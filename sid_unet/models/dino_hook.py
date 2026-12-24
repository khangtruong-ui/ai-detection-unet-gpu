"""DINOv3 ViT-L/16 + QKV LoRA + ViT-Hook + FPN tamper localizer.

The backbone is the DINOv3 + LoRA baseline of "DINOv3 Beats Specialized Detectors" (arXiv 2604.16083)
with ViT-Hook (Mei et al., Pattern Recognition 2026) on top: a small CNN produces tokens at 1/8, 1/16 and
1/32, ``num_hook`` hooks let them read the ViT's last block through deformable cross-attention, and an FPN
on the two finest levels feeds a small convolutional decoder. Logits come out at 1/4 and are upsampled to
the input size. Only LoRA, hook and decoder train.

LoRA is the weight parametrization of :mod:`sid_unet.models.dino_lora` (``W + alpha/r * B A``). It is
mathematically identical to PEFT's LoRA linear layer, but cannot be silently bypassed by ``timm`` attention
paths that read ``qkv.weight`` directly. Checkpoints written by the original training script (``{"model":
...}`` with PEFT key names) load through the same ``load_state_dict``.
"""
from __future__ import annotations

import math
from collections import OrderedDict
from functools import partial
from typing import Dict, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.parametrize as parametrize
from torch.utils.checkpoint import checkpoint
from torchvision.ops import FeaturePyramidNetwork

from sid_unet.models.dino_lora import DEFAULT_BACKBONE, LoRAWeight

__all__ = ["DinoHookLocalizer", "convert_peft_keys"]

# PEFT wraps ``attn.qkv`` in a module; the parametrization used here keeps the Linear itself.
_PEFT_KEYS = {
    ".qkv.lora_A.default.weight": ".qkv.parametrizations.weight.0.lora_A",
    ".qkv.lora_B.default.weight": ".qkv.parametrizations.weight.0.lora_B",
    ".qkv.base_layer.weight": ".qkv.parametrizations.weight.original",
    ".qkv.base_layer.bias": ".qkv.bias",
}


def convert_peft_keys(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Rename PEFT LoRA keys (the original repository's checkpoints) to this module's names."""
    out = {}
    for key, value in state_dict.items():
        for old, new in _PEFT_KEYS.items():
            if key.endswith(old):
                key = key[: -len(old)] + new
                break
        out[key] = value
    return out


def _init_weights(m: nn.Module) -> None:
    """Official ViT-Adapter / ViT-Hook initialisation."""
    from timm.layers import trunc_normal_

    if isinstance(m, nn.Linear):
        trunc_normal_(m.weight, std=0.02)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, (nn.LayerNorm, nn.BatchNorm2d, nn.SyncBatchNorm)):
        nn.init.constant_(m.bias, 0)
        nn.init.constant_(m.weight, 1.0)
    elif isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels // m.groups
        m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
        if m.bias is not None:
            m.bias.data.zero_()


class Conv3Decoder(nn.Module):
    """``[B C h w] -> [B 1 h w]``: two conv3x3-BN-ReLU blocks halving the width, then conv1x1."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(dim, dim // 2, 3, padding=1), nn.BatchNorm2d(dim // 2), nn.ReLU(inplace=True),
            nn.Conv2d(dim // 2, dim // 4, 3, padding=1), nn.BatchNorm2d(dim // 4), nn.ReLU(inplace=True),
            nn.Conv2d(dim // 4, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FpnDecoder(nn.Module):
    """FPN over the ``levels`` finest maps of the pyramid, then :class:`Conv3Decoder` on the finest output."""

    def __init__(self, in_dim: int, dim: int, levels: int) -> None:
        super().__init__()
        self.levels = levels
        self.fpn = FeaturePyramidNetwork([in_dim] * levels, dim)
        self.inner = Conv3Decoder(dim)

    def forward(self, feats) -> torch.Tensor:
        out = self.fpn(OrderedDict((str(i), f) for i, f in enumerate(feats[: self.levels])))
        return self.inner(out["0"])


class DinoViTHook(nn.Module):
    """ViT-Hook on a ``timm`` DINOv3 ViT: ``forward(backbone, image)`` returns ``[f4, f8, f16, f32]``.

    Parameters, initialisation and forward follow the official ``DINOHook``; only the ViT side differs
    (DINOv3's RoPE and CLS / register tokens). Nothing flows back into the ViT stream.
    """

    def __init__(
        self,
        dim: int,
        num_hook: int = 4,
        conv_inplane: int = 64,
        heads: int = 16,
        n_points: int = 4,
        deform_ratio: float = 0.5,
        msmlp_ratio: float = 0.25,
        drop_path: float = 0.4,
        pos_grid: int = 32,
        hook_checkpoint: bool = True,
        vit_checkpoint_blocks: Sequence[int] = (),
    ) -> None:
        super().__init__()
        from sid_unet.models.third_party.deformable_attn.ms_deform_attn import MSDeformAttn
        from sid_unet.models.third_party.vit_hook.hook_modules import HookModule, SpatialPriorModule

        self.grid = int(pos_grid)
        self.hook_checkpoint = bool(hook_checkpoint)
        self.vit_checkpoint_blocks = tuple(int(b) for b in vit_checkpoint_blocks)
        self.level_embed = nn.Parameter(torch.zeros(3, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.grid * self.grid, dim))
        self.spm = SpatialPriorModule(inplanes=conv_inplane, embed_dim=dim, with_cp=False)
        self.hooks = nn.ModuleList(
            HookModule(
                dim=dim, num_heads=heads, n_points=n_points, deform_ratio=deform_ratio,
                with_self_attn=True, use_self_flash_attn=True, use_cross_flash_attn=False, with_msmlp=True,
                msmlp_ratio=msmlp_ratio, drop_path=drop_path, norm_layer=partial(nn.LayerNorm, eps=1e-6),
            )
            for _ in range(num_hook)
        )
        self.outlayer1 = nn.SyncBatchNorm(dim)
        self.outlayer2 = nn.SyncBatchNorm(dim)
        self.outlayer3 = nn.SyncBatchNorm(dim)
        self.outlayer4 = nn.SyncBatchNorm(dim)
        self.up = nn.ConvTranspose2d(dim, dim, 2, 2)
        for module in (self.hooks, self.up, self.spm):
            module.apply(_init_weights)
        for module in self.modules():
            if isinstance(module, MSDeformAttn):
                module._reset_parameters()

    def vit_feature(self, backbone: nn.Module, image: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
        """Plain DINOv3 pass: patch tokens ``[B, H*W, C]`` after the last block (no final norm)."""
        height, width = backbone.patch_embed.dynamic_feat_size(image.shape[-2:])
        x, rope = backbone._pos_embed(backbone.patch_embed(image))
        x = backbone.norm_pre(x)
        for number, block in enumerate(backbone.blocks, 1):
            if number in self.vit_checkpoint_blocks and torch.is_grad_enabled():
                x = checkpoint(block, x, rope=rope, use_reentrant=False)
            else:
                x = block(x, rope=rope)
        return x[:, backbone.num_prefix_tokens:], height, width

    @staticmethod
    def _resize(pos: torch.Tensor, size: Tuple[int, int]) -> torch.Tensor:
        if pos.shape[-2:] != size:
            pos = F.interpolate(pos.float(), size=size, mode="bicubic", antialias=True)
        return pos.flatten(2).transpose(1, 2)

    def _add_pos_level_embed(self, c2, c3, c4, height: int, width: int):
        pos = self.pos_embed.transpose(1, 2).unflatten(2, (self.grid, self.grid))
        if (height, width) != (self.grid, self.grid):  # other input size: first to its 1/16 grid, as official
            pos = F.interpolate(pos.float(), size=(height, width), mode="bicubic", antialias=True)
        c2 = c2 + self.level_embed[0] + self._resize(pos, (height * 2, width * 2))
        c3 = c3 + self.level_embed[1] + self._resize(pos, (height, width))
        c4 = c4 + self.level_embed[2] + self._resize(pos, (height // 2, width // 2))
        return c2, c3, c4

    def forward(self, backbone: nn.Module, image: torch.Tensor):
        from sid_unet.models.third_party.vit_hook.hook_modules import multiscale_deform_inputs

        x, height, width = self.vit_feature(backbone, image)
        batch, _, dim = x.shape
        # 1. CNN tokens at 1/8, 1/16, 1/32 in one sequence (c1 at 1/4 skips the hooks)
        c1, c2, c3, c4 = self.spm(image)
        c2, c3, c4 = self._add_pos_level_embed(c2, c3, c4, height, width)
        sizes = [c2.size(1), c3.size(1), c4.size(1)]
        c = torch.cat([c2, c3, c4], dim=1)
        # 2. hooks: the CNN tokens read the ViT feature
        inputs1, inputs2 = multiscale_deform_inputs(image, image.shape[-2] // height)
        for hook in self.hooks:
            if self.hook_checkpoint and torch.is_grad_enabled():
                c = checkpoint(hook, c, x, inputs1, inputs2, height, width, use_reentrant=False)
            else:
                c = hook(c, x, inputs1, inputs2, height, width)
        # 3. back to maps, 1/4 from 1/8
        c2, c3, c4 = c.split(sizes, dim=1)
        c1 = c1.transpose(1, 2).reshape(batch, dim, height * 4, width * 4)
        c2 = c2.transpose(1, 2).reshape(batch, dim, height * 2, width * 2)
        c3 = c3.transpose(1, 2).reshape(batch, dim, height, width)
        c4 = c4.transpose(1, 2).reshape(batch, dim, height // 2, width // 2)
        c1 = c1 + self.up(c2)
        # 4. add the ViT feature to every level
        x = x.transpose(1, 2).reshape(batch, dim, height, width)
        c1, c2, c4 = [
            f + F.interpolate(x, size=f.shape[-2:], mode="bilinear", align_corners=False) for f in (c1, c2, c4)
        ]
        c3 = c3 + x
        return [self.outlayer1(c1), self.outlayer2(c2), self.outlayer3(c3), self.outlayer4(c4)]


class DinoHookLocalizer(nn.Module):
    """``[B, 3, H, W]`` ImageNet-normalised images to ``[B, 1, H, W]`` tamper logits.

    Args:
        input_size: run the network at this side length whatever the input size (``None``: the input's
            own size, rounded to a multiple of 32).
        lora_r: LoRA rank on every attention ``qkv`` (0 disables LoRA: only hook and decoder train).
        pos_grid: side of the learned position embedding, the training input size / 16.
        vit_checkpoint_blocks: 1-based ViT blocks to gradient-checkpoint.
    """

    def __init__(
        self,
        backbone_name: str = DEFAULT_BACKBONE,
        lora_r: int = 64,
        lora_alpha: float = 128.0,
        num_hook: int = 4,
        conv_inplane: int = 64,
        heads: int = 16,
        n_points: int = 4,
        deform_ratio: float = 0.5,
        msmlp_ratio: float = 0.25,
        drop_path: float = 0.4,
        pos_grid: int = 32,
        hook_checkpoint: bool = True,
        vit_checkpoint_blocks: Sequence[int] = (12, 24),
        fpn_levels: int = 2,
        fpn_dim: int = 256,
        input_size=None,
        pretrained: bool = True,
        allow_random_init: bool = False,
    ) -> None:
        super().__init__()
        if not pretrained and not allow_random_init:
            raise ValueError("dino_hook requires pretrained backbone weights (allow_random_init=False).")
        try:
            import timm
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError("dino_hook needs `timm` (pip install 'sid-unet[dino]')") from exc

        self.backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0,
                                          dynamic_img_size=True)
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.lora_r = int(lora_r)
        if self.lora_r > 0:
            for block in self.backbone.blocks:
                qkv = block.attn.qkv
                parametrize.register_parametrization(
                    qkv, "weight",
                    LoRAWeight(qkv.out_features, qkv.in_features, self.lora_r, float(lora_alpha)),
                    unsafe=True,
                )
        dim = self.backbone.embed_dim
        self.hook = DinoViTHook(
            dim, num_hook=num_hook, conv_inplane=conv_inplane, heads=heads, n_points=n_points,
            deform_ratio=deform_ratio, msmlp_ratio=msmlp_ratio, drop_path=drop_path, pos_grid=pos_grid,
            hook_checkpoint=hook_checkpoint, vit_checkpoint_blocks=vit_checkpoint_blocks,
        )
        self.decoder = FpnDecoder(dim, int(fpn_dim), int(fpn_levels))
        # pyramid levels the decoder never reads get no gradient: freeze them (DDP rejects unused trainables)
        for level in range(int(fpn_levels) + 1, 5):
            getattr(self.hook, f"outlayer{level}").requires_grad_(False)
        for block in self.decoder.fpn.layer_blocks[1:]:  # only the finest FPN output is decoded
            block.requires_grad_(False)
        self.input_size = int(input_size) if input_size else None
        self.in_channels, self.out_channels = 3, 1

    def train(self, mode: bool = True) -> "DinoHookLocalizer":
        super().train(mode)
        self.backbone.eval()  # frozen backbone: no dropout / drop-path
        return self

    def _is_frozen_key(self, key: str) -> bool:
        return key.startswith("backbone.") and not key.endswith(("lora_A", "lora_B"))

    def slim_state_dict(self) -> Dict[str, torch.Tensor]:
        """Everything but the frozen backbone, which ``timm`` rebuilds: ~0.16 GB instead of 1.3 GB."""
        return {k: v for k, v in self.state_dict().items() if not self._is_frozen_key(k)}

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        state_dict = convert_peft_keys(state_dict)
        if not any(self._is_frozen_key(k) for k in state_dict):  # a slim checkpoint: keep the timm backbone
            state_dict.update({k: v for k, v in self.state_dict().items() if self._is_frozen_key(k)})
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def load_lora(self, state_dict: Dict[str, torch.Tensor], scaling: float) -> int:
        """Warm-start the LoRA from a lower-or-equal-rank LoRA of the same backbone, e.g. ``dino_lora``.

        ``scaling`` is the source's ``alpha / r``. The source factors fill the first ranks (``B`` rescaled to
        this model's ``alpha / r``) and the other ranks keep ``B = 0``, so the adapted ViT computes exactly
        what the source's did. Returns the number of blocks loaded.
        """
        source = convert_peft_keys(state_dict)
        loaded = 0
        with torch.no_grad():
            for index, block in enumerate(self.backbone.blocks):
                prefix = f"backbone.blocks.{index}.attn.qkv.parametrizations.weight.0."
                if prefix + "lora_A" not in source:
                    continue
                lora = block.attn.qkv.parametrizations.weight[0]
                a, b = source[prefix + "lora_A"], source[prefix + "lora_B"]
                rank = a.shape[0]
                if rank > lora.lora_A.shape[0] or a.shape[1] != lora.lora_A.shape[1]:
                    raise ValueError(f"LoRA of rank {rank} and width {a.shape[1]} does not fit into "
                                     f"{tuple(lora.lora_A.shape)}")
                lora.lora_A[:rank] = a
                lora.lora_B.zero_()
                lora.lora_B[:, :rank] = b * (scaling / lora.scaling)
                loaded += 1
        if not loaded:
            raise ValueError("no LoRA weights of this backbone found in the source checkpoint")
        return loaded

    def load_original_checkpoint(self, path: str) -> dict:
        """Load a ``best_model.ckpt`` / ``last.ckpt`` of the original training script.

        Those hold only the trained parts (LoRA, hook, decoder); the backbone stays as built by ``timm``.
        """
        state = torch.load(path, map_location="cpu", weights_only=True)
        weights = convert_peft_keys(state["model"])
        result = self.load_state_dict(weights, strict=False)
        lacking = [k for k in result.missing_keys
                   if k.startswith(("hook.", "decoder.")) or k.endswith(("lora_A", "lora_B"))]
        if lacking or result.unexpected_keys:
            raise ValueError(f"{path}: missing trained weights {lacking[:3]}, unexpected {result.unexpected_keys[:3]}")
        return state

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        height, width = x.shape[-2:]
        if self.input_size:
            size = (self.input_size, self.input_size)
        else:
            size = (max(32, round(height / 32) * 32), max(32, round(width / 32) * 32))
        size = tuple(max(32, round(s / 32) * 32) for s in size)
        inp = x if (height, width) == size else F.interpolate(
            x.float(), size=size, mode="bilinear", align_corners=False
        ).to(x.dtype)
        logits = self.decoder(self.hook(self.backbone, inp))
        return F.interpolate(logits.float(), size=(height, width), mode="bilinear", align_corners=False)
