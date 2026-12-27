"""DINO ViT + LoRA + multi-layer convolutional decoder for tamper localization.

A supervised "specialist" meant to complement clustering-based detectors (FOCAL), which miss
generative edits because nothing in their features was ever trained on them. The backbone
(DINOv3 / DINOv2 through ``timm``) stays frozen; LoRA on every attention ``qkv`` plus a small
decoder over four intermediate layers are trained.

LoRA is applied as a weight parametrization (``W + B·A``) rather than a wrapper module, because
some ``timm`` attention paths read ``qkv.weight`` directly and would silently bypass a wrapper.
The optional noise branch adds a high-pass residual stream at 1/4 resolution.

Lighter variants (``docs/specialist_compression.md``): ``depth`` keeps only the first blocks of a ViT,
``drop_blocks`` removes any blocks by their original index, ``mlp_hidden`` narrows every block's MLP (weights
for a narrowed model come from ``scripts/compress_surgery.py``), ``train_backbone`` fine-tunes a small backbone as a whole, and convolutional backbones (ConvNeXt) feed
their four stages to the same decoder.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.parametrize as parametrize

DEFAULT_BACKBONE = "vit_large_patch16_dinov3.lvd1689m"


class LoRAWeight(nn.Module):
    """Parametrization returning ``W + (alpha / r) · B @ A``; ``B`` starts at zero (identity)."""

    def __init__(self, out_features: int, in_features: int, r: int, alpha: float) -> None:
        super().__init__()
        self.scaling = alpha / r
        self.lora_A = nn.Parameter(torch.empty(r, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=5 ** 0.5)

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        delta = self.lora_B.float() @ self.lora_A.float()
        return weight + (self.scaling * delta).to(weight.dtype)


def _conv_block(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
        nn.GroupNorm(16, out_ch),
        nn.GELU(),
    )


def narrow_mlp(mlp: nn.Module, hidden: int, keep: Optional[torch.Tensor] = None) -> None:
    """Shrink a two-layer (GELU) MLP to ``hidden`` units, in place, keeping units ``keep`` (default: the first)."""
    fc1, fc2 = mlp.fc1, mlp.fc2
    if getattr(mlp, "gate_mlp", None) is not None or fc2.in_features != fc1.out_features:
        raise ValueError("mlp_hidden needs a plain two-layer MLP (not SwiGLU)")
    keep = torch.arange(hidden) if keep is None else keep.sort().values
    first = nn.Linear(fc1.in_features, len(keep), bias=fc1.bias is not None)
    second = nn.Linear(len(keep), fc2.out_features, bias=fc2.bias is not None)
    with torch.no_grad():
        first.weight.copy_(fc1.weight[keep])
        second.weight.copy_(fc2.weight[:, keep])
        if fc1.bias is not None:
            first.bias.copy_(fc1.bias[keep])
        if fc2.bias is not None:
            second.bias.copy_(fc2.bias)
    for new, old in ((first, fc1), (second, fc2)):
        new.to(old.weight.device, old.weight.dtype).requires_grad_(old.weight.requires_grad)
    mlp.fc1, mlp.fc2 = first, second
    if isinstance(getattr(mlp, "norm", None), nn.LayerNorm):
        raise ValueError("mlp_hidden does not support MLPs with an inner norm")


class HighPassBranch(nn.Module):
    """Fixed second-derivative filters per colour channel followed by a small CNN (output stride 4)."""

    def __init__(self, out_channels: int = 64) -> None:
        super().__init__()
        kernels = torch.tensor(
            [
                [[0, 0, 0], [1, -2, 1], [0, 0, 0]],
                [[0, 1, 0], [0, -2, 0], [0, 1, 0]],
                [[-1, 2, -1], [2, -4, 2], [-1, 2, -1]],
            ],
            dtype=torch.float32,
        ) / 4.0
        self.register_buffer("kernels", kernels.repeat(3, 1, 1).unsqueeze(1), persistent=False)
        self.net = nn.Sequential(
            nn.Conv2d(9, 32, 3, stride=2, padding=1, bias=False), nn.GroupNorm(16, 32), nn.GELU(),
            nn.Conv2d(32, out_channels, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(16, out_channels), nn.GELU(),
            _conv_block(out_channels, out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = F.conv2d(x.float(), self.kernels, padding=1, groups=3)
        return self.net(residual.clamp(-3.0, 3.0))


class DinoLoRALocalizer(nn.Module):
    """Frozen DINO ViT with LoRA and a light FPN-less decoder; returns ``[B, 1, H, W]`` logits.

    Expects ImageNet-normalised input (the repository's default loader output).
    """

    def __init__(
        self,
        backbone_name: str = DEFAULT_BACKBONE,
        lora_r: int = 16,
        lora_alpha: float = 16.0,
        layer_indices: Optional[Sequence[int]] = None,
        decoder_dim: int = 256,
        noise_branch: bool = False,
        input_size: Optional[int] = None,
        pretrained: bool = True,
        allow_random_init: bool = False,
        grad_checkpointing: bool = False,
        depth: Optional[int] = None,
        train_backbone: bool = False,
        drop_blocks: Optional[Sequence[int]] = None,
        mlp_hidden: Optional[int] = None,
    ) -> None:
        super().__init__()
        if not pretrained and not allow_random_init:
            raise ValueError("dino_lora requires pretrained backbone weights (allow_random_init=False).")
        try:
            import timm
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError("dino_lora needs `timm` (pip install 'sid-unet[dino]')") from exc

        is_vit = "vit" in backbone_name
        self.backbone = timm.create_model(
            backbone_name, pretrained=pretrained, num_classes=0, **({"dynamic_img_size": True} if is_vit else {})
        )
        for p in self.backbone.parameters():
            p.requires_grad = bool(train_backbone)
        if grad_checkpointing and hasattr(self.backbone, "set_grad_checkpointing"):
            self.backbone.set_grad_checkpointing(True)

        if is_vit:
            if depth:
                if not 4 <= int(depth) <= len(self.backbone.blocks):
                    raise ValueError(f"depth must be between 4 and {len(self.backbone.blocks)}, got {depth}")
                self.backbone.blocks = self.backbone.blocks[: int(depth)]
            if drop_blocks:
                gone = {int(i) for i in drop_blocks}
                if not gone <= set(range(len(self.backbone.blocks))):
                    raise ValueError(f"drop_blocks {sorted(gone)} outside 0..{len(self.backbone.blocks) - 1}")
                self.backbone.blocks = nn.ModuleList(
                    b for i, b in enumerate(self.backbone.blocks) if i not in gone)
            if mlp_hidden:
                for block in self.backbone.blocks:
                    narrow_mlp(block.mlp, int(mlp_hidden))
            blocks = len(self.backbone.blocks)
            default_indices = [blocks * k // 4 - 1 for k in (1, 2, 3, 4)]
            self.patch_size = int(self.backbone.patch_embed.patch_size[0])
        else:
            if depth or drop_blocks or mlp_hidden:
                raise ValueError("depth, drop_blocks and mlp_hidden are only defined for ViT backbones")
            lora_r = 0  # no attention to adapt
            default_indices = [0, 1, 2, 3]
            self.patch_size = 32  # total stride: input sides are rounded to it
        self.is_vit = is_vit
        self.layer_indices: List[int] = [int(i) for i in layer_indices] if layer_indices else default_indices
        self.input_size = int(input_size) if input_size else None
        self.lora_r = int(lora_r)
        if self.lora_r > 0:
            for block in self.backbone.blocks:
                qkv = block.attn.qkv
                parametrize.register_parametrization(
                    qkv, "weight",
                    LoRAWeight(qkv.out_features, qkv.in_features, self.lora_r, float(lora_alpha)),
                    unsafe=True,
                )

        dims = (
            [self.backbone.embed_dim] * len(self.layer_indices) if is_vit
            else [self.backbone.feature_info[i]["num_chs"] for i in self.layer_indices]
        )
        self.laterals = nn.ModuleList(
            nn.Sequential(nn.Conv2d(dim, decoder_dim, 1, bias=False), nn.GroupNorm(16, decoder_dim))
            for dim in dims
        )
        self.fuse = _conv_block(decoder_dim * len(self.layer_indices), decoder_dim)
        self.up1 = _conv_block(decoder_dim, decoder_dim // 2)
        self.up2 = _conv_block(decoder_dim // 2, decoder_dim // 4)
        self.noise = HighPassBranch(decoder_dim // 4) if noise_branch else None
        head_in = decoder_dim // 4 * (2 if noise_branch else 1)
        self.head = nn.Sequential(_conv_block(head_in, decoder_dim // 4), nn.Conv2d(decoder_dim // 4, 1, 1))
        # start near the typical foreground fraction instead of p=0.5 everywhere
        nn.init.constant_(self.head[-1].bias, -2.0)
        self.in_channels, self.out_channels = 3, 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        height, width = x.shape[-2:]
        target = self.input_size or max(height, width)
        side = max(self.patch_size, round(target / self.patch_size) * self.patch_size)
        inp = x if (height, width) == (side, side) else F.interpolate(
            x.float(), size=(side, side), mode="bilinear", align_corners=False
        ).to(x.dtype)
        feats = self.backbone.forward_intermediates(
            inp, indices=self.layer_indices, output_fmt="NCHW", intermediates_only=True, norm=self.is_vit
        )
        maps = [lat(f) for lat, f in zip(self.laterals, feats)]
        if not self.is_vit:  # stages have different strides: meet at the second one (stride 8)
            size = feats[min(1, len(feats) - 1)].shape[-2:]
            maps = [F.interpolate(m, size=size, mode="bilinear", align_corners=False) for m in maps]
        y = self.fuse(torch.cat(maps, dim=1))
        y = self.up1(F.interpolate(y, scale_factor=2, mode="bilinear", align_corners=False))
        # ViT features sit at stride 16 and need both upsamplings to reach stride 4
        y = self.up2(F.interpolate(y, scale_factor=2 if self.is_vit else 1, mode="bilinear", align_corners=False))
        if self.noise is not None:
            noise = self.noise(inp)
            y = F.interpolate(y, size=noise.shape[-2:], mode="bilinear", align_corners=False)
            y = torch.cat([y, noise.to(y.dtype)], dim=1)
        logits = self.head(y)
        return F.interpolate(logits.float(), size=(height, width), mode="bilinear", align_corners=False)
