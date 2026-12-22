"""DINO ViT + LoRA + multi-layer convolutional decoder for tamper localization.

A supervised "specialist" meant to complement clustering-based detectors (FOCAL), which miss
generative edits because nothing in their features was ever trained on them. The backbone
(DINOv3 / DINOv2 through ``timm``) stays frozen; LoRA on every attention ``qkv`` plus a small
decoder over four intermediate layers are trained.

LoRA is applied as a weight parametrization (``W + B·A``) rather than a wrapper module, because
some ``timm`` attention paths read ``qkv.weight`` directly and would silently bypass a wrapper.
The optional noise branch adds a high-pass residual stream at 1/4 resolution.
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
    ) -> None:
        super().__init__()
        if not pretrained and not allow_random_init:
            raise ValueError("dino_lora requires pretrained backbone weights (allow_random_init=False).")
        try:
            import timm
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError("dino_lora needs `timm` (pip install 'sid-unet[dino]')") from exc

        self.backbone = timm.create_model(
            backbone_name, pretrained=pretrained, num_classes=0, dynamic_img_size=True
        )
        for p in self.backbone.parameters():
            p.requires_grad = False
        if grad_checkpointing and hasattr(self.backbone, "set_grad_checkpointing"):
            self.backbone.set_grad_checkpointing(True)

        depth = len(self.backbone.blocks)
        self.layer_indices: List[int] = (
            [int(i) for i in layer_indices]
            if layer_indices
            else [depth * k // 4 - 1 for k in (1, 2, 3, 4)]
        )
        self.patch_size = int(self.backbone.patch_embed.patch_size[0])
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

        dim = self.backbone.embed_dim
        self.laterals = nn.ModuleList(
            nn.Sequential(nn.Conv2d(dim, decoder_dim, 1, bias=False), nn.GroupNorm(16, decoder_dim))
            for _ in self.layer_indices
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
            inp, indices=self.layer_indices, output_fmt="NCHW", intermediates_only=True, norm=True
        )
        y = self.fuse(torch.cat([lat(f) for lat, f in zip(self.laterals, feats)], dim=1))
        y = self.up1(F.interpolate(y, scale_factor=2, mode="bilinear", align_corners=False))
        y = self.up2(F.interpolate(y, scale_factor=2, mode="bilinear", align_corners=False))
        if self.noise is not None:
            noise = self.noise(inp)
            y = F.interpolate(y, size=noise.shape[-2:], mode="bilinear", align_corners=False)
            y = torch.cat([y, noise.to(y.dtype)], dim=1)
        logits = self.head(y)
        return F.interpolate(logits.float(), size=(height, width), mode="bilinear", align_corners=False)
