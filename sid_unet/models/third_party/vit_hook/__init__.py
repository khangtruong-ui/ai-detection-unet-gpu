"""ViT-Hook modules (Mei et al., "Vision Transformer Hook for Dense Predictions", Pattern Recognition 2026), vendored from
https://github.com/siyuan-mei/ViT-Hook at commit a5f5fb02813a7c33618e5aa14f96101181d89363 under the Apache License 2.0
(LICENSE in this directory).

  hook_modules.py   mmseg/models/backbones/vit_hooks/hook_modules.py

Changes (marked "# modified" in the file): MSDeformAttn comes from ``..deformable_attn`` (the same Deformable DETR
module); the flash_attn MHA is timm's Attention (same parameters and result, PyTorch's FlashAttention kernel).
Everything else is unchanged.
"""
