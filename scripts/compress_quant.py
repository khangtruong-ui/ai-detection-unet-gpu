#!/usr/bin/env python
"""Storage-only compression of a ``dino_lora`` checkpoint: merge LoRA, then round weights to ``--bits``.

The output is an ordinary checkpoint (``lora_r: 0``) whose weights are already rounded and de-quantized, so
accuracy can be measured with ``scripts/probe_cache.py``. It changes file size, not compute.

    python scripts/compress_quant.py --model hf://...:vitl_lora_ft768/checkpoint_best.pt --bits 8 --out int8.pt
"""
from __future__ import annotations

import argparse

import torch
import torch.nn.utils.parametrize as parametrize

from sid_unet.models.unet import UNet


def merge_lora(model) -> int:
    """Fold every LoRA update into its weight; returns how many were folded."""
    n = 0
    for module in model.modules():
        if parametrize.is_parametrized(module, "weight"):
            parametrize.remove_parametrizations(module, "weight", leave_parametrized=True)
            n += 1
    return n


def round_weights(state: dict, bits: int) -> dict:
    """Symmetric per-output-channel rounding of every matrix / kernel to ``bits``; other tensors are untouched."""
    levels = 2 ** (bits - 1) - 1
    out = {}
    for name, w in state.items():
        if w.ndim >= 2 and w.is_floating_point():
            scale = w.float().flatten(1).abs().amax(1).clamp(min=1e-12) / levels
            scale = scale.view(-1, *([1] * (w.ndim - 1)))
            w = (torch.round(w.float() / scale) * scale).to(w.dtype)
        out[name] = w
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--bits", type=int, default=16, help="16: merge only (stored as fp16)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    model, cfg = UNet.from_checkpoint(args.model, device="cpu", return_config=True)
    cfg = cfg.to_dict() if hasattr(cfg, "to_dict") else dict(cfg)
    print(f"merged {merge_lora(model)} LoRA weights", flush=True)
    cfg["model"]["lora_r"] = 0
    state = {k: v.detach() for k, v in model.state_dict().items()}
    if args.bits < 16:
        state = round_weights(state, args.bits)
    state = {k: v.half() if v.is_floating_point() else v for k, v in state.items()}
    params = sum(v.numel() for v in state.values())
    print(f"params {params / 1e6:.1f}M -> {params * min(args.bits, 16) / 8e6:.0f} MB at {args.bits} bits", flush=True)
    torch.save({"model_state_dict": state, "config": cfg, "global_step": 0, "epoch": 0}, args.out)


if __name__ == "__main__":
    main()
