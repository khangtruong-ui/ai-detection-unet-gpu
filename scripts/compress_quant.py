#!/usr/bin/env python
"""Storage-only compression of a ``dino_lora`` checkpoint: merge LoRA, then round weights to ``--bits``.

``--out`` is an ordinary checkpoint (``lora_r: 0``) whose weights are already rounded and de-quantized, so
accuracy can be measured with ``scripts/probe_cache.py``. ``--pack`` writes the small file (8-bit integers
plus one scale per output channel) and ``--unpack`` turns it back into that checkpoint. This changes file
size, not compute.

    python scripts/compress_quant.py --model hf://...:vitl_lora_ft768/checkpoint_best.pt --bits 8 --pack int8.pt
    python scripts/compress_quant.py --unpack int8.pt --out checkpoint.pt
"""
from __future__ import annotations

import argparse
import os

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


def pack(state: dict) -> dict:
    """8-bit integers and per-output-channel scales for matrices / kernels, fp16 for everything else."""
    out = {}
    for name, w in state.items():
        if w.ndim >= 2 and w.is_floating_point():
            scale = w.float().flatten(1).abs().amax(1).clamp(min=1e-12) / 127
            q = torch.round(w.float() / scale.view(-1, *([1] * (w.ndim - 1)))).to(torch.int8)
            out[name] = (q, scale)
        else:
            out[name] = w.half() if w.is_floating_point() else w
    return out


def unpack(packed: dict) -> dict:
    out = {}
    for name, v in packed.items():
        if isinstance(v, tuple):
            q, scale = v
            v = (q.float() * scale.view(-1, *([1] * (q.ndim - 1)))).half()
        out[name] = v
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=None)
    ap.add_argument("--bits", type=int, default=16, help="16: merge only (stored as fp16)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--pack", default=None, help="write the 8-bit file (needs --bits 8)")
    ap.add_argument("--unpack", default=None, help="an 8-bit file to turn back into a checkpoint (--out)")
    args = ap.parse_args()
    if args.unpack:
        packed = torch.load(args.unpack, map_location="cpu", weights_only=False)
        torch.save({**packed, "model_state_dict": unpack(packed["model_state_dict"])}, args.out)
        return
    if not args.model or not (args.out or args.pack) or (args.pack and args.bits != 8):
        ap.error("need --model and --out or --pack (the latter with --bits 8)")

    model, cfg = UNet.from_checkpoint(args.model, device="cpu", return_config=True)
    cfg = cfg.to_dict() if hasattr(cfg, "to_dict") else dict(cfg)
    print(f"merged {merge_lora(model)} LoRA weights", flush=True)
    cfg["model"]["lora_r"] = 0
    state = {k: v.detach() for k, v in model.state_dict().items()}
    if args.pack:
        torch.save({"model_state_dict": pack(state), "config": cfg, "global_step": 0, "epoch": 0}, args.pack)
        print(f"packed file {os.path.getsize(args.pack) / 1e6:.0f} MB", flush=True)
        if not args.out:
            return
    if args.bits < 16:
        state = round_weights(state, args.bits)
    state = {k: v.half() if v.is_floating_point() else v for k, v in state.items()}
    params = sum(v.numel() for v in state.values())
    print(f"params {params / 1e6:.1f}M -> {params * min(args.bits, 16) / 8e6:.0f} MB at {args.bits} bits", flush=True)
    torch.save({"model_state_dict": state, "config": cfg, "global_step": 0, "epoch": 0}, args.out)


if __name__ == "__main__":
    main()
