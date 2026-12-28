#!/usr/bin/env python
"""Cost of specialist variants: parameters, stored size, FLOPs, latency, throughput and memory.

Usage (on a GPU)::

    python scripts/compress_profile.py --out profile.json \
        teacher=hf://KhangTruong/focal-v6-specialist:vitl_lora_ft768/checkpoint_best.pt cut=outputs/cut/checkpoint_best.pt
"""
from __future__ import annotations

import argparse
import json
import time

import torch
from torch.utils.flop_counter import FlopCounterMode

from sid_unet.models.unet import UNet


def stored_mb(model, bytes_per_param: int = 2) -> float:
    """Size of an fp16 file with LoRA merged into the weights it adapts."""
    n = sum(p.numel() for name, p in model.named_parameters() if not name.endswith(("lora_A", "lora_B")))
    return n * bytes_per_param / 1e6


@torch.inference_mode()
def timed(model, x: torch.Tensor, dtype: torch.dtype, runs: int) -> float:
    """Median seconds per forward pass of batch ``x``."""
    times = []
    for i in range(runs + 3):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.autocast("cuda", dtype=dtype):
            model(x)
        torch.cuda.synchronize()
        if i >= 3:  # warm-up
            times.append(time.perf_counter() - t0)
    return sorted(times)[len(times) // 2]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+", help="name=checkpoint")
    ap.add_argument("--sizes", type=int, nargs="+", default=[768])
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    rows = []
    for item in args.models:
        name, ref = item.split("=", 1)
        model = UNet.from_checkpoint(ref).cuda().eval()
        model.input_size = None
        for size in args.sizes:
            one = torch.randn(1, 3, size, size, device="cuda")
            with torch.inference_mode(), FlopCounterMode(display=False) as flops:
                model(one)
            torch.cuda.reset_peak_memory_stats()
            latency = timed(model, one, dtype, args.runs)
            batched = timed(model, one.repeat(args.batch, 1, 1, 1), dtype, args.runs)
            rows.append({
                "name": name, "size": size, "params_m": sum(p.numel() for p in model.parameters()) / 1e6,
                "fp16_mb": stored_mb(model), "gflops": flops.get_total_flops() / 1e9,
                "latency_ms": latency * 1e3, "img_per_s": args.batch / batched,
                "peak_gb": torch.cuda.max_memory_allocated() / 2**30, "gpu": torch.cuda.get_device_name(),
                "dtype": str(dtype),
            })
            print(json.dumps(rows[-1]), flush=True)
        del model
        torch.cuda.empty_cache()
    with open(args.out, "w") as f:
        json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
