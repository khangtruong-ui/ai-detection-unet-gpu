#!/usr/bin/env python
"""WiSE-FT weight-space interpolation between two sid-unet checkpoints.

    out = alpha * finetuned + (1 - alpha) * base      (floating-point tensors with identical shape/key)

Keys that exist in only one checkpoint (e.g. LoRA / newly added modules) are copied from the checkpoint that has
them; non-float tensors are taken from the fine-tuned checkpoint. Optimizer/scheduler state is dropped so the
result is a clean inference/warm-start checkpoint.

    python scripts/wise_ft.py --base v4.pt --finetuned e3.pt --alpha 0.65 --out wise.pt
"""
from __future__ import annotations

import argparse

import torch


def interpolate_state_dicts(base: dict, ft: dict, alpha: float) -> tuple[dict, dict]:
    out, stats = {}, {"interpolated": 0, "copied_ft_only": 0, "copied_base_only": 0, "non_float_from_ft": 0, "shape_mismatch": 0}
    for k, v_ft in ft.items():
        v_base = base.get(k)
        if v_base is None:
            out[k] = v_ft
            stats["copied_ft_only"] += 1
        elif not (torch.is_tensor(v_ft) and v_ft.is_floating_point()):
            out[k] = v_ft
            stats["non_float_from_ft"] += 1
        elif v_ft.shape != v_base.shape:
            out[k] = v_ft
            stats["shape_mismatch"] += 1
        else:
            out[k] = (alpha * v_ft.float() + (1.0 - alpha) * v_base.to(v_ft.device).float()).to(v_ft.dtype)
            stats["interpolated"] += 1
    for k, v in base.items():
        if k not in out:
            out[k] = v
            stats["copied_base_only"] += 1
    return out, stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="reference checkpoint (alpha=0)")
    ap.add_argument("--finetuned", required=True, help="adapted checkpoint (alpha=1)")
    ap.add_argument("--alpha", type=float, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cb = torch.load(a.base, map_location="cpu", weights_only=False)
    cf = torch.load(a.finetuned, map_location="cpu", weights_only=False)
    sb = cb.get("model_state_dict", cb)
    sf = cf.get("model_state_dict", cf)
    merged, stats = interpolate_state_dicts(sb, sf, a.alpha)
    out = {k: v for k, v in cf.items() if k not in ("optimizer_state_dict", "scheduler_state_dict", "scaler_state_dict")} if isinstance(cf, dict) and "model_state_dict" in cf else {}
    out["model_state_dict"] = merged
    out["wise_ft"] = {"alpha": a.alpha, "base": a.base, "finetuned": a.finetuned, **stats}
    torch.save(out, a.out)
    print(f"saved {a.out}: {stats}")


if __name__ == "__main__":
    main()
