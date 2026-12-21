#!/usr/bin/env python
"""Uniform model soup: average the weights of several checkpoints fine-tuned from the same initialization.

    python scripts/model_soup.py --ckpts e1.pt e3.pt e6.pt --out soup.pt [--weights 1 1 2]

Floating-point tensors with identical shape are (weighted-)averaged in fp32 and cast back; everything else is
taken from the first checkpoint. Optimizer/scheduler state is dropped.
"""
from __future__ import annotations

import argparse

import torch


def soup_state_dicts(states: list[dict], weights: list[float]) -> dict:
    total = float(sum(weights))
    out = {}
    for k, v0 in states[0].items():
        if torch.is_tensor(v0) and v0.is_floating_point() and all(k in s and s[k].shape == v0.shape for s in states):
            acc = torch.zeros_like(v0, dtype=torch.float32)
            for s, w in zip(states, weights):
                acc += (w / total) * s[k].float()
            out[k] = acc.to(v0.dtype)
        else:
            out[k] = v0
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--weights", nargs="*", type=float, default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    weights = a.weights or [1.0] * len(a.ckpts)
    assert len(weights) == len(a.ckpts), "--weights must match --ckpts"
    cks = [torch.load(p, map_location="cpu", weights_only=False) for p in a.ckpts]
    states = [c.get("model_state_dict", c) for c in cks]
    merged = soup_state_dicts(states, weights)
    first = cks[0]
    out = {k: v for k, v in first.items() if k not in ("optimizer_state_dict", "scheduler_state_dict", "scaler_state_dict")} if "model_state_dict" in first else {}
    out["model_state_dict"] = merged
    out["soup"] = {"ckpts": a.ckpts, "weights": weights}
    torch.save(out, a.out)
    print(f"saved {a.out} from {len(a.ckpts)} checkpoints")


if __name__ == "__main__":
    main()
