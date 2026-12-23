#!/usr/bin/env python
"""Average cached probability maps of several models, so that ``scripts/probe_fuse.py`` can score the mean.

This is the offline form of the ``routed`` model's list-of-experts setting.

    python scripts/probe_average.py --probes /content/probes --members ft768 hook --name ens
"""
from __future__ import annotations

import argparse

import numpy as np

from probe_cache import save_atomic


def average(maps) -> np.ndarray:
    """Mean of uint8 probability stacks, rounded back to uint8."""
    total = np.zeros(maps[0].shape, dtype=np.float32)
    for m in maps:
        total += m
    return np.round(total / len(maps)).astype(np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probes", required=True)
    ap.add_argument("--members", nargs="+", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--sets", nargs="+", default=["dev", "eval"])
    args = ap.parse_args()
    for split in args.sets:
        data = [np.load(f"{args.probes}/prob_{m}_{split}.npz") for m in args.members]
        if any(not np.array_equal(d["row"], data[0]["row"]) for d in data):
            raise SystemExit(f"{split}: the members were cached for different rows")
        save_atomic(f"{args.probes}/prob_{args.name}_{split}.npz",
                    prob=average([d["prob"] for d in data]), row=data[0]["row"])
        print(f"{args.name} {split}: mean of {', '.join(args.members)}")


if __name__ == "__main__":
    main()
