#!/usr/bin/env python
"""How close is the specialist's training data to the benchmark?

Samples rows from every training source and reports the Hamming distance from each image's 64-bit
difference hash to the nearest benchmark image: the share the trainer drops (``<= dedup_hamming``)
and the share that sits just outside the threshold.

    python scripts/audit_leakage.py --config configs/experiments/dino_lora/dinov3l_mix.yaml \
        --data-root /content/train_src --benchmark-dir /content/crosstest --per-source 1000
"""
from __future__ import annotations

import argparse
import json
import random

import numpy as np
import pyarrow.parquet as pq

from sid_unet.utils.config import load_config
from train_specialist import _open, benchmark_hashes, dhash, fetch_source


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--benchmark-dir", required=True)
    ap.add_argument("--per-source", type=int, default=1000)
    args = ap.parse_args()

    cfg = load_config(args.config).to_dict()["data"]
    bench = benchmark_hashes(args.benchmark_dir)
    limit = int(cfg.get("dedup_hamming", 2))
    for spec in cfg["sources"]:
        src = fetch_source(dict(spec), args.data_root)
        rng = random.Random(0)
        files = list(src["train_files"])
        rng.shuffle(files)
        dist = []
        for path in files:
            for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=["image"]):
                for value in batch.column("image").to_pylist():
                    if rng.random() < 0.3:
                        h = np.uint64(dhash(_open(value).convert("RGB")))
                        dist.append(int(np.bitwise_count(np.bitwise_xor(bench, h)).min()))
                if len(dist) >= args.per_source:
                    break
            if len(dist) >= args.per_source:
                break
        d = np.array(dist)
        print(json.dumps({"source": src["name"], "sampled": len(d),
                          "dropped_pct": round(100 * float((d <= limit).mean()), 2),
                          "within_6_bits_pct": round(100 * float((d <= 6).mean()), 2),
                          "median_distance": float(np.median(d))}), flush=True)


if __name__ == "__main__":
    main()
