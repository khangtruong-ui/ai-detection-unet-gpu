#!/usr/bin/env python
"""D7 step 0: is the specialist's loss on its own held-out sources a matter of edit size?

    python scripts/heldout_area.py --data-root train_src --model hf://repo:file --out step0.json
"""
from __future__ import annotations

import argparse
import json
import random

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image

from train_specialist import load_teacher, mean_iou, row_to_pair, to_tensors

BINS = ((0.0, 0.02), (0.02, 0.05), (0.05, 0.15), (0.15, 0.4), (0.4, 1.01))


def held_out(path: str, size: int, limit: int):
    rng = random.Random(0)
    xs, ys = [], []
    pf = pq.ParquetFile(path)
    cols = [c for c in ("image", "mask", "label") if c in pf.schema_arrow.names]
    for batch in pf.iter_batches(batch_size=32, columns=cols):
        for row in batch.to_pylist():
            pair = row_to_pair(row, {"keep_real": 0.0, "keep_synthetic": 0.0}, rng)
            if pair is None:
                continue
            x, y = to_tensors(pair[0].resize((size, size), Image.BILINEAR), pair[1].resize((size, size), Image.NEAREST))
            if y.any():
                xs.append(x.half())
                ys.append(y)
            if len(xs) >= limit:
                return torch.stack(xs), torch.stack(ys)
    return torch.stack(xs), torch.stack(ys)


def summary(iou: np.ndarray, area: np.ndarray) -> dict:
    lost = 1 - iou
    out = {"n": len(iou), "iou": float(iou.mean()), "bins": {}}
    for lo, hi in BINS:
        m = (area >= lo) & (area < hi)
        if m.any():
            out["bins"][f"{lo:.2f}-{min(hi, 1.0):.2f}"] = {
                "n": int(m.sum()), "iou": float(iou[m].mean()), "share_of_lost": float(lost[m].sum() / lost.sum())}
    big = area >= 0.05
    out["iou_5pct_or_more"] = float(iou[big].mean()) if big.any() else None
    out["share_of_lost_under_5pct"] = float(lost[~big].sum() / lost.sum())
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--sources", nargs="+", default=["casia2", "defacto", "opensdi_sd15"])
    ap.add_argument("--size", type=int, default=768)
    ap.add_argument("--limit", type=int, default=400)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_teacher(args.model, device)
    result, pooled = {}, []
    for name in args.sources:
        with open(f"{args.data_root}/_split_{name}.json") as f:
            x, y = held_out(json.load(f)["val_file"], args.size, args.limit)
        iou = mean_iou(model, x, y, device, batch=args.batch)
        area = y.flatten(1).mean(1).numpy()
        result[name] = summary(iou, area)
        if name in ("casia2", "defacto"):
            pooled.append((iou, area))
        print(name, json.dumps(result[name]), flush=True)
    result["casia2+defacto"] = summary(np.concatenate([p[0] for p in pooled]), np.concatenate([p[1] for p in pooled]))
    result["stop_d7"] = result["casia2+defacto"]["iou_5pct_or_more"] >= 0.75
    print(json.dumps({"casia2+defacto": result["casia2+defacto"], "stop_d7": result["stop_d7"]}, indent=1))
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
