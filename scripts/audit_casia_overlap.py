#!/usr/bin/env python
"""Which benchmark CASIA *test* images also appear in the CASIA-v2.0 *training* split?

Matches every ``eval`` image of the CASIA sub-datasets (the images ``sid-cross-eval`` scores) against
all CASIA-v2.0 training shards of ``KhangTruong/MVSS-train-set`` -- the split FOCAL v4/v5 and the
specialist draw from. ``identical`` means the same picture and the same mask.

    python scripts/audit_casia_overlap.py --benchmark-dir /content/crosstest --data-root /content/train_src
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import os

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

from probe_cache import PROTOCOL, select_indices
from sid_unet.dataset.loader import create_eval_dataloader, extract_domain_labels
from sid_unet.utils.config import load_config
from train_specialist import _open, dhash

REPO = "KhangTruong/MVSS-train-set"


def thumb(value, mode: str) -> np.ndarray:
    return np.asarray(_open(value).convert(mode).resize((128, 128)), dtype=np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark-dir", required=True)
    ap.add_argument("--data-root", required=True)
    args = ap.parse_args()

    files = sorted(f for f in HfApi().list_repo_files(REPO, repo_type="dataset")
                   if fnmatch.fnmatch(f, "data/train-casia-v2.0-*"))
    hashes, rows = [], []
    for name in files:
        path = hf_hub_download(REPO, name, repo_type="dataset",
                               local_dir=os.path.join(args.data_root, REPO.split("/")[-1]))
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=["image", "mask"]):
            for row in batch.to_pylist():
                hashes.append(dhash(_open(row["image"]).convert("RGB")))
                rows.append(row)
    hashes = np.array(hashes, dtype=np.uint64)

    cfg = load_config(PROTOCOL, overrides=[f"data.dataset_name={args.benchmark_dir}"])
    ds = create_eval_dataloader(cfg).dataset
    labels = [str(d) for d in extract_domain_labels(ds, domain_column="dataset")]
    chosen = select_indices(labels, 120, 40, int(cfg.project.get("seed", 42)))["eval"]

    bench_rows = []
    for path in sorted(os.path.join(args.benchmark_dir, f) for f in os.listdir(args.benchmark_dir)
                       if f.endswith(".parquet")):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=256, columns=["image", "mask"]):
            bench_rows.extend(batch.to_pylist())

    for domain in ("CASIA_V1", "CASIA_V2"):
        picked = [i for i in chosen if labels[i] == domain]
        identical, same_image = [], []
        for i in picked:
            dist = np.bitwise_count(hashes ^ np.uint64(dhash(_open(bench_rows[i]["image"]).convert("RGB"))))
            image, mask = thumb(bench_rows[i]["image"], "RGB"), thumb(bench_rows[i]["mask"], "L") > 127
            best = None
            for j in np.flatnonzero(dist <= 6):
                if np.abs(thumb(rows[j]["image"], "RGB") - image).mean() < 3:
                    other = thumb(rows[j]["mask"], "L") > 127
                    iou = (mask & other).sum() / max(1, (mask | other).sum())
                    best = max(best or 0.0, float(iou))
            if best is not None:
                same_image.append(i)
                if best > 0.9:
                    identical.append(i)
        print(json.dumps({"domain": domain, "eval_images": len(picked), "train_images": len(hashes),
                          "same_picture_in_train": len(same_image), "identical_image_and_mask": len(identical),
                          "identical_rows": identical}), flush=True)


if __name__ == "__main__":
    main()
