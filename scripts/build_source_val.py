#!/usr/bin/env python
"""Held-out images of the specialist's training sources, laid out like the benchmark.

Used to fit the per-image router without any benchmark labels: rows come from the shard each source
holds out of training. Writes ``<out>/cross_test-00000-of-00001.parquet`` so that
``scripts/probe_cache.py --data-dir <out> --sets eval`` can read it unchanged.

    python scripts/build_source_val.py --config configs/experiments/dino_lora/dinov3l_mix.yaml \
        --data-root /content/train_src --out /content/srcval --per-source 40
"""
from __future__ import annotations

import argparse
import io
import os
import random

import pyarrow as pa
import pyarrow.parquet as pq

from sid_unet.utils.config import load_config
from train_specialist import fetch_source, row_to_pair


def png(image) -> dict:
    buf = io.BytesIO()
    image.save(buf, "PNG")
    return {"bytes": buf.getvalue(), "path": None}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-source", type=int, default=40)
    args = ap.parse_args()

    images, masks, names = [], [], []
    for spec in load_config(args.config).to_dict()["data"]["sources"]:
        src = fetch_source(dict(spec), args.data_root)
        pf = pq.ParquetFile(src["val_file"])
        cols = [c for c in ("image", "mask", "label") if c in pf.schema_arrow.names]
        rng = random.Random(0)
        rows = [r for batch in pf.iter_batches(batch_size=64, columns=cols) for r in batch.to_pylist()]
        rng.shuffle(rows)
        kept = 0
        for row in rows:
            pair = row_to_pair(row, {**src, "keep_real": 0.0, "keep_synthetic": 0.0}, rng)
            if pair is None or pair[1].getextrema()[1] == 0:
                continue
            images.append(png(pair[0]))
            masks.append(png(pair[1]))
            names.append(src["name"])
            kept += 1
            if kept >= args.per_source:
                break
        print(f"{src['name']}: {kept}", flush=True)
    os.makedirs(args.out, exist_ok=True)
    image_type = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    table = pa.table({"image": pa.array(images, image_type), "mask": pa.array(masks, image_type),
                      "dataset": pa.array(names)})
    pq.write_table(table, os.path.join(args.out, "cross_test-00000-of-00001.parquet"), row_group_size=32)


if __name__ == "__main__":
    main()
