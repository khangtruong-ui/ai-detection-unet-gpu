#!/usr/bin/env python
"""Authentic (unedited) photographs in the benchmark's parquet layout, every mask all zero.

The MVSS-v1 split holds only tampered images, so it cannot show how often a model marks a region on a
clean one. This writes ``cross_test-*.parquet`` (columns ``image``, ``mask``, ``dataset``) that
``scripts/probe_cache.py --data-dir`` reads unchanged. Sources, neither listed in any training mix of
FOCAL v5 or the specialist:

* ``FiveK``  -- MIT-Adobe FiveK, ``original`` column (as-shot camera renderings), every 2nd test row
* ``DIV2K``  -- DIV2K training pictures (curated web photographs), evenly spaced
* ``*_jpeg75`` -- the same pictures re-compressed at JPEG quality 75 (sensitivity to compression)

Research licences: evaluation only, nothing is redistributed.

    python scripts/build_clean_set.py --out /content/clean
"""
from __future__ import annotations

import argparse
import io
import os
from typing import Iterator, List, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

FIVEK = "logasja/mit-adobe-fivek"
DIV2K = "mAiello00/DIV2K"
STRUCT = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
SCHEMA = pa.schema([("image", STRUCT), ("mask", STRUCT), ("dataset", pa.string())])


def zero_mask(size: Tuple[int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("L", size, 0).save(buf, format="PNG")
    return buf.getvalue()


def as_jpeg(data: bytes, quality: int) -> bytes:
    buf = io.BytesIO()
    Image.open(io.BytesIO(data)).convert("RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def evenly_spaced(items: List, n: int) -> List:
    return [items[i] for i in np.linspace(0, len(items) - 1, min(n, len(items))).round().astype(int)]


def fivek_images(n: int, token: str | None) -> Iterator[bytes]:
    from huggingface_hub import HfApi, hf_hub_download

    files = sorted(f for f in HfApi(token=token).list_repo_files(FIVEK, repo_type="dataset")
                   if f.startswith("a/test-"))
    row, done = 0, 0
    for f in files:
        path = hf_hub_download(FIVEK, f, repo_type="dataset", token=token)
        for batch in pq.ParquetFile(path).iter_batches(batch_size=8, columns=["original"]):
            for value in batch.column("original").to_pylist():
                if row % 2 == 0 and done < n:
                    done += 1
                    yield value["bytes"]
                row += 1
        os.remove(os.path.realpath(path))


def div2k_images(n: int, token: str | None) -> Iterator[bytes]:
    from huggingface_hub import HfApi, hf_hub_download

    files = sorted(f for f in HfApi(token=token).list_repo_files(DIV2K, repo_type="dataset")
                   if f.startswith("DIV2K_train_HR/") and f.endswith(".png"))
    for f in evenly_spaced(files, n):
        with open(hf_hub_download(DIV2K, f, repo_type="dataset", token=token), "rb") as handle:
            yield handle.read()


def write(path: str, rows: List[dict]) -> None:
    pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), path, row_group_size=16)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-source", type=int, default=500)
    ap.add_argument("--jpeg", type=int, default=75, help="quality of the re-compressed copies (0: none)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    token = os.environ.get("HF_TOKEN")

    shards: List[List[dict]] = []
    for name, images in (("FiveK", fivek_images), ("DIV2K", div2k_images)):
        rows, jpeg_rows = [], []
        for i, data in enumerate(images(args.per_source, token)):
            with Image.open(io.BytesIO(data)) as im:
                size, fmt = im.size, im.format
            if i % 100 == 0:
                print(f"{name} {i}: {fmt} {size} {len(data) / 1e6:.1f} MB", flush=True)
            mask = {"bytes": zero_mask(size), "path": None}
            rows.append({"image": {"bytes": data, "path": None}, "mask": mask, "dataset": name})
            if args.jpeg:
                jpeg_rows.append({"image": {"bytes": as_jpeg(data, args.jpeg), "path": None}, "mask": mask,
                                  "dataset": f"{name}_jpeg{args.jpeg}"})
        print(f"{name}: {len(rows)} images", flush=True)
        shards += [rows] + ([jpeg_rows] if jpeg_rows else [])
    for k, rows in enumerate(shards):
        write(f"{args.out}/cross_test-{k:05d}-of-{len(shards):05d}.parquet", rows)
    print("CLEAN_SET_DONE", flush=True)


if __name__ == "__main__":
    main()
