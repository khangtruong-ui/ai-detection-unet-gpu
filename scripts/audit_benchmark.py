#!/usr/bin/env python
"""Audit the ground truth of an image/mask benchmark stored as parquet (the MVSS-v1 protocol split).

Per sub-dataset it reports what can silently distort localization metrics:

* mask encodings: masks whose values are {0, 1} (the loader binarizes ``mask / 255 >= 0.5``, so they
  would be read as empty), and grey masks where the binarization threshold matters;
* image / mask size mismatches (the loader stretches the mask to the image with nearest neighbour), and
  what the extra image strip looks like when the image is larger by less than 8 px (padding or content);
* ground truth that is empty (left out of the averaged IoU) or covers the whole image;
* rows that repeat the same picture, and rows that repeat the same picture *and* mask.

    python scripts/audit_benchmark.py --data-dir /content/crosstest --out audit.json
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import io
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Dict

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True


def _bytes(value):
    return value.get("bytes") if isinstance(value, dict) else value


def inspect_row(row: Dict) -> Dict:
    """Facts about one ``{image, mask, label, dataset}`` row."""
    image = Image.open(io.BytesIO(_bytes(row["image"]))).convert("RGB")
    out = {"dataset": str(row.get("dataset")), "label": row.get("label"),
           "image_md5": hashlib.md5(image.tobytes()).hexdigest(), "width": image.width, "height": image.height}
    raw = _bytes(row.get("mask")) if row.get("mask") is not None else None
    if raw is None:
        out.update(mask_missing=True, empty=True)
        return out
    mask = Image.open(io.BytesIO(raw))
    out["mask_mode"] = mask.mode
    grey = np.asarray(mask.convert("L"))
    binary = grey >= 128  # what the loader keeps
    out["mask_md5"] = hashlib.md5(grey.tobytes()).hexdigest()
    out["max_value"] = int(grey.max())
    out["grey_fraction"] = float(((grey > 16) & (grey < 240)).mean())
    out["empty"] = not binary.any()
    out["nonzero_but_read_empty"] = bool(grey.any() and not binary.any())
    out["full"] = bool(binary.all())
    out["area"] = float(binary.mean())
    if mask.size != image.size:
        dw, dh = image.width - mask.width, image.height - mask.height
        out["size_mismatch"] = [image.width, image.height, mask.width, mask.height]
        if 0 <= dw < 8 and 0 <= dh < 8:
            pixels = np.asarray(image, dtype=np.float32)
            out["pad_like"] = True
            # difference between each extra row / column and the last one covered by the mask: ~0 for
            # replicated padding, the image's own gradient for real content
            diffs = []
            if dw:
                diffs.append(np.abs(pixels[:, mask.width:] - pixels[:, mask.width - 1:mask.width]).mean())
                out["extra_strip_std_w"] = float(pixels[:, mask.width:].std())
            if dh:
                diffs.append(np.abs(pixels[mask.height:] - pixels[mask.height - 1:mask.height]).mean())
                out["extra_strip_std_h"] = float(pixels[mask.height:].std())
            out["extra_strip_diff"] = float(np.mean(diffs)) if diffs else 0.0
    return out


def summarize(rows) -> Dict:
    by = defaultdict(list)
    for r in rows:
        by[r["dataset"]].append(r)
    report = {}
    for name, items in sorted(by.items()):
        fake = [r for r in items if r.get("label") != 0]
        mismatched = [r for r in items if "size_mismatch" in r]
        pad = [r for r in mismatched if r.get("pad_like")]
        report[name] = {
            "rows": len(items),
            "labels": dict(Counter(str(r.get("label")) for r in items)),
            "mask_modes": dict(Counter(r.get("mask_mode", "missing") for r in items)),
            "max_value_le_1": sum(1 for r in items if r.get("max_value", 255) == 1),
            "nonzero_but_read_empty": sum(bool(r.get("nonzero_but_read_empty")) for r in items),
            "empty_ground_truth_on_fake": sum(bool(r["empty"]) for r in fake),
            "full_ground_truth": sum(bool(r.get("full")) for r in items),
            "grey_masks_over_1pct": sum(r.get("grey_fraction", 0.0) > 0.01 for r in items),
            "median_area": float(np.median([r["area"] for r in items if r.get("area", 0) > 0] or [0])),
            "size_mismatch": len(mismatched),
            "size_mismatch_pad_like": len(pad),
            "pad_extra_strip_diff_median": float(np.median([r["extra_strip_diff"] for r in pad])) if pad else None,
            "duplicate_pictures": len(items) - len({r["image_md5"] for r in items}),
            "duplicate_picture_and_mask": len(items) - len({(r["image_md5"], r.get("mask_md5")) for r in items}),
        }
    pictures = defaultdict(set)
    for r in rows:
        pictures[r["image_md5"]].add(r["dataset"])
    shared = Counter(tuple(sorted(v)) for v in pictures.values() if len(v) > 1)
    report["_shared_across_datasets"] = {" + ".join(k): v for k, v in shared.items()}
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True, help="directory with the benchmark parquet files")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = []
    with ThreadPoolExecutor(12) as pool:
        for path in sorted(glob.glob(f"{args.data_dir}/*.parquet")):
            pf = pq.ParquetFile(path)
            cols = [c for c in ("image", "mask", "label", "dataset", "id") if c in pf.schema_arrow.names]
            for batch in pf.iter_batches(batch_size=64, columns=cols):
                data = batch.to_pylist()
                for row, facts in zip(data, pool.map(inspect_row, data)):
                    facts["id"] = row.get("id")
                    rows.append(facts)
            print(f"{path}: {len(rows)} rows", flush=True)
    report = summarize(rows)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
