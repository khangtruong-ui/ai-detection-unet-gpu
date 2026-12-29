#!/usr/bin/env python
"""Near-duplicate and mask-size audit of the ``index.jsonl`` files written by ``prep_data.py``.

For every test image: the Hamming distance of its 64-bit difference hash to the closest training image.
Aligned face crops collide more often than random pictures, so distance 0 is the number to read; the
distance between validation and training images is given next to it as the chance level.

    python scripts/face/audit.py dolos mmtt openforensics --root /content/face
"""
from __future__ import annotations

import argparse
import json
import os
import random
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True


def dhash(path: str) -> int:
    with Image.open(path) as image:
        image.draft("L", (64, 64))  # fast JPEG decode
        g = np.asarray(image.convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
    return int.from_bytes(np.packbits(g[:, 1:] > g[:, :-1]).tobytes(), "big")


def area(row: dict) -> float:
    if row["mask"] == "full":
        return 1.0
    mask = np.asarray(Image.open(row["mask"]).convert("L")) >= 128
    return float((~mask if row["invert"] else mask).mean())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="+")
    ap.add_argument("--root", default="/content/face")
    ap.add_argument("--sample", type=int, default=2000, help="test images and mask areas looked at per set")
    args = ap.parse_args()
    out = {}
    with ProcessPoolExecutor(3) as pool:
        for name in args.names:
            with open(os.path.join(args.root, name, "index.jsonl")) as f:
                rows = [json.loads(line) for line in f]
            out[name] = info = {}
            fake = [r for r in rows if r["fake"] and r["split"] != "train"]
            areas = np.array(list(pool.map(area, random.Random(0).sample(fake, min(len(fake), args.sample)), chunksize=16)))
            info["mask_area_fraction"] = {q: round(float(np.quantile(areas, p)), 4)
                                          for q, p in (("p10", .1), ("median", .5), ("p90", .9))}
            # what "every pixel is fake" would score on the forged images: the floor any claim has to clear
            info["all_foreground"] = {"iou": round(float(areas.mean()), 4), "f1": round(float((2 * areas / (1 + areas)).mean()), 4)}
            train = [r for r in rows if r["split"] == "train"]
            if train:
                reference = np.array(list(pool.map(dhash, [r["image"] for r in train], chunksize=64)), dtype=np.uint64)
                for split in ("valid", "test", "challenge"):
                    part = [r for r in rows if r["split"] == split]
                    if not part:
                        continue
                    part = random.Random(0).sample(part, min(len(part), args.sample))
                    nearest = np.array([int(np.bitwise_count(reference ^ np.uint64(h)).min())
                                        for h in pool.map(dhash, [r["image"] for r in part], chunksize=16)])
                    info[f"{split}_vs_train"] = {"n": len(part), "distance_0": round(float((nearest == 0).mean()), 4),
                                                 "distance_le_2": round(float((nearest <= 2).mean()), 4)}
            print(name, json.dumps(info), flush=True)
    with open(os.path.join(args.root, "audit.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
