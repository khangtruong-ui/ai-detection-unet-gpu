#!/usr/bin/env python
"""Does any benchmark *test* image also sit in the specialist's training data?

Hashes every image of every training shard, then, for each ``eval`` image, inspects all training
images within ``--search-bits``: ``same_picture`` if the 128x128 thumbnails differ by under 6 grey
levels on average, ``same_edit`` if the masks also match (IoU > 0.9). Matches the trainer's hash
filter would drop are reported separately from the ones that reached training.

    python scripts/audit_eval_overlap.py --config configs/experiments/dino_lora/dinov3l_mix.yaml \
        --data-root /content/train_src --benchmark-dir /content/crosstest
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow.parquet as pq

from probe_cache import PROTOCOL, select_indices
from sid_unet.dataset.loader import create_eval_dataloader, extract_domain_labels
from sid_unet.utils.config import load_config
from train_specialist import _open, dhash, fetch_source


def thumb(value, mode: str) -> np.ndarray:
    return np.asarray(_open(value).convert(mode).resize((128, 128)), dtype=np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--benchmark-dir", required=True)
    ap.add_argument("--search-bits", type=int, default=8)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default=None)
    ap.add_argument("--only", nargs="*", default=None, help="scan only these sources")
    ap.add_argument(
        "--filter-bits", type=int, default=None,
        help="judge every match against this filter instead of the config's; use the weakest filter of any training stage",
    )
    args = ap.parse_args()

    cfg = load_config(PROTOCOL, overrides=[f"data.dataset_name={args.benchmark_dir}"])
    ds = create_eval_dataloader(cfg).dataset
    labels = [str(d) for d in extract_domain_labels(ds, domain_column="dataset")]
    chosen = select_indices(labels, 120, 40, int(cfg.project.get("seed", 42)))["eval"]
    wanted = set(chosen)
    bench, row = {}, 0
    for name in sorted(os.listdir(args.benchmark_dir)):
        if not name.endswith(".parquet"):
            continue
        for batch in pq.ParquetFile(os.path.join(args.benchmark_dir, name)).iter_batches(
                batch_size=128, columns=["image", "mask"]):
            for value in batch.to_pylist():
                if row in wanted:
                    bench[row] = value
                row += 1
    ids = np.array(chosen)
    hashes = np.array([dhash(_open(bench[i]["image"]).convert("RGB")) for i in chosen], dtype=np.uint64)
    images = {i: thumb(bench[i]["image"], "RGB") for i in chosen}

    data = load_config(args.config).to_dict()["data"]
    found: dict = {}  # eval row -> {"same_picture": set of sources, ...}
    scanned = 0
    for spec in data["sources"]:
        if args.only and spec["name"] not in args.only:
            continue
        src = fetch_source(dict(spec), args.data_root)
        limit = (args.filter_bits if args.filter_bits is not None
                 else int(spec.get("dedup_hamming", data.get("dedup_hamming", 2))))

        def scan(value):
            if value["image"] is None:
                return []
            img = _open(value["image"]).convert("RGB")
            dist = np.bitwise_count(hashes ^ np.uint64(dhash(img)))
            near = np.flatnonzero(dist <= args.search_bits)
            if not len(near):
                return []
            small = np.asarray(img.resize((128, 128)), dtype=np.float32)
            hits = []
            for k in near:
                i = int(ids[k])
                if np.abs(small - images[i]).mean() >= 6:
                    continue
                same_edit = False
                if value.get("mask") is not None and value["mask"].get("bytes") is not None:
                    a, b = thumb(value["mask"], "L") > 127, thumb(bench[i]["mask"], "L") > 127
                    same_edit = (a & b).sum() / max(1, (a | b).sum()) > 0.9
                hits.append((i, bool(dist[k] <= limit), bool(same_edit)))
            return hits

        with ThreadPoolExecutor(args.workers) as pool:
            for path in src["train_files"]:
                pf = pq.ParquetFile(path)
                cols = [c for c in ("image", "mask") if c in pf.schema_arrow.names]
                for batch in pf.iter_batches(batch_size=64, columns=cols):
                    rows = batch.to_pylist()
                    scanned += len(rows)
                    for hits in pool.map(scan, rows):
                        for i, dropped, same_edit in hits:
                            entry = found.setdefault(i, {"dropped": set(), "trained_picture": set(), "trained_edit": set()})
                            if dropped:
                                entry["dropped"].add(spec["name"])
                            else:
                                entry["trained_picture"].add(spec["name"])
                                if same_edit:
                                    entry["trained_edit"].add(spec["name"])
        print(f"scanned {spec['name']} (total {scanned} images)", flush=True)

    report = {}
    for domain in sorted({labels[i] for i in chosen}):
        rows_ = [i for i in chosen if labels[i] == domain]
        report[domain] = {
            "eval_images": len(rows_),
            "removed_by_filter": sum(bool(found.get(i, {}).get("dropped")) for i in rows_),
            "same_picture_trained_on": sum(bool(found.get(i, {}).get("trained_picture")) for i in rows_),
            "same_edit_trained_on": sum(bool(found.get(i, {}).get("trained_edit")) for i in rows_),
            "trained_rows": [i for i in rows_ if found.get(i, {}).get("trained_picture")],
        }
        print(domain, {k: v for k, v in report[domain].items() if k != "trained_rows"}, flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"training_images_scanned": scanned, "per_domain": report}, f, indent=1)
    print("AUDIT_DONE", flush=True)


if __name__ == "__main__":
    main()
