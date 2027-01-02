#!/usr/bin/env python
"""What does a ``train_specialist.py`` data mix actually put in a batch? CPU, reads only labels and masks.

A source's config ``weight`` is the chance of *drawing* from it. Rows the trainer then rejects (``keep_real``,
``keep_synthetic``) are redrawn from any source, so a source that rejects many rows gets less than its weight,
and authentic pictures can end up far rarer than the config suggests.

The masks are read remotely (column projection), so no shard is downloaded. The near-duplicate filter
against the benchmark is not applied, and the shard held out for validation is counted too.

    python scripts/audit_mix.py configs/experiments/dino_lora/dinov3l_mix.yaml --out mix.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List

import pyarrow.parquet as pq
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_specialist import _open, pick_shards  # noqa: E402

#: ``edited`` and ``untouched`` come with a mask; ``authentic`` has label 0; ``no_mask`` has neither a mask nor
#: label 0, and the trainer then marks every pixel as generated
KINDS = ("edited", "authentic", "untouched", "no_mask")


def row_kind(label, mask) -> str:
    """The branch ``train_specialist.row_to_pair`` takes for a row with this label and decoded mask."""
    if label is not None and int(label) == 0:
        return "authentic"
    if mask is None:
        return "no_mask"
    return "edited" if mask.convert("L").getextrema()[1] >= 128 else "untouched"


def keep_probability(kind: str, src: Dict) -> float:
    if kind == "authentic":
        return min(1.0, float(src.get("keep_real", 0.3)))
    if kind == "no_mask":
        return min(1.0, float(src.get("keep_synthetic", 0.03)))
    return 1.0


def effective_mix(sources: List[Dict], counts: List[Counter]) -> Dict:
    """Share of training items per source and per target, given the row kinds counted in each source."""
    accepted = []  # per source: {kind: expected accepted items per draw}
    for src, c in zip(sources, counts):
        n = sum(c.values())
        if not n:
            raise ValueError(f"{src['name']}: no rows were read")
        accepted.append({k: float(src["weight"]) * keep_probability(k, src) * c[k] / n for k in KINDS})
    total = sum(sum(a.values()) for a in accepted)
    if not total:
        raise ValueError("every row of every source is rejected")
    target = {k: sum(a[k] for a in accepted) / total for k in KINDS}
    weight_sum = sum(float(s["weight"]) for s in sources)
    return {
        "sources": [
            {"name": src["name"], "config_share": float(src["weight"]) / weight_sum,
             "effective_share": sum(a.values()) / total, "rows_read": sum(c.values()),
             "rows": {k: c[k] / sum(c.values()) for k in KINDS}}
            for src, c, a in zip(sources, counts, accepted)
        ],
        "training_items": target,
        # what the model is asked to leave empty
        "empty_target_share": target["authentic"] + target["untouched"],
    }


def count_shard(repo: str, path: str, max_row_groups: int) -> Counter:
    from huggingface_hub import HfFileSystem

    out: Counter = Counter()
    with HfFileSystem().open(f"datasets/{repo}/{path}", "rb", block_size=1 << 20) as handle:
        pf = pq.ParquetFile(handle)
        cols = [c for c in ("mask", "label") if c in pf.schema_arrow.names]
        n = pf.num_row_groups
        groups = range(n) if not max_row_groups or n <= max_row_groups else sorted(
            {int(i * (n - 1) / max(1, max_row_groups - 1)) for i in range(max_row_groups)})
        for g in groups:
            if not cols:  # no mask and no label column at all
                out["no_mask"] += pf.metadata.row_group(g).num_rows
                continue
            for batch in pf.iter_batches(batch_size=64, row_groups=[g], columns=cols):
                for row in batch.to_pylist():
                    try:
                        out[row_kind(row.get("label"), _open(row.get("mask")))] += 1
                    except (OSError, ValueError):  # corrupt mask: the trainer skips the row too
                        continue
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--max-row-groups", type=int, default=4, help="evenly spaced row groups per shard (0: all)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    with open(args.config) as f:
        sources = yaml.safe_load(f)["data"]["sources"]

    counts = []
    with ThreadPoolExecutor(args.workers) as pool:
        for src in sources:
            shards = pick_shards(src)
            total: Counter = Counter()
            for c in pool.map(lambda p: count_shard(src["repo"], p, args.max_row_groups), shards):
                total.update(c)
            counts.append(total)
            print(f"{src['name']:14s} {len(shards):3d} shards  {dict(total)}", flush=True)

    report = effective_mix(sources, counts)
    print(f"\n{'source':14s} {'config':>7s} {'actual':>7s} | rows read: " + " ".join(f"{k:>9s}" for k in KINDS))
    for s in report["sources"]:
        print(f"{s['name']:14s} {s['config_share']:7.1%} {s['effective_share']:7.1%} | {s['rows_read']:10d} "
              + " ".join(f"{s['rows'][k]:9.1%}" for k in KINDS))
    print("\ntraining items:", "  ".join(f"{k} {v:.1%}" for k, v in report["training_items"].items()))
    print(f"items with an empty target: {report['empty_target_share']:.1%}")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
