#!/usr/bin/env python
"""Build the FOCAL v5 diverse tamper-mix training set as local split-prefixed Parquet shards.

Sources (none of them appear in ``configs/cross-eval/MVSS-v1-protocol.yaml``, so there is no
train/test leakage):
  * ``KhangTruong/MVSS-train-set``  (CASIA-v2.0 train/validation, DEFACTO-84k train/validation)
  * ``KhangTruong/DEAL300K-30K``    (diffusion-edited images, train/test)

Output layout (flat, split-prefixed -- the layout ``parquet-dataset-loader`` resolves into splits for
local directories)::

    <out>/train-00000-of-00020.parquet ... <out>/validation-00000-of-00001.parquet

Columns: ``image``, ``mask`` (same as the sources) plus ``dataset_source`` in
``{casia, deal300k, defacto}`` (usable with ``data.balance_domains`` / ``domain_column``).
Rows are shuffled at row level across shards so that "first N rows" subsets stay representative.

Usage::

    python scripts/build_focal_mix.py --out /content/mix_C --n-deal 8000 --defacto-shards 16
"""
from __future__ import annotations

import argparse
import glob
import os
import random
from typing import List, Tuple

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi, snapshot_download


def _download(repo: str, patterns: List[str], token: str | None) -> str:
    return snapshot_download(
        repo, repo_type="dataset", allow_patterns=patterns,
        local_dir=f"/tmp/focal_mix_src/{repo.split('/')[1]}", token=token,
    )


def _chunks(files: List[str], frac: float, source: str, rng: random.Random) -> Tuple[List[pa.Table], int]:
    """Read row-group-sized chunks (never concatenating multi-GB binary columns) with Bernoulli subsampling."""
    out: List[pa.Table] = []
    n = 0
    for f in files:
        pf = pq.ParquetFile(f)
        for g in range(pf.num_row_groups):
            t = pf.read_row_group(g, columns=["image", "mask"])
            if frac < 1.0:
                idx = [i for i in range(t.num_rows) if rng.random() < frac]
                if not idx:
                    continue
                t = t.take(idx)
            n += t.num_rows
            out.append(t.append_column("dataset_source", pa.array([source] * t.num_rows)))
    return out, n


def _write(chunks: List[pa.Table], out: str, name: str, shards: int, seed: int = 7) -> int:
    rng = random.Random(seed)
    buckets: List[List[pa.Table]] = [[] for _ in range(shards)]
    for t in chunks:
        assign = [rng.randrange(shards) for _ in range(t.num_rows)]
        for k in range(shards):
            idx = [i for i, a in enumerate(assign) if a == k]
            if idx:
                buckets[k].append(t.take(idx))
    total = 0
    for k in range(shards):
        t = pa.concat_tables(buckets[k]).combine_chunks()
        perm = list(range(t.num_rows))
        rng.shuffle(perm)
        t = t.take(perm)
        total += t.num_rows
        pq.write_table(t, f"{out}/{name}-{k:05d}-of-{shards:05d}.parquet", row_group_size=64)
        buckets[k] = []
    return total


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-deal", type=int, default=8000, help="DEAL300K train rows to keep (of 30000)")
    ap.add_argument("--defacto-shards", type=int, default=16, help="evenly spaced DEFACTO train shards to use (of 166)")
    ap.add_argument("--train-shards", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    token = os.environ.get("HF_TOKEN")
    rng = random.Random(args.seed)
    os.makedirs(args.out, exist_ok=True)
    allf = HfApi(token=token).list_repo_files("KhangTruong/MVSS-train-set", repo_type="dataset")

    p = _download("KhangTruong/MVSS-train-set", ["data/train-casia-v2.0-*", "data/validation-casia-v2.0-*"], token)
    casia_tr, _ = _chunks(sorted(glob.glob(p + "/data/train-casia-v2.0-*")), 1.0, "casia", rng)
    casia_va, _ = _chunks(sorted(glob.glob(p + "/data/validation-casia-v2.0-*")), 300 / 769, "casia", rng)

    p = _download("KhangTruong/DEAL300K-30K", ["data/train-*", "data/test-*"], token)
    deal_tr, _ = _chunks(sorted(glob.glob(p + "/data/train-*")), args.n_deal / 30000, "deal300k", rng)
    deal_va, _ = _chunks(sorted(glob.glob(p + "/data/test-*")), 150 / 3000, "deal300k", rng)

    names = sorted(f for f in allf if "train-defacto-84k-" in f)
    vnames = sorted(f for f in allf if "validation-defacto-84k-" in f)
    step = max(1, len(names) // args.defacto_shards)
    pick = names[::step][: args.defacto_shards]
    vpick = vnames[len(vnames) // 2]
    p = _download("KhangTruong/MVSS-train-set", pick + [vpick], token)
    def_tr, _ = _chunks([f"{p}/{x}" for x in pick], 1.0, "defacto", rng)
    vrows = pq.ParquetFile(f"{p}/{vpick}").metadata.num_rows
    def_va, _ = _chunks([f"{p}/{vpick}"], 150 / max(1, vrows), "defacto", rng)

    n_tr = _write(casia_tr + deal_tr + def_tr, args.out, "train", args.train_shards)
    n_va = _write(casia_va + deal_va + def_va, args.out, "validation", 1)
    print(f"wrote train={n_tr} validation={n_va} -> {args.out}")


if __name__ == "__main__":
    main()
