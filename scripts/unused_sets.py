#!/usr/bin/env python
"""D6: score FOCAL, the specialist and routing on sets of the owner's Hub that nothing else here uses.

    python scripts/unused_sets.py build --out d6                 # flat cross_test parquet of the sampled rows
    python scripts/probe_cache.py --data-dir d6 --sets eval --per-dataset 100000 --dev-per-dataset 0 ...
    python scripts/unused_sets.py audit --data d6 --train-dirs train_src --out audit.json
    python scripts/unused_sets.py score --probes d6_probes --audit audit.json --out d6.json

Evaluation only: none of these pictures may be used for training.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

BENCHMARK_SETS = ["CASIA_V1", "CASIA_V2", "COCO_Inpaint", "CocoGlide", "Columbia_Gray", "HiFi_IFDL", "IMD2020",
                  "IMD2020_RealLife", "NIST16", "OpenSDID_Flux.1", "OpenSDID_SD1.5", "OpenSDID_SDXL", "SAGI-D"]
# group prefix -> (repository, sub-datasets or None for all, images per sub-dataset)
PLAN = {
    "fake": ("KhangTruong/TICDF", ["CIMD", "DIS25k", "Diffseg30k", "DiverseInp", "TAMPCOCO", "TGIF"], 100),
    "facefake": ("KhangTruong/TFIF", None, 100),
    "real": ("KhangTruong/Tampered-Images-Combined-Dataset-Real", BENCHMARK_SETS, 54),
    "facereal": ("KhangTruong/TFIR", None, 100),
}


def build(args) -> None:
    from huggingface_hub import snapshot_download

    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(42)
    tables = []
    for prefix, (repo, wanted, per_set) in PLAN.items():
        root = snapshot_download(repo, repo_type="dataset", allow_patterns=["data/cross_test-*"])
        files = sorted(glob.glob(f"{root}/data/cross_test-*.parquet"))
        where: dict = {}
        for f in files:
            for row, name in enumerate(pq.read_table(f, columns=["dataset"])["dataset"].to_pylist()):
                where.setdefault(str(name), []).append((f, row))
        missing = set(wanted or []) - set(where)
        if missing:
            raise SystemExit(f"{repo}: no rows for {sorted(missing)}; found {sorted(where)}")
        chosen: dict = {}
        for name in sorted(wanted or where):
            pool = where[name]
            for f, row in (pool if len(pool) <= per_set else rng.sample(pool, per_set)):
                chosen.setdefault(f, []).append(row)
        for f, picked in sorted(chosen.items()):
            pf = pq.ParquetFile(f)
            start = 0
            for g in range(pf.num_row_groups):
                size = pf.metadata.row_group(g).num_rows
                inside = [r - start for r in sorted(picked) if start <= r < start + size]
                start += size
                if not inside:
                    continue
                t = pf.read_row_group(g, columns=["image", "mask", "dataset"]).take(inside)
                names = pc.binary_join_element_wise(pa.scalar(prefix), t["dataset"].cast(pa.string()), ":")
                tables.append(t.set_column(2, "dataset", names).replace_schema_metadata(None))
        print(f"{repo}: {sum(len(v) for v in chosen.values())} rows", flush=True)
    table = pa.concat_tables(tables)
    pq.write_table(table, f"{args.out}/cross_test-00000.parquet", row_group_size=64)
    print(f"wrote {table.num_rows} rows")


def _hash_file(path: str):
    """dHash of every image in one parquet file (and of its unpadded crop when the mask is smaller)."""
    from sid_unet.dataset.mask_utils import pad_mask_like_image
    from train_specialist import _open, dhash

    pf = pq.ParquetFile(path)
    cols = [c for c in ("image", "mask") if c in pf.schema_arrow.names]
    out = []
    for batch in pf.iter_batches(batch_size=32, columns=cols):
        for row in batch.to_pylist():
            try:
                image, mask = _open(row["image"]), _open(row.get("mask"))
                found = [dhash(image)]
                if mask is not None and mask.size != image.size and pad_mask_like_image(image, mask) is not mask:
                    found.append(dhash(image.crop((0, 0, *mask.size))))
            except (OSError, ValueError):
                found = []
            out.append(found)
    return out


def audit(args) -> None:
    train_files = sorted(f for d in args.train_dirs for f in glob.glob(f"{d}/**/*.parquet", recursive=True))
    if not train_files:
        raise SystemExit("no training parquet files found")
    with ProcessPoolExecutor(args.workers) as pool:
        train = np.array([h for rows in pool.map(_hash_file, train_files) for r in rows for h in r], dtype=np.uint64)
        ours = [r for f in sorted(glob.glob(f"{args.data}/*.parquet")) for r in pool.map(_hash_file, [f]) for r in r]
    names = pq.read_table(f"{args.data}/cross_test-00000.parquet", columns=["dataset"])["dataset"].to_pylist()
    result = {"train_images": int(len(train)), "train_files": len(train_files), "overlap": {}}
    for hamming in (2, 10):
        rows = [i for i, found in enumerate(ours)
                if any(int(np.bitwise_count(train ^ np.uint64(h)).min()) <= hamming for h in found)]
        groups: dict = {}
        for i in rows:
            groups[names[i]] = groups.get(names[i], 0) + 1
        result["overlap"][str(hamming)] = {"rows": rows, "per_set": groups}
        print(f"hamming <= {hamming}: {len(rows)} of {len(ours)}: {groups}", flush=True)
    with open(args.out, "w") as f:
        json.dump(result, f)


def score(args) -> None:
    from probe_fuse import load_split, pair_variants, paired_ci, score as score_one
    from sid_unet.postprocessing import MaskPostProcessor

    gt, datasets, probs = load_split(args.probes, "eval", ["v5", "base", "nott"])
    rows = np.load(f"{args.probes}/gt_eval.npz")["row"]
    with open(args.audit) as f:
        dup = json.load(f)["overlap"][str(args.hamming)]["rows"]
    keep = ~np.isin(rows, dup)
    post = MaskPostProcessor(min_area=64, fill_holes=True, max_hole_size=256, morphology="open_close",
                             morph_kernel_size=3, threshold=0.5)
    route = pair_variants("base")["base:route_confidence"]

    def one(i: int) -> dict:
        maps = {n: probs[n][i].astype(np.float32) / 255.0 for n in probs}
        systems = {"focal": maps["v5"], "specialist": maps["base"], "routed": route(maps["v5"], maps["base"]),
                   "specialist_notta": maps["nott"], "routed_notta": route(maps["v5"], maps["nott"])}
        out = {}
        for name, p in systems.items():
            s = score_one(p[None], gt[i], post)
            binary, _ = post.process_batch_binary_np((p >= 0.5).astype(np.uint8)[None, None], collect_stats=False)
            out[name] = (s["iou"], s["f1"], float(binary.mean()))
        return out

    with ThreadPoolExecutor(8) as pool:
        per = list(pool.map(one, range(len(gt))))
    systems = list(per[0])
    values = {s: np.array([p[s] for p in per]) for s in systems}
    groups = np.array([str(d).split(":")[0] for d in datasets])
    pos = gt.reshape(len(gt), -1).any(1)
    result = {"n": int(len(gt)), "dropped_as_training_duplicates": int((~keep).sum()), "hamming": args.hamming,
              "tampered": {}, "authentic": {}}

    def tampered(mask: np.ndarray) -> dict:
        out = {"n": int(mask.sum())}
        for s in systems:
            out[s] = {"iou": float(values[s][mask, 0].mean()), "f1": float(values[s][mask, 1].mean())}
        for a, b in (("specialist", "routed"), ("specialist_notta", "routed_notta"), ("specialist", "focal")):
            d = values[a][mask, 0] - values[b][mask, 0]
            out[f"{a}-minus-{b}"] = {"delta_iou": float(d.mean()), "delta_ci95": list(paired_ci(d))}
        return out

    def authentic(mask: np.ndarray) -> dict:
        out = {"n": int(mask.sum())}
        for s in systems:
            out[s] = {"any_region": float((values[s][mask, 2] > 0).mean()),
                      "over_1pct": float((values[s][mask, 2] > 0.01).mean()),
                      "mean_area": float(values[s][mask, 2].mean())}
        return out

    for label_, sel, fn, key in (("all", np.isin(groups, ["fake", "facefake"]) & pos, tampered, "tampered"),
                                 ("ticdf", (groups == "fake") & pos, tampered, "tampered"),
                                 ("face", (groups == "facefake") & pos, tampered, "tampered"),
                                 ("all", np.isin(groups, ["real", "facereal"]), authentic, "authentic"),
                                 ("benchmark_sources", groups == "real", authentic, "authentic"),
                                 ("face", groups == "facereal", authentic, "authentic")):
        result[key][label_] = fn(sel & keep)
    for name in np.unique(datasets):
        sel = (datasets == name) & keep
        if sel.any():
            if str(name).split(":")[0] in ("fake", "facefake"):
                result["tampered"][str(name)] = tampered(sel & pos)
            else:
                result["authentic"][str(name)] = authentic(sel)
    print(json.dumps({k: {n: v for n, v in result[k].items() if ":" not in n} for k in ("tampered", "authentic")},
                     indent=1))
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build")
    p.add_argument("--out", required=True)
    p = sub.add_parser("audit")
    p.add_argument("--data", required=True)
    p.add_argument("--train-dirs", nargs="+", required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", required=True)
    p = sub.add_parser("score")
    p.add_argument("--probes", required=True)
    p.add_argument("--audit", required=True)
    p.add_argument("--hamming", type=int, default=2)
    p.add_argument("--out", required=True)
    args = ap.parse_args()
    {"build": build, "audit": audit, "score": score}[args.cmd](args)


if __name__ == "__main__":
    main()
