#!/usr/bin/env python
"""Consult FOCAL only when the specialist itself marks more than ``--area`` of the picture. CPU only, cached maps.

    PYTHONPATH=$PWD python scripts/gate_route.py --probes maps --splits dev eval --out gate.json
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from probe_fuse import load_split, pair_variants, paired_ci, score
from sid_unet.postprocessing import MaskPostProcessor


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probes", required=True)
    ap.add_argument("--splits", nargs="+", required=True)
    ap.add_argument("--area", type=float, default=0.01)
    ap.add_argument("--primary", default="v5")
    ap.add_argument("--expert", default="base")
    ap.add_argument("--out", required=True)
    ap.add_argument("--audit", default=None, help="unused_sets.py audit: drop its training duplicates (hamming <= 2)")
    args = ap.parse_args()

    post = MaskPostProcessor(min_area=64, fill_holes=True, max_hole_size=256, morphology="open_close",
                             morph_kernel_size=3, threshold=0.5)
    route = pair_variants(args.expert)[f"{args.expert}:route_confidence"]

    def binary(p: np.ndarray) -> np.ndarray:
        out, _ = post.process_batch_binary_np((p >= 0.5).astype(np.uint8)[None, None], collect_stats=False)
        return out[0, 0]

    drop: tuple = ()
    if args.audit:
        with open(args.audit) as f:
            drop = tuple(json.load(f)["overlap"]["2"]["rows"])
    result = {"area": args.area}
    for split in args.splits:
        # the audit's row numbers belong to the unused-sets parquet: pass it only with that split
        gt, _, probs = load_split(args.probes, split, [args.primary, args.expert], drop)

        def one(i: int):
            a, b = (probs[n][i].astype(np.float32) / 255.0 for n in (args.primary, args.expert))
            routed = route(a, b)
            gated = routed if binary(b).mean() > args.area else b
            return [(score(p[None], gt[i], post)["iou"], float(binary(p).mean())) for p in (b, routed, gated)]

        with ThreadPoolExecutor(8) as pool:
            v = np.array(list(pool.map(one, range(len(gt)))))  # image x (specialist, routed, gated) x (iou, area)
        pos = gt.reshape(len(gt), -1).any(1)
        out = {}
        if pos.any():
            d = v[pos, 2, 0] - v[pos, 1, 0]
            out["tampered"] = {"n": int(pos.sum()), "specialist": float(v[pos, 0, 0].mean()),
                               "routed": float(v[pos, 1, 0].mean()), "gated": float(v[pos, 2, 0].mean()),
                               "gated-minus-routed": float(d.mean()), "ci95": list(paired_ci(d))}
        if (~pos).any():
            share = (v[~pos, :, 1] > args.area).mean(0)
            out["authentic_over_area"] = {"n": int((~pos).sum()), "specialist": float(share[0]),
                                          "routed": float(share[1]), "gated": float(share[2])}
        result[split] = out
        print(split, json.dumps(out), flush=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
