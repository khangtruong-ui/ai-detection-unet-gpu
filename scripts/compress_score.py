#!/usr/bin/env python
"""Score specialist variants against a reference one, alone and routed, with paired 95 % CIs. CPU only.

Reads ``scripts/probe_cache.py`` maps; IoU / F1 use the MVSS-v1 protocol post-processing.

    python scripts/compress_score.py --probes probes --split dev --primary v5 --reference base --variants cut vitb
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from probe_fuse import evaluate, load_split, pair_variants, paired_ci
from sid_unet.postprocessing import MaskPostProcessor


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probes", required=True)
    ap.add_argument("--split", required=True, choices=["dev", "eval"])
    ap.add_argument("--primary", default="v5", help="the model the router chooses against")
    ap.add_argument("--reference", default="base", help="the specialist to compare with")
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    names = [args.primary, args.reference, *args.variants]
    gt, datasets, probs = load_split(args.probes, args.split, names)
    pos = gt.reshape(len(gt), -1).any(1)
    post = MaskPostProcessor(min_area=64, fill_holes=True, max_hole_size=256, morphology="open_close",
                             morph_kernel_size=3, threshold=0.5)
    rows = {}
    with ThreadPoolExecutor(12) as pool:
        for name in [args.reference, *args.variants]:
            alone = evaluate(lambda p: p, gt, [probs[name]], post, pool)
            route = pair_variants(name)[f"{name}:route_confidence"]
            routed = evaluate(route, gt, [probs[args.primary], probs[name]], post, pool)
            rows[name] = {"alone": alone, "routed": routed}

    ref = rows[args.reference]
    results = []
    for name, r in rows.items():
        out = {"variant": name, "split": args.split, "n": int(pos.sum())}
        for kind in ("alone", "routed"):
            delta = (r[kind]["iou"] - ref[kind]["iou"])[pos]
            out[kind] = {"iou": float(r[kind]["iou"][pos].mean()), "f1": float(r[kind]["f1"][pos].mean()),
                         "delta_iou": float(delta.mean()), "delta_ci95": list(paired_ci(delta))}
        out["per_dataset_iou"] = {str(d): float(r["alone"]["iou"][pos & (datasets == d)].mean())
                                  for d in np.unique(datasets[pos])}
        results.append(out)
        print(f"{name:20s} " + " | ".join(
            f"{k} {out[k]['iou']:.4f} {out[k]['delta_iou']:+.4f} [{out[k]['delta_ci95'][0]:+.4f}, "
            f"{out[k]['delta_ci95'][1]:+.4f}]" for k in ("alone", "routed")), flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
