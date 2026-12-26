#!/usr/bin/env python
"""Score the local-statistics arms of ``lsm_probe.py`` (CPU).

Metric and paired bootstrap are those of ``probe_fuse.py``. "Routed" picks FOCAL v5 or the arm by
foreground confidence, as the ``routed`` model does.

**Rule fixed before training:** the paper's statistics improve our approach only if, on the MVSS-v1
``eval`` images, routed ``lsm`` beats both routed ``zero`` (same head, no statistics) and routed ``base``
(no head) with paired 95 % CIs above zero, and the gain over ``base`` is at least 0.005 IoU.

    python scripts/lsm_score.py --probes probes --sets dev eval --out lsm_results.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_fuse import (evaluate, fit_router, line, load_split, routed_metrics, router_features,  # noqa: E402
                        summarise)
from zoom_probe import protocol_postprocessor, routed_map  # noqa: E402

from sid_unet.models.local_stats import STAT_CHANNELS  # noqa: E402

ARMS = ("base", "zero", "corr", "lsm")
PAIRS = (("lsm", "zero"), ("lsm", "base"), ("zero", "base"), ("corr", "zero"))


def stats_report(probes: str, split: str) -> Dict:
    """How well each statistic alone ranks edited against untouched pixels (0.5 is chance)."""
    a = np.load(f"{probes}/stats_{split}.npz")["auroc"]
    return {name: {"mean": float(np.nanmean(a[:, i])), "median": float(np.nanmedian(a[:, i])),
                   "share_above_0.7": float(np.nanmean(np.maximum(a[:, i], 1 - a[:, i]) > 0.7))}
            for i, name in enumerate(STAT_CHANNELS)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probes", required=True)
    ap.add_argument("--sets", nargs="+", default=["dev", "eval"])
    ap.add_argument("--primary", default="v5")
    ap.add_argument("--extra", nargs="*", default=[], help="other cached models to score beside the arms")
    ap.add_argument("--fit-probes", default=None, help="probe dir whose dev split fits the linear routers")
    ap.add_argument("--router-l2", type=float, default=30.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    post = protocol_postprocessor()
    pool = ThreadPoolExecutor(os.cpu_count() or 4)
    report: Dict = {}
    fit_dir = args.fit_probes or args.probes
    routers: Dict = {}

    def features(maps, stats):
        x = np.array([router_features([maps[args.primary][i] / 255.0, maps["lsm"][i] / 255.0])
                      for i in range(len(maps["lsm"]))])
        return x if stats is None else np.c_[x, stats]

    # linear routers (FOCAL v5 or the lsm arm), with and without the paper's image-level features
    gt, _, maps = load_split(fit_dir, "dev", [args.primary, "lsm"])
    base = evaluate(lambda a: a, gt, [maps[args.primary]], post, pool)
    expert = evaluate(lambda a: a, gt, [maps["lsm"]], post, pool)
    image_stats_dev = np.load(f"{fit_dir}/stats_dev.npz")["features"]
    for name, extra in (("router", None), ("router_paper_features", image_stats_dev)):
        routers[name] = fit_router(features(maps, extra), (expert["iou"] - base["iou"])[:, None], args.router_l2)

    for split in args.sets:
        gt, datasets, maps = load_split(args.probes, split, [args.primary, *ARMS, *args.extra])
        single = {n: evaluate(lambda a: a, gt, [maps[n]], post, pool) for n in (args.primary, *ARMS, *args.extra)}
        routed = {n: evaluate(routed_map, gt, [maps[args.primary], maps[n]], post, pool)
                  for n in (*ARMS, *args.extra)}
        rows: List[Dict] = []
        reference = routed["base"]
        for n in (args.primary, *ARMS, *args.extra):
            rows.append(summarise(n, single[n], single["base"], gt, datasets, ("CASIA_V2",)))
        for n in (*ARMS, *args.extra):
            rows.append(summarise(f"routed_{n}", routed[n], reference, gt, datasets, ("CASIA_V2",)))
        image_stats = np.load(f"{args.probes}/stats_{split}.npz")["features"]
        linear = {}
        for name, router in routers.items():
            choice = router(features(maps, image_stats if name.endswith("features") else None))
            linear[name] = routed_metrics(choice, single[args.primary], [single["lsm"]])
            rows.append(summarise(f"{name}_lsm", linear[name], reference, gt, datasets, ("CASIA_V2",)))
        paired = []
        for a, b in PAIRS:
            paired.append(summarise(f"{a} - {b}", single[a], single[b], gt, datasets, ("CASIA_V2",)))
            paired.append(summarise(f"routed_{a} - routed_{b}", routed[a], routed[b], gt, datasets, ("CASIA_V2",)))
        paired.append(summarise("router_paper_features - router", linear["router_paper_features"],
                                linear["router"], gt, datasets, ("CASIA_V2",)))
        for other in args.extra:
            paired.append(summarise(f"lsm - {other}", single["lsm"], single[other], gt, datasets))
            paired.append(summarise(f"routed_lsm - {other}", routed["lsm"], single[other], gt, datasets))

        area = gt.reshape(len(gt), -1).mean(1)
        buckets = {f"{lo:g}-{hi:g}": {n: float(routed[n]["iou"][(area > lo) & (area <= hi)].mean()) for n in ARMS}
                   for lo, hi in ((0, 0.02), (0.02, 0.05), (0.05, 0.15), (0.15, 0.4), (0.4, 1.01))
                   if ((area > lo) & (area <= hi)).any()}
        report[split] = {"systems": rows, "paired": paired, "routed_iou_by_edit_area": buckets,
                         "statistics_alone_pixel_auroc": stats_report(args.probes, split)}
        print(f"\n===== {split} ({len(gt)} images) =====")
        print("-- systems (delta against the specialist / routed specialist without a head)")
        for r in rows:
            print(line(r))
        print("-- paired differences (first minus second)")
        for r in paired:
            print(line(r))
        print("-- each statistic alone, pixel AUROC", json.dumps(report[split]["statistics_alone_pixel_auroc"]))
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)
    print("LSM_SCORE_DONE", flush=True)


if __name__ == "__main__":
    main()
