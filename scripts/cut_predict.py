#!/usr/bin/env python
"""D9: can label-free map statistics pick each image's threshold? CPU only, 5-fold on cached dev maps.

    PYTHONPATH=$PWD python scripts/cut_predict.py --probes maps --out d9.json
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from probe_fuse import image_stats, load_split, paired_ci, score
from sid_unet.postprocessing import MaskPostProcessor

THRESHOLDS = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probes", required=True)
    ap.add_argument("--split", default="dev", choices=["dev"])
    ap.add_argument("--primary", default="v5")
    ap.add_argument("--expert", default="base")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    gt, _, probs = load_split(args.probes, args.split, [args.primary, args.expert])
    post = MaskPostProcessor(min_area=64, fill_holes=True, max_hole_size=256, morphology="open_close",
                             morph_kernel_size=3, threshold=0.5)

    def one(i: int):
        a, b = (probs[n][i].astype(np.float32) / 255.0 for n in (args.primary, args.expert))
        use_b = image_stats(b)[1] > image_stats(a)[1]
        p = b if use_b else a
        masks = [p >= t for t in THRESHOLDS]
        ious = [score(np.where(m, 1.0, 0.0)[None], gt[i], post)["iou"] for m in masks]
        areas = [float(m.mean()) for m in masks]
        # how much the mask moves between neighbouring thresholds
        stable = [float((x & y).sum() / max(1, (x | y).sum())) for x, y in zip(masks, masks[1:])]
        feats = [float(use_b), *image_stats(a), *image_stats(b), *areas, *stable]
        return feats, ious

    todo = [i for i in range(len(gt)) if gt[i].any()]
    with ThreadPoolExecutor(8) as pool:
        rows = list(pool.map(one, todo))
    x = np.array([r[0] for r in rows])
    y = np.array([r[1] for r in rows])
    half = THRESHOLDS.index(0.5)
    delta = y - y[:, [half]]
    folds = np.random.default_rng(0).permutation(len(x)) % 5
    pred = np.zeros_like(delta)
    for f in range(5):
        train, test = folds != f, folds == f
        for j in range(len(THRESHOLDS)):
            if j == half:
                continue
            model = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.03, max_iter=200,
                                                  min_samples_leaf=20, l2_regularization=1.0, random_state=0)
            pred[test, j] = model.fit(x[train], delta[train, j]).predict(x[test])
    choice = np.where(pred.max(1) > 0, pred.argmax(1), half)
    chosen = y[np.arange(len(y)), choice]
    d = chosen - y[:, half]
    result = {"split": args.split, "n": len(y), "fixed_0.5": float(y[:, half].mean()),
              "predicted_cut": float(chosen.mean()), "delta_iou": float(d.mean()), "delta_ci95": list(paired_ci(d)),
              "oracle_cut": float(y.max(1).mean()), "images_moved": int((choice != half).sum())}
    print(json.dumps(result, indent=1))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
