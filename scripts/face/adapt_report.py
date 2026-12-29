#!/usr/bin/env python
"""Tables for ``adapt.py`` confirmation runs ``c_<source>_<variant>_s<seed>``: test IoU averaged over seeds, and the
gain over the plain model with a paired bootstrap over test images::

    python scripts/face/adapt_report.py --out /content/out --seeds 42 43 44 --json report.json

The same resampled images are used for every training source, method and seed, so the interval measures how much the
gain depends on which test images were drawn. Spread over training seeds is listed separately.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

GEN = ("ldm", "lama", "pluralistic", "repaint-p2-9k")
NAME = {"ldm": "LDM", "lama": "LaMa", "pluralistic": "Pluralistic", "repaint-p2-9k": "P2"}
# cells where the plain model is above every published number (docs/face_protocol_headroom.md, table 1b)
LEADING = [("ldm", g) for g in GEN] + [("repaint-p2-9k", "ldm"), ("lama", "repaint-p2-9k"), ("lama", "pluralistic"),
                                       ("pluralistic", "repaint-p2-9k"), ("pluralistic", "pluralistic")]
# (label, run variant, blend); the first is the baseline
ARMS = [("plain", "base", "1"), ("plain + blend", "base", "0.75"),
        ("pseudo-fakes", "sbi", "1"), ("pseudo-fakes + blend", "sbi", "0.75")]
GROUPS = {"unseen (12 cells)": [(s, t) for s in GEN for t in GEN if s != t],
          "leading (9 cells)": LEADING,
          "in-domain (4 cells)": [(g, g) for g in GEN]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="/content/out")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    iou = {}  # (arm, source, target) -> [seeds, images]
    for label, variant, alpha in ARMS:
        for source in GEN:
            per_seed = {t: [] for t in GEN}
            for seed in args.seeds:
                z = np.load(os.path.join(args.out, f"c_{source}_{variant}_s{seed}", "per_image.npz"))
                key = [k for k in z.files if k.endswith(f"_a{alpha}|{GEN[0]}|tp")]
                if len(key) != 1:
                    raise SystemExit(f"{source} {variant} seed {seed}: alpha {alpha} not scored")
                prefix = key[0].split("|")[0]
                for t in GEN:
                    tp, fp, fn = (z[f"{prefix}|{t}|{k}"].astype(np.float64) for k in ("tp", "fp", "fn"))
                    union = tp + fp + fn
                    per_seed[t].append(np.where(union > 0, tp / np.maximum(union, 1), 1.0))
            for t in GEN:
                iou[label, source, t] = np.stack(per_seed[t])

    rng = np.random.default_rng(0)
    size = {t: iou["plain", GEN[0], t].shape[1] for t in GEN}
    draws = {t: rng.integers(0, size[t], (args.boot, size[t])) for t in GEN}
    out = {"seeds": args.seeds, "cells": {}, "groups": {}}

    print(f"seeds {args.seeds}; IoU in percent, mean over seeds\n")
    print("| train -> test | " + " | ".join(a[0] for a in ARMS) + " | gain of last [95 % over images] |")
    print("|---|" + "---:|" * (len(ARMS) + 1))
    for s in GEN:
        for t in GEN:
            values = [100 * iou[a[0], s, t].mean() for a in ARMS]
            diff = 100 * (iou[ARMS[-1][0], s, t] - iou["plain", s, t]).mean(0)
            low, high = np.percentile(diff[draws[t]].mean(1), (2.5, 97.5))
            out["cells"][f"{s}>{t}"] = {**{a[0]: v for a, v in zip(ARMS, values)}, "ci": [low, high]}
            mark = "*" if (s, t) in LEADING else ""
            print(f"| {NAME[s]} -> {NAME[t]}{mark} | " + " | ".join(f"{v:.1f}" for v in values)
                  + f" | {values[-1] - values[0]:+.1f} [{low:+.1f}, {high:+.1f}] |")

    print("\n| mean over | " + " | ".join(a[0] for a in ARMS) + " |")
    print("|---|" + "---:|" * len(ARMS))
    gains = []
    for group, cells in GROUPS.items():
        per_seed = {a[0]: 100 * np.mean([iou[a[0], s, t].mean(1) for s, t in cells], axis=0) for a in ARMS}
        print(f"| {group} | " + " | ".join(f"{per_seed[a[0]].mean():.2f}" for a in ARMS) + " |")
        out["groups"][group] = {a[0]: per_seed[a[0]].tolist() for a in ARMS}
        for label, *_ in ARMS[1:]:
            boot = 100 * np.mean([(iou[label, s, t] - iou["plain", s, t]).mean(0)[draws[t]].mean(1)
                                  for s, t in cells], axis=0)
            delta = per_seed[label] - per_seed["plain"]
            low, high = np.percentile(boot, (2.5, 97.5))
            gains.append(f"| {group} | {label} | {delta.mean():+.2f} | [{low:+.2f}, {high:+.2f}] | "
                         + ", ".join(f"{d:+.2f}" for d in delta) + " |")
    print("\n| mean over | method | gain over plain | 95 % over images | gain per seed |")
    print("|---|---|---:|---:|---|")
    print("\n".join(gains))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
