#!/usr/bin/env python
"""Where is the remaining IoU? CPU-only diagnosis of ``scripts/probe_cache.py`` outputs.

Run it on ``dev`` (the default) so that direction choices never look at test images.

    python .agents/skills/research-brainstorm/scripts/diagnose_probes.py \
        --probes <dir> --baseline v5 --expert up768tta --extra hook768

The "routed" system is the label-free confidence rule between ``--baseline`` and ``--expert``.
Every "oracle" number uses the ground truth and is a ceiling, not an achievable score.
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, label as label_regions
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts"))
from probe_fuse import image_stats, load_split  # noqa: E402

from sid_unet.postprocessing import MaskPostProcessor  # noqa: E402

THRESHOLDS = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
BAND_PX = 5
FAR_PX = 16
MIN_IMAGES = 1


def iou(pred: np.ndarray, gt: np.ndarray, keep: np.ndarray | None = None) -> float:
    if keep is not None:
        pred, gt = pred & keep, gt & keep
    union = np.logical_or(pred, gt).sum()
    return float(np.logical_and(pred, gt).sum() / union) if union else 1.0


def auroc(prob: np.ndarray, gt: np.ndarray) -> float:
    n_pos = int(gt.sum())
    n_neg = gt.size - n_pos
    if not n_pos or not n_neg:
        return float("nan")
    ranks = rankdata(prob.ravel())
    return float((ranks[gt.ravel()].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probes", required=True)
    ap.add_argument("--split", default="dev", choices=["dev", "eval"])
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--expert", required=True)
    ap.add_argument("--extra", nargs="*", default=[], help="more experts, used only in the oracle ceilings")
    args = ap.parse_args()

    names = [args.baseline, args.expert, *args.extra]
    gt, datasets, probs = load_split(args.probes, args.split, names)
    post = MaskPostProcessor(min_area=64, fill_holes=True, max_hole_size=256, morphology="open_close",
                             morph_kernel_size=3, threshold=0.5)

    def binarize(prob: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        out, _ = post.process_batch_binary_np((prob >= threshold).astype(np.uint8)[None, None], collect_stats=False)
        return out[0, 0].astype(bool)

    def one(i: int) -> dict:
        g = gt[i]
        maps = {n: probs[n][i].astype(np.float32) / 255.0 for n in names}
        preds = {n: binarize(m) for n, m in maps.items()}
        a, b = maps[args.baseline], maps[args.expert]
        pick = args.expert if image_stats(b)[1] > image_stats(a)[1] else args.baseline
        single = {n: iou(p, g) for n, p in preds.items()}
        stack = np.stack([preds[n] for n in names])
        pair = stack[:2]
        p = preds[pick]
        union = max(int((p | g).sum()), 1)
        regions = label_regions(p, structure=np.ones((3, 3)))[0]
        touching = np.unique(regions[g & p])
        kept = np.isin(regions, touching[touching > 0])
        band = binary_dilation(g, iterations=BAND_PX) & ~binary_erosion(g, iterations=BAND_PX)
        return {
            "dataset": str(datasets[i]),
            "area": float(g.mean()),
            **{f"iou:{n}": v for n, v in single.items()},
            "routed": single[pick],
            "oracle_pick_pair": max(single[args.baseline], single[args.expert]),
            "oracle_pick_all": max(single.values()),
            # a pixel is wrong only if every model is wrong there: ceiling of any per-pixel combiner
            "oracle_pixel_pair": iou(np.where(g, pair.any(0), pair.all(0)), g),
            "oracle_pixel_all": iou(np.where(g, stack.any(0), stack.all(0)), g),
            "by_threshold": [iou(binarize(maps[pick], t), g) for t in THRESHOLDS],
            "auroc": auroc(maps[pick], g),
            "no_band": iou(preds[pick], g, ~band),
            "inverse": iou(~preds[pick], g),
            # 1 - IoU = (false positives + false negatives) / union
            "fp": float((p & ~g).sum()) / union,
            "fn": float((g & ~p).sum()) / union,
            "fp_far": float((p & ~binary_dilation(g, iterations=FAR_PX)).sum()) / union,
            "hit_nothing": not (p & g).any(),
            "empty": not p.any(),
            # ceiling of a verifier that can only delete whole predicted regions
            "oracle_drop_regions": iou(kept, g),
            "picked": pick,
        }

    todo = [i for i in range(len(gt)) if gt[i].any()]
    rows = []
    with ThreadPoolExecutor(2) as pool:
        for row in pool.map(one, todo):
            rows.append(row)
            if len(rows) % 50 == 0:
                print(f"  {len(rows)}/{len(todo)} images", file=sys.stderr, flush=True)

    def col(key: str) -> np.ndarray:
        return np.array([r[key] for r in rows])

    n = len(rows)
    routed = col("routed")
    lost = 1.0 - routed
    print(f"split={args.split} images_with_an_edit={n} routed={args.baseline}|{args.expert}\n")
    print("== systems and ceilings (mean IoU) ==")
    for key in [f"iou:{m}" for m in names] + ["routed", "oracle_pick_pair", "oracle_pick_all",
                                              "oracle_pixel_pair", "oracle_pixel_all",
                                              "oracle_drop_regions"]:
        print(f"{key:24s} {col(key).mean():.4f}")

    by_t = np.array([r["by_threshold"] for r in rows])
    print("\n== threshold headroom on the routed map ==")
    print("global:", "  ".join(f"{t}:{v:.3f}" for t, v in zip(THRESHOLDS, by_t.mean(0))))
    print(f"per-image oracle threshold: {by_t.max(1).mean():.4f} (fixed 0.5: {routed.mean():.4f})")

    print("\n== images with routed IoU < 0.5, by what the probability map ranks ==")
    au = col("auroc")
    bad = routed < 0.5
    for label, mask in (("no evidence (pixel AUROC < 0.7)", au < 0.7),
                        ("weak (0.7 to 0.9)", (au >= 0.7) & (au < 0.9)),
                        ("ranked right, cut wrong (>= 0.9)", au >= 0.9)):
        m = bad & mask
        print(f"{label:36s} images {m.sum():4d} ({m.sum() / n:5.1%})  share of all lost IoU {lost[m].sum() / lost.sum():5.1%}")

    best = col("oracle_pick_all")
    miss = best < 0.1
    print(f"\nmissed by every model (best IoU < 0.1): {miss.sum()} ({miss.mean():.1%}), "
          f"share of routed lost IoU {lost[miss].sum() / lost.sum():.1%}")
    print(f"polarity flips (routed < 0.1, inverse > 0.4): {((routed < 0.1) & (col('inverse') > 0.4)).sum()}")
    print(f"routed IoU ignoring a {BAND_PX}px band around the true boundary: {col('no_band').mean():.4f}")

    nothing = col("hit_nothing")
    print("\n== what the lost IoU is made of ==")
    print(f"false positives {col('fp').sum() / lost.sum():5.1%} (of which > {FAR_PX}px from the edit "
          f"{col('fp_far').sum() / lost.sum():5.1%}), false negatives {col('fn').sum() / lost.sum():5.1%}")
    print(f"no overlap with the edit: {nothing.sum()} images ({nothing.mean():.1%}), of which empty mask "
          f"{(nothing & col('empty')).sum()}; share of lost IoU {lost[nothing].sum() / lost.sum():5.1%}")

    picked = col("picked")
    for name in (args.baseline, args.expert):
        m = picked == name
        print(f"routed to {name}: {m.sum()} images, IoU {routed[m].mean():.3f}, share of lost IoU "
              f"{lost[m].sum() / lost.sum():5.1%}, far false positives {col('fp_far')[m].sum() / lost[m].sum():5.1%} "
              "of their lost IoU")
    weak = bad & (au < 0.7)
    found, counts = np.unique(col("dataset")[weak], return_counts=True)
    print("no-evidence images by sub-dataset:",
          ", ".join(f"{d} {c}" for c, d in sorted(zip(counts, found), reverse=True)))

    print("\n== by edited area ==")
    area = col("area")
    for lo, hi in ((0, 0.02), (0.02, 0.05), (0.05, 0.15), (0.15, 0.4), (0.4, 1.01)):
        m = (area >= lo) & (area < hi)
        if m.sum() >= MIN_IMAGES:
            print(f"{lo:4.0%} to {min(hi, 1):4.0%}: images {m.sum():4d}  routed {routed[m].mean():.3f}  "
                  f"best-pick ceiling {best[m].mean():.3f}  share of lost IoU {lost[m].sum() / lost.sum():5.1%}")

    print("\n== by sub-dataset ==")
    print(f"{'dataset':20s} {'n':>3s} {'area':>6s} {'routed':>7s} {'pick*':>6s} {'pixel*':>6s} {'thr*':>6s} {'AUROC':>6s} {'miss':>5s}")
    ds = col("dataset")
    for d in sorted(set(ds)):
        m = ds == d
        print(f"{d:20s} {m.sum():3d} {area[m].mean():6.1%} {routed[m].mean():7.3f} {best[m].mean():6.3f} "
              f"{col('oracle_pixel_all')[m].mean():6.3f} {by_t.max(1)[m].mean():6.3f} {np.nanmean(au[m]):6.3f} {miss[m].mean():5.0%}")


if __name__ == "__main__":
    main()
