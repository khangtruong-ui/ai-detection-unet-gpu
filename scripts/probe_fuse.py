#!/usr/bin/env python
"""Score single models and fusion rules from ``scripts/probe_cache.py`` outputs (CPU only).

Metric matches ``sid-cross-eval``: per-image IoU at 0.5 after the protocol post-processing,
averaged over images with a non-empty ground truth. Comparisons against ``--baseline`` are paired
per image with a bootstrap 95 % CI, which the aggregate cross-eval reports cannot provide.

Variants are ranked on ``dev``; ``eval`` is printed only for the variants named in ``--report``
(plus the baseline), so that test images do not drive the choice.

Usage::

    python scripts/probe_fuse.py --probes /content/probes --baseline v5 --expert spec
    python scripts/probe_fuse.py ... --report route_logreg mean_0.50 --out results.json
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Dict, List, Tuple

import numpy as np

from sid_unet.postprocessing import MaskPostProcessor


def load_split(probes: str, split: str, names: List[str]) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    g = np.load(f"{probes}/gt_{split}.npz", allow_pickle=False)
    shape = tuple(int(x) for x in g["shape"])
    gt = np.unpackbits(g["gt"], count=int(np.prod(shape))).reshape(shape).astype(bool)
    models = {}
    for name in names:
        d = np.load(f"{probes}/prob_{name}_{split}.npz")
        if not np.array_equal(d["row"], g["row"]):
            raise ValueError(f"row mismatch between gt and {name} on {split}")
        models[name] = d["prob"]
    return gt, g["dataset"], models


def image_stats(p: np.ndarray) -> List[float]:
    """Label-free per-image confidence descriptors of one probability map."""
    fg = p >= 0.5
    area = float(fg.mean())
    conf_fg = float(p[fg].mean()) if fg.any() else 0.0
    conf_bg = float((1.0 - p[~fg]).mean()) if (~fg).any() else 0.0
    ambiguous = float(((p > 0.2) & (p < 0.8)).mean())
    return [area, conf_fg, conf_bg, ambiguous, float(p.max()), float(p.mean())]


def pair_features(a: np.ndarray, b: np.ndarray) -> List[float]:
    fa, fb = a >= 0.5, b >= 0.5
    union = np.logical_or(fa, fb).sum()
    agree = float(np.logical_and(fa, fb).sum() / union) if union else 1.0
    return image_stats(a) + image_stats(b) + [agree]


def make_variants(base: str, expert: str) -> Dict[str, Callable[[np.ndarray, np.ndarray], np.ndarray]]:
    v: Dict[str, Callable] = {base: lambda a, b: a, expert: lambda a, b: b}
    for w in (0.25, 0.4, 0.5, 0.6, 0.75):
        v[f"mean_{w:.2f}"] = lambda a, b, w=w: (1 - w) * a + w * b
    v["max"] = np.maximum
    v["min"] = np.minimum
    v["noisy_or"] = lambda a, b: 1 - (1 - a) * (1 - b)
    v["geomean"] = lambda a, b: np.sqrt(a * b)
    v["route_confidence"] = lambda a, b: b if image_stats(b)[1] > image_stats(a)[1] else a
    v["route_ambiguity"] = lambda a, b: b if image_stats(b)[3] < image_stats(a)[3] else a
    for t in (0.6, 0.7, 0.8, 0.9):
        v[f"expert_if_conf>{t}"] = lambda a, b, t=t: b if ((b >= 0.5).any() and image_stats(b)[1] > t) else a
    return v


def score(pred_prob: np.ndarray, gt: np.ndarray, post: MaskPostProcessor) -> Dict[str, float]:
    binary = (pred_prob >= 0.5).astype(np.uint8)
    out, _ = post.process_batch_binary_np(binary[None], collect_stats=False)
    pred = out[0, 0].astype(bool)
    tp = float(np.logical_and(pred, gt).sum())
    fp = float(pred.sum()) - tp
    fn = float(gt.sum()) - tp
    return {
        "iou": tp / (tp + fp + fn) if (tp + fp + fn) else 1.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if (tp + fp + fn) else 1.0,
    }


def evaluate(fn, gt, a, b, post, pool) -> Dict[str, np.ndarray]:
    def one(i):
        return score(fn(a[i] / 255.0, b[i] / 255.0), gt[i], post)

    rows = list(pool.map(one, range(len(gt))))
    return {k: np.array([r[k] for r in rows]) for k in ("iou", "f1")}


def paired_ci(delta: np.ndarray, n: int = 4000, seed: int = 0) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = [delta[rng.integers(0, len(delta), len(delta))].mean() for _ in range(n)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def fit_router(x: np.ndarray, gain: np.ndarray, l2: float = 1.0) -> Callable[[np.ndarray], np.ndarray]:
    """Weighted logistic regression: P(expert beats base), samples weighted by |IoU gain|."""
    mu, sd = x.mean(0), x.std(0) + 1e-6
    z = np.c_[(x - mu) / sd, np.ones(len(x))]
    y = (gain > 0).astype(float)
    w = np.abs(gain)
    w = w / (w.mean() + 1e-9)
    theta = np.zeros(z.shape[1])
    reg = np.r_[np.full(z.shape[1] - 1, l2), 0.0]
    for _ in range(50):  # Newton steps
        p = 1 / (1 + np.exp(-np.clip(z @ theta, -30, 30)))
        grad = z.T @ (w * (p - y)) + reg * theta
        hess = (z * (w * p * (1 - p))[:, None]).T @ z + np.diag(reg + 1e-6)
        theta -= np.linalg.solve(hess, grad)
    return lambda q: np.c_[(q - mu) / sd, np.ones(len(q))] @ theta


def summarise(name, m, base_m, gt, datasets) -> Dict:
    pos = gt.reshape(len(gt), -1).any(1)
    delta = (m["iou"] - base_m["iou"])[pos]
    lo, hi = paired_ci(delta)
    per = {str(d): float(m["iou"][pos & (datasets == d)].mean()) for d in np.unique(datasets) if (pos & (datasets == d)).any()}
    return {
        "variant": name, "n": int(pos.sum()), "iou": float(m["iou"][pos].mean()), "f1": float(m["f1"][pos].mean()),
        "delta_iou": float(delta.mean()), "delta_ci95": [lo, hi], "per_dataset_iou": per,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probes", required=True)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--expert", required=True)
    ap.add_argument("--report", nargs="*", default=[], help="variants to score on eval (chosen from dev)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    post = MaskPostProcessor(min_area=64, fill_holes=True, max_hole_size=256, morphology="open_close",
                             morph_kernel_size=3, threshold=0.5)
    names = [args.baseline, args.expert]
    variants = make_variants(args.baseline, args.expert)
    pool = ThreadPoolExecutor(12)

    gt, ds, probs = load_split(args.probes, "dev", names)
    a, b = probs[args.baseline], probs[args.expert]
    base = evaluate(variants[args.baseline], gt, a, b, post, pool)
    exp = evaluate(variants[args.expert], gt, a, b, post, pool)
    feats = np.array([pair_features(a[i] / 255.0, b[i] / 255.0) for i in range(len(gt))])
    router = fit_router(feats, exp["iou"] - base["iou"])
    results = {"dev": [], "eval": []}
    for name, fn in variants.items():
        results["dev"].append(summarise(name, evaluate(fn, gt, a, b, post, pool), base, gt, ds))

    # Router: 5-fold cross-fitted on dev so its dev score is not a training score.
    folds = np.arange(len(gt)) % 5
    choose = np.zeros(len(gt), dtype=bool)
    for k in range(5):
        r = fit_router(feats[folds != k], (exp["iou"] - base["iou"])[folds != k])
        choose[folds == k] = r(feats[folds == k]) > 0
    routed = {k: np.where(choose, exp[k], base[k]) for k in base}
    results["dev"].append(summarise("route_logreg", routed, base, gt, ds))
    results["dev"].append(summarise(
        "oracle_route", {k: np.where(exp["iou"] > base["iou"], exp[k], base[k]) for k in base}, base, gt, ds))

    results["dev"].sort(key=lambda r: -r["iou"])
    print("== dev ==")
    for r in results["dev"]:
        print(f"{r['variant']:22s} iou {r['iou']:.4f} f1 {r['f1']:.4f} d {r['delta_iou']:+.4f} "
              f"[{r['delta_ci95'][0]:+.4f}, {r['delta_ci95'][1]:+.4f}]")

    if args.report:
        gt, ds, probs = load_split(args.probes, "eval", names)
        a, b = probs[args.baseline], probs[args.expert]
        base = evaluate(variants[args.baseline], gt, a, b, post, pool)
        exp = evaluate(variants[args.expert], gt, a, b, post, pool)
        print("== eval ==")
        for name in [args.baseline, *args.report]:
            if name == "route_logreg":
                q = np.array([pair_features(a[i] / 255.0, b[i] / 255.0) for i in range(len(gt))])
                pick = router(q) > 0
                m = {k: np.where(pick, exp[k], base[k]) for k in base}
            else:
                m = evaluate(variants[name], gt, a, b, post, pool)
            r = summarise(name, m, base, gt, ds)
            results["eval"].append(r)
            print(f"{r['variant']:22s} iou {r['iou']:.4f} f1 {r['f1']:.4f} d {r['delta_iou']:+.4f} "
                  f"[{r['delta_ci95'][0]:+.4f}, {r['delta_ci95'][1]:+.4f}]")
            print("   " + "  ".join(f"{k}={v:.3f}" for k, v in r["per_dataset_iou"].items()))

    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
