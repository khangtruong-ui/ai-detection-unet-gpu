#!/usr/bin/env python
"""Score single models and fusion rules from ``scripts/probe_cache.py`` outputs (CPU only).

Metric matches ``sid-cross-eval``: per-image IoU at 0.5 after the protocol post-processing,
averaged over images with a non-empty ground truth. Comparisons against ``--baseline`` are paired
per image with a bootstrap 95 % CI, which the aggregate cross-eval reports cannot provide.

Variants are ranked on ``dev``; ``eval`` is printed only for the variants named in ``--report``
(plus the baseline), so that test images do not drive the choice.

Usage::

    python scripts/probe_fuse.py --probes /content/probes --baseline v5 --expert maskclip spec
    python scripts/probe_fuse.py ... --report route_all spec:route --out results.json
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Dict, List, Tuple

import numpy as np

from sid_unet.postprocessing import MaskPostProcessor


def load_split(
    probes: str, split: str, names: List[str], drop_rows: Tuple[int, ...] = ()
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    g = np.load(f"{probes}/gt_{split}.npz", allow_pickle=False)
    shape = tuple(int(x) for x in g["shape"])
    gt = np.unpackbits(g["gt"], count=int(np.prod(shape))).reshape(shape).astype(bool)
    models = {}
    for name in names:
        d = np.load(f"{probes}/prob_{name}_{split}.npz")
        if not np.array_equal(d["row"], g["row"]):
            raise ValueError(f"row mismatch between gt and {name} on {split}")
        models[name] = d["prob"]
    keep = ~np.isin(g["row"], np.array(drop_rows, dtype=np.int64))
    if keep.all():
        return gt, g["dataset"], models
    return gt[keep], g["dataset"][keep], {k: v[keep] for k, v in models.items()}


def image_stats(p: np.ndarray) -> List[float]:
    """Label-free per-image confidence descriptors of one probability map."""
    fg = p >= 0.5
    area = float(fg.mean())
    conf_fg = float(p[fg].mean()) if fg.any() else 0.0
    conf_bg = float((1.0 - p[~fg]).mean()) if (~fg).any() else 0.0
    ambiguous = float(((p > 0.2) & (p < 0.8)).mean())
    return [area, conf_fg, conf_bg, ambiguous, float(p.max()), float(p.mean())]


def router_features(maps: List[np.ndarray]) -> List[float]:
    """Per-image descriptors of every model plus each expert's agreement with the baseline."""
    base_fg = maps[0] >= 0.5
    out: List[float] = []
    for i, p in enumerate(maps):
        out.extend(image_stats(p))
        if i:
            fg = p >= 0.5
            union = np.logical_or(base_fg, fg).sum()
            out.append(float(np.logical_and(base_fg, fg).sum() / union) if union else 1.0)
    return out


def pair_variants(expert: str) -> Dict[str, Callable[[np.ndarray, np.ndarray], np.ndarray]]:
    """Label-free fusion rules of the baseline map ``a`` with one expert map ``b``."""
    v: Dict[str, Callable] = {}
    for w in (0.25, 0.5):
        v[f"{expert}:mean_{w:.2f}"] = lambda a, b, w=w: (1 - w) * a + w * b
    v[f"{expert}:max"] = np.maximum
    v[f"{expert}:noisy_or"] = lambda a, b: 1 - (1 - a) * (1 - b)
    v[f"{expert}:route_confidence"] = lambda a, b: b if image_stats(b)[1] > image_stats(a)[1] else a
    for t in (0.6, 0.7, 0.8, 0.9):
        v[f"{expert}:if_conf>{t}"] = lambda a, b, t=t: b if ((b >= 0.5).any() and image_stats(b)[1] > t) else a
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


def evaluate(fn, gt, maps: List[np.ndarray], post, pool) -> Dict[str, np.ndarray]:
    """``fn`` receives the per-image probability maps of ``maps`` in order."""

    def one(i):
        return score(fn(*[m[i] / 255.0 for m in maps]), gt[i], post)

    rows = list(pool.map(one, range(len(gt))))
    return {k: np.array([r[k] for r in rows]) for k in ("iou", "f1")}


def paired_ci(delta: np.ndarray, n: int = 4000, seed: int = 0) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = [delta[rng.integers(0, len(delta), len(delta))].mean() for _ in range(n)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def fit_router(x: np.ndarray, gains: np.ndarray, l2: float) -> Callable[[np.ndarray], np.ndarray]:
    """Ridge regression of every expert's IoU gain over the baseline from label-free features.

    ``gains`` is ``[N, K]``; the returned function gives the chosen column per row, ``-1`` for baseline.
    """
    mu, sd = x.mean(0), x.std(0) + 1e-6

    def design(q: np.ndarray) -> np.ndarray:
        z = np.clip((q - mu) / sd, -5, 5)
        return np.c_[z, z ** 2, np.ones(len(q))]

    z = design(x)
    reg = np.eye(z.shape[1]) * l2
    reg[-1, -1] = 0.0
    theta = np.linalg.solve(z.T @ z + reg, z.T @ gains)

    def choose(q: np.ndarray) -> np.ndarray:
        pred = design(q) @ theta
        best = pred.argmax(1)
        return np.where(pred[np.arange(len(q)), best] > 0, best, -1)

    choose.params = {"mu": mu.tolist(), "sd": sd.tolist(), "theta": theta.T.tolist()}
    return choose


def routed_metrics(choice: np.ndarray, base: Dict, experts: List[Dict]) -> Dict[str, np.ndarray]:
    out = {k: base[k].copy() for k in base}
    for j, m in enumerate(experts):
        for k in out:
            out[k][choice == j] = m[k][choice == j]
    return out


def summarise(name, m, base_m, gt, datasets, exclude: Tuple[str, ...] = ()) -> Dict:
    pos = gt.reshape(len(gt), -1).any(1)
    delta = (m["iou"] - base_m["iou"])[pos]
    lo, hi = paired_ci(delta)
    per = {str(d): float(m["iou"][pos & (datasets == d)].mean()) for d in np.unique(datasets) if (pos & (datasets == d)).any()}
    out = {
        "variant": name, "n": int(pos.sum()), "iou": float(m["iou"][pos].mean()), "f1": float(m["f1"][pos].mean()),
        "delta_iou": float(delta.mean()), "delta_ci95": [lo, hi], "per_dataset_iou": per,
    }
    if exclude:
        keep = pos & ~np.isin(datasets, exclude)
        d = (m["iou"] - base_m["iou"])[keep]
        out["excluding"] = {"datasets": list(exclude), "n": int(keep.sum()), "iou": float(m["iou"][keep].mean()),
                            "f1": float(m["f1"][keep].mean()), "delta_iou": float(d.mean()), "delta_ci95": list(paired_ci(d))}
    return out


def line(r: Dict) -> str:
    text = (f"{r['variant']:32s} iou {r['iou']:.4f} f1 {r['f1']:.4f} d {r['delta_iou']:+.4f} "
            f"[{r['delta_ci95'][0]:+.4f}, {r['delta_ci95'][1]:+.4f}]")
    x = r.get("excluding")
    if x:
        text += (f" || without {','.join(x['datasets'])}: iou {x['iou']:.4f} f1 {x['f1']:.4f} d {x['delta_iou']:+.4f} "
                 f"[{x['delta_ci95'][0]:+.4f}, {x['delta_ci95'][1]:+.4f}]")
    return text


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probes", required=True)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--expert", nargs="+", required=True)
    ap.add_argument("--report", nargs="*", default=[], help="variants to score on eval (chosen from dev)")
    ap.add_argument("--router-l2", type=float, default=30.0)
    ap.add_argument(
        "--leak-audit", default=None,
        help="audit_eval_overlap.py output; eval images whose picture was trained on are dropped",
    )
    ap.add_argument(
        "--exclude", nargs="*", default=["CASIA_V2"],
        help="also report without these sub-datasets (CASIA_V2 test images overlap CASIA-v2.0 training data)",
    )
    ap.add_argument(
        "--fit-probes", default=None,
        help="probe dir of non-benchmark images (build_source_val.py); adds 'srcroute' routers fit only there",
    )
    ap.add_argument(
        "--save-router", default=None,
        help="write the dev-fitted router of the first expert, for the `routed` model (model.router_path)",
    )
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    post = MaskPostProcessor(min_area=64, fill_holes=True, max_hole_size=256, morphology="open_close",
                             morph_kernel_size=3, threshold=0.5)
    names = [args.baseline, *args.expert]
    pool = ThreadPoolExecutor(12)

    drop_rows: Tuple[int, ...] = ()
    if args.leak_audit:
        with open(args.leak_audit) as f:
            drop_rows = tuple(r for d in json.load(f)["per_domain"].values() for r in d["trained_rows"])
        print(f"dropping {len(drop_rows)} eval images whose picture is in the training data")

    def load(split):
        gt, ds, probs = load_split(args.probes, split, names, drop_rows if split == "eval" else ())
        maps = [probs[n] for n in names]
        singles = [evaluate(lambda p: p, gt, [m], post, pool) for m in maps]
        feats = np.array([router_features([m[i] / 255.0 for m in maps]) for i in range(len(gt))])
        return gt, ds, maps, singles, feats

    def router_members():
        """Every expert alone against the baseline, and all experts together."""
        members = {f"{e}:route": [j] for j, e in enumerate(args.expert)}
        if len(args.expert) > 1:
            members["route_all"] = list(range(len(args.expert)))
        return members

    def oracle(cols, base, exp):
        stack = np.stack([base["iou"], *[exp[j]["iou"] for j in cols]], 1)
        return routed_metrics(stack.argmax(1) - 1, base, [exp[j] for j in cols])

    source_routers = {}
    if args.fit_probes:
        g, _, probs = load_split(args.fit_probes, "eval", names)
        maps_s = [probs[n] for n in names]
        singles_s = [evaluate(lambda p: p, g, [m], post, pool) for m in maps_s]
        x = np.array([router_features([m[i] / 255.0 for m in maps_s]) for i in range(len(g))])
        # feature layout depends on which experts are present, so subset routers reuse the full layout
        y = np.stack([m["iou"] - singles_s[0]["iou"] for m in singles_s[1:]], 1)
        for name, cols in router_members().items():
            source_routers[name.replace("route", "srcroute")] = (fit_router(x, y[:, cols], args.router_l2), cols)

    gt, ds, maps, singles, feats = load("dev")
    base, exp = singles[0], singles[1:]
    results = {"dev": [], "eval": []}
    results["dev"].append(summarise(args.baseline, base, base, gt, ds, tuple(args.exclude)))
    for j, e in enumerate(args.expert):
        results["dev"].append(summarise(e, exp[j], base, gt, ds, tuple(args.exclude)))
        for name, fn in pair_variants(e).items():
            results["dev"].append(summarise(name, evaluate(fn, gt, [maps[0], maps[j + 1]], post, pool), base, gt, ds, tuple(args.exclude)))

    gains = np.stack([m["iou"] - base["iou"] for m in exp], 1)
    routers = {}
    folds = np.random.default_rng(0).permutation(len(gt)) % 10
    for name, cols in router_members().items():
        routers[name] = fit_router(feats, gains[:, cols], args.router_l2)
        # cross-fitted so that the dev score of a router is not its training score
        choice = np.full(len(gt), -1)
        for k in range(10):
            r = fit_router(feats[folds != k], gains[folds != k][:, cols], args.router_l2)
            choice[folds == k] = r(feats[folds == k])
        results["dev"].append(summarise(name, routed_metrics(choice, base, [exp[j] for j in cols]), base, gt, ds, tuple(args.exclude)))
        results["dev"].append(summarise(name.replace("route", "ORACLE"), oracle(cols, base, exp), base, gt, ds, tuple(args.exclude)))

    if args.save_router:
        pair = routers[f"{args.expert[0]}:route"].params
        if len(args.expert) != 1:
            raise SystemExit("--save-router supports exactly one --expert")
        with open(args.save_router, "w") as f:
            json.dump({**pair, "theta": pair["theta"][0], "baseline": args.baseline, "expert": args.expert[0],
                       "fit_on": "dev probes", "n_fit": int(len(gt))}, f, indent=1)

    for name, (router, cols) in source_routers.items():
        m = routed_metrics(router(feats), base, [exp[j] for j in cols])
        results["dev"].append(summarise(name, m, base, gt, ds, tuple(args.exclude)))

    results["dev"].sort(key=lambda r: -r["iou"])
    print("== dev ==")
    for r in results["dev"]:
        print(line(r))

    if args.report:
        gt, ds, maps, singles, feats = load("eval")
        base, exp = singles[0], singles[1:]
        print("== eval ==")
        for name in [args.baseline, *args.report]:
            if name in names:
                m = singles[names.index(name)]
            elif name in source_routers:
                router, cols = source_routers[name]
                m = routed_metrics(router(feats), base, [exp[j] for j in cols])
            elif name in routers:
                cols = router_members()[name]
                m = routed_metrics(routers[name](feats), base, [exp[j] for j in cols])
            else:
                e = name.split(":")[0]
                m = evaluate(pair_variants(e)[name], gt, [maps[0], maps[names.index(e)]], post, pool)
            r = summarise(name, m, base, gt, ds, tuple(args.exclude))
            results["eval"].append(r)
            print(line(r))
            print("   " + "  ".join(f"{k}={v:.3f}" for k, v in r["per_dataset_iou"].items()))

    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
