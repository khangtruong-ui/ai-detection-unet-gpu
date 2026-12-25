#!/usr/bin/env python
"""How often each system marks a region on authentic images, and what an image-level gate would cost (CPU).

Inputs are ``probe_cache.py`` directories (maps of FOCAL v5 and the specialist) for the clean set of
``build_clean_set.py`` and for tampered images, plus optional ``zoom_probe.py`` directories for a zoom
variant of ``zoom_fuse.py``. A region counts when anything survives the protocol post-processing.

The image-level part compares simple scores of the final map between clean and tampered images. The two
groups also differ in source, resolution and compression, so those AUROCs are optimistic about a gate.

    python scripts/clean_report.py --clean probes_clean --tampered probes --tampered-set dev \
        --clean-zoom zoom_clean --tampered-zoom zoom --variant post:u2+tiles:replace
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Optional, Sequence

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_fuse import load_split, score  # noqa: E402
from zoom_fuse import variant_map  # noqa: E402
from zoom_probe import protocol_mask, protocol_postprocessor, routed_map, unpack  # noqa: E402

SCORES = ("area", "fg_conf", "max", "top1pct", "mean")


def image_scores(prob: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
    flat = prob.ravel()
    k = max(1, flat.size // 100)
    return {"area": float(mask.mean()), "fg_conf": float(prob[mask].mean()) if mask.any() else 0.0,
            "max": float(flat.max()), "top1pct": float(np.partition(flat, -k)[-k:].mean()),
            "mean": float(flat.mean())}


def auroc(positive: np.ndarray, negative: np.ndarray) -> float:
    """Mann-Whitney AUROC with mid-ranks for ties."""
    values = np.concatenate([positive, negative])
    order = np.argsort(values, kind="mergesort")
    _, inverse, counts = np.unique(values[order], return_inverse=True, return_counts=True)
    ranks = np.empty(len(values))
    ranks[order] = (np.cumsum(counts) - (counts - 1) / 2)[inverse]
    n_pos, n_neg = len(positive), len(negative)
    return float((ranks[:n_pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def collect(probes: str, split: str, zoom: Optional[str], variants: Sequence[str], primary: str, expert: str,
            with_iou: bool):
    gt, datasets, probs = load_split(probes, split, [primary, expert])
    crops = {}
    if zoom:
        for f in os.listdir(zoom):
            if f.startswith("crop_") and f.endswith(f"_{split}.npz"):
                crops[f[len("crop_"):-len(f"_{split}.npz")]] = unpack(os.path.join(zoom, f))
    post = protocol_postprocessor()
    names = ["v5", "specialist", "routed", *variants]
    out = {n: {k: [] for k in (*SCORES, "iou")} for n in names}
    took_primary = []  # images on which the router returns FOCAL
    for i in range(len(gt)):
        a, b = probs[primary][i] / 255.0, probs[expert][i] / 255.0
        maps = {"primary": a, "expert": b, "routed": routed_map(a, b)}
        took_primary.append(maps["routed"] is a)
        here = {k: v.get(i, []) for k, v in crops.items()}
        for name in names:
            p = {"v5": a, "specialist": b, "routed": maps["routed"]}.get(name)
            if p is None:
                p = variant_map(name, maps, here)
            for k, v in image_scores(p, protocol_mask(p, post)).items():
                out[name][k].append(v)
            if with_iou:
                out[name]["iou"].append(score(p, gt[i], post)["iou"])
    out = {n: {k: np.array(v) for k, v in d.items()} for n, d in out.items()}
    out["routed"]["took_primary"] = np.array(took_primary)
    return out, datasets


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clean", required=True)
    ap.add_argument("--clean-set", default="eval")
    ap.add_argument("--clean-zoom", default=None)
    ap.add_argument("--tampered", required=True)
    ap.add_argument("--tampered-set", default="dev")
    ap.add_argument("--tampered-zoom", default=None)
    ap.add_argument("--variant", nargs="*", default=[])
    ap.add_argument("--primary-name", default="v5")
    ap.add_argument("--expert-name", default="up768tta")
    ap.add_argument("--target-fpr", type=float, nargs="*", default=[0.05, 0.10, 0.30])
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    clean, sources = collect(args.clean, args.clean_set, args.clean_zoom, args.variant, args.primary_name,
                             args.expert_name, with_iou=False)
    tampered, _ = collect(args.tampered, args.tampered_set, args.tampered_zoom, args.variant, args.primary_name,
                          args.expert_name, with_iou=True)
    report: Dict[str, dict] = {}
    for name in clean:
        c, t = clean[name], tampered[name]
        flagged = c["area"] > 0
        entry = {"clean": {}, "auroc": {}, "gate": {}}
        for src in ["all", *sorted(set(sources.tolist()))]:
            sel = np.ones(len(sources), bool) if src == "all" else sources == src
            area = c["area"][sel]
            entry["clean"][src] = {
                "n": int(sel.sum()), "share_with_region": float((area > 0).mean()), "mean_area": float(area.mean()),
                "median_area_when_flagged": float(np.median(area[area > 0])) if (area > 0).any() else 0.0,
                "share_area_over_1pct": float((area > 0.01).mean())}
        if "took_primary" in c:
            entry["router_takes_primary"] = {"clean": float(c["took_primary"].mean()),
                                             "tampered": float(t["took_primary"].mean())}
        # the same gate driven by the specialist's score, whichever system draws the mask
        for fpr in args.target_fpr:
            tau = float(np.quantile(clean["specialist"]["top1pct"], 1 - fpr, method="higher"))
            keep_t = tampered["specialist"]["top1pct"] > tau
            keep_c = clean["specialist"]["top1pct"] > tau
            entry.setdefault("gate_specialist", {})[f"{fpr:g}"] = {
                "threshold": tau, "clean_flagged": float((keep_c & flagged).mean()),
                "tampered_kept": float(keep_t.mean()), "tampered_iou": float(np.where(keep_t, t["iou"], 0.0).mean())}
        entry["tampered_share_with_region"] = float((t["area"] > 0).mean())
        entry["tampered_iou"] = float(t["iou"].mean())
        for key in SCORES:
            entry["auroc"][key] = auroc(t[key], c[key])
        # an image passes the gate only if its score is strictly above the clean quantile
        for key in SCORES:
            for fpr in args.target_fpr:
                tau = float(np.quantile(c[key], 1 - fpr, method="higher"))
                keep_t, keep_c = t[key] > tau, c[key] > tau
                empty_iou = 0.0  # every tampered benchmark image has a non-empty truth
                entry["gate"].setdefault(key, {})[f"{fpr:g}"] = {
                    "threshold": tau, "clean_flagged": float((keep_c & flagged).mean()),
                    "tampered_kept": float(keep_t.mean()),
                    "tampered_iou": float(np.where(keep_t, t["iou"], empty_iou).mean())}
        report[name] = entry

    for name, e in report.items():
        print(f"\n== {name} == tampered {args.tampered_set}: iou {e['tampered_iou']:.4f}, "
              f"region on {e['tampered_share_with_region']:.1%}")
        for src, r in e["clean"].items():
            print(f"  clean {src:14s} n={r['n']:4d} region on {r['share_with_region']:6.1%}  "
                  f"over 1% of the image {r['share_area_over_1pct']:6.1%}  mean area {r['mean_area']:.2%}")
        print("  image AUROC " + "  ".join(f"{k}={v:.3f}" for k, v in e["auroc"].items()))
        best = max(e["auroc"], key=e["auroc"].get)
        for fpr, g in e["gate"][best].items():
            print(f"  gate on {best} at clean rate <= {float(fpr):.0%}: tampered kept {g['tampered_kept']:.1%}, "
                  f"iou {g['tampered_iou']:.4f}")
        for fpr, g in e["gate_specialist"].items():
            print(f"  gate on specialist top1pct at {float(fpr):.0%}: clean flagged {g['clean_flagged']:.1%}, "
                  f"tampered kept {g['tampered_kept']:.1%}, iou {g['tampered_iou']:.4f}")
        if "router_takes_primary" in e:
            r = e["router_takes_primary"]
            print(f"  router returns FOCAL on {r['clean']:.1%} of clean and {r['tampered']:.1%} of tampered images")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
