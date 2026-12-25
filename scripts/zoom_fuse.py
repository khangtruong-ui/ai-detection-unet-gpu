#!/usr/bin/env python
"""Paste ``scripts/zoom_probe.py`` crop predictions back into the 512 px frame and score them (CPU).

Metric and paired bootstrap are those of ``scripts/probe_fuse.py``; the reference is the routed system.

The **primary** variant was fixed before any crop was decoded (docs/brainstorm, D1 stage 2):
``post:u2+tiles:replace`` -- the routed map, replaced inside twice the box of its mask by the
specialist's prediction on that crop; 2 x 2 tiles (mean) when the routed mask is empty. Pass if the
dev IoU gains >= 0.01 with a paired 95 % CI above zero. Every other variant is exploratory: choose
it on dev and name it in ``--report`` to score it once on eval.

    python scripts/zoom_fuse.py --probes probes --zoom zoom --set dev --out zoom_dev.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_fuse import load_split, paired_ci, score  # noqa: E402
from zoom_probe import FRAME, protocol_mask, protocol_postprocessor, routed_map, unpack  # noqa: E402

PRIMARY = "post:u2+tiles:replace"
BUCKETS = ((0.0, 0.02), (0.02, 0.05), (0.05, 0.15), (0.15, 0.4), (0.4, 1.01))
Crops = List[Tuple[Tuple[int, int, int], np.ndarray]]


def paste(base: np.ndarray, crops: Crops, mode: str = "replace", outside_zero: bool = False) -> np.ndarray:
    """Put crop probabilities (uint8) into ``base`` (float, [0, 1]); overlapping crops are averaged."""
    if not crops:
        return base
    total = np.zeros_like(base)
    count = np.zeros_like(base)
    for (x0, y0, side), p in crops:
        total[y0:y0 + side, x0:x0 + side] += p / 255.0
        count[y0:y0 + side, x0:x0 + side] += 1
    inside = count > 0
    value = total[inside] / count[inside]
    out = np.zeros_like(base) if outside_zero else base.copy()
    if mode == "replace":
        out[inside] = value
    elif mode == "mean":
        out[inside] = (base[inside] + value) / 2
    elif mode == "max":
        out[inside] = np.maximum(base[inside], value)
    else:
        raise ValueError(f"unknown paste mode {mode!r}")
    return out


def fg_conf(p: np.ndarray) -> float:
    fg = p >= 0.5
    return float(p[fg].mean()) if fg.any() else 0.0


def variant_map(name: str, maps: Dict[str, np.ndarray], crops: Dict[str, Crops]) -> np.ndarray:
    """``name`` = ``<where>:<crop set>:<mode>[:<option>...]``.

    ``where``: ``post`` pastes into the routed map; ``pre`` pastes into the specialist's map and routes
    afterwards. ``crop set``: a scheme, ``a+b`` meaning ``b`` only where ``a`` has no crop. Options:
    ``side<t`` apply only if every box side is below ``t`` (frame fraction), ``conf`` keep the pasted map
    only if its foreground is more confident than the base's, ``nonempty`` keep the base if the paste
    predicts nothing.
    """
    where, schemes, mode, *options = name.split(":")
    chosen: Crops = []
    for scheme in schemes.split("+"):
        if crops.get(scheme):
            chosen = crops[scheme]
            break
    base = maps["routed"] if where == "post" else maps["expert"]
    out = paste(base, chosen, mode)
    for option in options:
        if option.startswith("side<"):
            if any(box[2] >= float(option[5:]) * FRAME for box, _ in chosen):
                out = base
        elif option == "conf":
            if not fg_conf(out) > fg_conf(base):
                out = base
        elif option == "nonempty":
            if not (out >= 0.5).any():
                out = base
        else:
            raise ValueError(f"unknown option {option!r}")
    return routed_map(maps["primary"], out) if where == "pre" else out


def candidate_names(schemes: Sequence[str]) -> List[str]:
    have = set(schemes)
    sets = [s for s in ("u1.5", "u2", "u3", "c2") if s in have]
    sets += [f"{s}+tiles" for s in sets if "tiles" in have]
    sets += [s for s in ("tiles", "u2low") if s in have]
    names = []
    for s in sets:
        for where in ("post", "pre"):
            for mode in ("replace", "mean"):
                names.append(f"{where}:{s}:{mode}")
            names += [f"{where}:{s}:replace:side<0.5", f"{where}:{s}:replace:side<0.75",
                      f"{where}:{s}:replace:conf", f"{where}:{s}:replace:nonempty"]
    return names


_STATE: dict = {}


def _init(probes: str, zoom: str, split: str, primary: str, expert: str, names: List[str]) -> None:
    gt, datasets, probs = load_split(probes, split, [primary, expert])
    crops = {}
    for f in os.listdir(zoom):
        if f.startswith("crop_") and f.endswith(f"_{split}.npz"):
            crops[f[len("crop_"):-len(f"_{split}.npz")]] = unpack(os.path.join(zoom, f))
    _STATE.update(gt=gt, datasets=datasets, a=probs[primary], b=probs[expert], crops=crops,
                  names=names, post=protocol_postprocessor())


def _score_image(i: int) -> Dict[str, Tuple[float, float]]:
    s, post = _STATE, _STATE["post"]
    gt = s["gt"][i]
    a, b = s["a"][i] / 255.0, s["b"][i] / 255.0
    maps = {"primary": a, "expert": b, "routed": routed_map(a, b)}
    crops = {k: v.get(i, []) for k, v in s["crops"].items()}
    out: Dict[str, np.ndarray] = {"routed": maps["routed"], "specialist": b, "v5": a}
    if "full" in crops:
        full = paste(np.zeros_like(a), crops["full"])
        out["full768"] = full
        out["routed_full768"] = routed_map(a, full)
    for name in s["names"]:
        out[name] = variant_map(name, maps, crops)
    # ceilings: they read the true box, so they bound a gain and are never a system
    for k, v in crops.items():
        if k.startswith("gt") and v:
            inside = paste(np.zeros_like(a), [(box, np.full_like(p, 255)) for box, p in v]) > 0
            out[f"ceiling:{k}:replace"] = paste(maps["routed"], v)
            out[f"ceiling:{k}:outside0"] = paste(maps["routed"], v, outside_zero=True)
            out[f"control:{k}box:routed"] = maps["routed"] * inside
            if "full768" in out:
                out[f"control:{k}box:full768"] = out["full768"] * inside
        elif k.startswith("gt"):
            for suffix in ("replace", "outside0"):
                out[f"ceiling:{k}:{suffix}"] = maps["routed"]
    result = {}
    for name, p in out.items():
        m = score(p, gt, post)
        result[name] = (m["iou"], m["f1"])
    result["_coarse_empty"] = (float(not protocol_mask(maps["routed"], post).any()), 0.0)
    return result


def summarise(rows: List[Dict], gt: np.ndarray, datasets: np.ndarray, name: str) -> Dict:
    pos = gt.reshape(len(gt), -1).any(1)
    area = gt.reshape(len(gt), -1).mean(1)
    iou = np.array([r[name][0] for r in rows])
    f1 = np.array([r[name][1] for r in rows])
    base = np.array([r["routed"][0] for r in rows])
    delta = iou - base
    out = {"variant": name, "n": int(pos.sum()), "iou": float(iou[pos].mean()), "f1": float(f1[pos].mean()),
           "delta_iou": float(delta[pos].mean()), "delta_ci95": list(paired_ci(delta[pos])), "by_area": {}}
    for lo, hi in BUCKETS + ((0.0, 0.05),):
        sel = pos & (area >= lo) & (area < hi)
        if sel.any():
            out["by_area"][f"{lo:g}-{min(hi, 1.0):g}"] = {
                "n": int(sel.sum()), "iou": float(iou[sel].mean()), "delta_iou": float(delta[sel].mean()),
                "delta_ci95": list(paired_ci(delta[sel]))}
    out["per_dataset_iou"] = {str(d): float(iou[pos & (datasets == d)].mean())
                              for d in np.unique(datasets) if (pos & (datasets == d)).any()}
    # kept so that two runs (e.g. two crop decoders) can be compared image by image
    out["per_image_iou"] = [round(float(v), 6) for v in iou[pos]]
    return out


def line(r: Dict) -> str:
    small = r["by_area"].get("0-0.05")
    text = (f"{r['variant']:36s} iou {r['iou']:.4f} f1 {r['f1']:.4f} d {r['delta_iou']:+.4f} "
            f"[{r['delta_ci95'][0]:+.4f}, {r['delta_ci95'][1]:+.4f}]")
    if small:
        text += (f" | <5% (n={small['n']}) d {small['delta_iou']:+.4f} "
                 f"[{small['delta_ci95'][0]:+.4f}, {small['delta_ci95'][1]:+.4f}]")
    return text


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probes", required=True)
    ap.add_argument("--zoom", required=True)
    ap.add_argument("--set", default="dev", choices=["dev", "eval"])
    ap.add_argument("--primary-name", default="v5")
    ap.add_argument("--expert-name", default="up768tta")
    ap.add_argument("--report", nargs="*", default=None,
                    help="score only these variants (besides the references); use it on eval")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    schemes = [f[len("crop_"):-len(f"_{args.set}.npz")] for f in os.listdir(args.zoom)
               if f.startswith("crop_") and f.endswith(f"_{args.set}.npz")]
    names = args.report if args.report is not None else candidate_names(schemes)
    if args.report is None and args.set == "eval":
        raise SystemExit("on eval, name the variants chosen on dev with --report")
    g = np.load(f"{args.probes}/gt_{args.set}.npz")
    n = int(g["shape"][0])
    init = (args.probes, args.zoom, args.set, args.primary_name, args.expert_name, names)
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=init) as pool:
        rows = list(pool.map(_score_image, range(n), chunksize=4))
    gt, datasets, _ = load_split(args.probes, args.set, [])
    results = [summarise(rows, gt, datasets, name) for name in rows[0] if not name.startswith("_")]
    results.sort(key=lambda r: -r["iou"])
    print(f"== {args.set}: {n} images, coarse mask empty on {sum(r['_coarse_empty'][0] for r in rows):.0f} ==")
    for r in results:
        print(line(r))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
