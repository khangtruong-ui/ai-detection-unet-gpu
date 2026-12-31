#!/usr/bin/env python
"""Decision cuts for unseen generators, from ``calib_dump.py`` outputs (CPU only).

    python scripts/face/calib_analyze.py dump_s42.npz dump_s44.npz --out calib.json

Three kinds of rule, by what they are allowed to see:

* **no target data**: one constant, or one rule per picture, whose single parameter is chosen on ``valid`` pictures
  of the training generator, pseudo-fakes and authentic faces only;
* **k unlabeled target pictures**: one cut per target set, computed from ``k`` pictures drawn from it;
* **ceilings** (use target labels): one cut per target set, one cut per picture.

Every rule is scored by mean IoU on the unseen-generator and same-generator cells and by the share of authentic
pictures with more than 1 % of their area marked."""
from __future__ import annotations

import argparse
import json

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

GENERATORS = ("ldm", "lama", "pluralistic", "repaint-p2-9k")
EDGES = (np.arange(241) - 160) / 10.0
CUTS = np.arange(41) / 4.0 - 8.0
GRID = np.round((CUTS + 16) * 10).astype(int)  # CUTS as indices into EDGES (rounded to the nearest edge)
MID = np.concatenate([[EDGES[0] - 0.05], (EDGES[1:] + EDGES[:-1]) / 2, [EDGES[-1] + 0.05]])  # bin centres
PIXELS = 256 * 256
ZERO_CUT = 160
KS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 900)


def index_of(logit) -> np.ndarray:
    return np.clip(np.round((np.asarray(logit) + 16) * 10), 0, 240).astype(int)


class Set:
    """One model on one image set."""

    def __init__(self, data: dict, key: str) -> None:
        self.pos = data[f"{key}|pos"].astype(np.float64)
        self.neg = data[f"{key}|neg"].astype(np.float64)
        self.extra = {k: data[f"{key}|{k}"].astype(np.float32) for k in ("flip", "zero", "edge") if f"{key}|{k}" in data}
        tp = self.pos[:, ::-1].cumsum(1)[:, ::-1][:, 1:]  # pixels above each edge
        fp = self.neg[:, ::-1].cumsum(1)[:, ::-1][:, 1:]
        union = self.pos.sum(1, keepdims=True) + fp
        self.iou = np.where(union > 0, tp / np.maximum(union, 1), 1.0).astype(np.float32)
        self.area = ((tp + fp) / PIXELS).astype(np.float32)
        self.total = self.pos + self.neg
        self.cdf = self.total.cumsum(1) / PIXELS
        self.n = len(self.pos)

    def quantile(self, q: float) -> np.ndarray:
        """Per-picture logit quantile (bin centre)."""
        return MID[np.argmax(self.cdf >= q - 1e-12, axis=1)]

    def at(self, j) -> np.ndarray:
        j = np.broadcast_to(j, (self.n,))
        return self.iou[np.arange(self.n), j]

    def alarm(self, j) -> np.ndarray:
        j = np.broadcast_to(j, (self.n,))
        return self.area[np.arange(self.n), j] > 0.01


# --------------------------------------------------------------------------- per-picture rules

def otsu(hist: np.ndarray) -> np.ndarray:
    weight = hist.cumsum(1)
    mass = (hist * MID).cumsum(1)
    rest = weight[:, -1:] - weight
    between = weight * rest * (mass / np.maximum(weight, 1) - (mass[:, -1:] - mass) / np.maximum(rest, 1)) ** 2
    return np.minimum(between.argmax(1), 240)  # bin b ends at EDGES[b]


def among(s: Set, values: np.ndarray, low: float) -> np.ndarray:
    """The cut in [low, 0] that maximises ``values`` [n, len(CUTS)] among cuts marking at least 0.5 %; else 0."""
    allowed = (CUTS >= low) & (CUTS <= 0)
    ok = allowed[None] & (s.area[:, GRID] >= 0.005)
    scored = np.where(ok, values + 1e-6 * CUTS[None], -np.inf)  # ties: the higher cut
    return np.where(ok.any(1), GRID[scored.argmax(1)], ZERO_CUT)


def stability(s: Set) -> np.ndarray:
    """SAM's stability score per cut: area half a logit above / area half a logit below."""
    return s.area[:, np.minimum(GRID + 5, 240)] / np.maximum(s.area[:, np.maximum(GRID - 5, 0)], 1e-9)


def expected_iou(s: Set, shift: float, temp: float) -> np.ndarray:
    p = 1 / (1 + np.exp(-(MID + shift) / temp))
    hit = (s.total * p)[:, ::-1].cumsum(1)[:, ::-1][:, 1:]
    miss = (s.total * (1 - p))[:, ::-1].cumsum(1)[:, ::-1][:, 1:]
    return (hit / np.maximum((s.total * p).sum(1, keepdims=True) + miss, 1e-9)).argmax(1)


def rules(tag: str) -> dict:
    """name -> list of (parameter, function(Set) -> per-picture cut index)."""
    out = {
        "otsu (per picture)": [(None, lambda s: otsu(s.total))],
        "mid (per picture)": [(None, lambda s: index_of(0.5 * (s.quantile(0.5) + s.quantile(0.99))))],
        "below peak": [(k, lambda s, k=k: index_of(np.minimum(s.quantile(0.995) - k, 0)))
                       for k in (0.25, 0.5, 1, 1.5, 2, 3, 4, 5, 6, 8)],
        "share of peak": [(k, lambda s, k=k: index_of(np.log(k / (1 + np.exp(-s.quantile(0.995)) - k))))
                          for k in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6)],
        "above noise floor": [(k, lambda s, k=k: index_of(np.clip(
            s.quantile(0.5) + k * (s.quantile(0.75) - s.quantile(0.25)), -12, 0)))
            for k in (1, 2, 3, 4, 6, 8, 10, 14)],
        "expected IoU": [((b, t), lambda s, b=b, t=t: expected_iou(s, b, t))
                         for b in (0, 1, 2, 3, 4, 5) for t in (1.0, 2.0, 3.0)],
        "stability": [(k, lambda s, k=k: among(s, stability(s), k)) for k in (-8, -6, -5, -4, -3, -2)],
        "agrees with specialist": [(k, lambda s, k=k: among(s, s.extra["zero"], k)) for k in (-8, -6, -5, -4, -3, -2)],
    }
    if not tag.endswith("_sbi"):
        out["agrees with mirror"] = [(k, lambda s, k=k: among(s, s.extra["flip"], k)) for k in (-8, -6, -5, -4, -3, -2)]
        out["mask on image edges"] = [(k, lambda s, k=k: among(s, s.extra["edge"], k)) for k in (-8, -6, -5, -4, -3, -2)]
    return out


def quality_features(s: Set) -> tuple:
    """Rows (picture, cut) for the learned mask-quality predictor."""
    base = np.stack([s.quantile(q) for q in (0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 0.995, 0.999)], 1)
    grid = slice(0, 41, 2)
    at = GRID[grid]
    cols = [s.area[:, at]] + [s.extra[k][:, grid] for k in ("flip", "zero", "edge") if k in s.extra]
    per_cut = np.stack(cols + [np.broadcast_to(CUTS[grid], (s.n, len(at)))], 2)
    repeated = np.broadcast_to(base[:, None], (s.n, len(at), base.shape[1]))
    return np.concatenate([repeated, per_cut], 2).reshape(s.n * len(at), -1), s.iou[:, at], at


# --------------------------------------------------------------------------- evaluation

def evaluate_model(data: dict, tag: str, rng: np.random.Generator, area: float) -> dict:
    """rule name -> {split -> {"cells": {gen: per-picture IoU}, "alarm": float}} and the chosen parameters."""
    source = tag.rsplit("_", 1)[0]
    sets = {name: Set(data, f"{tag}|{name}")
            for name in [f"{sp}/{g}" for sp in ("valid", "test") for g in (*GENERATORS, "real")] + ["valid/pseudo"]}
    src, pseudo, real = sets[f"valid/{source}"], sets["valid/pseudo"], sets["valid/real"]
    result: dict = {}
    chosen: dict = {}

    def add(name, rule):
        """``rule(Set) -> per-picture cut index``, the same rule for forged and authentic pictures."""
        result[name] = {sp: {"cells": {g: sets[f"{sp}/{g}"].at(rule(sets[f"{sp}/{g}"])) for g in GENERATORS},
                             "alarm": float(sets[f"{sp}/real"].alarm(rule(sets[f"{sp}/real"])).mean())}
                        for sp in ("valid", "test")}

    def source_side(rule) -> float:
        return float(src.at(rule(src)).mean() + pseudo.at(rule(pseudo)).mean()) / 2

    add("fixed 0.5", lambda s: ZERO_CUT)
    for p in (0.2, 0.1, 0.05, 0.02):
        j = int(index_of(np.log(p / (1 - p))))
        add(f"fixed {p:g}", lambda s, j=j: j)
    for name, objective in (("tuned on source valid", src.iou), ("tuned on pseudo-fakes", pseudo.iou),
                            ("tuned on source + pseudo", (src.iou.mean(0) + pseudo.iou.mean(0))[None])):
        j = int(objective.mean(0).argmax())
        chosen[name] = float(EDGES[j])
        add(name, lambda s, j=j: j)
    pixel_fpr = real.neg[:, ::-1].cumsum(1)[:, ::-1][:, 1:].sum(0) / real.neg.sum()
    for a in (0.001, 0.003, 0.01, 0.03):
        j = int(np.argmax(pixel_fpr <= a))
        chosen[f"authentic pixel FPR {a:g}"] = float(EDGES[j])
        add(f"authentic pixel FPR {a:g}", lambda s, j=j: j)
    image_fpr = (real.area > 0.01).mean(0)
    for a in (0.05, 0.1, 0.2):
        j = int(np.argmax(image_fpr <= a))
        chosen[f"authentic picture FPR {a:g}"] = float(EDGES[j])
        add(f"authentic picture FPR {a:g}", lambda s, j=j: j)

    for name, family in rules(tag).items():
        parameter, rule = max(family, key=lambda pr: source_side(pr[1])) if len(family) > 1 else family[0]
        chosen[name] = parameter
        add(name, rule)

    # mark nothing unless the picture's peak passes a gate set on authentic faces, then cut by expected IoU
    peak = real.quantile(0.995)
    for a in (0.05, 0.2, 0.5):
        gate = float(np.quantile(peak, 1 - a))
        chosen[f"gated expected IoU, authentic FPR {a:g}"] = gate
        add(f"gated expected IoU, authentic FPR {a:g}",
            lambda s, gate=gate: np.where(s.quantile(0.995) > gate, expected_iou(s, 0, 1.0), 240))

    # learned: predict the IoU of each cut from label-free features, trained on source valid + pseudo-fakes
    parts = [quality_features(src), quality_features(pseudo)]
    model = HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, max_iter=300, random_state=0)
    model.fit(np.concatenate([p[0] for p in parts]), np.concatenate([p[1].ravel() for p in parts]))
    cache: dict = {}

    def learned(s):
        if id(s) not in cache:
            x, _, at = quality_features(s)
            cache[id(s)] = at[model.predict(x).reshape(s.n, len(at)).argmax(1)]
        return cache[id(s)]

    add("learned quality predictor", learned)

    # --- k unlabeled target pictures
    base_cut = int((src.iou.mean(0) + pseudo.iou.mean(0)).argmax())

    def area_cut(hist: np.ndarray, n: int, share: float = area) -> np.ndarray:
        """``hist`` [draws, bins] pooled over n pictures: the edge whose marked share is closest to ``share``."""
        above = hist[:, ::-1].cumsum(1)[:, ::-1][:, 1:] / (n * PIXELS)
        return np.abs(above - share).argmin(1)

    # how much the whole-set cut depends on the assumed forged area
    for factor in (0.5, 0.75, 1.5, 2.0):
        for split in ("valid", "test"):
            cells = {g: sets[f"{split}/{g}"] for g in GENERATORS}
            real_alarm = (sets[f"{split}/real"].area > 0.01).mean(0)
            j = {g: int(area_cut(c.total.sum(0)[None], c.n, factor * area)[0]) for g, c in cells.items()}
            result.setdefault(f"k=900 area, assumed area x{factor:g}", {})[split] = {
                "cells": {g: cells[g].iou[:, j[g]] for g in GENERATORS},
                "alarm": float(np.mean([real_alarm[j[g]] for g in GENERATORS]))}

    kshot = {"area": area_cut, "pooled otsu": lambda hist, n: otsu(hist)}
    for split in ("valid", "test"):
        cells = {g: sets[f"{split}/{g}"] for g in GENERATORS}
        reals = sets[f"{split}/real"]
        real_alarm = (reals.area > 0.01).mean(0)
        pools = {"": {g: cells[g].total for g in GENERATORS},
                 " (half authentic)": {g: None for g in GENERATORS},
                 " (all generators mixed)": {g: np.concatenate([c.total for c in cells.values()]) for g in GENERATORS}}
        for suffix, pool in pools.items():
            for kind, fn in kshot.items():
                if suffix and kind != "area":
                    continue
                for k in KS:
                    for shrink in (0, 8) if (kind == "area" and not suffix) else (0,):
                        name = f"k={k} {kind}{suffix}" + (" shrunk" if shrink else "")
                        cell_out, alarms = {}, []
                        for g in GENERATORS:
                            n = min(k, cells[g].n)
                            draws = 1 if n == cells[g].n and not suffix else 100
                            hist = np.empty((draws, 242))
                            for d in range(draws):
                                if pool[g] is None:  # half from the target set, half authentic (k=1: either)
                                    fakes = n // 2 + (rng.random() < n / 2 - n // 2)
                                    hist[d] = (cells[g].total[rng.choice(cells[g].n, fakes, replace=False)].sum(0)
                                               + reals.total[rng.choice(reals.n, n - fakes, replace=False)].sum(0))
                                else:
                                    hist[d] = pool[g][rng.choice(len(pool[g]), n, replace=False)].sum(0)
                            j = fn(hist, n)
                            if shrink:
                                j = np.round((n * j + shrink * base_cut) / (n + shrink)).astype(int)
                            cell_out[g] = cells[g].iou[:, j].mean(1)
                            alarms.append(real_alarm[j].mean())
                        result.setdefault(name, {})[split] = {"cells": cell_out, "alarm": float(np.mean(alarms))}

    # --- ceilings (target labels)
    for split in ("valid", "test"):
        cells = {g: sets[f"{split}/{g}"] for g in GENERATORS}
        real_alarm = (sets[f"{split}/real"].area > 0.01).mean(0)
        best = {g: int(c.iou.mean(0).argmax()) for g, c in cells.items()}
        result.setdefault("ceiling: one cut per target set", {})[split] = {
            "cells": {g: cells[g].iou[:, best[g]] for g in GENERATORS},
            "alarm": float(np.mean([real_alarm[best[g]] for g in GENERATORS]))}
        result.setdefault("ceiling: one cut per picture", {})[split] = {
            "cells": {g: cells[g].iou.max(1) for g in GENERATORS}, "alarm": float("nan")}
    # can the picture's peak separate each generator's pictures from authentic ones?
    ranking = {}
    for g in GENERATORS:
        x, r = sets[f"test/{g}"].quantile(0.995), np.sort(sets["test/real"].quantile(0.995))
        ranking[g] = float((np.searchsorted(r, x, "left") + np.searchsorted(r, x, "right")).mean() / (2 * len(r)))
    constant = {(split, g): sets[f"{split}/{g}"].iou.mean(0) for split in ("valid", "test") for g in GENERATORS}
    return {"rules": result, "chosen": chosen, "curves": constant, "ranking": ranking}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dumps", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--area", type=float, default=0.1827,
                    help="mean forged area of the training pictures (600 drawn as in score_runs.py; same for all "
                         "generators); the dumps hold no training pictures")
    args = ap.parse_args()

    runs: dict = {}  # (seed index, tag) -> evaluation
    for seed, path in enumerate(args.dumps):
        with np.load(path) as f:
            data = {k: f[k] for k in f.files}
        for tag in sorted({k.split("|")[0] for k in data} - {"zero"}):
            runs[seed, tag] = evaluate_model(data, tag, np.random.default_rng(seed), args.area)
            print(f"evaluated dump {seed} {tag}: {json.dumps(runs[seed, tag]['chosen'])}", flush=True)

    seeds = range(len(args.dumps))
    out: dict = {}
    for method in ("base", "sbi"):
        tags = [f"{s}_{method}" for s in GENERATORS]
        # leave-target-out constant: chosen with labels, but never from the source model or the target generator
        for seed in seeds:
            for split in ("valid", "test"):
                cells, alarms = {s: {} for s in GENERATORS}, []
                for s in GENERATORS:
                    for g in GENERATORS:
                        others = [runs[seed, f"{a}_{method}"]["curves"]["valid", b] for a in GENERATORS
                                  for b in GENERATORS if a != s and b != a and b != g]
                        j = int(np.mean(others, 0).argmax())
                        cells[s][g] = j
                for s, tag in zip(GENERATORS, tags):
                    runs[seed, tag].setdefault("loto", {})[split] = cells[s]

    for method, label in (("base", "plain dino_lora"), ("sbi", "PR 55 (pseudo-fakes + 0.75 blend)")):
        names = list(runs[0, f"ldm_{method}"]["rules"])
        print(f"\n## {label}\nunseen IoU / same IoU / authentic pictures flagged, percent; mean over {len(args.dumps)} seeds"
              f"\n{'rule':48s}{'valid':>22s}{'test':>22s}")
        for name in names:
            row = {}
            for split in ("valid", "test"):
                per_seed = []
                for seed in seeds:
                    entries = {s: runs[seed, f"{s}_{method}"]["rules"][name][split] for s in GENERATORS}
                    unseen = [entries[s]["cells"][g].mean() for s in GENERATORS for g in GENERATORS if g != s]
                    same = [entries[s]["cells"][s].mean() for s in GENERATORS]
                    per_seed.append((np.mean(unseen), np.mean(same), np.mean([entries[s]["alarm"] for s in GENERATORS])))
                row[split] = [float(x) for x in np.mean(per_seed, 0)]
                row[f"{split}_seeds"] = [float(p[0]) for p in per_seed]
            out[f"{method}|{name}"] = row
            print(f"{name:48s}" + "".join(f"{100 * row[sp][0]:8.1f}/{100 * row[sp][1]:5.1f}/{100 * row[sp][2]:5.1f}"
                                          for sp in ("valid", "test")), flush=True)

    # paired bootstrap over test pictures: unseen IoU of each rule minus the pseudo-fake-tuned constant and fixed 0.5
    rng = np.random.default_rng(0)
    print("\n## paired differences in unseen test IoU, points [95 % bootstrap over pictures]")
    for method in ("base", "sbi"):
        def per_picture(name):
            return {g: np.mean([runs[seed, f"{s}_{method}"]["rules"][name]["test"]["cells"][g]
                                for seed in seeds for s in GENERATORS if s != g], 0) for g in GENERATORS}

        refs = {r: per_picture(r) for r in ("fixed 0.5", "tuned on source + pseudo", "k=900 area")}
        draws = {g: rng.integers(0, len(v), (2000, len(v))) for g, v in refs["fixed 0.5"].items()}
        for name in runs[0, f"ldm_{method}"]["rules"]:
            value = per_picture(name)
            line = f"{method:5s}{name:48s}"
            for ref, base in refs.items():
                diff = np.mean([(value[g] - base[g])[draws[g]].mean(1) for g in GENERATORS], 0)
                lo, hi = np.percentile(diff, [2.5, 97.5])
                out[f"{method}|{name}"][f"minus {ref}"] = [float(100 * diff.mean()), float(100 * lo), float(100 * hi)]
                line += f"  vs {ref}: {100 * diff.mean():+5.1f} [{100 * lo:+5.1f},{100 * hi:+5.1f}]"
            print(line)

        for kind, keep in (("same", True), ("unseen", False)):
            value = np.mean([runs[seed, f"{s}_{method}"]["ranking"][g] for seed in seeds for s in GENERATORS
                             for g in GENERATORS if (g == s) == keep])
            out[f"{method}|picture AUROC against authentic, {kind}"] = float(value)
            print(f"{method} picture-level AUROC (peak), {kind}-generator fakes against authentic faces: {value:.3f}")

        # leave-target-out constant
        per_seed = {sp: [] for sp in ("valid", "test")}
        for seed in seeds:
            for split in ("valid", "test"):
                unseen = [runs[seed, f"{s}_{method}"]["curves"][split, g][runs[seed, f"{s}_{method}"]["loto"][split][g]]
                          for s in GENERATORS for g in GENERATORS if g != s]
                per_seed[split].append(np.mean(unseen))
        out[f"{method}|constant from other generators (uses their labels)"] = {
            sp: [float(np.mean(v))] for sp, v in per_seed.items()}
        cuts = sorted({float(EDGES[j]) for seed in seeds for s in GENERATORS
                       for j in runs[seed, f"{s}_{method}"]["loto"]["test"].values()})
        print(f"{method} constant from other generators: unseen valid {100 * np.mean(per_seed['valid']):.1f} "
              f"test {100 * np.mean(per_seed['test']):.1f}; logit cuts used {cuts}")

        # unseen IoU against one global constant: how flat is the optimum
        curve = np.mean([runs[seed, f"{s}_{method}"]["curves"]["test", g] for seed in seeds
                         for s in GENERATORS for g in GENERATORS if g != s], 0)
        out[f"{method}|constant curve (test, unseen)"] = [float(v) for v in curve]
        print(f"{method} unseen test IoU by constant logit cut: "
              + " ".join(f"{EDGES[j]:g}:{100 * curve[j]:.1f}" for j in range(80, 201, 10)))

    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print("ANALYSIS_DONE", flush=True)


if __name__ == "__main__":
    main()
