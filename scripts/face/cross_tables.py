#!/usr/bin/env python
"""Big comparison tables from the ``cross_dump.py`` outputs (CPU only).

    python scripts/face/cross_tables.py DUMP_DIR [DUMP_DIR ...] --area source_area.json --out OUT

Writes ``results.json`` (every method, set and metric), ``tables.md`` and ``dump_s<seed>.npz`` (the Dolos part, for
``calib_analyze.py``). All numbers are percent at mask size 256."""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re

import numpy as np

GENERATORS = ("ldm", "lama", "pluralistic", "repaint-p2-9k")
SHORT = {"ldm": "LDM", "lama": "LaMa", "pluralistic": "Pluralistic", "repaint-p2-9k": "P2"}
ZERO = 160  # histogram bins above this index are logit > 0, i.e. probability > 0.5
PIXELS = 256 * 256

# (key, label, kind): kind "gen" = one model per training generator, "one" = a single model
METHODS = [
    ("ours_zero", "untrained specialist (our warm start)", "one"),
    ("ours_base", "**ours**: plain `dino_lora` (PR 55 baseline)", "gen"),
    ("ours_blend", "**ours**: + anchor blend 0.75 (PR 55)", "gen"),
    ("ours_pseudo", "**ours**: + pseudo-fakes (PR 55)", "gen"),
    ("ours_sbi", "**ours**: + pseudo-fakes + blend (PR 55)", "gen"),
    ("ours_erase", "**ours**: dominant-cue erasure (PR 56)", "gen"),
    ("ours_ens", "**ours**: ensemble plain + PR 55 (PR 56)", "gen"),
    ("declip_vit", "DeCLIP ViT-L/14 (released weights)", "gen"),
    ("declip_fusion", "DeCLIP ViT-L/14 + RN50 (released weights)", "gen"),
    ("patches_full_rp2", "Dolos Patches, full supervision on P2 (released weights)", "rp2"),
    ("patches_weak_rp2", "Dolos Patches, weak supervision, setup B (released weights)", "rp2"),
    ("pscc", "PSCC-Net (released general weights)", "one"),
    ("trufor", "TruFor (released general weights)", "one"),
]
SETS = [("openforensics", "OpenForensics"), ("mmtt", "MMTT"), ("ddl", "DDL-I"), ("mvss", "MVSS-v1 sample"),
        ("autosplice", "AutoSplice"), ("cocoglide", "CocoGlide")]
AUTHENTIC = [("test/real", "CelebA-HQ real"), ("ddl", "DDL-I real"),
             ("cocoglide", "CocoGlide real"), ("realmix", "Combined-Real")]
PUBLISHED_MEANS = [  # DeCLIP (arXiv 2409.08849) Table 2: retrained on each Dolos generator
    ("Xception patch classifier, linear", 69.3, 20.4), ("Xception patch classifier, conv-20", 70.4, 12.6),
    ("CLIP ViT-L/14, linear", 36.2, 18.5), ("PSCC-Net (retrained on Dolos)", 81.0, 21.6),
    ("CAT-Net (retrained on Dolos)", 18.5, 17.9), ("DeCLIP ViT-L/14", 67.9, 32.6), ("DeCLIP RN50", 71.0, 32.0),
    ("DeCLIP ViT-L/14 + RN50", 73.8, 34.7)]
PUBLISHED_VIT = {  # DeCLIP ViT-L/14, train -> test (LDM, LaMa, Pluralistic, P2), its Figure 5 / Table 5
    "ldm": (49.1, 42.6, 55.5, 43.7), "lama": (13.6, 75.6, 50.3, 20.1),
    "pluralistic": (9.5, 20.3, 80.4, 16.4), "repaint-p2-9k": (29.7, 30.7, 59.1, 66.4)}
PUBLISHED_RP2 = {"pscc": 14.3, "trufor": 23.1}  # Dolos paper Table 4: Repaint-P2 / CelebA-HQ


def tag_of(group: str, tag: str):
    """A stored tag -> (method key, training generator or None)."""
    if group == "ours":
        if tag == "zero":
            return "ours_zero", None
        src, kind = tag.rsplit("_", 1)
        return f"ours_{kind}", src
    if group == "declip":
        _, family, src = tag.split("_", 2)
        return f"declip_{family}", src
    if group == "patches":
        return tag, "repaint-p2-9k"
    return tag, None


def metrics(pos: np.ndarray, neg: np.ndarray, fake: np.ndarray, area: float) -> dict:
    """Per-picture arrays from histograms [n, bins]."""
    pos, neg = pos.astype(np.float64), neg.astype(np.float64)
    above_p, above_n = pos[:, ::-1].cumsum(1)[:, ::-1], neg[:, ::-1].cumsum(1)[:, ::-1]
    p, n = above_p[:, 0], above_n[:, 0]

    def counts(j):  # mark logit > edge j
        return above_p[:, j + 1], above_n[:, j + 1]

    def iou(tp, fp):
        union = p + fp
        return np.where(union > 0, tp / np.maximum(union, 1), 1.0)

    tp, fp = counts(ZERO)
    share = (above_p + above_n)[:, 1:].mean(0) / PIXELS  # mean marked share of the set at each edge
    cut = int(np.abs(share - area).argmin())
    # AUROC: forged pixels ranked above authentic ones, ties within a bin count half
    below = np.concatenate([np.zeros((len(neg), 1)), neg.cumsum(1)[:, :-1]], 1)
    auc = np.where((p > 0) & (n > 0), (pos * (below + neg / 2)).sum(1) / np.maximum(p * n, 1), np.nan)
    best = np.zeros(len(p))
    for j in range(0, 240, 2):
        best = np.maximum(best, iou(*counts(j)))
    out = {"iou": iou(tp, fp), "f1": np.where(p + tp + fp > 0, 2 * tp / np.maximum(p + tp + fp, 1), 1.0),
           "auc": auc, "iou_area": iou(*counts(cut)), "iou_best": best,
           "alarm": ((tp + fp) / PIXELS > 0.01).astype(float)}
    return {k: v for k, v in out.items()}, (tp[fake].sum(), fp[fake].sum(), p[fake].sum())


def summary(per: dict, pooled, fake: np.ndarray, domain: np.ndarray) -> dict:
    out = {"n": int(len(fake)), "n_fake": int(fake.sum())}
    if fake.any():
        for k in ("iou", "f1", "auc", "iou_area", "iou_best"):
            out[k] = float(np.nanmean(per[k][fake]))
        tp, fp, p = pooled
        out["pooled_iou"] = float(tp / max(p + fp, 1))
        groups = sorted(set(domain[fake]) - {""})
        if len(groups) > 1:
            out["domains"] = {g: float(per["iou"][fake & (domain == g)].mean()) for g in groups}
    if (~fake).sum() >= 50:  # OpenForensics' sample holds only 3 authentic pictures: no rate from those
        out["alarm"] = float(per["alarm"][~fake].mean())
    return out


def load(dirs: list, areas: dict) -> tuple:
    """{(method, source, seed, set): summary}, and the merged Dolos dumps of our runs for calib_analyze."""
    results, calib = {}, collections.defaultdict(dict)
    default_area = float(np.mean(list(areas.values())))
    files = sorted(f for d in dirs for f in glob.glob(os.path.join(d, "**", "*__*.npz"), recursive=True))
    for path in files:
        match = re.fullmatch(r"(ours|declip|patches|pscc|trufor)(?:_s(\d+))?__(.+)\.npz", os.path.basename(path))
        if not match:
            continue
        group, seed, name = match.group(1), int(match.group(2) or 0), match.group(3)
        name = name.replace("-", "/", 1) if name.startswith(("test-", "valid-")) else name
        with np.load(path) as f:
            data = {k: f[k] for k in f.files}
        fake, domain = data.pop("fake").astype(bool), data.pop("domain")
        for tag in sorted({k.split("|")[0] for k in data}):
            method, src = tag_of(group, tag)
            per, pooled = metrics(data[f"{tag}|pos"], data[f"{tag}|neg"], fake, areas.get(src, default_area))
            results[method, src, seed, name] = summary(per, pooled, fake, domain)
        if group == "ours" and name.startswith(("test/", "valid/")):
            for key, value in data.items():
                if key.split("|")[0].endswith(("_base", "_sbi")):
                    tag, kind = key.split("|")
                    calib[seed][f"{tag}|{name}|{kind}"] = value
        print("read", os.path.basename(path), flush=True)
    return results, calib


class Table:
    def __init__(self, results: dict) -> None:
        self.r = results
        self.seeds = sorted({k[2] for k in results})

    def value(self, method: str, name: str, metric: str, sources=None):
        """(mean, sd over seeds) of ``metric`` on set ``name``, averaged over the training generators."""
        per_seed = []
        for seed in self.seeds:
            values = [s[metric] for (m, src, sd, n), s in self.r.items()
                      if m == method and sd == seed and n == name and metric in s
                      and (sources is None or src in sources)]
            if values:
                per_seed.append(np.mean(values))
        if not per_seed:
            return None
        return float(np.mean(per_seed)), float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else None

    def dolos(self, method: str, metric: str, same: bool):
        """Mean over the same-generator or unseen-generator Dolos cells."""
        per_seed = []
        for seed in self.seeds:
            values = [s[metric] for (m, src, sd, n), s in self.r.items()
                      if m == method and sd == seed and n.startswith("test/") and n != "test/real" and metric in s
                      and (src is None and not same or src is not None and (n[5:] == src) == same)]
            if values:
                per_seed.append(np.mean(values))
        if not per_seed:
            return None
        return float(np.mean(per_seed)), float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else None


def fmt(v, sd: bool = False) -> str:
    if v is None:
        return "–"
    return f"{100 * v[0]:.1f}" + (f" ±{100 * v[1]:.1f}" if sd and v[1] is not None else "")


def markdown(header: list, rows: list, best_of=()) -> str:
    """Bold the highest number of each column in ``best_of`` (column indices)."""
    for c in best_of:
        values = [(float(r[c].split()[0]), i) for i, r in enumerate(rows) if r[c] not in ("–", "")]
        if values:
            top = max(v for v, _ in values)
            for v, i in values:
                if v == top:
                    rows[i][c] = f"**{rows[i][c]}**"
    out = ["| " + " | ".join(header) + " |", "|---|" + "---:|" * (len(header) - 1)]
    return "\n".join(out + ["| " + " | ".join(r) + " |" for r in rows])


def render(results: dict) -> str:
    t = Table(results)
    present = [m for m in METHODS if any(k[0] == m[0] for k in results)]
    labels = {key: label + (" †" if kind == "rp2" else "") for key, label, kind in present}
    out = []

    def block(title, note, header, rows, best=True):
        if rows:
            out.extend([f"### {title}", note, markdown(header, rows, range(1, len(header)) if best else ()), ""])

    rows = [[labels[k], fmt(t.dolos(k, "iou", False), True), fmt(t.dolos(k, "iou", True), True),
             fmt(t.dolos(k, "f1", False)), fmt(t.dolos(k, "iou_area", False)), fmt(t.dolos(k, "iou_area", True)),
             fmt(t.dolos(k, "auc", False)), fmt(t.dolos(k, "iou_best", False))] for k, _, _ in present]
    block("1. Dolos cross-generator, means", "Mean over the 12 unseen-generator and the 4 same-generator cells, test "
          "split, measured here on the same pictures. A single general model has no training generator: its 4 cells "
          "are all unseen. † one training generator only (P2): 3 unseen and 1 same cell. Cut 0.5 unless stated.",
          ["Method", "unseen IoU", "same IoU", "unseen F1", "unseen IoU, label-free cut", "same IoU, label-free cut",
           "unseen pixel AUROC", "unseen IoU, best cut per picture (ceiling)"], rows)

    measured = {"DeCLIP ViT-L/14": "declip_vit", "DeCLIP ViT-L/14 + RN50": "declip_fusion"}
    rows = [[name, f"{same:.1f}", f"{unseen:.1f}", fmt(t.dolos(measured[name], "iou", True)) if name in measured else "–",
             fmt(t.dolos(measured[name], "iou", False)) if name in measured else "–"]
            for name, same, unseen in PUBLISHED_MEANS]
    block("2. Published Dolos numbers, and our re-measurement where weights are public",
          "Published columns are the authors' own numbers; none of them was computed on our run.",
          ["Method", "published same IoU", "published unseen IoU", "measured same IoU", "measured unseen IoU"],
          rows, best=False)

    columns = [k for k, _, kind in present]
    short = {"ours_zero": "untrained", "ours_base": "ours plain", "ours_blend": "+blend", "ours_pseudo": "+pseudo",
             "ours_sbi": "ours PR55", "ours_erase": "erasure", "ours_ens": "ensemble", "declip_vit": "DeCLIP ViT",
             "declip_fusion": "DeCLIP ViT+RN", "patches_full_rp2": "Patches full†",
             "patches_weak_rp2": "Patches weak†", "pscc": "PSCC-Net", "trufor": "TruFor"}
    kinds = {k: kind for k, _, kind in present}
    for metric, title in (("iou", "IoU at cut 0.5"), ("f1", "F1 at cut 0.5"), ("auc", "pixel AUROC"),
                          ("iou_area", "IoU under the label-free cut")):
        rows = []
        for src in GENERATORS:
            for gen in GENERATORS:
                row = [f"{SHORT[src]} → {SHORT[gen]}"]
                for k in columns:
                    if kinds[k] == "one":
                        v = t.value(k, f"test/{gen}", metric)
                    else:
                        v = t.value(k, f"test/{gen}", metric, sources=(src,))
                    row.append(fmt(v))
                rows.append(row)
        block(f"3. Dolos cell by cell: {title}", "train → test. General models ignore the training generator "
              "(their rows repeat). † trained on P2 only.", ["train → test"] + [short[k] for k in columns], rows,
              best=False)
        for row in rows:  # bold per row
            values = [float(v) for v in row[1:] if v != "–"]
            row[1:] = [f"**{v}**" if v != "–" and float(v) == max(values) else v for v in row[1:]]
        out[-2] = markdown(["train → test"] + [short[k] for k in columns], rows)

    rows = [[f"{SHORT[src]} → {SHORT[gen]}", f"{PUBLISHED_VIT[src][j]:.1f}",
             fmt(t.value("declip_vit", f"test/{gen}", "iou", sources=(src,)))]
            for src in GENERATORS for j, gen in enumerate(GENERATORS)]
    block("4. Check of the re-run: DeCLIP ViT-L, published against measured",
          "The same released model; a large gap would mean our evaluation differs from theirs.",
          ["train → test", "published IoU", "measured IoU"], rows, best=False)
    rows = [[labels[k], f"{v:.1f}", fmt(t.value(k, "test/repaint-p2-9k", "iou"))] for k, v in PUBLISHED_RP2.items()
            if k in labels]
    block("5. Check of the re-run: general localizers on Repaint-P2", "Published: Dolos paper Table 4.",
          ["Method", "published IoU", "measured IoU"], rows, best=False)

    present_sets = [(n, label) for n, label in SETS if any(k[3] == n for k in results)]
    for metric, title in (("iou", "IoU at cut 0.5"), ("f1", "F1 at cut 0.5"), ("pooled_iou", "pooled IoU at cut 0.5"),
                          ("auc", "pixel AUROC"), ("iou_area", "IoU under the label-free cut"),
                          ("iou_best", "IoU at the best cut per picture (ceiling)")):
        rows = []
        for k, _, _ in present:
            cells = [fmt(t.value(k, n, metric)) for n, _ in present_sets]
            dolos = fmt(t.dolos(k, metric, False)) if metric != "pooled_iou" else fmt(t.dolos(k, metric, False))
            rows.append([labels[k], dolos] + cells)
        block(f"6. Cross-dataset: {title}", "Forged pictures only. Models with one version per training generator are "
              "averaged over them (and over seeds). The first column is the Dolos unseen-generator mean, for "
              "reference. Nothing was trained on the other sets by our Dolos models or DeCLIP.",
              ["Method", "Dolos unseen"] + [label for _, label in present_sets], rows)

    present_real = [(n, label) for n, label in AUTHENTIC
                    if any(k[3] == n and "alarm" in s for k, s in results.items())]
    rows = [[labels[k]] + [fmt(t.value(k, n, "alarm")) for n, _ in present_real] for k, _, _ in present]
    block("7. False alarms on authentic pictures", "Share of authentic pictures with more than 1 % of their area "
          "marked at cut 0.5. **Lower is better.**", ["Method"] + [label for _, label in present_real], rows, best=False)

    for name, title in (("mvss", "MVSS-v1 sample by source benchmark"), ("mmtt", "MMTT by manipulation family")):
        domains = sorted({d for k, s in results.items() if k[3] == name for d in s.get("domains", {})})
        if not domains:
            continue
        rows = []
        for d in domains:
            row = [d]
            for k, _, _ in present:
                per_seed = []
                for seed in t.seeds:
                    values = [s["domains"][d] for key, s in results.items()
                              if key[0] == k and key[2] == seed and key[3] == name and d in s.get("domains", {})]
                    if values:
                        per_seed.append(np.mean(values))
                row.append(fmt((float(np.mean(per_seed)), None)) if per_seed else "–")
            values = [float(v) for v in row[1:] if v != "–"]
            row[1:] = [f"**{v}**" if v != "–" and float(v) == max(values) else v for v in row[1:]]
            rows.append(row)
        block(f"8. {title}", "IoU at cut 0.5.", ["domain"] + [short[k] for k, _, _ in present], rows, best=False)

    for name, label in present_sets:
        rows = [[labels[k]] + [fmt(t.value(k, name, "iou", sources=(src,))) for src in GENERATORS]
                for k, _, kind in present if kind == "gen"]
        block(f"9. {label}: by training generator (IoU at cut 0.5)", "", ["Method"] + [SHORT[s] for s in GENERATORS], rows)
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dumps", nargs="+")
    ap.add_argument("--area", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    with open(args.area) as f:
        areas = json.load(f)
    os.makedirs(args.out, exist_ok=True)
    results, calib = load(args.dumps, areas)
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump([{"method": m, "source": s, "seed": sd, "set": n, **v} for (m, s, sd, n), v in results.items()], f)
    with open(os.path.join(args.out, "tables.md"), "w") as f:
        f.write(render(results) + "\n")
    for seed, data in calib.items():
        np.savez_compressed(os.path.join(args.out, f"dump_s{seed}.npz"), **data)
    print("TABLES_DONE", len(results), "entries", flush=True)


if __name__ == "__main__":
    main()
