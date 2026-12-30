#!/usr/bin/env python
"""Re-score trained runs (``trainable.pt`` from ``adapt.py``) and pairs of them under ranking and label-free cuts.

    python scripts/face/score_runs.py --runs DIR [DIR ...] --sources pluralistic lama --out scores.json

A run is ``<source>_<tag>_s<seed>``; pseudo-fake runs (tag ``sbi``) are blended at 0.75. Pairs average the two
models' probabilities: the plain model with the unchanged specialist (``zero``) and with every other run."""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import adapt  # noqa: E402
import probe  # noqa: E402

GENERATORS = adapt.GENERATORS
SIZE, GT = 384, 256


def pair(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Logit of the mean probability, in double precision so that confident values do not saturate."""
    out = []
    for i in range(0, len(a), 64):
        p = 0.5 * (torch.sigmoid(a[i:i + 64].cuda().double()) + torch.sigmoid(b[i:i + 64].cuda().double()))
        out.append(torch.logit(p, eps=1e-12).float().half().cpu())
    return torch.cat(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--sources", nargs="+", default=list(GENERATORS))
    ap.add_argument("--root", default="/tmp/face")
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", nargs="+", default=["valid", "test"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    found = {os.path.basename(os.path.dirname(f)): f
             for d in args.runs for f in sorted(glob.glob(os.path.join(d, "*", "trainable.pt")))}
    model, _ = probe.build(probe.SPECIALIST, lora=True)
    model.cuda()
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    anchor = [p.detach().clone() for _, p in named]

    def use(run):
        with torch.no_grad():
            if run is None:
                for (_, p), a in zip(named, anchor):
                    p.copy_(a)
                return
            saved = torch.load(found[run], map_location="cuda", weights_only=True)
            alpha = 0.75 if "_sbi_" in run else 1.0
            for (n, p), a in zip(named, anchor):
                p.copy_(torch.lerp(a, saved[n].to(p.dtype), alpha))

    rows = {}
    for split in args.splits:
        for gen in GENERATORS:
            r = probe.load_rows(args.root, f"dolos:{split}:celebahq/{gen}")
            if split == "valid" and len(r) > 300:
                r = random.Random(0).sample(r, 300)  # the images adapt.py scores
            rows[split, gen] = r

    def predict(run):
        use(run)
        return {key: adapt.predict_logits(model, r, SIZE, GT, 32, args.workers) for key, r in rows.items()}

    result = {}

    def score(name, source, maps, area):
        for (split, gen), (z, y) in maps.items():
            result[f"{source}|{name}|{split}|{gen}"] = adapt.score_logits(z, y, area)
        cells = " ".join(f"{g}={result[f'{source}|{name}|{args.splits[-1]}|{g}']['fixed']:.3f}/"
                         f"{result[f'{source}|{name}|{args.splits[-1]}|{g}']['area_set']:.3f}/"
                         f"{result[f'{source}|{name}|{args.splits[-1]}|{g}']['auc']:.3f}" for g in GENERATORS)
        print(f"score {source} {name} (fixed/area_set/auc) {cells}", flush=True)
        with open(args.out + ".tmp", "w") as f:
            json.dump(result, f)
        os.replace(args.out + ".tmp", args.out)

    zero = predict(None)
    for source in args.sources:
        pool = probe.load_rows(args.root, f"dolos:train:celebahq/{source}")
        area = float(np.mean([np.asarray(probe.open_pair(r)[1].resize((GT, GT))).mean() / 255
                              for r in random.Random(5).sample(pool, 600)]))
        base_name = f"{source}_base_s{args.seed}"
        base = predict(base_name)
        score("zero", source, zero, area)
        score("base", source, base, area)
        score("base+zero", source, {k: (pair(base[k][0], zero[k][0]), base[k][1]) for k in base}, area)
        for run in sorted(found):
            if run.startswith(source + "_") and run.endswith(f"_s{args.seed}") and run != base_name:
                tag = run[len(source) + 1:].rsplit("_", 1)[0]
                maps = predict(run)
                score(tag, source, maps, area)
                score("base+" + tag, source, {k: (pair(base[k][0], maps[k][0]), base[k][1]) for k in base}, area)


if __name__ == "__main__":
    main()
