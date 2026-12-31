#!/usr/bin/env python
"""Unseen- / same-generator means from ``score_runs.py`` outputs, for every cut and model.

    python scripts/face/novelty_report.py scores_a.json scores_b.json [--split test] [--sources pluralistic lama]

Only models scored for every requested source are listed."""
from __future__ import annotations

import argparse
import json

GENERATORS = ("ldm", "lama", "pluralistic", "repaint-p2-9k")
KEYS = ("fixed", "otsu", "mid", "area_set", "area_image", "best", "auc")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--split", default="test")
    ap.add_argument("--sources", nargs="+", default=list(GENERATORS))
    args = ap.parse_args()
    cells = {}
    for path in args.files:
        with open(path) as f:
            cells.update(json.load(f))
    names = list(dict.fromkeys(k.split("|")[1] for k in cells))
    print(f"{args.split}, trained on {' '.join(args.sources)}: unseen/same generator, percent")
    print(f"{'':16s}" + "".join(f"{k:>13s}" for k in KEYS))
    for name in names:
        if any(f"{s}|{name}|{args.split}|{g}" not in cells for s in args.sources for g in GENERATORS):
            continue
        line = f"{name:16s}"
        for key in KEYS:
            unseen = [cells[f"{s}|{name}|{args.split}|{g}"][key] for s in args.sources for g in GENERATORS if g != s]
            same = [cells[f"{s}|{name}|{args.split}|{s}"][key] for s in args.sources]
            line += f"  {100 * sum(unseen) / len(unseen):5.1f}/{100 * sum(same) / len(same):5.1f}"
        print(line)


if __name__ == "__main__":
    main()
