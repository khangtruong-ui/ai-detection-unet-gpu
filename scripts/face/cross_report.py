#!/usr/bin/env python
"""Tables from the ``cross_dump.py`` outputs, plus PR 57's calibration rules on the Dolos part (CPU only).

    python scripts/face/cross_report.py DUMP_DIR [DUMP_DIR ...] --area source_area.json --out OUT

Runs ``cross_tables.py``, then ``calib_analyze.py`` on the per-seed Dolos files that it writes."""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dumps", nargs="+")
    ap.add_argument("--area", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    subprocess.run([sys.executable, f"{HERE}/cross_tables.py", *args.dumps, "--area", args.area, "--out", args.out],
                   check=True)
    files = sorted(glob.glob(f"{args.out}/dump_s*.npz"))
    with open(args.area) as f:
        share = sum(json.load(f).values()) / 4
    with open(f"{args.out}/calib.txt", "w") as log:
        subprocess.run([sys.executable, f"{HERE}/calib_analyze.py", *files, "--area", f"{share:.4f}",
                        "--out", f"{args.out}/calib.json"], check=True, stdout=log)
    for path in files:  # rebuilt from the dumps when needed
        os.remove(path)
    print("REPORT_DONE", flush=True)


if __name__ == "__main__":
    main()
