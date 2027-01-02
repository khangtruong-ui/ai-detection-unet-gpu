#!/usr/bin/env python
"""One part of the cross-evaluation on a two-GPU Kaggle runtime: unpack, fetch other work's weights, dump every
(group, set) of the part. Re-running skips finished dumps; ``cross_report.py`` then builds the tables on a CPU.

    python scripts/face/cross_run.py --part ours42|ours43|ours44|others|ddl --packs /kaggle/input --out /kaggle/working

Inputs under ``--packs``: the ``<set>.tar`` files of ``cross_pack.py`` and every ``trainable.pt`` of the attached
runs. ``--weights urls.json`` (``{"<run>/trainable.pt": url}``) fetches further runs, e.g. through short-lived links
to a private model repository, so that no account token has to reach the runtime."""
from __future__ import annotations

import argparse
import glob
import json
import os
import queue
import random
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
TMP = "/tmp/cross"
EXT, PACK, RUNS = f"{TMP}/ext", f"{TMP}/pack", f"{TMP}/runs"
DECLIP = "https://storage.googleapis.com/bitdefender_ml_artifacts/declip"
PATCHES = "https://sharing.speed.pub.ro/owncloud/index.php/s/MTSTY7tnKqn21h4/download"
REPOS = {"DeCLIP": "https://github.com/bit-ml/DeCLIP", "dolos": "https://github.com/bit-ml/dolos",
         "PSCC-Net": "https://github.com/proteus1991/PSCC-Net"}
GENERATORS = ("ldm", "lama", "pluralistic", "repaint-p2-9k")
DOLOS_TEST = [f"test/{g}" for g in (*GENERATORS, "real")]
DOLOS_VALID = [f"valid/{g}" for g in (*GENERATORS, "real", "pseudo")]
CROSS = ["cocoglide", "autosplice", "openforensics", "mmtt", "mvss", "realmix"]
N_DDL = 1500
SEEDS = (42, 43, 44)
start = time.time()


def log(*a) -> None:
    print(f"[{(time.time() - start) / 60:.1f} min]", *a, flush=True)


def sh(cmd: str, check: bool = True) -> int:
    log("$", cmd)
    return subprocess.run(cmd, shell=True, check=check, executable="/bin/bash").returncode


def download(url: str, path: str) -> None:
    if os.path.exists(path):
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for attempt in range(4):
        try:
            urllib.request.urlretrieve(url, path + ".part")
            os.replace(path + ".part", path)
            return
        except OSError as error:
            log(f"download failed ({attempt}) {os.path.basename(path)}: {type(error).__name__}")
            time.sleep(20)


def prepare(packs: str, weights: str | None) -> list:
    os.makedirs(PACK, exist_ok=True)
    if weights:  # first: the links expire
        with open(weights) as f:
            links = json.load(f)
        for rel, url in links.items():
            download(url, os.path.join(RUNS, rel))
        missing = [rel for rel in links if not os.path.exists(os.path.join(RUNS, rel))]
        if missing:  # stop before any GPU time is spent: push again with fresh links
            raise SystemExit(f"{len(missing)} of {len(links)} weight files not fetched (links expired?)")
        log("fetched runs", len(links))
    for name, repo in REPOS.items():
        if not os.path.exists(f"{EXT}/{name}"):
            sh(f"git clone -q --depth 1 {repo} {EXT}/{name}", check=False)
    for family, folder, stem in (("vit", "backbone_VIT", "ViT_layer20_conv-20"),
                                 ("fusion", "backbone_VIT%2BRN50", "ViT_layer20%2BRN50_layer3_conv-20")):
        for gen in GENERATORS:
            name = f"{stem.replace('%2B', '+')}_{gen}.pth"
            download(f"{DECLIP}/{folder}/{stem}_{gen}.pth",
                     f"{EXT}/declip_weights/{folder.replace('%2B', '+')}/{name}")
    download(PATCHES, f"{EXT}/patches.zip")
    if os.path.exists(f"{EXT}/patches.zip"):
        with zipfile.ZipFile(f"{EXT}/patches.zip") as z:
            z.extractall(f"{EXT}/patches_weights")
    for tar in sorted(glob.glob(f"{packs}/**/*.tar", recursive=True)):
        if os.path.basename(tar) == "dolos_celebahq.tar":
            continue
        with tarfile.open(tar) as t:
            t.extractall(PACK)
        log("unpacked", os.path.basename(tar))
    return [d for d in (packs, RUNS) if os.path.isdir(d)]


def fetch_ddl() -> bool:
    """Stream the DDL-I test archive (licence: stays on this runtime) and keep a seeded sample."""
    log("fetching DDL-I")
    try:
        os.makedirs(TMP, exist_ok=True)
        with open(f"{TMP}/ddl_prep.log", "w") as out:
            subprocess.run([sys.executable, f"{HERE}/prep_data.py", "ddl", "--root", f"{TMP}/ddl_full"], check=True,
                           stdout=out, stderr=subprocess.STDOUT)
        with open(f"{TMP}/ddl_full/ddl/index.jsonl") as f:
            rows = sorted((json.loads(line) for line in f), key=lambda r: r["image"])
        rows = random.Random(0).sample(rows, min(N_DDL, len(rows)))
        os.makedirs(f"{PACK}/ddl", exist_ok=True)
        with open(f"{PACK}/ddl/index.jsonl", "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        log("DDL-I ready:", len(rows))
        return True
    except Exception as error:
        log("DDL-I failed:", error)
        sh(f"tail -20 {TMP}/ddl_prep.log", check=False)
        return False


def memory_available() -> int:
    """MiB of host memory still available."""
    with open("/proc/meminfo") as f:
        return next(int(line.split()[1]) for line in f if line.startswith("MemAvailable")) // 1024


def heartbeat(out: str) -> None:
    """Watch host memory every 5 s (an out-of-memory kill leaves no traceback and no output) and report every
    5 minutes: the lowest available memory, the GPUs and the last line of the newest logs."""
    lowest, last, warned = memory_available(), time.time(), 0.0
    top = "ps -eo rss,pid,args --sort=-rss | head -6 | cut -c1-160"
    while True:
        time.sleep(5)
        now = memory_available()
        lowest = min(lowest, now)
        if now < 4096 and time.time() - warned > 30:
            warned = time.time()
            log(f"LOW MEMORY: {now} MiB available")
            subprocess.run(top, shell=True)
        if time.time() - last >= 300:
            last = time.time()
            log(f"memory available {now} MiB, lowest so far {lowest} MiB")
            subprocess.run(f"{top}; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; "
                           f"ls -t {out}/logs/*.log {TMP}/ddl_prep.log 2>/dev/null | head -3 | xargs -r -n1 tail -n1",
                           shell=True)


def run_jobs(jobs: list, out: str, runs: list, args) -> None:
    todo: queue.Queue = queue.Queue()
    for job in jobs:
        todo.put(job)

    def worker(gpu: int) -> None:
        while True:
            try:
                group, seed, sets = todo.get_nowait()
            except queue.Empty:
                return
            sets = [s for s in sets if os.path.exists(os.path.join(PACK, s if "/" not in s else "dolos", "index.jsonl"))]
            if not sets:
                continue
            name = f"{group}_s{seed}_{sets[0].replace('/', '-')}"
            cmd = [sys.executable, f"{HERE}/cross_dump.py", "--pack", PACK, "--ext", EXT, "--out", f"{out}/dumps",
                   "--group", group, "--seed", str(seed), "--sets", *sets, "--runs", *runs,
                   "--deadline", str(start + args.hours * 3600), "--limit", str(8 if args.smoke else 0)]
            if group == "trufor":
                cmd += ["--workers", "4"]
            log(f"gpu{gpu} start {name}: {' '.join(sets)}")
            t = time.time()
            with open(f"{out}/logs/{name}.log", "w") as f:
                code = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT,
                                      env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))).returncode
            lines = [l for l in open(f"{out}/logs/{name}.log").read().splitlines() if l.strip()]
            log(f"gpu{gpu} {name} exit {code} after {(time.time() - t) / 60:.1f} min")
            print("\n".join([l for l in lines if l.startswith(("DONE", "no ", "loaded"))] + (lines[-25:] if code else [])),
                  flush=True)

    threads = [threading.Thread(target=worker, args=(g,)) for g in range(args.gpus)]
    for thread in threads:
        thread.start()
        time.sleep(5 if args.smoke else 60)
    for thread in threads:
        thread.join()


def plan(part: str) -> list:
    """(group, seed, sets) jobs of one part. Parts are separate kernels, so that a lost one costs little."""
    others = ("declip", "patches", "pscc", "trufor")
    if part == "others":
        return [(g, 42, DOLOS_TEST) for g in others] + [(g, 42, CROSS) for g in others]
    if part == "ddl":
        return [(g, s, ["ddl"]) for g, s in [*(("ours", s) for s in SEEDS), *((g, 42) for g in others)]]
    seed = int(part.removeprefix("ours"))
    chunks = [CROSS[:3], CROSS[3:], DOLOS_TEST[:2], DOLOS_TEST[2:4], DOLOS_TEST[4:] + DOLOS_VALID[:2], DOLOS_VALID[2:]]
    return [("ours", seed, sets) for sets in chunks]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", required=True, choices=["others", "ddl", *(f"ours{s}" for s in SEEDS)])
    ap.add_argument("--packs", default="/kaggle/input")
    ap.add_argument("--out", default="/kaggle/working")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--smoke", action="store_true", help="8 pictures per set")
    ap.add_argument("--hours", type=float, default=10.5, help="no new set is started after this")
    ap.add_argument("--gpus", type=int, default=2)
    args = ap.parse_args()
    os.makedirs(f"{args.out}/logs", exist_ok=True)
    os.makedirs(f"{args.out}/dumps", exist_ok=True)
    runs = prepare(args.packs, args.weights)
    sh(f"df -h /tmp; du -sh {TMP}/*; free -g", check=False)
    threading.Thread(target=heartbeat, args=(args.out,), daemon=True).start()
    if args.part == "ddl" and not fetch_ddl():
        raise SystemExit("DDL-I not fetched")
    run_jobs(plan(args.part), args.out, runs, args)
    shutil.copy(f"{PACK}/dolos/source_area.json", f"{args.out}/source_area.json")
    n = len(glob.glob(f"{args.out}/dumps/*.npz"))
    log(f"CROSS_DONE {args.part}: {n} dumps")


if __name__ == "__main__":
    main()
