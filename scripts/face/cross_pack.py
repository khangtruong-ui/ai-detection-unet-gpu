#!/usr/bin/env python
"""Build the evaluation pack of the cross-evaluation study (CPU only; run on a free CPU kernel, not on a GPU one).

    python scripts/face/cross_pack.py --out /kaggle/working/pack --sets dolos openforensics mmtt mvss ...

Each set becomes ``<out>/<set>/index.jsonl`` (rows of ``prep_data.py``, paths relative to ``<out>``) with only the
sampled pictures, original files untouched. Sampling is seeded. ``--tar`` then writes one ``<set>.tar`` per set and
removes the folder. DDL-I is not packed: its licence forbids redistribution, so ``cross_run.py`` fetches it on the
runtime that scores it."""
from __future__ import annotations

import argparse
import collections
import io
import json
import os
import random
import shutil
import sys
import tarfile

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prep_data  # noqa: E402

GENERATORS = ("ldm", "lama", "pluralistic", "repaint-p2-9k")
N_TEST, N_VALID = 900, 300  # per Dolos cell, as in calib_dump.py
N_OF, N_MMTT, N_AUTOSPLICE, N_REAL, N_PER_DOMAIN = 1500, 1500, 1500, 800, 200
HF_SETS = {  # set -> (dataset repo, pictures)
    "mvss": ("KhangTruong/Tampered-Images-Combined-Dataset-Fake", None),
    "autosplice": ("KhangTruong/AutoSplice", N_AUTOSPLICE),
    "cocoglide": ("KhangTruong/CocoGlide", None),
    "realmix": ("KhangTruong/Tampered-Images-Combined-Dataset-Real", N_REAL),
}
EXTENSIONS = {"JPEG": ".jpg", "PNG": ".png", "TIFF": ".tif", "BMP": ".bmp", "WEBP": ".webp", "GIF": ".gif"}


def sample(rows: list, n: int) -> list:
    rows = sorted(rows, key=lambda r: r["image"])
    return random.Random(0).sample(rows, n) if len(rows) > n else rows


def write(out: str, name: str, rows: list) -> None:
    prep_data.write_index(os.path.join(out, name), rows)
    print(f"PACKED {name}: {len(rows)} pictures, {sum(r['fake'] for r in rows)} forged", flush=True)


def copy_rows(out: str, name: str, rows: list, root: str) -> list:
    """Copy the files of ``rows`` (under ``root``) into the pack and make their paths relative to ``out``."""
    done = []
    for row in rows:
        row = dict(row)
        for key in ("image", "mask"):
            if row[key] not in (None, "full"):
                rel = os.path.join(name, "files", os.path.relpath(row[key], root))
                os.makedirs(os.path.dirname(os.path.join(out, rel)), exist_ok=True)
                shutil.copyfile(row[key], os.path.join(out, rel))
                row[key] = rel
        done.append(row)
    return done


def dolos(out: str, work: str, tar_path: str) -> None:
    folder = os.path.join(work, "dolos")
    os.makedirs(folder, exist_ok=True)
    with tarfile.open(tar_path) as tar:
        tar.extractall(folder)  # the CelebA-HQ part kept by the prep kernel
    open(os.path.join(folder, "raw", ".done"), "w").close()
    prep_data.dolos(folder)
    with open(os.path.join(folder, "index.jsonl")) as f:
        rows = [json.loads(line) for line in f]
    cells = collections.defaultdict(list)
    for r in rows:
        cells[r["split"], r["group"].split("/")[-1]].append(r)
    picked = []
    for split, n in (("test", N_TEST), ("valid", N_VALID)):
        for gen in (*GENERATORS, "real"):
            picked += sample(cells[split, gen], n)
    # mean forged share of each training generator, for the label-free cut (same draw as score_runs.py)
    area = {}
    for gen in GENERATORS:
        pool = sorted(cells["train", gen], key=lambda r: r["image"])
        shares = []
        for r in random.Random(5).sample(pool, min(600, len(pool))):
            mask = np.asarray(Image.open(r["mask"]).convert("L")) >= 128
            mask = Image.fromarray(((~mask if r["invert"] else mask) * 255).astype(np.uint8))
            shares.append(np.asarray(mask.resize((256, 256))).mean() / 255)
        area[gen] = float(np.mean(shares))
    os.makedirs(os.path.join(out, "dolos"), exist_ok=True)
    with open(os.path.join(out, "dolos", "source_area.json"), "w") as f:
        json.dump(area, f)
    print("source area", area, flush=True)
    write(out, "dolos", copy_rows(out, "dolos", picked, folder))
    shutil.rmtree(folder)


def openforensics(out: str, work: str) -> None:
    folder = os.path.join(work, "openforensics")
    os.makedirs(folder, exist_ok=True)
    rows: list = []
    prep_data.openforensics(folder, {"test": prep_data.OF_SPLITS["test"]}, rows)
    write(out, "openforensics", copy_rows(out, "openforensics", sample(rows, N_OF), folder))
    shutil.rmtree(folder)


class Parts(io.RawIOBase):
    """The split MMTT archive as one stream: each part is downloaded when reached and deleted when read."""

    def __init__(self, folder: str, names: list) -> None:
        self.folder, self.names, self.handle = folder, list(names), None

    def readable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        from huggingface_hub import hf_hub_download

        while True:
            if self.handle is None:
                if not self.names:
                    return 0
                print("fetching", self.names[0], flush=True)
                self.path = hf_hub_download(prep_data.MMTT_REPO, self.names.pop(0), repo_type="dataset",
                                            local_dir=self.folder)
                self.handle = open(self.path, "rb")
            n = self.handle.readinto(buffer)
            if n:
                return n
            self.handle.close()
            self.handle = None
            os.remove(self.path)


def mmtt(out: str, work: str) -> None:
    from huggingface_hub import hf_hub_download

    folder = os.path.join(work, "mmtt")
    os.makedirs(folder, exist_ok=True)
    meta = hf_hub_download(prep_data.MMTT_REPO, "dataset_json.tar.gz", repo_type="dataset", local_dir=folder)
    with tarfile.open(meta) as tar:
        member = next(m for m in tar if m.name.endswith("test-mutilabel.json"))
        items = json.load(tar.extractfile(member))
    items = random.Random(0).sample(sorted(items, key=lambda i: i["img_path"]), min(N_MMTT, len(items)))
    wanted = {i[k] for i in items for k in ("img_path", "mask_path")}
    found: dict = {}
    parts = Parts(folder, [f"dataset.tar.gz.part{i:02d}" for i in range(6)])
    with tarfile.open(fileobj=io.BufferedReader(parts, 1 << 22), mode="r|gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            names = member.name.split("/")
            rel = next((r for r in ("/".join(names[i:]) for i in range(len(names))) if r in wanted), None)
            if rel is None:
                continue
            target = os.path.join("mmtt", "files", os.path.normpath(rel).lstrip("/."))
            os.makedirs(os.path.dirname(os.path.join(out, target)), exist_ok=True)
            with open(os.path.join(out, target), "wb") as f:
                shutil.copyfileobj(tar.extractfile(member), f)
            found[rel] = target
            if len(found) == len(wanted):
                break
    rows = [{"image": found[i["img_path"]], "mask": found[i["mask_path"]], "invert": False, "split": "test",
             "group": "mmtt", "fake": True, "domain": i["img_path"].split("/")[2]}
            for i in items if i["img_path"] in found and i["mask_path"] in found]
    print(f"mmtt: {len(items) - len(rows)} sampled rows not found in the archive", flush=True)
    write(out, "mmtt", rows)
    shutil.rmtree(folder)


def from_hub(out: str, work: str, name: str) -> None:
    """Sample a ``cross_test`` split of one of the repo's evaluation datasets, one parquet shard at a time."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    repo, n = HF_SETS[name]
    shards = sorted(f for f in HfApi().list_repo_files(repo, repo_type="dataset") if "cross_test" in f and f.endswith(".parquet"))
    folder = os.path.join(work, name)
    keys = []  # (domain, shard index, row)
    for i, shard in enumerate(shards):
        path = hf_hub_download(repo, shard, repo_type="dataset", local_dir=folder)
        schema = pq.read_schema(path).names
        table = pq.read_table(path, columns=["dataset"] if "dataset" in schema else [schema[0]])
        domains = table.column("dataset").to_pylist() if "dataset" in schema else [name] * len(table)
        keys += [(d, i, j) for j, d in enumerate(domains)]
    if name == "mvss":  # balanced over the source benchmarks
        groups = collections.defaultdict(list)
        for key in keys:
            groups[key[0]].append(key)
        picked = [k for d in sorted(groups) for k in random.Random(0).sample(groups[d], min(N_PER_DOMAIN, len(groups[d])))]
    else:
        picked = random.Random(0).sample(keys, min(n or len(keys), len(keys)))
    rows, bad = [], 0
    for i, shard in enumerate(shards):
        wanted = {j: d for d, s, j in picked if s == i}
        if not wanted:
            continue
        path = hf_hub_download(repo, shard, repo_type="dataset", local_dir=folder)
        parquet, offset = pq.ParquetFile(path), 0
        columns = [c for c in ("image", "mask") if c in parquet.schema_arrow.names]
        for batch in parquet.iter_batches(batch_size=64, columns=columns):
            for j in sorted(k for k in wanted if offset <= k < offset + batch.num_rows):
                stem = os.path.join(name, "files", f"{i:02d}_{j:06d}")
                try:
                    cell = batch.column("image")[j - offset].as_py()
                    picture = Image.open(io.BytesIO(cell["bytes"]))
                    picture.convert("RGB")  # fail here, not in the GPU job
                    image = stem + EXTENSIONS.get(picture.format, ".png")
                    os.makedirs(os.path.dirname(os.path.join(out, image)), exist_ok=True)
                    with open(os.path.join(out, image), "wb") as f:
                        f.write(cell["bytes"])
                    mask, fake = None, False
                    cell = batch.column("mask")[j - offset].as_py() if "mask" in columns else None
                    if cell and cell.get("bytes"):
                        m = Image.open(io.BytesIO(cell["bytes"])).convert("L")
                        fake = bool((np.asarray(m) >= 128).any())
                        if fake:
                            mask = stem + "_mask.png"
                            m.save(os.path.join(out, mask), compress_level=1)
                    rows.append({"image": image, "mask": mask, "invert": False, "split": "test", "group": name,
                                 "fake": fake, "domain": wanted[j]})
                except (OSError, ValueError) as error:
                    bad += 1
                    print(f"{name}: unreadable row {i}/{j}: {error}", flush=True)
            offset += batch.num_rows
        os.remove(path)
    print(f"{name}: {bad} unreadable rows; per domain {dict(collections.Counter(r['domain'] for r in rows))}", flush=True)
    write(out, name, rows)
    shutil.rmtree(folder, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default="/tmp/work")
    ap.add_argument("--sets", nargs="+", required=True, choices=["dolos", "openforensics", "mmtt", *HF_SETS])
    ap.add_argument("--dolos-tar", default=None)
    ap.add_argument("--tar", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.work, exist_ok=True)
    failed = []
    for name in args.sets:
        os.makedirs(os.path.join(args.out, name), exist_ok=True)
        try:
            if name == "dolos":
                dolos(args.out, args.work, args.dolos_tar)
            elif name == "openforensics":
                openforensics(args.out, args.work)
            elif name == "mmtt":
                mmtt(args.out, args.work)
            else:
                from_hub(args.out, args.work, name)
        except Exception as error:  # keep the other sets
            import traceback

            traceback.print_exc()
            failed.append(name)
            shutil.rmtree(os.path.join(args.out, name), ignore_errors=True)
            continue
        if args.tar:
            with tarfile.open(os.path.join(args.out, name + ".tar"), "w") as tar:
                tar.add(os.path.join(args.out, name), arcname=name)
            shutil.rmtree(os.path.join(args.out, name))
    print("PACK_DONE failed:", failed, flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
