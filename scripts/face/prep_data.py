#!/usr/bin/env python
"""Fetch a face-manipulation benchmark and write ``<root>/<name>/index.jsonl`` for ``probe.py``.

One row per image: ``image``, ``mask`` (null = authentic), ``invert`` (mask stores the fake region as black),
``split``, ``group`` (generator / method) and ``fake``. Runs on a Colab/Kaggle runtime, not the controller VM.

    python scripts/face/prep_data.py {dolos,mmtt,openforensics,ddl} --root /content/face
"""
from __future__ import annotations

import argparse
import collections
import io
import json
import os
import re
import shutil
import subprocess
import tarfile
import time
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

from PIL import Image, ImageDraw

IMAGE_EXT = (".png", ".jpg", ".jpeg")
DOLOS_URL = "https://sharing.speed.pub.ro/owncloud/index.php/s/8kPtPO8efjRMUAG/download"
MMTT_REPO = "LianJC/MMTT-Dataset"
ZENODO = "https://zenodo.org/api/records/5528418/files/{}/content"


def run(cmd: str) -> None:
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True, executable="/bin/bash")


def fetch(url: str, path: str) -> str:
    """Resumable multi-connection download; a finished file is left alone."""
    if os.path.exists(path) and not os.path.exists(path + ".aria2"):
        return path
    if not shutil.which("aria2c"):
        apt = "apt-get -qq -o DPkg::Lock::Timeout=900"  # parallel preps install it at the same time
        run(f"{apt} update >/dev/null 2>&1; {apt} install -y aria2 >/dev/null")
    run(f"aria2c -q -c -x8 -s8 -m0 --retry-wait=15 --auto-file-renaming=false --allow-overwrite=true "
        f"-d '{os.path.dirname(path)}' -o '{os.path.basename(path)}' '{url}'")
    return path


def write_index(folder: str, rows: list) -> None:
    with open(os.path.join(folder, "index.jsonl.tmp"), "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    os.replace(os.path.join(folder, "index.jsonl.tmp"), os.path.join(folder, "index.jsonl"))
    count = collections.Counter((r["split"], r["group"], r["fake"]) for r in rows)
    for key, n in sorted(count.items(), key=str):
        print(f"  {key}: {n}", flush=True)


# --------------------------------------------------------------------------- Dolos

def dolos(folder: str) -> None:
    """Layout: ``.../<celebahq|ffhq>/fake/<gen>/{images,masks}/<split>/x`` and ``.../real/.../<split>/x``."""
    raw = os.path.join(folder, "raw")
    if not os.path.exists(os.path.join(raw, ".done")):
        archive = fetch(DOLOS_URL, os.path.join(folder, "dolos-data.zip"))
        with zipfile.ZipFile(archive) as z:
            z.extractall(raw)
        open(os.path.join(raw, ".done"), "w").close()
        os.remove(archive)
    rows, skipped = [], collections.Counter()
    for base, _, files in os.walk(raw):
        parts = os.path.relpath(base, raw).split(os.sep)
        source = next((p for p in parts if p in ("celebahq", "ffhq")), None)
        split = next((p for p in parts if p in ("train", "valid", "val", "test")), None)
        images = [f for f in files if f.lower().endswith(IMAGE_EXT)]
        if not images or source is None or split is None or "masks" in parts:
            if images and "masks" not in parts:
                skipped["/".join(parts)] += len(images)
            continue
        split = "valid" if split == "val" else split
        fake = "fake" in parts
        group = f"{source}/{parts[parts.index('fake') + 1]}" if fake else f"{source}/real"
        mask_dir = None
        if fake and "images" in parts:
            swapped = list(parts)
            swapped[len(parts) - 1 - parts[::-1].index("images")] = "masks"
            mask_dir = os.path.join(raw, *swapped)
        for name in images:
            mask = None
            if fake and mask_dir:
                stem = os.path.splitext(name)[0]
                mask = next((p for p in (os.path.join(mask_dir, stem + e) for e in IMAGE_EXT) if os.path.exists(p)), None)
                if mask is None:
                    skipped["no mask: " + group] += 1
                    continue
            elif fake:  # fully generated images carry no mask file: every pixel is fake
                mask = "full"
            rows.append({"image": os.path.join(base, name), "mask": mask, "invert": bool(mask and mask != "full"),
                         "split": split, "group": group, "fake": fake})
    print("skipped:", dict(skipped), flush=True)
    write_index(folder, rows)


# --------------------------------------------------------------------------- MMTT

def mmtt(folder: str) -> None:
    from huggingface_hub import hf_hub_download

    raw, parts_dir = os.path.join(folder, "raw"), os.path.join(folder, "parts")
    if not os.path.exists(os.path.join(raw, ".done")):
        os.makedirs(raw, exist_ok=True)
        names = [f"dataset.tar.gz.part{i:02d}" for i in range(6)] + ["dataset_json.tar.gz"]
        for name in names:
            hf_hub_download(MMTT_REPO, name, repo_type="dataset", local_dir=parts_dir)
        run(f"cd '{raw}' && cat '{parts_dir}'/dataset.tar.gz.part* | tar -xz")
        run(f"cd '{raw}' && tar -xzf '{parts_dir}/dataset_json.tar.gz'")
        shutil.rmtree(parts_dir)
        open(os.path.join(raw, ".done"), "w").close()
    found = {f: os.path.join(b, f) for b, _, files in os.walk(raw) for f in files if f.endswith("-mutilabel.json")}

    def locate(rel: str) -> str:
        for root in (raw, os.path.dirname(found["train-mutilabel.json"]), os.path.join(raw, "dataset")):
            if os.path.exists(os.path.join(root, rel)):
                return os.path.join(root, rel)
        return ""

    def source(path: str) -> tuple:  # (source set, source picture): shared across generators
        return path.split("/")[1], os.path.splitext(os.path.basename(path))[0]

    rows, missing, train_sources = [], 0, set()
    for split, name in (("train", "train"), ("valid", "eval"), ("test", "test")):
        with open(found[f"{name}-mutilabel.json"]) as f:
            items = json.load(f)
        for item in items:
            image, mask = locate(item["img_path"]), locate(item["mask_path"])
            if not image or not mask:
                missing += 1
                continue
            if split == "train":
                train_sources.add(source(item["img_path"]))
            rows.append({"image": image, "mask": mask, "invert": False, "split": split,
                         "group": item["img_path"].split("/")[2], "fake": True,
                         "shared_source": split != "train" and source(item["img_path"]) in train_sources})
    print(f"rows with a missing file: {missing}", flush=True)
    write_index(folder, rows)


# --------------------------------------------------------------------------- OpenForensics

def _render(task):
    """Union of the forged-face polygons of one image -> PNG; returns (file name, path, has fake)."""
    name, width, height, polys, path = task
    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)
    for poly in polys:
        if len(poly) >= 6:
            draw.polygon(poly, fill=255)
    mask.save(path, compress_level=1)
    return name, path, mask.getbbox() is not None


def openforensics(folder: str, splits: dict, rows: list) -> None:
    """Add ``splits`` to ``rows`` and rewrite the index. Zenodo throttles each file, so fetch all parts at once."""
    wanted = [(split, part) for split, (parts, _) in splits.items() for part in parts
              if not os.path.exists(os.path.join(folder, "raw", split, f".{part}"))]
    with urllib.request.urlopen("https://zenodo.org/api/records/5528418", timeout=60) as r:
        sizes = {f["key"]: f["size"] for f in json.load(r)["files"]}
    for _, part in wanted:  # an interrupted download can look finished: compare with the published size
        path = os.path.join(folder, part)
        if os.path.exists(path) and os.path.getsize(path) != sizes[part] and not os.path.exists(path + ".aria2"):
            os.remove(path)
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(lambda w: fetch(ZENODO.format(w[1]), os.path.join(folder, w[1])), wanted))
    for split, (parts, poly_name) in splits.items():
        raw, masks = os.path.join(folder, "raw", split), os.path.join(folder, "masks", split)
        os.makedirs(raw, exist_ok=True)
        os.makedirs(masks, exist_ok=True)
        for part in parts:
            if os.path.exists(os.path.join(raw, f".{part}")):
                continue
            archive = fetch(ZENODO.format(part), os.path.join(folder, part))
            with zipfile.ZipFile(archive) as z:
                z.extractall(raw)
            open(os.path.join(raw, f".{part}"), "w").close()
            os.remove(archive)
        with open(fetch(ZENODO.format(poly_name), os.path.join(folder, poly_name))) as f:
            coco = json.load(f)
        fake_ids = {c["id"] for c in coco["categories"] if "fake" in c["name"].lower() or "forg" in c["name"].lower()}
        print(split, "categories:", coco["categories"], "fake ids:", fake_ids, flush=True)
        if not fake_ids:
            raise RuntimeError(f"no fake category in {poly_name}: {coco['categories']}")
        polys = collections.defaultdict(list)
        for a in coco["annotations"]:
            if a["category_id"] in fake_ids:
                polys[a["image_id"]].extend(a["segmentation"])
        on_disk = {f: os.path.join(b, f) for b, _, files in os.walk(raw) for f in files
                   if f.lower().endswith(IMAGE_EXT)}
        tasks = []
        for info in coco["images"]:
            name = os.path.basename(info["file_name"])
            if name in on_disk:
                stem = os.path.splitext(name)[0]
                tasks.append((name, info["width"], info["height"], polys.get(info["id"], []),
                              os.path.join(masks, stem + ".png")))
        print(f"{split}: {len(tasks)} of {len(coco['images'])} listed images are on disk", flush=True)
        with ProcessPoolExecutor() as pool:
            for name, path, fake in pool.map(_render, tasks, chunksize=32):
                rows.append({"image": on_disk[name], "mask": path if fake else None, "invert": False,
                             "split": split, "group": "openforensics", "fake": fake})
    write_index(folder, rows)


OF_SPLITS = {
    "train": (["Train_part_1.zip", "Train_part_2.zip"], "Train_poly.json"),
    "test": (["Test-Dev_part_1.zip", "Test-Dev_part_2.zip"], "Test-Dev_poly.json"),
}
OF_LATER = {"challenge": (["Test-Challenge_part_1.zip"], "Test-Challenge_poly.json")}


# --------------------------------------------------------------------------- DDL-I (OOD test only)

DDL_TEST = ("https://modelscope.cn/api/v1/datasets/DDLteam/DDL_dataset/repo"
            "?Revision=master&FilePath=phase2/track1/test.tar.gz")


class Resumable(io.RawIOBase):
    """An HTTP body that reconnects with a Range header where a dropped connection left off."""

    def __init__(self, url: str) -> None:
        self.url, self.pos, self.total, self.body, self.failures = url, 0, None, None, 0

    def readable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        while True:
            try:
                if self.body is None:
                    request = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-"})
                    self.body = urllib.request.urlopen(request, timeout=120)
                    if self.total is None:
                        self.total = self.pos + int(self.body.headers["Content-Length"])
                chunk = self.body.read(len(buffer))
                if not chunk and self.pos < self.total:
                    raise OSError("connection closed early")
                buffer[:len(chunk)] = chunk
                self.pos += len(chunk)
                self.failures = 0
                return len(chunk)
            except OSError as error:
                self.body, self.failures = None, self.failures + 1
                print(f"retry at byte {self.pos}: {error}", flush=True)
                if self.failures > 20:
                    raise
                time.sleep(15)


def ddl(folder: str, keep_every: int = 12) -> None:
    """Stream the official test archive once and keep every ``keep_every``-th image (by its hash name).

    The DDL licence forbids redistribution: the files stay on the runtime disk and are never uploaded.
    """
    raw = os.path.join(folder, "raw")
    labels_path = os.path.join(raw, "labels.txt")
    if not os.path.exists(os.path.join(raw, ".done")):
        stream = io.BufferedReader(Resumable(DDL_TEST), 1 << 22)
        kept, seen = 0, 0
        with tarfile.open(fileobj=stream, mode="r|gz") as tar:
            for member in tar:
                tar.members.clear()  # a streamed archive keeps every header otherwise; this one has very many
                if not member.isfile():
                    continue
                parent, name = os.path.split(os.path.normpath(member.name))
                if name != "labels.txt":
                    if not re.fullmatch(r"[0-9a-f]{32}\.\w+", name):  # the archive holds stray tool files
                        print("skipping", member.name, flush=True)
                        continue
                    seen += 1
                    if seen % 50000 == 0:
                        print(f"seen {seen} kept {kept} read {stream.raw.pos / 1e9:.1f} GB", flush=True)
                    if int(name[:8], 16) % keep_every:
                        continue
                    kept += 1
                out = os.path.join(raw, "" if name == "labels.txt" else os.path.basename(parent), name)
                os.makedirs(os.path.dirname(out), exist_ok=True)
                with open(out, "wb") as f:
                    shutil.copyfileobj(tar.extractfile(member), f)
        open(os.path.join(raw, ".done"), "w").close()
    masks, images = {}, {}
    for base, _, files in os.walk(raw):
        for name in files:
            if name.lower().endswith(IMAGE_EXT):
                (masks if os.path.basename(base) == "masks" else images)[os.path.splitext(name)[0]] = os.path.join(base, name)
    rows, problems = [], collections.Counter()
    with open(labels_path) as f:
        for line in f:
            name, label = line.strip().rsplit(",", 1)
            stem, fake = os.path.splitext(name)[0], label == "1"
            if stem not in images:
                continue
            if fake and stem not in masks:
                problems["fake without mask"] += 1
                continue
            if not fake and stem in masks:
                problems["real with mask"] += 1
            rows.append({"image": images[stem], "mask": masks[stem] if fake else None, "invert": False,
                         "split": "test", "group": "ddl_i_ood", "fake": fake})
    print("problems:", dict(problems), "image folders:",
          collections.Counter(os.path.dirname(p) for p in images.values()), flush=True)
    write_index(folder, rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", choices=["dolos", "mmtt", "openforensics", "ddl"])
    ap.add_argument("--root", default="/content/face")
    args = ap.parse_args()
    folder = os.path.join(args.root, args.name)
    os.makedirs(folder, exist_ok=True)
    if args.name == "openforensics":
        rows = []
        openforensics(folder, OF_SPLITS, rows)
        print("READY train+test", flush=True)
        openforensics(folder, OF_LATER, rows)
    else:
        {"dolos": dolos, "mmtt": mmtt, "ddl": ddl}[args.name](folder)
    print("DONE", args.name, flush=True)


if __name__ == "__main__":
    main()
