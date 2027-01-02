#!/usr/bin/env python
"""Train a tamper-localization specialist (``dino_lora`` or ``dino_hook``) on a weighted mix of public datasets.

Why not ``sid-train``: the sources have different schemas (missing masks on real / fully synthetic
rows), must be mixed by weight, and must be filtered against the benchmark; the LR schedule also
needs to step per iteration. Checkpoints use the ``sid_unet`` format, so ``sid-cross-eval``,
``UNet.from_checkpoint`` and ``scripts/probe_cache.py`` load them unchanged.

Leak control: every training image whose 64-bit difference hash is within ``dedup_hamming`` bits of
any benchmark (``cross_test``) image is dropped.

Usage::

    python scripts/train_specialist.py --config configs/experiments/dino_lora/dinov3l_mix.yaml \
        --benchmark-dir /content/crosstest --data-root /content/train_src --out outputs/spec \
        --steps 8000 --hf-repo <user>/<repo> --hf-subdir v1
"""
from __future__ import annotations

import argparse
import copy
import fnmatch
import glob
import io
import json
import math
import os
import random
import sys
import threading
import time
from typing import Dict, List

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from PIL import Image, ImageEnhance, ImageFile, ImageFilter
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from sid_unet.dataset.mask_utils import pad_mask_like_image
from sid_unet.models.unet import build_model
from sid_unet.utils.config import load_config

ImageFile.LOAD_TRUNCATED_IMAGES = True
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


# --------------------------------------------------------------------------- data

def dhash(image: Image.Image) -> int:
    g = np.asarray(image.convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
    return int.from_bytes(np.packbits(g[:, 1:] > g[:, :-1]).tobytes(), "big")


def _open(value) -> Image.Image | None:
    if value is None:
        return None
    data = value.get("bytes") if isinstance(value, dict) else value
    return None if data is None else Image.open(io.BytesIO(data))


def benchmark_hashes(bench_dir: str) -> np.ndarray:
    """Difference hashes of every benchmark image (cached next to the data)."""
    cache = os.path.join(bench_dir, "_dhash_v2.npy")
    if os.path.exists(cache):
        return np.load(cache)
    from concurrent.futures import ThreadPoolExecutor

    def hashes(row: Dict) -> List[int]:
        # a mirror-padded picture is also hashed without its padding, as a training copy would have it
        image, mask = _open(row["image"]), _open(row.get("mask"))
        out = [dhash(image)]
        if mask is not None and mask.size != image.size and pad_mask_like_image(image, mask) is not mask:
            out.append(dhash(image.crop((0, 0, *mask.size))))
        return out

    out: List[int] = []
    with ThreadPoolExecutor(12) as pool:
        for path in sorted(glob.glob(f"{bench_dir}/*.parquet")):
            for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=["image", "mask"]):
                for found in pool.map(hashes, batch.to_pylist()):
                    out.extend(found)
    arr = np.array(out, dtype=np.uint64)
    np.save(cache, arr)
    return arr


def filter_by_key(repo: str, files: List[str], prefix: str) -> List[str]:
    """Keep shards whose first row's ``key`` starts with ``prefix`` (reads only that column remotely).

    OpenSDID+ shards are sorted: fully synthetic, then authentic, then the partially edited images that
    carry masks, so shard choice matters.
    """
    from concurrent.futures import ThreadPoolExecutor
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()

    def first_key(f: str) -> str:
        with fs.open(f"datasets/{repo}/{f}", "rb") as handle:
            pf = pq.ParquetFile(handle)
            return next(pf.iter_batches(batch_size=1, row_groups=[0], columns=["key"])).column("key")[0].as_py()

    with ThreadPoolExecutor(8) as pool:
        keys = list(pool.map(first_key, files))
    return [f for f, k in zip(files, keys) if k.startswith(prefix)]


def has_positive_rows(path: str) -> bool:
    pf = pq.ParquetFile(path)
    if "mask" not in pf.schema_arrow.names:
        return False
    batch = next(pf.iter_batches(batch_size=16, columns=["mask"]))
    return any(v is not None and v.get("bytes") is not None and _open(v).convert("L").getextrema()[1] >= 128
               for v in batch.column("mask").to_pylist())


def pick_shards(src: Dict) -> List[str]:
    """Repository paths of the evenly spaced shards one source uses (training shards and the held-out one)."""
    from huggingface_hub import HfApi

    files = sorted(f for f in HfApi().list_repo_files(src["repo"], repo_type="dataset")
                   if fnmatch.fnmatch(f, src["pattern"]))
    if src.get("key_prefix"):
        files = filter_by_key(src["repo"], files, src["key_prefix"])
    if len(files) < 2:
        raise RuntimeError(f"{src['name']}: {src['pattern']} matched {len(files)} files in {src['repo']}")
    n = min(int(src["shards"]) + 1, len(files))
    return [files[int(i * (len(files) - 1) / max(1, n - 1))] for i in range(n)]


def fetch_source(src: Dict, root: str) -> Dict:
    """Download evenly spaced shards of one source; one shard with tampered rows is held out."""
    from huggingface_hub import hf_hub_download

    os.makedirs(root, exist_ok=True)
    cache = os.path.join(root, f"_split_{src['name']}.json")
    key = [src["repo"], src["pattern"], src.get("key_prefix"), int(src["shards"])]
    if os.path.exists(cache):
        with open(cache) as f:
            saved = json.load(f)
        if saved["key"] == key:
            return {**src, "train_files": saved["train_files"], "val_file": saved["val_file"]}
    local = [hf_hub_download(src["repo"], f, repo_type="dataset",
                             local_dir=os.path.join(root, src["repo"].split("/")[-1])) for f in pick_shards(src)]
    held = next((p for p in reversed(local) if has_positive_rows(p)), local[-1])
    train = [p for p in local if p != held]
    with open(cache, "w") as f:
        json.dump({"key": key, "train_files": train, "val_file": held}, f)
    return {**src, "train_files": train, "val_file": held}


def row_to_pair(row: Dict, src: Dict, rng: random.Random):
    """``(image, mask)`` or ``None`` when the row is filtered out."""
    label = row.get("label")
    image = _open(row.get("image"))
    if image is None:
        return None
    mask = _open(row.get("mask"))
    if label is not None and int(label) == 0:  # authentic image
        if rng.random() > float(src.get("keep_real", 0.3)):
            return None
        mask = None
    elif mask is None:  # fully synthetic image: every pixel is generated
        if rng.random() > float(src.get("keep_synthetic", 0.03)):
            return None
        return image.convert("RGB"), Image.new("L", image.size, 255)
    image = image.convert("RGB")
    if mask is None:
        return image, Image.new("L", image.size, 0)
    mask = pad_mask_like_image(image, mask).convert("L")
    if mask.size != image.size:
        mask = mask.resize(image.size, Image.NEAREST)
    return image, mask.point(lambda p: 255 if p >= 128 else 0)


def zoom_window(mask: np.ndarray, rng: random.Random, factors=(1.5, 3.0), min_side: float = 0.25):
    """``(x0, y0, side)`` of a square window in normalised coordinates, as ``zoom_probe.py`` cuts at test time.

    With an edit: ``factors`` times its bounding box, off-centre but containing it. Without one (authentic
    picture): any window, so that crops of clean images are learnt to be clean.
    """
    if not mask.any():
        side = rng.uniform(min_side, 1.0)
        return rng.uniform(0.0, 1.0 - side), rng.uniform(0.0, 1.0 - side), side
    ys, xs = np.nonzero(mask)
    h, w = mask.shape
    spans = ((xs.min() / w, (xs.max() + 1) / w), (ys.min() / h, (ys.max() + 1) / h))
    edit = max(hi - lo for lo, hi in spans)
    side = min(1.0, max(min_side, edit, edit * rng.uniform(*factors)))
    corner = []
    for lo, hi in spans:
        start = (lo + hi - side) / 2 + rng.uniform(-0.25, 0.25) * edit
        start = min(max(start, hi - side), lo)  # keep the edit inside the window,
        corner.append(min(max(start, 0.0), 1.0 - side))  # and the window inside the picture
    return corner[0], corner[1], side


def augment(image: Image.Image, mask: Image.Image, size: int, rng: random.Random, zoom_prob: float = 0.0):
    w, h = image.size
    if zoom_prob and rng.random() < zoom_prob:
        x0, y0, side = zoom_window(np.asarray(mask), rng)
        box = (int(x0 * w), int(y0 * h), max(int(x0 * w) + 1, round((x0 + side) * w)),
               max(int(y0 * h) + 1, round((y0 + side) * h)))
        image, mask = image.crop(box), mask.crop(box)
    elif rng.random() < 0.5 and min(w, h) >= 256:  # random crop, keeping some edited pixels
        m = np.asarray(mask)
        for _ in range(8):
            s = rng.uniform(0.5, 1.0)
            cw, ch = int(w * s), int(h * s)
            x, y = rng.randint(0, w - cw), rng.randint(0, h - ch)
            if not m.any() or m[y:y + ch, x:x + cw].any():
                image, mask = image.crop((x, y, x + cw, y + ch)), mask.crop((x, y, x + cw, y + ch))
                break
    image, mask = image.resize((size, size), Image.BILINEAR), mask.resize((size, size), Image.NEAREST)
    if rng.random() < 0.5:
        image, mask = image.transpose(Image.FLIP_LEFT_RIGHT), mask.transpose(Image.FLIP_LEFT_RIGHT)
    if rng.random() < 0.25:
        image, mask = image.transpose(Image.FLIP_TOP_BOTTOM), mask.transpose(Image.FLIP_TOP_BOTTOM)
    k = rng.randrange(4) if rng.random() < 0.3 else 0
    if k:
        image, mask = image.rotate(90 * k), mask.rotate(90 * k)
    if rng.random() < 0.15:
        f = rng.uniform(0.5, 0.9)
        image = image.resize((int(size * f),) * 2, Image.BICUBIC).resize((size, size), Image.BICUBIC)
    if rng.random() < 0.1:
        image = image.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.2)))
    if rng.random() < 0.3:
        for enhancer in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
            image = enhancer(image).enhance(rng.uniform(0.85, 1.15))
    if rng.random() < 0.5:
        buf = io.BytesIO()
        image.save(buf, "JPEG", quality=rng.randint(50, 100))
        image = Image.open(buf).convert("RGB")
    return image, mask


def to_tensors(image: Image.Image, mask: Image.Image):
    x = torch.from_numpy(np.array(image, dtype=np.float32)).permute(2, 0, 1) / 255.0
    y = torch.from_numpy((np.array(mask) >= 128).astype(np.float32))[None]
    return (x - MEAN) / STD, y


class MixStream(IterableDataset):
    """Endless stream drawing each item from a source chosen with probability ``weight``."""

    def __init__(self, sources: List[Dict], bench: np.ndarray, size: int, hamming: int, seed: int,
                 zoom_prob: float = 0.0) -> None:
        self.sources, self.bench, self.size, self.hamming, self.seed = sources, bench, size, hamming, seed
        self.zoom_prob = zoom_prob

    def _rows(self, src: Dict, worker: int, rng: random.Random):
        files = list(src["train_files"])
        while True:
            rng.shuffle(files)
            for path in files:
                # stream each row group page by page: image row groups run to hundreds of MB and every
                # worker holds one per source
                pf = pq.ParquetFile(path, buffer_size=1 << 20, pre_buffer=False)
                cols = [c for c in ("image", "mask", "label") if c in pf.schema_arrow.names]
                groups = list(range(pf.num_row_groups))
                rng.shuffle(groups)
                for g in groups:
                    for batch in pf.iter_batches(batch_size=16, row_groups=[g], columns=cols):
                        rows = batch.to_pylist()
                        rng.shuffle(rows)
                        yield from rows

    def __iter__(self):
        info = get_worker_info()
        worker = info.id if info else 0
        rng = random.Random(self.seed * 1000 + worker)
        streams = [self._rows(s, worker, random.Random(self.seed + 7919 * worker + i))
                   for i, s in enumerate(self.sources)]
        weights = [float(s["weight"]) for s in self.sources]
        while True:
            i = rng.choices(range(len(streams)), weights)[0]
            row = next(streams[i])
            try:
                pair = row_to_pair(row, self.sources[i], rng)
                if pair is None:
                    continue
                if self.bench.size:
                    diff = np.bitwise_xor(self.bench, np.uint64(dhash(pair[0])))
                    if int(np.bitwise_count(diff).min()) <= int(self.sources[i].get("dedup_hamming", self.hamming)):
                        continue
                yield to_tensors(*augment(*pair, self.size, rng, self.zoom_prob))
            except (OSError, ValueError):  # corrupt image
                continue


def source_validation(sources: List[Dict], size: int, per_source: int) -> Dict[str, tuple]:
    out = {}
    for src in sources:
        rng = random.Random(0)
        xs, ys = [], []
        pf = pq.ParquetFile(src["val_file"])
        cols = [c for c in ("image", "mask", "label") if c in pf.schema_arrow.names]
        for batch in pf.iter_batches(batch_size=64, columns=cols):
            for row in batch.to_pylist():
                pair = row_to_pair(row, {**src, "keep_real": 0.0, "keep_synthetic": 0.0}, rng)
                if pair is None:
                    continue
                x, y = to_tensors(pair[0].resize((size, size), Image.BILINEAR),
                                  pair[1].resize((size, size), Image.NEAREST))
                if y.any():
                    xs.append(x.half())  # held in RAM for the whole run
                    ys.append(y)
                if len(xs) >= per_source:
                    break
            if len(xs) >= per_source:
                break
        if xs:
            out[src["name"]] = (torch.stack(xs), torch.stack(ys))
    return out


def benchmark_dev_set(bench_dir: str, size: int):
    """The ``dev`` rows of ``scripts/probe_cache.py`` (disjoint from the reported ``eval`` rows)."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from probe_cache import PROTOCOL, ThreadedBatches, select_indices
    from sid_unet.dataset.loader import create_eval_dataloader, extract_domain_labels

    cfg = load_config(PROTOCOL, overrides=[f"data.dataset_name={bench_dir}", "data.batch_size=8",
                                           "data.num_workers=2", f"data.image_size=[{size},{size}]"])
    ds = create_eval_dataloader(cfg).dataset
    labels = [str(d) for d in extract_domain_labels(ds, domain_column="dataset")]
    idx = select_indices(labels, 120, 40, int(cfg.project.get("seed", 42)))["dev"]
    xs, ys, names = [], [], []
    for batch in ThreadedBatches(ds, idx, 16, 8):
        xs.append(batch["image"].half())  # held in RAM for the whole run
        ys.append(batch["mask"].reshape(len(batch["image"]), 1, size, size))
        names.extend(str(d) for d in batch["dataset"])
    return torch.cat(xs), torch.cat(ys), names


# --------------------------------------------------------------------------- distillation

def load_teacher(ref: str, device):
    """A frozen ``sid_unet`` checkpoint (path or ``hf://repo:file``) that runs at the size it is given."""
    from sid_unet.models.unet import UNet

    teacher = UNet.from_checkpoint(ref).to(device).eval()
    teacher.input_size = None
    return teacher.requires_grad_(False)


def distill_loss(logits: torch.Tensor, teacher_logits: torch.Tensor) -> torch.Tensor:
    """BCE of the student against the teacher's probabilities (soft targets, every pixel)."""
    return F.binary_cross_entropy_with_logits(logits.float(), torch.sigmoid(teacher_logits.float()))


# --------------------------------------------------------------------------- training

def amp_dtype() -> torch.dtype:
    """bf16 where the GPU computes it natively, else fp16 (with loss scaling): a T4 has no bf16."""
    native = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
    return torch.bfloat16 if native else torch.float16


@torch.inference_mode()
def mean_iou(model, x: torch.Tensor, y: torch.Tensor, device, batch: int = 16) -> np.ndarray:
    out = []
    for i in range(0, len(x), batch):
        with torch.autocast("cuda", dtype=amp_dtype(), enabled=device.type == "cuda"):
            logits = model(x[i:i + batch].to(device).float())
        pred = logits.float() > 0
        gt = y[i:i + batch].to(device) > 0.5
        inter = (pred & gt).flatten(1).sum(1).float()
        union = (pred | gt).flatten(1).sum(1).float()
        out.extend(torch.where(union > 0, inter / union.clamp(min=1), torch.ones_like(union)).cpu().tolist())
    return np.array(out)


def edge_band(mask: torch.Tensor, width: int) -> torch.Tensor:
    """Pixels within the ``width x width`` neighbourhood of the mask boundary (dilation minus erosion)."""
    pad = width // 2
    dilated = F.max_pool2d(mask, width, stride=1, padding=pad)
    eroded = -F.max_pool2d(-mask, width, stride=1, padding=pad)
    return dilated - eroded


def loss_fn(logits: torch.Tensor, target: torch.Tensor, pos_weight: float = 1.0, bce_weight: float = 1.0,
            dice_weight: float = 1.0, edge_weight: float = 0.0, edge_width: int = 7) -> torch.Tensor:
    """``bce_weight * BCE + dice_weight * Dice (tampered images) + edge_weight * BCE in the boundary band``."""
    logits = logits.float()
    loss = bce_weight * F.binary_cross_entropy_with_logits(
        logits, target, pos_weight=torch.tensor(pos_weight, device=logits.device))
    if dice_weight:
        p = torch.sigmoid(logits).flatten(1)
        t = target.flatten(1)
        dice = 1 - (2 * (p * t).sum(1) + 1) / (p.sum(1) + t.sum(1) + 1)
        has = t.sum(1) > 0
        if has.any():
            loss = loss + dice_weight * dice[has].mean()
    if edge_weight:
        # averaged over all pixels, as in the DINOv3-IML / IML-ViT loss
        loss = loss + edge_weight * F.binary_cross_entropy_with_logits(
            logits, target, weight=edge_band(target, edge_width))
    return loss


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--benchmark-dir", required=True, help="flat local copy of the benchmark parquet files")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--init-from", default=None, help="checkpoint to warm-start the weights from")
    ap.add_argument("--resume", default=None, help="train_state.pt of an interrupted run of the same config")
    ap.add_argument("--lora-from", default=None,
                    help="checkpoint (path or hf://repo:file) of a model on the same backbone to take the LoRA from")
    ap.add_argument("--hf-repo", default=None)
    ap.add_argument("--hf-subdir", default="run")
    ap.add_argument("--override", nargs="*", default=[])
    ap.add_argument("--source-val", type=int, default=48, help="held-out images per training source")
    ap.add_argument("--teacher", default=None,
                    help="checkpoint (path or hf://repo:file) to distil from; adds kd-weight * BCE to its probabilities")
    ap.add_argument("--kd-weight", type=float, default=1.0)
    ap.add_argument("--fetch-only", action="store_true", help="download the sources and hash the benchmark, then stop")
    args = ap.parse_args()

    cfg = load_config(args.config, overrides=args.override)
    train, data = cfg.training, cfg.to_dict()["data"]
    seed = int(cfg.project.get("seed", 42))
    random.seed(seed)
    torch.manual_seed(seed)
    size = int(data["image_size"][0])
    os.makedirs(args.out, exist_ok=True)

    print("fetching sources", flush=True)
    sources = [fetch_source(dict(s), args.data_root) for s in data["sources"]]
    bench = benchmark_hashes(args.benchmark_dir)
    print(f"benchmark hashes: {len(bench)}", flush=True)
    if args.fetch_only:
        return
    val = source_validation(sources, size, per_source=args.source_val)
    dev_x, dev_y, dev_names = benchmark_dev_set(args.benchmark_dir, size)
    dev_pos = dev_y.flatten(1).any(1).numpy()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg).to(device)
    if args.init_from:
        state = torch.load(args.init_from, map_location="cpu", weights_only=False)["model_state_dict"]
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"warm start: missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    if args.lora_from:
        path = args.lora_from
        if path.startswith("hf://"):
            from huggingface_hub import hf_hub_download

            path = hf_hub_download(*path[5:].split(":", 1))
        source = torch.load(path, map_location="cpu", weights_only=False)
        src_model = source["config"]["model"]
        scaling = float(src_model.get("lora_alpha", 16.0)) / int(src_model.get("lora_r", 16))
        print(f"LoRA warm start: {model.load_lora(source['model_state_dict'], scaling)} blocks", flush=True)
    if train.get("freeze_lora", False):
        for n, p in model.named_parameters():
            if n.endswith(("lora_A", "lora_B")):
                p.requires_grad = False
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    lora = [p for n, p in named if n.endswith(("lora_A", "lora_B"))]
    backbone = [p for n, p in named if n.startswith("backbone.") and not n.endswith(("lora_A", "lora_B"))]
    head = [p for n, p in named if not n.startswith("backbone.") and not n.endswith(("lora_A", "lora_B"))]
    print(f"trainable: lora {sum(p.numel() for p in lora) / 1e6:.2f}M head {sum(p.numel() for p in head) / 1e6:.2f}M "
          f"backbone {sum(p.numel() for p in backbone) / 1e6:.2f}M", flush=True)
    lr_head, lr_lora = float(train.learning_rate), float(train.get("lora_learning_rate", train.learning_rate))
    lr_backbone = float(train.get("backbone_learning_rate", lr_lora))
    groups = [{"params": p, "lr": lr}
              for p, lr in ((lora, lr_lora), (head, lr_head), (backbone, lr_backbone)) if p]
    opt = torch.optim.AdamW(groups, weight_decay=float(train.weight_decay), fused=device.type == "cuda")
    dtype = amp_dtype()
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and dtype == torch.float16,
                                  init_scale=2.0 ** 12)
    warmup = min(500, args.steps // 10)

    def schedule(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        t = (step - warmup) / max(1, args.steps - warmup)
        return 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, t)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, schedule)
    ema = [p.detach().clone() for _, p in named]
    decay = float(train.get("ema_decay", 0.998))
    accum = int(train.get("gradient_accumulation_steps", 1))
    batch_size = int(data["batch_size"])

    loader = DataLoader(
        MixStream(sources, bench, size, int(data.get("dedup_hamming", 2)), seed,
                  zoom_prob=float(data.get("zoom_crop_prob", 0.0))),
        batch_size=batch_size, num_workers=int(data.get("num_workers", 10)),
        pin_memory=True, prefetch_factor=4, persistent_workers=True,
    )
    stream = iter(loader)
    best, history, uploader, start = -1.0, [], None, 0
    loss_cfg = cfg.to_dict().get("loss", {})
    loss_args = {k: float(loss_cfg[k]) for k in ("pos_weight", "bce_weight", "dice_weight", "edge_weight")
                 if k in loss_cfg}
    loss_args["edge_width"] = int(loss_cfg.get("edge_mask_width", 7))
    clip = float(train.get("grad_clip_norm", 1.0))
    print(f"loss {loss_args} grad clip {clip}", flush=True)
    teacher = load_teacher(args.teacher, device) if args.teacher else None
    if teacher is not None:
        print(f"distilling from {args.teacher} (weight {args.kd_weight})", flush=True)
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["model_state_dict"])
        opt.load_state_dict(saved["optimizer"])
        sched.load_state_dict(saved["scheduler"])
        if scaler.is_enabled() and saved.get("scaler"):
            scaler.load_state_dict(saved["scaler"])
        ema = [e.to(device) for e in saved["ema"]]
        best, history, start = saved["best"], saved["history"], saved["step"]
        print(f"resumed at step {start} (best dev iou {best:.4f})", flush=True)

    def weights() -> Dict[str, torch.Tensor]:
        """The checkpoint tensors on the CPU; models with a frozen backbone may leave it out."""
        state = getattr(model, "slim_state_dict", model.state_dict)()
        return {k: v.detach().cpu() for k, v in state.items()}

    def upload(paths: List[str]) -> None:
        from huggingface_hub import HfApi

        api = HfApi()
        for p in paths:
            try:
                api.upload_file(path_or_fileobj=p, repo_id=args.hf_repo,
                                path_in_repo=f"{args.hf_subdir}/{os.path.basename(p)}")
            except Exception as exc:  # keep training if the Hub hiccups
                print(f"upload failed: {type(exc).__name__}: {exc}", flush=True)

    if args.hf_repo:
        from huggingface_hub import HfApi

        HfApi().create_repo(args.hf_repo, private=True, exist_ok=True)

    model.train()
    model.backbone.eval()
    t0, running = time.time(), 0.0
    for step in range(start + 1, args.steps + 1):
        for _ in range(accum):
            x, y = next(stream)
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=dtype, enabled=device.type == "cuda"):
                logits = model(x)
                if teacher is not None:
                    with torch.no_grad():
                        soft = teacher(x)
            loss = loss_fn(logits, y, **loss_args)
            if teacher is not None:
                loss = loss + args.kd_weight * distill_loss(logits, soft)
            loss = loss / accum
            scaler.scale(loss).backward()
            running += loss.detach()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(lora + head + backbone, clip)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        sched.step()
        with torch.no_grad():
            d = min(decay, step / (step + 10))
            torch._foreach_lerp_(ema, [p for _, p in named], 1 - d)

        if step % 50 == 0:
            rate = (step - start) * batch_size * accum / (time.time() - t0)
            print(f"step {step}/{args.steps} loss {float(running) / 50:.4f} {rate:.1f} img/s "
                  f"mem {torch.cuda.max_memory_allocated() / 2**30 if device.type == 'cuda' else 0:.1f}G", flush=True)
            running = 0.0

        if step % args.eval_every == 0 or step == args.steps:
            backup = [p.detach().clone() for _, p in named]
            with torch.no_grad():
                for (_, p), e in zip(named, ema):
                    p.copy_(e)
            model.eval()
            scores = {k: float(mean_iou(model, xv, yv, device).mean()) for k, (xv, yv) in val.items()}
            dev = mean_iou(model, dev_x, dev_y, device)
            names = np.array(dev_names)
            per = {d: round(float(dev[dev_pos & (names == d)].mean()), 4)
                   for d in sorted(set(dev_names)) if (dev_pos & (names == d)).any()}
            dev_iou = float(dev[dev_pos].mean())
            record = {"step": step, "dev_iou": dev_iou, "dev_per_dataset": per, "source_val_iou": scores}
            history.append(record)
            print("EVAL " + json.dumps(record), flush=True)
            payload = {"model_state_dict": weights(), "config": copy.deepcopy(cfg.to_dict()),
                       "global_step": step, "epoch": 1, "best_score": max(best, dev_iou)}
            paths = [os.path.join(args.out, "checkpoint_latest.pt"), os.path.join(args.out, "history.json")]
            torch.save(payload, paths[0])
            with open(paths[1], "w") as f:
                json.dump(history, f, indent=1)
            if dev_iou > best:
                best = dev_iou
                paths.append(os.path.join(args.out, "checkpoint_best.pt"))
                torch.save(payload, paths[-1])
            with torch.no_grad():
                for (_, p), b in zip(named, backup):
                    p.copy_(b)
            # everything needed to continue after a reclaimed runtime (raw weights, not the EMA)
            resume_path = os.path.join(args.out, "train_state.pt")
            torch.save({"model_state_dict": weights(),
                        "optimizer": opt.state_dict(), "scheduler": sched.state_dict(), "scaler": scaler.state_dict(),
                        "ema": [e.cpu() for e in ema], "step": step, "best": best, "history": history},
                       resume_path + ".tmp")
            os.replace(resume_path + ".tmp", resume_path)
            if args.hf_repo and (uploader is None or not uploader.is_alive()):
                uploader = threading.Thread(target=upload, args=(paths + [resume_path],))
                uploader.start()
            model.train()
            model.backbone.eval()

    if args.hf_repo:
        if uploader is not None:
            uploader.join()
        upload([os.path.join(args.out, f) for f in ("checkpoint_best.pt", "history.json")])
    print(f"TRAIN_DONE best dev iou {best:.4f}", flush=True)


if __name__ == "__main__":
    main()
