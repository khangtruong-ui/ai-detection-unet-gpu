#!/usr/bin/env python
"""Does the local-statistics signal of Wong & Ng (ICASSP 2025) help the specialist localize? (GPU)

The specialist (DINOv3 + LoRA) stays frozen. Small residual heads on top of its decoder are trained on
the source mix of ``train_specialist.py``, one per arm, all on the **same batches and the same backbone
pass**, so the arms differ only in what the head is allowed to see:

* ``lsm``   all eight statistics maps (``sid_unet.models.local_stats``) -- the primary arm, fixed in advance
* ``corr``  only the paper's headline feature, the cross-channel local correlation
* ``zero``  no statistics (control: what a head of this size gains from extra training alone)

``train`` writes ``heads.pt``; ``predict`` writes per-image probability maps in the format of
``probe_cache.py`` (``prob_base`` = the specialist without a head), scored by ``lsm_score.py``.

Statistics are computed from the picture at its native resolution; the network input is the native picture
resized to 768 px (the ``routed_full768`` control of ``zoom_fuse.py``), with horizontal-flip TTA.

    python scripts/lsm_probe.py train --benchmark-dir crosstest --data-root train_src --out outputs/lsm
    python scripts/lsm_probe.py predict --heads outputs/lsm/heads.pt --probes probes --data-dir crosstest
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import DataLoader, get_worker_info

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_specialist import (MEAN, STD, MixStream, amp_dtype, benchmark_hashes, dhash,  # noqa: E402
                              fetch_source, loss_fn, row_to_pair)

from sid_unet.models.dino_lora import DinoLoRALocalizer  # noqa: E402
from sid_unet.models.local_stats import (STAT_CHANNELS, LocalStatsHead, image_features,  # noqa: E402
                                         local_statistics)
from sid_unet.models.unet import UNet  # noqa: E402
from sid_unet.utils.config import load_config  # noqa: E402

SPECIALIST = "hf://KhangTruong/focal-v6-specialist:vitl_lora_ft768/checkpoint_best.pt"
MIX_CONFIG = "configs/experiments/dino_lora/dinov3l_mix.yaml"
ARMS = {"lsm": tuple(range(len(STAT_CHANNELS))), "corr": (3, 4, 5), "zero": ()}
SIZE = 768
MAX_TRAIN_SIDE = 2048


class Specialist:
    """The frozen specialist; returns its decoder features and logits at the decoder's resolution."""

    def __init__(self, checkpoint: str, device: torch.device) -> None:
        model = UNet.from_checkpoint(checkpoint)
        core = next(m for m in model.modules() if isinstance(m, DinoLoRALocalizer))
        core.input_size = SIZE
        self.model = model.to(device).eval().requires_grad_(False)
        self.device = device
        self._seen: tuple = ()
        core.head.register_forward_hook(lambda _m, inputs, output: setattr(self, "_seen", (inputs[0], output)))

    @torch.no_grad()
    def __call__(self, x: torch.Tensor):
        with torch.autocast("cuda", dtype=amp_dtype(), enabled=self.device.type == "cuda"):
            self.model(x)
        feat, logits = self._seen
        return feat.float(), logits.float()


def statistics_batch(natives: List[torch.Tensor], size: int, device: torch.device) -> torch.Tensor:
    return torch.stack([local_statistics(n.to(device, non_blocking=True).float(), size) for n in natives])


# --------------------------------------------------------------------------- data

def augment_native(image: Image.Image, mask: Image.Image, rng: random.Random):
    """The augmentations of ``train_specialist.augment`` applied **before** any resize to the network size."""
    w, h = image.size
    if rng.random() < 0.5 and min(w, h) >= 256:  # random crop, keeping some edited pixels
        m = np.asarray(mask)
        for _ in range(8):
            s = rng.uniform(0.5, 1.0)
            cw, ch = int(w * s), int(h * s)
            x, y = rng.randint(0, w - cw), rng.randint(0, h - ch)
            if not m.any() or m[y:y + ch, x:x + cw].any():
                image, mask = image.crop((x, y, x + cw, y + ch)), mask.crop((x, y, x + cw, y + ch))
                break
    if max(image.size) > MAX_TRAIN_SIDE:
        scale = MAX_TRAIN_SIDE / max(image.size)
        size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
        image, mask = image.resize(size, Image.BILINEAR), mask.resize(size, Image.NEAREST)
    for flip, p in ((Image.FLIP_LEFT_RIGHT, 0.5), (Image.FLIP_TOP_BOTTOM, 0.25)):
        if rng.random() < p:
            image, mask = image.transpose(flip), mask.transpose(flip)
    if rng.random() < 0.3:
        turn = rng.choice([Image.ROTATE_90, Image.ROTATE_180, Image.ROTATE_270])
        image, mask = image.transpose(turn), mask.transpose(turn)
    if rng.random() < 0.15:
        f = rng.uniform(0.5, 0.9)
        full = image.size
        image = image.resize((max(1, int(full[0] * f)), max(1, int(full[1] * f))), Image.BICUBIC)
        image = image.resize(full, Image.BICUBIC)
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


def network_input(image: Image.Image) -> torch.Tensor:
    x = torch.from_numpy(np.array(image.resize((SIZE, SIZE), Image.BILINEAR), dtype=np.float32))
    return (x.permute(2, 0, 1) / 255.0 - MEAN) / STD


def native_tensor(image: Image.Image) -> torch.Tensor:
    return torch.from_numpy(np.array(image, dtype=np.uint8)).permute(2, 0, 1).contiguous()


class NativeMixStream(MixStream):
    """``MixStream`` that also yields the augmented picture at its own resolution."""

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
                image, mask = augment_native(*pair, rng)
                y = np.asarray(mask.resize((SIZE, SIZE), Image.NEAREST)) >= 128
                yield network_input(image), torch.from_numpy(y.astype(np.float32))[None], native_tensor(image)
            except (OSError, ValueError):  # corrupt image
                continue


def collate(items):
    return torch.stack([a for a, _, _ in items]), torch.stack([b for _, b, _ in items]), [c for _, _, c in items]


# --------------------------------------------------------------------------- train

def train(args) -> None:
    cfg = load_config(MIX_CONFIG)
    data = cfg.to_dict()["data"]
    seed = int(cfg.project.get("seed", 42))
    torch.manual_seed(seed)
    os.makedirs(args.out, exist_ok=True)
    sources = [dict(s, shards=max(1, math.ceil(int(s["shards"]) * args.shard_scale))) for s in data["sources"]]
    with ThreadPoolExecutor(4) as pool:
        sources = list(pool.map(lambda s: fetch_source(s, args.data_root), sources))
    bench = benchmark_hashes(args.benchmark_dir)
    print(f"sources ready; benchmark hashes: {len(bench)}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    specialist = Specialist(args.specialist, device)
    heads = {}
    for name, channels in ARMS.items():
        torch.manual_seed(seed)  # identical initial weights in every arm
        heads[name] = LocalStatsHead(channels=channels).to(device)
    opts = {k: torch.optim.AdamW(h.parameters(), lr=args.lr, weight_decay=0.01) for k, h in heads.items()}
    warmup = min(200, args.steps // 10)

    def schedule(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        t = (step - warmup) / max(1, args.steps - warmup)
        return 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, t)))

    scheds = {k: torch.optim.lr_scheduler.LambdaLR(o, schedule) for k, o in opts.items()}
    ema = {k: [p.detach().clone() for p in h.parameters()] for k, h in heads.items()}

    loader = DataLoader(
        NativeMixStream(sources, bench, SIZE, int(data.get("dedup_hamming", 2)), seed),
        batch_size=args.batch_size, num_workers=args.num_workers, collate_fn=collate,
        pin_memory=True, prefetch_factor=3, persistent_workers=True,
    )
    stream = iter(loader)
    scalers = {k: torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and amp_dtype() == torch.float16,
                                       init_scale=2.0 ** 12) for k in ARMS}
    running = {k: 0.0 for k in (*ARMS, "base")}
    history, t0 = [], time.time()

    def save() -> None:
        state = {}
        for k, h in heads.items():
            averaged = dict(zip((n for n, _ in h.named_parameters()), ema[k]))
            state[k] = {n: averaged.get(n, v).detach().cpu() for n, v in h.state_dict().items()}
        torch.save({"heads": state, "channels": ARMS, "specialist": args.specialist, "step": step,
                    "history": history}, os.path.join(args.out, "heads.pt.tmp"))
        os.replace(os.path.join(args.out, "heads.pt.tmp"), os.path.join(args.out, "heads.pt"))
        if args.hf_repo:
            try:
                from huggingface_hub import HfApi

                api = HfApi()
                api.create_repo(args.hf_repo, private=True, exist_ok=True)
                api.upload_file(path_or_fileobj=os.path.join(args.out, "heads.pt"), repo_id=args.hf_repo,
                                path_in_repo="heads.pt")
            except Exception as exc:  # keep training if the Hub hiccups
                print(f"upload failed: {type(exc).__name__}: {exc}", flush=True)

    for step in range(1, args.steps + 1):
        x, y, natives = next(stream)
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        feat, logits = specialist(x)
        stats = statistics_batch(natives, logits.shape[-1], device)
        with torch.no_grad():
            running["base"] += loss_fn(F.interpolate(logits, size=(SIZE, SIZE), mode="bilinear",
                                                     align_corners=False), y, pos_weight=1.5).detach()
        for k, head in heads.items():
            with torch.autocast("cuda", dtype=amp_dtype(), enabled=device.type == "cuda"):
                out = head(feat, logits, stats)
            out = F.interpolate(out.float(), size=(SIZE, SIZE), mode="bilinear", align_corners=False)
            loss = loss_fn(out, y, pos_weight=1.5)
            opts[k].zero_grad(set_to_none=True)
            scalers[k].scale(loss).backward()
            scalers[k].unscale_(opts[k])
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            scalers[k].step(opts[k])
            scalers[k].update()
            scheds[k].step()
            running[k] += loss.detach()
            with torch.no_grad():
                torch._foreach_lerp_(ema[k], list(head.parameters()), 1 - min(0.995, step / (step + 10)))
        if step % 50 == 0:
            record = {"step": step, **{k: round(float(v) / 50, 4) for k, v in running.items()}}
            history.append(record)
            running = {k: 0.0 for k in running}
            mem = torch.cuda.max_memory_allocated() / 2 ** 30 if device.type == "cuda" else 0
            print(f"LOSS {json.dumps(record)} {step * args.batch_size / (time.time() - t0):.1f} img/s "
                  f"mem {mem:.1f}G", flush=True)
        if step % args.save_every == 0 or step == args.steps:
            save()
    print("LSM_TRAIN_DONE", flush=True)


# --------------------------------------------------------------------------- predict

def pixel_auroc(score: torch.Tensor, truth: torch.Tensor) -> float:
    """Rank AUROC of a ``[h, w]`` map against a boolean mask; NaN when one class is absent."""
    s, t = score.flatten(), truth.flatten()
    n_pos = int(t.sum())
    n_neg = t.numel() - n_pos
    if not n_pos or not n_neg:
        return float("nan")
    order = torch.argsort(s)
    ranks = torch.empty_like(s, dtype=torch.float64)
    ranks[order] = torch.arange(1, s.numel() + 1, device=s.device, dtype=torch.float64)
    return float((ranks[t].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def predict(args) -> None:
    from probe_cache import save_atomic
    from sid_unet.dataset.loader import create_eval_dataloader
    from sid_unet.dataset.mask_utils import ensure_rgb_image

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    saved = torch.load(args.heads, map_location="cpu", weights_only=False)
    specialist = Specialist(saved["specialist"], device)
    heads = {}
    for name, state in saved["heads"].items():
        head = LocalStatsHead(channels=saved["channels"][name])
        head.load_state_dict(state)
        heads[name] = head.to(device).eval()
    config = load_config(args.protocol, overrides=["data.batch_size=4", "data.num_workers=2",
                                                   f"data.dataset_name={args.data_dir}"])
    dataset = create_eval_dataloader(config).dataset
    arms = ["base", *heads]
    for split in args.sets:
        if os.path.exists(f"{args.probes}/prob_lsm_{split}.npz"):
            continue
        gt_file = np.load(f"{args.probes}/gt_{split}.npz", allow_pickle=False)
        shape = tuple(int(v) for v in gt_file["shape"])
        gt = np.unpackbits(gt_file["gt"], count=int(np.prod(shape))).reshape(shape).astype(bool)
        rows = gt_file["row"]
        probs = {a: np.zeros(shape, np.uint8) for a in arms}
        auroc = np.zeros((len(rows), len(STAT_CHANNELS)), np.float32)
        features, sides = [], []

        def prepare(i: int):
            image = ensure_rgb_image(dataset.data[int(rows[i])]["image"])
            return i, network_input(image), native_tensor(image)

        t0 = time.time()
        with ThreadPoolExecutor(args.num_workers) as pool:
            for start in range(0, len(rows), args.batch_size):
                items = list(pool.map(prepare, range(start, min(len(rows), start + args.batch_size))))
                x = torch.stack([t for _, t, _ in items]).to(device)
                natives = [n.to(device) for _, _, n in items]
                total = {a: 0.0 for a in arms}
                for flip in (False, True):
                    feat, logits = specialist(x.flip(-1) if flip else x)
                    stats = statistics_batch([n.flip(-1) if flip else n for n in natives], logits.shape[-1], device)
                    with torch.no_grad():
                        outs = {"base": logits, **{k: h(feat, logits, stats) for k, h in heads.items()}}
                    for a, out in outs.items():
                        p = torch.sigmoid(F.interpolate(out.float(), size=(SIZE, SIZE), mode="bilinear",
                                                        align_corners=False))
                        total[a] = total[a] + (p.flip(-1) if flip else p)
                    if not flip:
                        for j, (i, _, _) in enumerate(items):
                            truth = F.interpolate(torch.from_numpy(gt[i]).to(device).float()[None, None],
                                                  size=stats.shape[-2:], mode="nearest")[0, 0] > 0.5
                            auroc[i] = [pixel_auroc(m, truth) for m in stats[j]]
                for a in arms:
                    p = F.interpolate(total[a] / 2, size=shape[-2:], mode="bilinear", align_corners=False)
                    q = torch.round(p * 255).to(torch.uint8)[:, 0].cpu().numpy()
                    for j, (i, _, _) in enumerate(items):
                        probs[a][i] = q[j]
                for n in natives:
                    features.append(image_features(n.float()))
                    sides.append(max(n.shape[-2:]))
                if start % (50 * args.batch_size) == 0:
                    print(f"  [{split}] {start}/{len(rows)} {(start + len(items)) / (time.time() - t0):.1f} img/s",
                          flush=True)
        save_atomic(f"{args.probes}/stats_{split}.npz", auroc=auroc, features=np.stack(features),
                    side=np.array(sides), row=rows)
        for a in [*heads, "base"]:  # prob_lsm is the "done" marker, so it is written after the others
            if a != "lsm":
                save_atomic(f"{args.probes}/prob_{a}_{split}.npz", prob=probs[a], row=rows)
        save_atomic(f"{args.probes}/prob_lsm_{split}.npz", prob=probs["lsm"], row=rows)
        print(f"[{split}] predicted {len(rows)} images", flush=True)
    print("LSM_PREDICT_DONE", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train")
    t.add_argument("--benchmark-dir", required=True)
    t.add_argument("--data-root", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--steps", type=int, default=3000)
    t.add_argument("--batch-size", type=int, default=16)
    t.add_argument("--num-workers", type=int, default=11)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--save-every", type=int, default=500)
    t.add_argument("--shard-scale", type=float, default=0.5, help="share of the mix's shards to download")
    t.add_argument("--specialist", default=SPECIALIST)
    t.add_argument("--hf-repo", default=None)
    p = sub.add_parser("predict")
    p.add_argument("--heads", required=True)
    p.add_argument("--probes", required=True, help="holds gt_<split>.npz; prob_*.npz are written here")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--protocol", default="configs/cross-eval/MVSS-v1-protocol.yaml")
    p.add_argument("--sets", nargs="+", default=["dev", "eval"])
    p.add_argument("--batch-size", type=int, default=12)
    p.add_argument("--num-workers", type=int, default=12)
    args = ap.parse_args()
    (train if args.command == "train" else predict)(args)


if __name__ == "__main__":
    main()
