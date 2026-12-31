#!/usr/bin/env python
"""Dolos cross-generator: ``dino_lora`` fine-tuning with optional attachments, scored on all four generators.

Trains on one generator exactly as ``probe.py`` does (same warm start, data, schedule, EMA), plus any of:

``--relative``    zero-initialised side path into the decoder: every pyramid feature minus its image mean, and its
                  cosine to that mean ("how unlike the rest of this picture is this patch").
``--dsu P``       Uncertainty-modelled feature statistics (Li et al., ICLR 2022) on the first half of the blocks.
``--selfblend P`` with probability P a training item is a real face with one region locally degraded and pasted
                  back; the region is the target. Uses no generator.
``--erase P``     per image with probability P, remove the running fake-minus-authentic token direction.
``--dilute P``    per image with probability P, mix forged tokens with authentic ones of the same picture (label kept).
``--reals P``     control for ``--selfblend``: the real face as it is, with an empty target.

After training, the weights are also scored blended toward the warm start (``--alphas``; 1 = the trained model)::

    python scripts/face/adapt.py --run ldm_rel_s42 --source ldm --relative

Writes ``result.json`` (scores per generator, per blend and checkpoint step), ``per_image.npz`` (test pixel counts),
``trainable.pt`` (the few MB that training changes; score it again with ``--load``, which also takes a full checkpoint) and, with ``--save``,
``checkpoint.pt`` (blended at the last ``--alphas`` value).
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

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import probe  # noqa: E402  (also puts scripts/ on the path)
from train_specialist import augment, loss_fn, to_tensors  # noqa: E402

GENERATORS = ("ldm", "lama", "pluralistic", "repaint-p2-9k")


# --------------------------------------------------------------------------- attachments

class Relative(nn.Module):
    """Residual added to the decoder's fused map from image-relative features; a no-op at initialisation."""

    def __init__(self, levels: int, dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.levels, self.dim = levels, dim
        self.reduce = nn.Sequential(nn.Conv2d(levels * (dim + 1), hidden, 1, bias=False),
                                    nn.GroupNorm(16, hidden), nn.GELU())
        self.out = nn.Conv2d(hidden, dim, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, maps: torch.Tensor) -> torch.Tensor:
        b, _, h, w = maps.shape
        x = maps.float().view(b, self.levels, self.dim, h, w)
        mean = x.mean((3, 4), keepdim=True)
        cos = F.cosine_similarity(x, mean.expand_as(x), dim=2)
        features = torch.cat([(x - mean).flatten(1, 2), cos], dim=1)
        return self.out(self.reduce(features.to(maps.dtype)))


def attach_relative(model: nn.Module) -> None:
    model.relative = Relative(len(model.laterals), model.fuse[0].out_channels)
    model.fuse.register_forward_hook(lambda module, args, out: out + model.relative(args[0]).to(out.dtype))


def attach_dsu(model: nn.Module, p: float) -> None:
    def hook(module, args, out):
        if not module.training or random.random() >= p:
            return out
        x = out.float()
        mu = x.mean(1, keepdim=True)
        sig = (x.var(1, keepdim=True) + 1e-6).sqrt()
        spread_mu = (mu.var(0, keepdim=True) + 1e-6).sqrt().detach()
        spread_sig = (sig.var(0, keepdim=True) + 1e-6).sqrt().detach()
        new_mu = mu + torch.randn_like(mu) * spread_mu
        new_sig = sig + torch.randn_like(sig) * spread_sig
        return ((x - mu) / sig * new_sig + new_mu).to(out.dtype)

    for block in model.backbone.blocks[: len(model.backbone.blocks) // 2]:
        block.register_forward_hook(hook)


class Eraser:
    """Dominant-cue erasure: with probability ``p`` per image, remove from each tapped token map its component along
    the running inside-minus-outside mean direction, so the decoder and LoRA must also carry other evidence.
    Training only; ``random_dir`` erases a fixed random direction instead (control)."""

    def __init__(self, model: nn.Module, p: float, random_dir: bool = False, k: int = 0) -> None:
        """``k > 0``: erase the top ``k`` directions of recent per-image differences instead of their mean."""
        self.p, self.random_dir, self.k, self.mask = p, random_dir, k, None
        self.directions = [None] * len(model.laterals)
        self.buffers = [[] for _ in model.laterals]
        self.calls = [0] * len(model.laterals)
        for i, lateral in enumerate(model.laterals):
            lateral.register_forward_pre_hook(self.hook(i, lateral))

    def hook(self, i: int, lateral: nn.Module):
        def pre(module, args):
            if not lateral.training or self.mask is None:
                return None
            x = args[0].float()
            b, c, h, w = x.shape
            m = F.adaptive_avg_pool2d(self.mask, (h, w))
            with torch.no_grad():
                if self.random_dir:
                    if self.directions[i] is None:
                        g = torch.Generator().manual_seed(100 + i)
                        self.directions[i] = torch.randn(c, generator=g).to(x.device)
                elif self.k:
                    n_in, n_out = m.sum((2, 3)), (1 - m).sum((2, 3))
                    usable = ((n_in >= 1) & (n_out >= 1))[:, 0]
                    d = (x * m).sum((2, 3)) / n_in.clamp(min=1) - (x * (1 - m)).sum((2, 3)) / n_out.clamp(min=1)
                    self.buffers[i] = (self.buffers[i] + list(F.normalize(d[usable], dim=1).cpu()))[-256:]
                    self.calls[i] += 1
                    if len(self.buffers[i]) >= 4 * self.k and (self.directions[i] is None or self.calls[i] % 20 == 0):
                        # on CPU: the T4 image lacks CUDA kernels for some solvers
                        v = torch.linalg.svd(torch.stack(self.buffers[i]), full_matrices=False).Vh[: self.k]
                        self.directions[i] = v.to(x.device)
                elif m.sum() > 1:
                    d = (x * m).sum((0, 2, 3)) / m.sum() - (x * (1 - m)).sum((0, 2, 3)) / (1 - m).sum().clamp(min=1)
                    old = self.directions[i]
                    self.directions[i] = d if old is None else 0.95 * old + 0.05 * d
                if self.directions[i] is None:
                    return None
                u = self.directions[i]
                u = u if u.dim() == 2 else F.normalize(u, dim=0)[None]  # [k, c], orthonormal rows
                chosen = (torch.rand(b, 1, 1, 1, device=x.device) < self.p).float()
            x = x - chosen * torch.einsum("bkhw,kc->bchw", torch.einsum("bchw,kc->bkhw", x, u), u)
            return (x.to(args[0].dtype),)

        return pre


def attach_channel_drop(model: nn.Module, p: float) -> None:
    """Control for erasure: drop whole feature channels of the tapped token maps (training only)."""
    for lateral in model.laterals:
        lateral.register_forward_pre_hook(
            lambda module, args: (F.dropout2d(args[0].float(), p).to(args[0].dtype),) if module.training else None)


class Diluter:
    """Evidence dilution: with probability ``p`` per image, every forged token is mixed with a random authentic token
    of the same picture (share ``1 - lambda``, lambda uniform in [``low``, 1]) and keeps the label "forged", so weak
    evidence must still be called. The same positions and lambda are used in all tapped layers. Training only."""

    def __init__(self, model: nn.Module, p: float, low: float) -> None:
        self.p, self.low, self.mask, self.plan = p, low, None, None
        for lateral in model.laterals:
            lateral.register_forward_pre_hook(self.hook)

    def new_batch(self, mask: torch.Tensor) -> None:
        self.mask, self.plan = mask, None

    def hook(self, module, args):
        if not module.training or self.mask is None:
            return None
        x = args[0].float()
        b, c, h, w = x.shape
        forged = F.adaptive_avg_pool2d(self.mask, (h, w)).flatten(1) > 0.5
        if self.plan is None:
            authentic = (F.adaptive_avg_pool2d(self.mask, (h, w)).flatten(1) == 0).float()
            enough = authentic.sum(1) >= 1
            authentic[~enough] = 1
            donor = torch.multinomial(authentic, h * w, replacement=True)
            lam = self.low + (1 - self.low) * torch.rand(b, device=x.device)
            lam = torch.where((torch.rand(b, device=x.device) < self.p) & enough, lam, torch.ones_like(lam))
            self.plan = donor, lam
        donor, lam = self.plan
        flat = x.flatten(2)
        other = flat.gather(2, donor[:, None].expand(b, c, h * w))
        mixed = lam[:, None, None] * flat + (1 - lam[:, None, None]) * other
        return (torch.where(forged[:, None], mixed, flat).view(b, c, h, w).to(args[0].dtype),)


def otsu(logits: torch.Tensor, bins: int = 256) -> torch.Tensor:
    """Otsu's cut per row of ``logits`` (clipped to [-12, 12])."""
    x = logits.clamp(-12, 12)
    index = ((x + 12) / 24 * (bins - 1)).round().long()
    hist = torch.zeros(len(x), bins, device=x.device).scatter_add_(1, index, torch.ones_like(x))
    levels = torch.linspace(-12, 12, bins, device=x.device)
    weight = hist.cumsum(1)
    mass = (hist * levels).cumsum(1)
    rest = weight[:, -1:] - weight
    between = weight * rest * (mass / weight.clamp(min=1) - (mass[:, -1:] - mass) / rest.clamp(min=1)) ** 2
    return levels[between.argmax(1)][:, None]


def pixel_auroc(score: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """Per-image AUROC; NaN when a class is absent."""
    rank = torch.empty_like(score)
    rank.scatter_(1, score.argsort(1), torch.arange(1, score.shape[1] + 1, device=score.device,
                                                    dtype=score.dtype).expand_as(score))
    n = gt.sum(1).float()
    m = gt.shape[1] - n
    return ((rank * gt).sum(1) - n * (n + 1) / 2) / (n * m)


@torch.inference_mode()
def predict_logits(model, rows: list, size: int, gt_size: int, batch: int, workers: int):
    """Logits [n, gt_size^2] (half, CPU) and truth."""
    model.eval()
    model.input_size = size
    logits, truth = [], []
    for x, y, _ in DataLoader(probe.Test(rows, size, gt_size), batch_size=batch, num_workers=workers):
        with torch.autocast("cuda", dtype=probe.amp_dtype()):
            out = model(x.cuda(non_blocking=True))
        out = F.interpolate(out.float(), size=(gt_size, gt_size), mode="bilinear", align_corners=False)
        logits.append(out.flatten(1).half().cpu())
        truth.append(y.flatten(1))
    return torch.cat(logits), torch.cat(truth)


def calibrated(model, rows: list, size: int, gt_size: int, batch: int, workers: int, area: float) -> dict:
    return score_logits(*predict_logits(model, rows, size, gt_size, batch, workers), area, batch)


@torch.inference_mode()
def score_logits(logits: torch.Tensor, truth: torch.Tensor, area: float, batch: int = 32) -> dict:
    """Threshold-free ranking (``auc``) and IoU under cuts that need no target labels, next to the fixed 0.5.

    ``otsu``: Otsu's cut on each picture's logits. ``mid``: halfway between the picture's median and 99th percentile
    logit. ``area_image``: each picture marks the training generator's mean forged share. ``area_set``: one cut for
    the whole unlabeled set such that the mean marked share equals it. ``best``: ceiling, uses the truth."""

    def iou(pred, gt):
        union = (pred | gt).sum(1)
        return torch.where(union > 0, (pred & gt).sum(1) / union.clamp(min=1), torch.ones(len(pred), device=pred.device))

    values = {k: [] for k in ("auc", "fixed", "otsu", "mid", "area_image", "best")}
    keep = max(1, int(round(area * logits.shape[1])))
    for i in range(0, len(logits), batch):
        z, y = logits[i:i + batch].cuda().float(), truth[i:i + batch].cuda()
        values["auc"].append(pixel_auroc(z, y))
        values["fixed"].append(iou(z > 0, y))
        values["otsu"].append(iou(z > otsu(z), y))
        ordered = z.sort(1).values
        middle = 0.5 * (ordered[:, z.shape[1] // 2] + ordered[:, int(0.99 * z.shape[1])])
        values["mid"].append(iou(z > middle[:, None], y))
        values["area_image"].append(iou(z >= z.topk(keep, dim=1).values[:, -1:], y))
        cuts = (-7.0, -5.0, -4.0, -3.0, -2.2, -1.4, -0.85, -0.4, 0.0, 0.4, 0.85, 1.4, 2.2, 3.0)
        values["best"].append(torch.stack([iou(z > t, y) for t in cuts], 1).amax(1))
    out = {k: float(torch.cat(v).nanmean()) for k, v in values.items()}
    sample = logits.flatten()[:: max(1, logits.numel() // 4_000_000)].float()
    cut = float(torch.quantile(sample, 1 - area))
    out["area_set"] = float(torch.cat([iou(logits[i:i + batch].cuda().float() > cut, truth[i:i + batch].cuda())
                                       for i in range(0, len(logits), batch)]).mean())
    out["set_cut"] = 1 / (1 + math.exp(-cut))
    return out


# --------------------------------------------------------------------------- pseudo-fakes

def random_region(size: tuple, rng: random.Random) -> Image.Image:
    """One to three random polygons covering roughly 3-50 % of the picture."""
    w, h = size
    mask = Image.new("L", size, 0)
    draw = ImageDraw.Draw(mask)
    for _ in range(rng.choice((1, 1, 2, 3))):
        cx, cy = rng.uniform(0.2, 0.8) * w, rng.uniform(0.2, 0.8) * h
        rx, ry = rng.uniform(0.08, 0.35) * w, rng.uniform(0.08, 0.35) * h
        n = rng.randint(6, 12)
        points = []
        for i in range(n):
            angle = 2 * math.pi * i / n
            radius = rng.uniform(0.6, 1.2)
            points.append((cx + rx * radius * math.cos(angle), cy + ry * radius * math.sin(angle)))
        draw.polygon(points, fill=255)
    return mask


def degrade(image: Image.Image, rng: random.Random) -> Image.Image:
    """A local re-rendering: resampling, smoothing or sharpening, noise, recompression, colour."""
    w, h = image.size
    ops = rng.sample(("resample", "resample", "blur", "sharpen", "noise", "jpeg", "colour"), rng.randint(1, 3))
    for op in ops:
        if op == "resample":
            f = rng.uniform(0.35, 0.8)
            modes = (Image.BILINEAR, Image.BICUBIC, Image.LANCZOS, Image.NEAREST)
            small = image.resize((max(8, int(w * f)), max(8, int(h * f))), rng.choice(modes[:3]))
            image = small.resize((w, h), rng.choice(modes))
        elif op == "blur":
            image = image.filter(ImageFilter.GaussianBlur(rng.uniform(0.5, 2.0)))
        elif op == "sharpen":
            image = image.filter(ImageFilter.UnsharpMask(radius=rng.uniform(1.0, 3.0), percent=rng.randint(60, 200)))
        elif op == "noise":
            noise = np.random.default_rng(rng.getrandbits(32)).normal(0, rng.uniform(2.0, 8.0), (h, w, 3))
            image = Image.fromarray(np.clip(np.asarray(image, np.float32) + noise, 0, 255).astype(np.uint8))
        elif op == "jpeg":
            buf = io.BytesIO()
            image.save(buf, "JPEG", quality=rng.randint(30, 80))
            image = Image.open(buf).convert("RGB")
        else:
            for enhancer in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
                image = enhancer(image).enhance(rng.uniform(0.85, 1.15))
    return image


def pseudo_fake(image: Image.Image, rng: random.Random):
    mask = random_region(image.size, rng)
    feather = mask.filter(ImageFilter.GaussianBlur(rng.uniform(0.0, 0.012) * image.size[0]))
    return Image.composite(degrade(image, rng), image, feather), mask


class TrainMixed(probe.Train):
    def __init__(self, pools, size, length, seed, reals, share, degrade_region=True):
        super().__init__(pools, size, length, seed)
        self.reals, self.share, self.degrade_region = reals, share, degrade_region

    def __getitem__(self, i):
        rng = random.Random(self.seed * 7_000_003 + i)
        if self.reals and rng.random() < self.share:
            image = Image.open(self.reals[rng.randrange(len(self.reals))]["image"]).convert("RGB")
            pair = pseudo_fake(image, rng) if self.degrade_region else (image, Image.new("L", image.size, 0))
            return to_tensors(*augment(*pair, self.size, rng))
        return super().__getitem__(i)


# --------------------------------------------------------------------------- run

def blend(params: list, anchor: list, trained: list, names: list, alpha: float) -> None:
    """``anchor + alpha (trained - anchor)``; the side path has no anchor, only its zero-initialised output scales."""
    with torch.no_grad():
        for p, a, t, name in zip(params, anchor, trained, names):
            p.copy_(t if name.startswith("relative.reduce") else torch.lerp(a, t, alpha))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--source", required=True, choices=GENERATORS)
    ap.add_argument("--root", default="/content/face")
    ap.add_argument("--out", default="/content/out")
    ap.add_argument("--relative", action="store_true")
    ap.add_argument("--dsu", type=float, default=0.0)
    ap.add_argument("--erase", type=float, default=0.0, help="dominant-cue erasure probability")
    ap.add_argument("--erase-k", type=int, default=0, help="erase the top K difference directions, not the mean one")
    ap.add_argument("--channel-drop", type=float, default=0.0, help="control: drop token channels at this rate")
    ap.add_argument("--dilute", type=float, default=0.0, help="evidence dilution probability")
    ap.add_argument("--dilute-low", type=float, default=0.3, help="smallest share of a forged token kept")
    ap.add_argument("--pos-weight", type=float, default=1.5)
    ap.add_argument("--calib", action="store_true", help="also score label-free cuts on the final model")
    ap.add_argument("--erase-random", action="store_true", help="control: erase a fixed random direction")
    ap.add_argument("--selfblend", type=float, default=0.0)
    ap.add_argument("--reals", type=float, default=0.0)
    ap.add_argument("--steps", type=int, default=900)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--eval-batch", type=int, default=32)
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--gt-size", type=int, default=256)
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.5, 0.75, 1.0])
    ap.add_argument("--checkpoints", type=int, nargs="*", default=[300, 600], help="steps also scored on valid")
    ap.add_argument("--valid-images", type=int, default=300)
    ap.add_argument("--init", default=probe.SPECIALIST)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lora-lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save", action="store_true", help="also write a full checkpoint.pt, blended at the last --alphas value")
    ap.add_argument("--splits", nargs="+", default=["valid", "test"], choices=["valid", "test"])
    ap.add_argument("--load", default=None, help="score a saved trainable.pt instead of training")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    folder = os.path.join(args.out, args.run)
    os.makedirs(folder, exist_ok=True)
    model, config = probe.build(args.init, lora=True)
    if args.relative:
        attach_relative(model)
    if args.dsu:
        attach_dsu(model, args.dsu)
    eraser = Eraser(model, args.erase, args.erase_random, args.erase_k) if args.erase else None
    if args.channel_drop:
        attach_channel_drop(model, args.channel_drop)
    diluter = Diluter(model, args.dilute, args.dilute_low) if args.dilute else None
    model.cuda()

    pool = probe.load_rows(args.root, f"dolos:train:celebahq/{args.source}")
    reals = probe.load_rows(args.root, "dolos:train:celebahq/real") if args.selfblend or args.reals else []
    splits = {}
    for split in ("valid", "test"):
        for gen in GENERATORS:
            rows = probe.load_rows(args.root, f"dolos:{split}:celebahq/{gen}")
            if split == "valid" and len(rows) > args.valid_images:
                rows = random.Random(0).sample(rows, args.valid_images)
            splits[split, gen] = rows
    print(f"train {len(pool)} reals {len(reals)} " + " ".join(f"{s}/{g}={len(r)}" for (s, g), r in splits.items()), flush=True)

    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    names, params = [n for n, _ in named], [p for _, p in named]
    anchor = [p.detach().clone() for p in params]
    lora = [p for n, p in named if n.endswith(("lora_A", "lora_B"))]
    head = [p for n, p in named if not n.endswith(("lora_A", "lora_B"))]
    print(f"trainable: lora {sum(p.numel() for p in lora) / 1e6:.2f}M head {sum(p.numel() for p in head) / 1e6:.2f}M", flush=True)
    opt = torch.optim.AdamW([{"params": lora, "lr": args.lora_lr}, {"params": head, "lr": args.lr}],
                            weight_decay=0.05, fused=True)
    warm = max(1, min(200, args.steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                              0.02 + 0.49 * (1 + math.cos(math.pi * (s - warm) / max(1, args.steps - warm))))
    dtype = probe.amp_dtype()
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16, init_scale=2.0 ** 12)
    ema = [p.detach().clone() for p in params]
    if args.load:
        saved = torch.load(args.load, map_location="cpu", weights_only=True)
        if "model_state_dict" in saved:  # a full checkpoint, e.g. one written by probe.py
            saved = {n: saved["model_state_dict"][n] for n in names if n in saved["model_state_dict"]}
        if set(saved) != set(names):
            raise SystemExit("--load does not match the model: check the attachment flags")
        ema = [saved[n].to(p.device, p.dtype) for n, p in zip(names, params)]
        args.steps = 0
    loader = [] if args.load else DataLoader(TrainMixed([pool], args.size, args.steps * args.batch, args.seed, reals, args.selfblend or args.reals,
                                                   degrade_region=bool(args.selfblend)),
                        batch_size=args.batch, num_workers=args.workers, pin_memory=True, prefetch_factor=4)
    result = {"args": vars(args), "gpu": torch.cuda.get_device_name(), "valid": {}, "test": {}}
    arrays = {}

    def evaluate(split: str, key: str) -> None:
        cell = {}
        for gen in GENERATORS:
            rows = splits[split, gen]
            raw = probe.score(model, rows, args.size, args.gt_size, args.eval_batch, args.workers)
            cell[gen] = probe.summarise(rows, raw)
            if split == "test":
                arrays.update({f"{key}|{gen}|{k}": raw[k].astype(np.float32) for k in ("tp", "fp", "fn")})
        result[split][key] = cell
        print(f"{split.upper()} {args.run} {key}: " + " ".join(f"{g}={cell[g]['iou']:.4f}" for g in GENERATORS), flush=True)
        with open(os.path.join(folder, "result.json"), "w") as f:
            json.dump(result, f, indent=1)

    start, seen = time.time(), 0.0
    model.train()
    model.input_size = None
    for step, (x, y) in enumerate(loader, 1):
        if eraser:
            eraser.mask = y.cuda(non_blocking=True)
        if diluter:
            diluter.new_batch(y.cuda(non_blocking=True))
        with torch.autocast("cuda", dtype=dtype):
            logits = model(x.cuda(non_blocking=True))
        loss = loss_fn(logits, y.cuda(non_blocking=True), pos_weight=args.pos_weight)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        with torch.no_grad():
            torch._foreach_lerp_(ema, [p.detach() for p in params], 1 - min(0.995, step / (step + 10)))
        seen += float(loss.detach())
        if step % 100 == 0:
            print(f"step {step}/{args.steps} loss {seen / 100:.4f} {step * args.batch / (time.time() - start):.1f} img/s", flush=True)
            seen = 0.0
        if step in args.checkpoints and step < args.steps:
            keep = [p.detach().clone() for p in params]
            with torch.no_grad():
                torch._foreach_copy_(params, ema)
            evaluate("valid", f"step{step}_a1")
            with torch.no_grad():
                torch._foreach_copy_(params, keep)
            model.train()
            model.input_size = None
    result["train_minutes"] = (time.time() - start) / 60
    if not args.load:
        torch.save({n: e.cpu() for n, e in zip(names, ema)}, os.path.join(folder, "trainable.pt"))

    for alpha in args.alphas:
        blend(params, anchor, ema, names, alpha)
        for split in args.splits:
            evaluate(split, f"step{args.steps}_a{alpha:g}")
    np.savez_compressed(os.path.join(folder, "per_image.npz"), **arrays)
    if args.calib:
        sample = random.Random(5).sample(pool, min(600, len(pool)))
        area = float(np.mean([np.asarray(probe.open_pair(r)[1].resize((args.gt_size,) * 2)).mean() / 255 for r in sample]))
        result["calib"] = {"source_area": area}
        for split in args.splits:
            result["calib"][split] = {gen: calibrated(model, splits[split, gen], args.size, args.gt_size, args.eval_batch,
                                                      args.workers, area) for gen in GENERATORS}
            for gen, cell in result["calib"][split].items():
                print(f"CALIB {args.run} {split} {gen} " + " ".join(f"{k}={v:.4f}" for k, v in cell.items()), flush=True)
        with open(os.path.join(folder, "result.json"), "w") as f:
            json.dump(result, f, indent=1)
    if args.save:
        blend(params, anchor, ema, names, args.alphas[-1])
        state = {k: v.cpu() for k, v in getattr(model, "slim_state_dict", model.state_dict)().items()}
        torch.save({"config": config, "model_state_dict": state,
                    "attachments": {"relative": args.relative}}, os.path.join(folder, "checkpoint.pt"))
    print(f"RUN_DONE {args.run}", flush=True)


if __name__ == "__main__":
    main()
