#!/usr/bin/env python
"""Fine-tune a ``dino_lora`` localizer on one face benchmark split and score it with that benchmark's metrics.

A data spec is ``name[:split[:group,group]]`` over the ``index.jsonl`` files of ``prep_data.py``; groups match
exactly. ``--steps 0`` scores the starting checkpoint unchanged (zero-shot)::

    python scripts/face/probe.py --run dolos_ldm --train dolos:train:celebahq/ldm --steps 1200 \
        --val dolos:valid:celebahq/ldm --test dolos:test:celebahq/ldm dolos:test:celebahq/lama

Masks are compared at ``--gt-size`` (square), predictions resized bilinearly, threshold 0.5. Per-image pixel
counts are stored, so both the mean of per-image scores and the pooled score are reported.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFile
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from train_specialist import augment, loss_fn, to_tensors  # noqa: E402

from sid_unet.models.unet import build_model  # noqa: E402
from sid_unet.utils.config import ConfigDict, load_config  # noqa: E402

ImageFile.LOAD_TRUNCATED_IMAGES = True
SPECIALIST = "hf://KhangTruong/focal-v6-specialist:vitl_lora_512/checkpoint_best.pt"


def load_rows(root: str, spec: str) -> list:
    name, split, groups = (spec.split(":") + [None, None])[:3]
    with open(os.path.join(root, name, "index.jsonl")) as f:
        rows = [json.loads(line) for line in f]
    wanted = groups.split(",") if groups else None
    out = [r for r in rows if (not split or r["split"] == split)
           and (not wanted or r["group"] in wanted)]
    if not out:
        raise SystemExit(f"no rows for {spec}; groups are {sorted({(r['split'], r['group']) for r in rows})}")
    return sorted(out, key=lambda r: r["image"])


def open_pair(row: dict):
    image = Image.open(row["image"]).convert("RGB")
    if row["mask"] is None:
        return image, Image.new("L", image.size, 0)
    if row["mask"] == "full":
        return image, Image.new("L", image.size, 255)
    mask = np.asarray(Image.open(row["mask"]).convert("L")) >= 128
    mask = Image.fromarray(((~mask if row["invert"] else mask) * 255).astype(np.uint8))
    if mask.size != image.size:
        mask = mask.resize(image.size, Image.NEAREST)
    return image, mask


class Train(Dataset):
    """Random draws; with several pools (one per ``--train`` spec) each pool is equally likely."""

    def __init__(self, pools, size, length, seed):
        self.pools, self.size, self.length, self.seed = pools, size, length, seed

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        rng = random.Random(self.seed * 1_000_003 + i)
        for _ in range(20):
            rows = self.pools[rng.randrange(len(self.pools))] if len(self.pools) > 1 else self.pools[0]
            try:
                return to_tensors(*augment(*open_pair(rows[rng.randrange(len(rows))]), self.size, rng))
            except (OSError, ValueError):
                continue
        raise RuntimeError("twenty unreadable training images in a row")


class Test(Dataset):
    def __init__(self, rows, size, gt_size):
        self.rows, self.size, self.gt_size = rows, size, gt_size

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        image, mask = open_pair(self.rows[i])
        x, _ = to_tensors(image.resize((self.size, self.size), Image.BILINEAR), mask.resize((8, 8)))
        y = mask.resize((self.gt_size, self.gt_size), Image.BILINEAR if mask.size != (self.gt_size,) * 2 else Image.NEAREST)
        return x, torch.from_numpy(np.array(y) >= 128), i


def amp_dtype():
    return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16


@torch.inference_mode()
def score(model, rows, size, gt_size, batch, workers) -> dict:
    """Per-image arrays: tp, fp, fn, predicted area, and two image-level scores."""
    model.eval()
    model.input_size = size
    out = {k: np.zeros(len(rows)) for k in ("tp", "fp", "fn", "area", "top", "mean")}
    loader = DataLoader(Test(rows, size, gt_size), batch_size=batch, num_workers=workers, pin_memory=True)
    for x, y, idx in loader:
        with torch.autocast("cuda", dtype=amp_dtype()):
            logits = model(x.cuda(non_blocking=True))
        prob = torch.sigmoid(logits.float())
        if prob.shape[-1] != gt_size:
            prob = F.interpolate(prob, size=(gt_size, gt_size), mode="bilinear", align_corners=False)
        prob = prob.flatten(1)
        pred, gt = prob > 0.5, y.cuda().flatten(1)
        i = idx.numpy()
        out["tp"][i] = (pred & gt).sum(1).cpu().numpy()
        out["fp"][i] = (pred & ~gt).sum(1).cpu().numpy()
        out["fn"][i] = (~pred & gt).sum(1).cpu().numpy()
        out["area"][i] = pred.float().mean(1).cpu().numpy()
        out["top"][i] = prob.topk(max(1, prob.shape[1] // 100), dim=1).values.mean(1).cpu().numpy()
        out["mean"][i] = prob.mean(1).cpu().numpy()
    return out


def auc(scores: np.ndarray, label: np.ndarray) -> float:
    order = np.argsort(scores, kind="mergesort")
    values, inverse, count = np.unique(scores[order], return_inverse=True, return_counts=True)
    rank = (np.cumsum(count) - (count - 1) / 2)[inverse]  # average rank over ties
    pos = label[order]
    n, m = pos.sum(), (~pos).sum()
    return float((rank[pos].sum() - n * (n + 1) / 2) / (n * m))


def summarise(rows: list, raw: dict) -> dict:
    fake = np.array([r["fake"] for r in rows])
    tp, fp, fn = raw["tp"], raw["fp"], raw["fn"]
    union = tp + fp + fn
    iou = np.where(union > 0, tp / np.maximum(union, 1), 1.0)
    f1 = np.where(union > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 1.0)
    out = {"n": len(rows), "n_fake": int(fake.sum())}
    if fake.any():
        t, p, n = tp[fake].sum(), fp[fake].sum(), fn[fake].sum()
        out.update(iou=float(iou[fake].mean()), f1=float(f1[fake].mean()),
                   pooled_iou=float(t / max(t + p + n, 1)), pooled_f1=float(2 * t / max(2 * t + p + n, 1)),
                   precision=float(np.mean(tp[fake] / np.maximum(tp[fake] + fp[fake], 1))),
                   recall=float(np.mean(tp[fake] / np.maximum(tp[fake] + fn[fake], 1))))
    if (~fake).any():
        out["real_fpr_1pct"] = float((raw["area"][~fake] > 0.01).mean())
        out["all_pooled_iou"] = float(tp.sum() / max(union.sum(), 1))
    if fake.any() and (~fake).any():
        out["auc_top"], out["auc_mean"] = auc(raw["top"], fake), auc(raw["mean"], fake)
        out["acc_top"] = float(((raw["top"] > 0.5) == fake).mean())
        out["ddl_overall"] = (out["auc_top"] + out["f1"] + out["iou"]) / 3
    if any("shared_source" in r for r in rows):
        keep = fake & ~np.array([bool(r.get("shared_source")) for r in rows])
        if keep.any() and keep.sum() < fake.sum():
            out.update(n_unshared=int(keep.sum()), iou_unshared=float(iou[keep].mean()), f1_unshared=float(f1[keep].mean()))
    groups = sorted({r["group"] for r in rows})
    if len(groups) > 1:
        g = np.array([r["group"] for r in rows])
        out["group_iou"] = {name: round(float(iou[(g == name) & fake].mean()), 4) for name in groups if ((g == name) & fake).any()}
    return out


def build(init: str, lora: bool):
    """The specialist checkpoint as warm start, or (``init=pretrained``) DINOv3 with an untrained decoder."""
    if init == "pretrained":
        cfg = load_config(os.path.join(os.path.dirname(__file__), "..", "..", "configs/experiments/dino_lora/dinov3l_mix.yaml"))
        config = cfg.to_dict()
        state = None
    else:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(*init[5:].split(":", 1)) if init.startswith("hf://") else init
        saved = torch.load(path, map_location="cpu", weights_only=False)
        config, state = saved["config"], saved["model_state_dict"]
    config = copy.deepcopy(config)
    config["model"]["input_size"] = None
    if not lora:
        config["model"]["lora_r"] = 0
    model = build_model(ConfigDict(config))
    if state is not None:
        if not lora:
            state = {k: v for k, v in state.items() if "lora_" not in k and "parametrizations" not in k}
        missing, unexpected = model.load_state_dict(state, strict=False)
        trained = {n for n, p in model.named_parameters() if p.requires_grad}
        lost = sorted(trained & set(missing))
        if lost or (unexpected and lora):
            raise SystemExit(f"checkpoint does not fit: missing trainable {lost[:5]}, unexpected {unexpected[:5]}")
    return model, config


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--root", default="/content/face")
    ap.add_argument("--out", default="/content/out")
    ap.add_argument("--train", nargs="*", default=[])
    ap.add_argument("--val", default=None)
    ap.add_argument("--test", nargs="+", required=True)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--eval-batch", type=int, default=32)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--eval-size", type=int, default=None)
    ap.add_argument("--gt-size", type=int, default=256)
    ap.add_argument("--eval-every", type=int, default=400)
    ap.add_argument("--val-images", type=int, default=600)
    ap.add_argument("--max-test", type=int, default=0, help="seeded subsample of each test spec (0 = all)")
    ap.add_argument("--init", default=SPECIALIST)
    ap.add_argument("--frozen", action="store_true", help="no LoRA: only the decoder trains")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lora-lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    folder = os.path.join(args.out, args.run)
    os.makedirs(folder, exist_ok=True)
    eval_size = args.eval_size or args.size
    model, config = build(args.init, lora=not args.frozen)
    model.cuda()
    history, result = [], {"args": vars(args), "gpu": torch.cuda.get_device_name()}

    if args.steps:
        pools = [load_rows(args.root, spec) for spec in args.train]
        val = load_rows(args.root, args.val) if args.val else []
        random.Random(0).shuffle(val)
        val = val[:args.val_images]
        print(f"train rows {[len(p) for p in pools]} val rows {len(val)}", flush=True)
        named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        lora = [p for n, p in named if n.endswith(("lora_A", "lora_B"))]
        head = [p for n, p in named if not n.endswith(("lora_A", "lora_B"))]
        print(f"trainable: lora {sum(p.numel() for p in lora) / 1e6:.2f}M head {sum(p.numel() for p in head) / 1e6:.2f}M", flush=True)
        groups = [{"params": p, "lr": lr} for p, lr in ((lora, args.lora_lr), (head, args.lr)) if p]
        opt = torch.optim.AdamW(groups, weight_decay=0.05, fused=True)
        warm = min(200, args.steps // 10)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                                  0.02 + 0.49 * (1 + math.cos(math.pi * (s - warm) / max(1, args.steps - warm))))
        dtype = amp_dtype()
        scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16, init_scale=2.0 ** 12)
        ema = copy.deepcopy([p.detach() for _, p in named])
        loader = DataLoader(Train(pools, args.size, args.steps * args.batch, args.seed), batch_size=args.batch,
                            num_workers=args.workers, pin_memory=True, prefetch_factor=4)
        start, seen = time.time(), 0.0
        model.train()
        model.input_size = None
        for step, (x, y) in enumerate(loader, 1):
            with torch.autocast("cuda", dtype=dtype):
                logits = model(x.cuda(non_blocking=True))
            loss = loss_fn(logits, y.cuda(non_blocking=True), pos_weight=1.5)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([p for _, p in named], 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            decay = min(0.995, step / (step + 10))
            with torch.no_grad():
                torch._foreach_lerp_(ema, [p.detach() for _, p in named], 1 - decay)
            seen += float(loss.detach())
            if step % 100 == 0:
                print(f"step {step}/{args.steps} loss {seen / 100:.4f} {step * args.batch / (time.time() - start):.1f} img/s", flush=True)
                seen = 0.0
            if val and (step % args.eval_every == 0 or step == args.steps):
                keep = [p.detach().clone() for _, p in named]
                with torch.no_grad():
                    torch._foreach_copy_([p for _, p in named], ema)
                s = summarise(val, score(model, val, eval_size, args.gt_size, args.eval_batch, args.workers))
                history.append({"step": step, **s})
                print(f"val step {step} iou {s.get('iou', float('nan')):.4f} f1 {s.get('f1', float('nan')):.4f}", flush=True)
                with torch.no_grad():
                    torch._foreach_copy_([p for _, p in named], keep)
                model.train()
                model.input_size = None
        with torch.no_grad():
            torch._foreach_copy_([p for _, p in named], ema)
        state = {k: v.cpu() for k, v in getattr(model, "slim_state_dict", model.state_dict)().items()}
        torch.save({"config": config, "model_state_dict": state}, os.path.join(folder, "checkpoint.pt"))
        result["train_minutes"] = (time.time() - start) / 60

    result["history"], result["test"] = history, {}
    arrays = {}
    for spec in args.test:
        rows = load_rows(args.root, spec)
        if args.max_test and len(rows) > args.max_test:
            rows = random.Random(0).sample(rows, args.max_test)
        t = time.time()
        raw = score(model, rows, eval_size, args.gt_size, args.eval_batch, args.workers)
        result["test"][spec] = summarise(rows, raw)
        print(f"TEST {args.run} {spec} ({(time.time() - t) / 60:.1f} min): {json.dumps(result['test'][spec])}", flush=True)
        key = spec.replace("/", "-")
        arrays.update({f"{key}|{k}": v.astype(np.float32) for k, v in raw.items()})
        arrays[f"{key}|image"] = np.array([r["image"] for r in rows])
        with open(os.path.join(folder, "result.json"), "w") as f:
            json.dump(result, f, indent=1)
    np.savez_compressed(os.path.join(folder, "per_image.npz"), **arrays)
    print(f"RUN_DONE {args.run}", flush=True)


if __name__ == "__main__":
    main()
