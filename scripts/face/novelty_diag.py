#!/usr/bin/env python
"""Why does Dolos cross-generator localization fail, and is there a cue that survives it? (valid split only)

``maps``     probability maps of the unchanged specialist and of every trained run found in ``--runs``:
             per image pixel AUROC, IoU at 0.5 and at its best cut, probability inside and outside the edit.
``pairs``    fake against its authentic original (same file name): does the generator touch pixels outside the edit?
``mine``     kill test, per unseen (source, target): a linear probe on the source model's own backbone tokens,
             fitted on its confident predictions over the whole unlabeled target set (and, as the boring
             baseline, per image). ``oracle`` fits it on true labels of half the set: what is linearly there.
``normal``   kill test, generator-free: per-position Mahalanobis distance from authentic aligned faces.
``swap``     kill test, inference only: placebo-controlled transplant of test cells into authentic donor faces.
``selfcal``  kill test, inference only: the cut chosen on degraded regions of the same picture.
``readout``  kill test: linear directions of the source-adapted tokens, one after another, and which of them
             also separate pseudo-fakes; scored on every generator.
``context``  kill test, generator-free: how well each token of the frozen backbone is predicted from a picture
             in which that token's block is blanked. Forgeries too predictable or too surprising?

    python scripts/face/novelty_diag.py --root /tmp/face --runs /tmp/out --out /tmp/diag --stages pairs maps mine

A run is a folder ``<source>_<base|sbi>_s<seed>`` with ``trainable.pt`` (from ``adapt.py``).
"""
from __future__ import annotations

import argparse
import glob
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
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import probe  # noqa: E402  (also puts scripts/ on the path)
from train_specialist import to_tensors  # noqa: E402

GENERATORS = ("ldm", "lama", "pluralistic", "repaint-p2-9k")
SIZE, GT = 384, 256
CUTS = (0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)


def valid_rows(root: str, gen: str, n: int) -> list:
    rows = probe.load_rows(root, f"dolos:valid:celebahq/{gen}")
    return random.Random(0).sample(rows, n) if len(rows) > n else rows  # the images adapt.py scores


def load_batch(rows: list):
    xs, ys = [], []
    for row in rows:
        image, mask = probe.open_pair(row)
        xs.append(to_tensors(image.resize((SIZE, SIZE), Image.BILINEAR), mask.resize((8, 8)))[0])
        ys.append(torch.from_numpy(np.array(mask.resize((GT, GT), Image.BILINEAR)) >= 128))
    return torch.stack(xs).cuda(), torch.stack(ys).cuda()


def batches(rows: list, size: int = 16):
    for i in range(0, len(rows), size):
        yield load_batch(rows[i:i + size])


def autocast():
    return torch.autocast("cuda", dtype=probe.amp_dtype())


# --------------------------------------------------------------------------- scoring

def auroc(score: torch.Tensor, gt: torch.Tensor) -> np.ndarray:
    """Per-image pixel AUROC (ties broken arbitrarily); NaN when a class is absent."""
    s, y = score.flatten(1).float(), gt.flatten(1)
    rank = torch.empty_like(s)
    rank.scatter_(1, s.argsort(1), torch.arange(1, s.shape[1] + 1, device=s.device, dtype=s.dtype).expand_as(s))
    n = y.sum(1).float()
    m = y.shape[1] - n
    out = ((rank * y).sum(1) - n * (n + 1) / 2) / (n * m)
    return out.cpu().numpy()


def iou_at(prob: torch.Tensor, gt: torch.Tensor, cut: float) -> torch.Tensor:
    pred = prob.flatten(1) > cut
    y = gt.flatten(1)
    union = (pred | y).sum(1)
    return torch.where(union > 0, (pred & y).sum(1) / union.clamp(min=1), torch.ones_like(union, dtype=torch.float))


class Scores:
    def __init__(self):
        self.auc, self.iou, self.inside, self.outside = [], [], [], []

    def add(self, prob: torch.Tensor, gt: torch.Tensor) -> None:
        self.auc.append(auroc(prob, gt))
        self.iou.append(torch.stack([iou_at(prob, gt, c) for c in CUTS], 1).cpu().numpy())
        y = gt.flatten(1).float()
        p = prob.flatten(1)
        self.inside.append(((p * y).sum(1) / y.sum(1).clamp(min=1)).cpu().numpy())
        self.outside.append(((p * (1 - y)).sum(1) / (1 - y).sum(1).clamp(min=1)).cpu().numpy())

    def summary(self) -> dict:
        iou = np.concatenate(self.iou)
        cell = iou.mean(0)
        return {"auc": float(np.nanmean(np.concatenate(self.auc))), "iou": float(cell[CUTS.index(0.5)]),
                "iou_best_cell_cut": float(cell.max()), "best_cut": CUTS[int(cell.argmax())],
                "iou_best_image_cut": float(iou.max(1).mean()),
                "p_inside": float(np.concatenate(self.inside).mean()),
                "p_outside": float(np.concatenate(self.outside).mean())}


def save(out: str, name: str, result: dict) -> None:
    path = os.path.join(out, name + ".json")
    with open(path + ".tmp", "w") as f:
        json.dump(result, f, indent=1)
    os.replace(path + ".tmp", path)


# --------------------------------------------------------------------------- models

class Bank:
    """The specialist, with the trainable weights of any run swapped in."""

    def __init__(self, runs: str):
        self.model, _ = probe.build(probe.SPECIALIST, lora=True)
        self.model.cuda().eval()
        self.model.input_size = SIZE
        self.named = [(n, p) for n, p in self.model.named_parameters() if p.requires_grad]
        self.anchor = [p.detach().clone() for _, p in self.named]
        self.runs = {os.path.basename(os.path.dirname(f)): f for f in sorted(glob.glob(os.path.join(runs, "*", "trainable.pt")))}

    def use(self, name: str) -> None:
        """``zero`` or a run name; pseudo-fake runs are blended at 0.75 as in the adaptation study."""
        with torch.no_grad():
            if name == "zero":
                for (_, p), a in zip(self.named, self.anchor):
                    p.copy_(a)
                return
            saved = torch.load(self.runs[name], map_location="cuda", weights_only=True)
            alpha = 0.75 if "_sbi_" in name else 1.0
            for (n, p), a in zip(self.named, self.anchor):
                p.copy_(torch.lerp(a, saved[n].to(p.dtype), alpha))

    @torch.inference_mode()
    def prob(self, x: torch.Tensor) -> torch.Tensor:
        with autocast():
            logits = self.model(x)
        return F.interpolate(torch.sigmoid(logits.float()), (GT, GT), mode="bilinear", align_corners=False)[:, 0]

    @torch.inference_mode()
    def tokens(self, x: torch.Tensor) -> torch.Tensor:
        """Last tapped backbone layer of the current weights, [B, H, W, C]."""
        with autocast():
            feats = self.model.backbone.forward_intermediates(
                x, indices=self.model.layer_indices[-1:], output_fmt="NCHW", intermediates_only=True, norm=True)
        return feats[0].float().permute(0, 2, 3, 1)


# --------------------------------------------------------------------------- stages

def stage_maps(bank: Bank, args) -> None:
    result = {}
    for name in ["zero"] + list(bank.runs):
        bank.use(name)
        for gen in GENERATORS:
            scores = Scores()
            for x, y in batches(valid_rows(args.root, gen, args.images)):
                scores.add(bank.prob(x), y)
            result[f"{name}|{gen}"] = scores.summary()
            print("maps", name, gen, {k: round(v, 3) for k, v in result[f"{name}|{gen}"].items()}, flush=True)
            save(args.out, "maps", result)


def stage_pairs(args) -> None:
    index = {}
    with open(os.path.join(args.root, "dolos", "index.jsonl")) as f:
        for line in f:
            row = json.loads(line)
            if row["group"] == "celebahq/real":
                index[os.path.splitext(os.path.basename(row["image"]))[0]] = row["image"]
    result = {}
    for gen in GENERATORS:
        inside, outside, seam, found, size = [], [], [], 0, None
        for row in valid_rows(args.root, gen, args.images):
            stem = os.path.splitext(os.path.basename(row["image"]))[0]
            if stem not in index:
                continue
            image, mask = probe.open_pair(row)
            real = Image.open(index[stem]).convert("RGB")
            size = image.size
            if real.size != image.size:
                real = real.resize(image.size, Image.BICUBIC)
            diff = np.abs(np.asarray(image, np.float32) - np.asarray(real, np.float32)).mean(2)
            m = np.asarray(mask) >= 128
            found += 1
            if m.any():
                inside.append(diff[m].mean())
            if (~m).any():
                outside.append(diff[~m].mean())
                seam.append(float((diff[~m] < 0.5).mean()))
        result[gen] = {"pairs": found, "size": size, "diff_inside": float(np.mean(inside)) if inside else None,
                       "diff_outside": float(np.mean(outside)) if outside else None,
                       "outside_untouched_share": float(np.mean(seam)) if seam else None}
        print("pairs", gen, result[gen], flush=True)
    save(args.out, "pairs", result)


def collect(bank: Bank, rows: list):
    """Tokens [N, h, w, C] (half, CPU), model probability maps [N, GT, GT] and truth."""
    tokens, probs, truth = [], [], []
    for x, y in batches(rows):
        tokens.append(bank.tokens(x).half().cpu())
        probs.append(bank.prob(x).half().cpu())
        truth.append(y.cpu())
    return torch.cat(tokens), torch.cat(probs), torch.cat(truth)


def fit_linear(x: torch.Tensor, y: torch.Tensor, steps: int = 200, decay: float = 1e-2) -> nn.Module:
    """Class-balanced logistic regression on standardised features."""
    mean, std = x.mean(0), x.std(0) + 1e-4
    z = (x - mean) / std
    w = torch.zeros(x.shape[1], device=x.device, requires_grad=True)
    b = torch.zeros(1, device=x.device, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=steps, line_search_fn="strong_wolfe")
    weight = torch.where(y > 0.5, 0.5 / y.mean(), 0.5 / (1 - y.mean()))

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(z @ w + b, y, weight=weight) + decay * w.square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    w, b = w.detach(), b.detach()
    return lambda t: ((t - mean) / std) @ w + b


def score_tokens(predict, tokens: torch.Tensor, probs: torch.Tensor, truth: torch.Tensor, blend=(0.0, 0.5)) -> dict:
    """Score ``predict`` (tokens -> logits) alone and averaged with the model's probability."""
    scores = {b: Scores() for b in blend}
    for i in range(0, len(tokens), 16):
        t = tokens[i:i + 16].cuda().float()
        logit = predict(t.flatten(0, 2), i).view(t.shape[0], 1, t.shape[1], t.shape[2])
        logit = F.interpolate(logit, (GT, GT), mode="bilinear", align_corners=False)[:, 0]
        p, y = probs[i:i + 16].cuda().float(), truth[i:i + 16].cuda()
        for b in blend:
            scores[b].add((1 - b) * torch.sigmoid(logit) + b * p, y)
    return {f"blend{b:g}": scores[b].summary() for b in blend}


def pseudo_labels(probs: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """1 confident fake, 0 confident authentic, -1 unsure; per token."""
    p = F.adaptive_avg_pool2d(probs.cuda().float()[:, None], (h, w))[:, 0]
    return torch.where(p > 0.7, 1, torch.where(p < 0.1, 0, -1)).cpu()


def stage_mine(bank: Bank, args) -> None:
    result = {}
    for name in [n for n in bank.runs if n.endswith(f"_s{args.seed}")]:
        source = name.split("_")[0]
        bank.use(name)
        for gen in GENERATORS:
            if gen == source:
                continue
            tokens, probs, truth = collect(bank, valid_rows(args.root, gen, args.images))
            n, h, w, c = tokens.shape
            labels = pseudo_labels(probs, h, w)
            cell = {"pos_share": float((labels == 1).float().mean())}
            # the model itself
            base = Scores()
            for i in range(0, n, 16):
                base.add(probs[i:i + 16].cuda().float(), truth[i:i + 16].cuda())
            cell["model"] = base.summary()
            gen_rng = torch.Generator().manual_seed(0)

            def fit_on(flat_tokens, flat_labels, limit=200_000):
                keep = torch.nonzero(flat_labels >= 0)[:, 0]
                keep = keep[torch.randperm(len(keep), generator=gen_rng)[:limit]]
                return fit_linear(flat_tokens[keep].cuda().float(), flat_labels[keep].cuda().float())

            flat = tokens.reshape(n * h * w, c)
            if (labels == 1).sum() > 50:
                mined = fit_on(flat, labels.reshape(-1))
                cell["mine_set"] = score_tokens(lambda t, i: mined(t), tokens, probs, truth)
            # boring baseline: prototypes of this picture's own confident tokens
            proto_scores = Scores()
            for i in range(n):
                t = F.normalize(tokens[i].cuda().float().flatten(0, 1), dim=1)
                lab = labels[i].flatten().cuda()
                p = probs[i:i + 1].cuda().float()
                if (lab == 1).sum() >= 4 and (lab == 0).sum() >= 4:
                    fake, real = F.normalize(t[lab == 1].mean(0), dim=0), F.normalize(t[lab == 0].mean(0), dim=0)
                    q = torch.sigmoid(20 * (t @ fake - t @ real)).view(1, 1, h, w)
                    p = 0.5 * p + 0.5 * F.interpolate(q, (GT, GT), mode="bilinear", align_corners=False)[:, 0]
                proto_scores.add(p, truth[i:i + 1].cuda())
            cell["per_image_prototype"] = proto_scores.summary()
            # what is linearly present: true labels on even images, scored on odd ones
            true = (F.adaptive_avg_pool2d(truth.cuda().float()[:, None], (h, w))[:, 0] > 0.5).long().cpu()
            oracle = fit_on(tokens[0::2].reshape(-1, c), true[0::2].reshape(-1))
            cell["oracle_odd_half"] = score_tokens(lambda t, i: oracle(t), tokens[1::2], probs[1::2], truth[1::2])
            result[f"{name}|{gen}"] = cell
            brief = {k: (round(v["iou"], 3) if "iou" in v else {b: round(s["iou"], 3) for b, s in v.items()})
                     for k, v in cell.items() if isinstance(v, dict)}
            print("mine", name, "->", gen, "pos", round(cell["pos_share"], 3), brief, flush=True)
            save(args.out, "mine", result)


def plain_backbone():
    model, _ = probe.build(probe.SPECIALIST, lora=False)
    return model.backbone.cuda().eval(), model.layer_indices


@torch.inference_mode()
def layers(backbone, indices, x):
    with autocast():
        feats = backbone.forward_intermediates(x, indices=indices, output_fmt="NCHW", intermediates_only=True, norm=True)
    return [f.float() for f in feats]


def real_rows(args, split: str, n: int) -> list:
    rows = probe.load_rows(args.root, f"dolos:{split}:celebahq/real")
    random.Random(1).shuffle(rows)
    return rows[:n]


def token_scores(maps_fn, args, result: dict, tag: str) -> None:
    for gen in GENERATORS:
        scores = {}
        for x, y in batches(valid_rows(args.root, gen, args.images)):
            for key, m in maps_fn(x).items():
                up = F.interpolate(m[:, None], (GT, GT), mode="bilinear", align_corners=False)[:, 0]
                scores.setdefault(key, []).append(auroc(up, y))
        for key, values in scores.items():
            result[f"{key}|{gen}"] = float(np.nanmean(np.concatenate(values)))
        print(tag, gen, {k: round(result[f"{k}|{gen}"], 3) for k in scores}, flush=True)


def stage_normal(args) -> None:
    backbone, indices = plain_backbone()
    picks = [indices[1], indices[2], indices[3]]
    rng = torch.Generator(device="cuda").manual_seed(0)
    proj = [torch.randn(backbone.embed_dim, 96, device="cuda", generator=rng) / math.sqrt(96) for _ in picks]
    sums, outer, count = None, None, 0
    for x, _ in batches(real_rows(args, "train", args.reals)):
        feats = [torch.einsum("bchw,cd->bhwd", f, P) for f, P in zip(layers(backbone, picks, x), proj)]
        if sums is None:
            sums = [f.new_zeros(f.shape[1:]).double() for f in feats]
            outer = [f.new_zeros(f.shape[1:] + (96,)).double() for f in feats]
        for s, o, f in zip(sums, outer, feats):
            s += f.sum(0)
            o += torch.einsum("bhwi,bhwj->hwij", f, f).double()
        count += len(x)
    stats = []
    for s, o in zip(sums, outer):
        mean = s / count
        cov = o / count - mean[..., :, None] * mean[..., None, :]
        shared = cov.mean((0, 1))
        cov = 0.9 * cov + 0.1 * shared + 1e-3 * torch.eye(96, device="cuda", dtype=cov.dtype)
        # on CPU: the T4 image has no CUDA kernel for the batched solver
        stats.append((mean.float(), torch.linalg.inv(cov.cpu()).to(mean.device).float()))

    def maps_fn(x):
        out = {}
        for layer, f, P, (mean, precision) in zip(picks, layers(backbone, picks, x), proj, stats):
            d = torch.einsum("bchw,cd->bhwd", f, P) - mean
            out[f"normal_layer{layer}"] = torch.einsum("bhwi,hwij,bhwj->bhw", d, precision, d)
        return out

    result = {"reals": count}
    token_scores(maps_fn, args, result, "normal")
    save(args.out, "normal", result)


class Predictor(nn.Module):
    """Predicts the clean tokens from the tokens of a picture with blocks blanked."""

    def __init__(self, dim: int, grid: int, width: int = 384):
        super().__init__()
        self.inp = nn.Linear(dim, width)
        self.blank = nn.Parameter(torch.zeros(width))
        self.pos = nn.Parameter(torch.randn(grid * grid, width) * 0.02)
        layer = nn.TransformerEncoderLayer(width, 6, width * 4, 0.0, "gelu", batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, 4, enable_nested_tensor=False)
        self.out = nn.Linear(width, dim)

    def forward(self, tokens, mask):
        h = torch.where(mask[..., None], self.blank, self.inp(tokens)) + self.pos
        return self.out(self.body(h))


def stage_context(args) -> None:
    backbone, indices = plain_backbone()
    layer = [indices[1]]  # a middle layer: the last one already mixes in the whole picture
    patch = backbone.patch_embed.patch_size[0]
    grid, block = SIZE // patch, 2

    def blank(x, mask):
        up = mask.view(len(x), 1, grid, grid).repeat_interleave(patch, 2).repeat_interleave(patch, 3)
        return x * ~up  # zero is the mean colour after normalisation

    def tokens(x):
        return F.layer_norm(layers(backbone, layer, x)[0].flatten(2).transpose(1, 2), (backbone.embed_dim,))

    torch.manual_seed(0)
    predictor = Predictor(backbone.embed_dim, grid).cuda()
    opt = torch.optim.AdamW(predictor.parameters(), lr=4e-4, weight_decay=0.05)
    pool = real_rows(args, "train", 10 ** 9)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-4, total_steps=args.context_steps, pct_start=0.1)
    from torch.utils.data import DataLoader
    loader = DataLoader(probe.Train([pool], SIZE, args.context_steps * 32, 7), batch_size=32, num_workers=args.workers,
                        pin_memory=True)
    start = time.time()
    coarse = grid // block
    for step, (x, _) in enumerate(loader, 1):
        x = x.cuda(non_blocking=True)
        mask = (torch.rand(len(x), coarse, coarse, device="cuda") < 0.3)
        mask = mask.repeat_interleave(block, 1).repeat_interleave(block, 2).flatten(1)
        target, seen = tokens(x), tokens(blank(x, mask))
        with autocast():
            pred = predictor(seen.clone(), mask)
        error = 1 - F.cosine_similarity(pred.float(), target, dim=2)
        loss = (error * mask).sum() / mask.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 100 == 0:
            print(f"context step {step} loss {loss.item():.4f} {(time.time() - start) / 60:.1f} min", flush=True)
    predictor.eval()

    @torch.inference_mode()
    def surprise(x):
        """Every token is blanked exactly once, a quarter of the blocks at a time."""
        target = tokens(x)
        out = torch.zeros(len(x), grid * grid, device="cuda")
        yy, xx = torch.meshgrid(torch.arange(grid, device="cuda"), torch.arange(grid, device="cuda"), indexing="ij")
        for oy in (0, 1):
            for ox in (0, 1):
                mask = (((yy // block) % 2 == oy) & ((xx // block) % 2 == ox)).flatten().expand(len(x), -1)
                with autocast():
                    pred = predictor(tokens(blank(x, mask)), mask)
                out[mask] = (1 - F.cosine_similarity(pred.float(), target, dim=2))[mask]
        return out.view(len(x), grid, grid)

    # per-position normal level from authentic faces: aligned faces make eyes and hair hard to predict everywhere
    ref = torch.cat([surprise(x) for x, _ in batches(real_rows(args, "valid", 600))])
    mean, std = ref.mean(0), ref.std(0) + 1e-3

    def maps_fn(x):
        s = surprise(x)
        return {"surprise": s, "surprise_z": (s - mean) / std}

    result = {"steps": args.context_steps, "layer": layer[0]}
    token_scores(maps_fn, args, result, "context")
    save(args.out, "context", result)
    torch.save(predictor.state_dict(), os.path.join(args.out, "predictor.pt"))


# --------------------------------------------------------------------------- test-time interventions

def cell_patterns(cells: int = 8) -> torch.Tensor:
    """Four masks [4, 1, SIZE, SIZE] of non-adjacent square cells that together cover the picture once."""
    side = SIZE // cells
    out = torch.zeros(4, 1, SIZE, SIZE, dtype=torch.bool)
    for y in range(cells):
        for x in range(cells):
            out[(y % 2) * 2 + x % 2, 0, y * side:(y + 1) * side, x * side:(x + 1) * side] = True
    return out


def stage_swap(bank: Bank, args) -> None:
    """Placebo-controlled transplant: cells of the test picture are pasted into an authentic donor face and the
    model is read inside them; the same cells of another authentic face give the placebo (paste seam, position).
    Evidence = test - placebo, so only what travels with the pixels counts."""
    patterns = cell_patterns().cuda()
    keep = F.interpolate(patterns.float(), (GT, GT), mode="nearest")[:, 0].bool()
    reals = real_rows(args, "valid", 10 ** 9)
    result = {}
    for name in [n for n in bank.runs if n.endswith(f"_s{args.seed}")]:
        source = name.split("_")[0]
        bank.use(name)
        for gen in GENERATORS:
            rows = valid_rows(args.root, gen, args.images)
            rng = random.Random(3)
            scores = {k: Scores() for k in ("model", "transplant", "evidence", "evidence_blend")}
            for i in range(0, len(rows), 8):
                x, y = load_batch(rows[i:i + 8])
                donor = load_batch(rng.sample(reals, len(x)))[0]
                control = load_batch(rng.sample(reals, len(x)))[0]
                test, placebo = torch.zeros_like(y, dtype=torch.float), torch.zeros_like(y, dtype=torch.float)
                for pattern, inside in zip(patterns, keep):
                    test[:, inside] = bank.prob(torch.where(pattern, x, donor))[:, inside]
                    placebo[:, inside] = bank.prob(torch.where(pattern, control, donor))[:, inside]
                prob = bank.prob(x)
                evidence = (test - placebo).clamp(min=0)
                for key, value in (("model", prob), ("transplant", test), ("evidence", evidence),
                                   ("evidence_blend", 0.5 * prob + 0.5 * evidence)):
                    scores[key].add(value, y)
            result[f"{name}|{gen}"] = {k: v.summary() for k, v in scores.items()}
            print("swap", name, gen, {k: (round(v["iou"], 3), round(v["auc"], 3)) for k, v in result[f"{name}|{gen}"].items()},
                  flush=True)
            save(args.out, "swap", result)


def stage_selfcal(bank: Bank, args) -> None:
    """Each test picture carries its own calibration set: regions of it are degraded (answer known), and the cut
    that best recovers them is applied to the untouched picture."""
    import adapt  # pseudo-fake synthesis of the adaptation study

    result = {}
    for name in [n for n in bank.runs if n.endswith(f"_s{args.seed}")]:
        source = name.split("_")[0]
        bank.use(name)
        for gen in GENERATORS:
            rows = valid_rows(args.root, gen, args.images)
            rng = random.Random(5)
            iou = {k: [] for k in ("fixed", "selfcal", "halfway", "best")}
            chosen = []
            for row in rows:
                image = Image.open(row["image"]).convert("RGB")
                forged = [adapt.pseudo_fake(image, rng) for _ in range(args.forgeries)]
                x, y = load_batch([row])
                xs = torch.stack([to_tensors(a.resize((SIZE, SIZE), Image.BILINEAR), m.resize((8, 8)))[0] for a, m in forged]).cuda()
                ys = torch.stack([torch.from_numpy(np.array(m.resize((GT, GT), Image.BILINEAR)) >= 128) for _, m in forged]).cuda()
                probs = bank.prob(torch.cat([x, xs]))
                own = torch.stack([iou_at(probs[1:], ys, c) for c in CUTS], 1).mean(0)
                cut = CUTS[int(own.argmax())] if own.max() > 0.1 else 0.5
                chosen.append(cut)
                every = [float(iou_at(probs[:1], y, c)) for c in CUTS]
                iou["fixed"].append(every[CUTS.index(0.5)])
                iou["selfcal"].append(every[CUTS.index(cut)])
                middle = min(CUTS, key=lambda c: abs(c - (cut + 0.5) / 2))
                iou["halfway"].append(every[CUTS.index(middle)])
                iou["best"].append(max(every))
            cell = {k: float(np.mean(v)) for k, v in iou.items()}
            cell["mean_cut"] = float(np.mean(chosen))
            result[f"{name}|{gen}"] = cell
            print("selfcal", name, gen, {k: round(v, 3) for k, v in cell.items()}, flush=True)
            save(args.out, "selfcal", result)


# --------------------------------------------------------------------------- which directions travel

@torch.inference_mode()
def two_layer_tokens(bank: Bank, x: torch.Tensor) -> torch.Tensor:
    """Middle and last tapped layers of the current weights, [B, h, w, 2C]."""
    idx = [bank.model.layer_indices[1], bank.model.layer_indices[-1]]
    with autocast():
        feats = bank.model.backbone.forward_intermediates(
            x, indices=idx, output_fmt="NCHW", intermediates_only=True, norm=True)
    return torch.cat([f.float() for f in feats], 1).permute(0, 2, 3, 1)


def token_set(bank: Bank, pairs: list):
    """(PIL image, PIL mask) pairs -> tokens [n, C] and labels [n], half covered tokens left out."""
    tokens, labels = [], []
    for i in range(0, len(pairs), 16):
        chunk = pairs[i:i + 16]
        x = torch.stack([to_tensors(a.resize((SIZE, SIZE), Image.BILINEAR), m.resize((8, 8)))[0] for a, m in chunk]).cuda()
        y = torch.stack([torch.from_numpy(np.array(m.resize((GT, GT), Image.BILINEAR)) >= 128) for _, m in chunk]).cuda()
        t = two_layer_tokens(bank, x)
        cover = F.adaptive_avg_pool2d(y.float()[:, None], t.shape[1:3])[:, 0]
        keep = (cover < 0.1) | (cover > 0.9)
        tokens.append(t[keep].half().cpu())
        labels.append((cover[keep] > 0.9).float().cpu())
    return torch.cat(tokens), torch.cat(labels)


def subsample(x: torch.Tensor, y: torch.Tensor, n: int, seed: int = 0):
    pick = torch.randperm(len(x), generator=torch.Generator().manual_seed(seed))[:n]
    return x[pick].cuda().float(), y[pick].cuda()


def probe_direction(z: torch.Tensor, y: torch.Tensor, decay: float = 1e-2):
    """Balanced logistic regression on standardised tokens -> (weight, bias)."""
    w = torch.zeros(z.shape[1], device=z.device, requires_grad=True)
    b = torch.zeros(1, device=z.device, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=100, line_search_fn="strong_wolfe")
    weight = torch.where(y > 0.5, 0.5 / y.mean(), 0.5 / (1 - y.mean()))

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(z @ w + b, y, weight=weight) + decay * w.square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach(), b.detach()


def token_auc(score: torch.Tensor, y: torch.Tensor) -> float:
    order = score.argsort()
    rank = torch.empty_like(score, dtype=torch.float64)
    rank[order] = torch.arange(1, len(score) + 1, device=score.device, dtype=torch.float64)
    n = float(y.sum())
    return float((rank[y > 0.5].sum() - n * (n + 1) / 2) / (n * (len(y) - n)))


def build_readouts(source, pseudo, directions: int):
    """Linear readouts from labelled source tokens and pseudo-fake tokens; no target data.

    Directions are found one after another, each on tokens with the earlier ones projected out. ``certified``
    weighs a direction by how well it also separates pseudo-fakes, which no generator made.
    """
    xs, ys = subsample(*source, 120_000)
    xp, yp = subsample(*pseudo, 120_000, seed=1)
    mean, std = xs.mean(0), xs.std(0) + 1e-4
    zs, zp = (xs - mean) / std, (xp - mean) / std
    weights, biases, scales, cert, src_auc = [], [], [], [], []
    rest = zs.clone()
    for k in range(directions):
        w, b = probe_direction(rest, ys)
        u = F.normalize(w, dim=0)
        logit_s = rest @ w + b
        # the same projections applied to the pseudo-fake tokens
        zq = zp
        for prev in weights:
            v = F.normalize(prev, dim=0)
            zq = zq - (zq @ v)[:, None] * v
        cert.append(max(0.0, token_auc(zq @ w, yp) - 0.5))
        src_auc.append(token_auc(logit_s, ys))
        weights.append(w)
        biases.append(b)
        scales.append(logit_s.std() + 1e-4)
        rest = rest - (rest @ u)[:, None] * u
    w_all, b_all, sc = torch.stack(weights), torch.cat(biases), torch.stack(scales)

    def parts(t: torch.Tensor) -> torch.Tensor:  # [n, K] standardised logits of every direction
        z = (t - mean) / std
        out = []
        for k in range(directions):
            out.append((z @ w_all[k] + b_all[k]) / sc[k])
            v = F.normalize(w_all[k], dim=0)
            z = z - (z @ v)[:, None] * v
        return torch.stack(out, 1)

    def combine(coeff: torch.Tensor):
        """Weighted sum of direction logits, rescaled on source tokens so that 0 is the cut."""
        train = parts(xs) @ coeff
        a, c = probe_direction((train / train.std())[:, None], ys, decay=0.0)
        spread = train.std()
        return lambda t: (parts(t) @ coeff) / spread * a[0] + c

    one = torch.zeros(directions, device=xs.device)
    one[0] = 1
    cert_t = torch.tensor(cert, device=xs.device, dtype=torch.float32)
    readouts = {"probe1": combine(one), "all_dirs": combine(torch.ones_like(one) / directions),
                "certified": combine(cert_t / cert_t.sum().clamp(min=1e-6))}
    for k in (1, 3, 7):
        if k < directions:
            e = torch.zeros_like(one)
            e[k] = 1
            readouts[f"dir{k + 1}"] = combine(e)

    def plain(x, y):
        w, b = probe_direction((x - mean) / std, y)
        return lambda t: ((t - mean) / std) @ w + b

    readouts["pseudo_only"] = plain(xp, yp)
    readouts["source_plus_pseudo"] = plain(torch.cat([xs, xp]), torch.cat([ys, yp]))
    info = {"source_auc": src_auc, "certificate": cert}
    return readouts, info, plain


def stage_readout(bank: Bank, args) -> None:
    """Kill test (inference + linear algebra): do other directions than the first one travel to unseen generators?"""
    import adapt

    result = {}
    reals = real_rows(args, "train", 600)
    rng = random.Random(11)
    pseudo_pairs = [adapt.pseudo_fake(Image.open(r["image"]).convert("RGB"), rng) for r in reals]
    zero_maps = {}
    bank.use("zero")
    for gen in GENERATORS:
        zero_maps[gen] = torch.cat([bank.prob(x).half().cpu() for x, _ in batches(valid_rows(args.root, gen, args.images))])
    for name in [n for n in bank.runs if n.endswith(f"_s{args.seed}")]:
        source = name.split("_")[0]
        bank.use(name)
        train_rows = probe.load_rows(args.root, f"dolos:train:celebahq/{source}")
        train_rows = random.Random(2).sample(train_rows, 600)
        readouts, info, plain = build_readouts(token_set(bank, [probe.open_pair(r) for r in train_rows]),
                                               token_set(bank, pseudo_pairs), args.directions)
        print("readout", name, "certificates", [round(c, 3) for c in info["certificate"]], flush=True)
        result[f"{name}|info"] = info
        for gen in GENERATORS:
            rows = valid_rows(args.root, gen, args.images)
            tokens, probs, truth = [], [], []
            for x, y in batches(rows):
                tokens.append(two_layer_tokens(bank, x).half().cpu())
                probs.append(bank.prob(x).half().cpu())
                truth.append(y.cpu())
            tokens, probs, truth = torch.cat(tokens), torch.cat(probs), torch.cat(truth)
            n, h, w, c = tokens.shape
            true = (F.adaptive_avg_pool2d(truth.cuda().float()[:, None], (h, w))[:, 0] > 0.5).float().cpu()
            oracle = plain(*subsample(tokens[0::2].reshape(-1, c), true[0::2].reshape(-1), 120_000))
            model_scores, ensembles = Scores(), {"zero_mean": Scores(), "zero_max": Scores()}
            for i in range(0, n, 16):
                p, y = probs[i:i + 16].cuda().float(), truth[i:i + 16].cuda()
                z = zero_maps[gen][i:i + 16].cuda().float()
                model_scores.add(p, y)
                ensembles["zero_mean"].add(0.5 * (p + z), y)
                ensembles["zero_max"].add(torch.maximum(p, z), y)
            cell = {"model": model_scores.summary(), **{k: v.summary() for k, v in ensembles.items()}}
            for key, fn in readouts.items():
                cell[key] = score_tokens(lambda t, i, fn=fn: fn(t), tokens, probs, truth)
            cell["oracle_odd_half"] = score_tokens(lambda t, i: oracle(t), tokens[1::2], probs[1::2], truth[1::2])
            result[f"{name}|{gen}"] = cell
            brief = {k: (round(v["iou"], 3) if "iou" in v else [round(s["iou"], 3) for s in v.values()]) for k, v in cell.items()}
            print("readout", name, "->", gen, brief, flush=True)
            save(args.out, "readout", result)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="/tmp/face")
    ap.add_argument("--runs", default="/tmp/out")
    ap.add_argument("--out", default="/tmp/diag")
    ap.add_argument("--stages", nargs="+", default=["pairs", "maps", "mine", "swap", "selfcal", "normal", "context"])
    ap.add_argument("--images", type=int, default=300)
    ap.add_argument("--reals", type=int, default=3000)
    ap.add_argument("--context-steps", type=int, default=900)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--forgeries", type=int, default=6)
    ap.add_argument("--directions", type=int, default=16)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    bank = None
    for stage in args.stages:
        start = time.time()
        if stage in ("maps", "mine", "swap", "selfcal", "readout"):
            bank = bank or Bank(args.runs)
            {"maps": stage_maps, "mine": stage_mine, "swap": stage_swap, "selfcal": stage_selfcal,
             "readout": stage_readout}[stage](bank, args)
        else:
            {"pairs": stage_pairs, "normal": stage_normal, "context": stage_context}[stage](args)
        print(f"STAGE_DONE {stage} {(time.time() - start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
