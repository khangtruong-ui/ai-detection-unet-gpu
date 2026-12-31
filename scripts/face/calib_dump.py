#!/usr/bin/env python
"""One inference pass that keeps what any decision cut needs, so calibration rules can be studied without a GPU.

    python scripts/face/calib_dump.py --runs DIR [DIR ...] --seed 42 --out dump_s42.npz

Models: the unchanged specialist (``zero``) and every ``<source>_{base,sbi}_s<seed>`` run (``sbi`` blended at 0.75).
Sets: the four generators and the authentic faces of valid and test, plus ``valid/pseudo`` (authentic valid faces
with a locally degraded region, seeded; no generator involved).

Per model and set (``<model>|<set>|<key>``, one row per image):

``pos`` / ``neg``   histograms of forged / authentic pixel logits. Bin ``b`` counts ``EDGES[b-1] < z <= EDGES[b]``,
                    so the pixels marked at cut ``EDGES[j]`` are ``hist[j+1:].sum()``.
``flip``            (zero and base) IoU of the masks of the picture and of its mirror image, at each of ``CUTS``.
``zero``            (not zero) IoU with the unchanged specialist's mask at the same cut.
``edge``            (zero and base) mean picture gradient along the mask boundary, at each of ``CUTS``."""
from __future__ import annotations

import argparse
import glob
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import adapt  # noqa: E402
import probe  # noqa: E402
from train_specialist import to_tensors  # noqa: E402  (scripts/, put on the path by probe)

SIZE, GT = 384, 256
EDGES = (np.arange(241) - 160) / 10.0  # -16 .. 8, with 0 (probability 0.5) exactly on an edge
CUTS = np.arange(41) / 4.0 - 8.0       # -8 .. 2


class Pseudo(Dataset):
    """Seeded pseudo-fakes of authentic faces, returned like ``probe.Test``."""

    def __init__(self, rows: list) -> None:
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        image, mask = adapt.pseudo_fake(Image.open(self.rows[i]["image"]).convert("RGB"), random.Random(911_000 + i))
        x, _ = to_tensors(image.resize((SIZE, SIZE), Image.BILINEAR), mask.resize((8, 8)))
        y = mask.resize((GT, GT), Image.BILINEAR)
        return x, torch.from_numpy(np.array(y) >= 128), i


def histograms(z: torch.Tensor, y: torch.Tensor):
    """``z`` [b, p] logits, ``y`` [b, p] truth: (pos, neg) counts [b, len(EDGES) + 1]."""
    n = len(EDGES) + 1
    index = torch.ceil((z - float(EDGES[0])) * 10.0 - 1e-4).long().clamp(0, n - 1)
    index = index + n * torch.arange(len(z), device=z.device)[:, None] + n * len(z) * y.long()
    count = torch.bincount(index.flatten(), minlength=2 * n * len(z)).view(2, len(z), n)
    return count[1].int().cpu().numpy(), count[0].int().cpu().numpy()


def mask_iou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    union = (a | b).flatten(2).sum(2)
    return torch.where(union > 0, (a & b).flatten(2).sum(2) / union.clamp(min=1), torch.ones_like(union, dtype=torch.float32))


def boundary_gradient(mask: torch.Tensor, grad: torch.Tensor) -> torch.Tensor:
    """``mask`` [b, c, h, w] bool, ``grad`` [b, h, w]: mean gradient on each mask's inner boundary (0 if empty)."""
    m = mask.float()
    edge = m - (-F.max_pool2d(-m, 3, 1, 1))
    total = edge.flatten(2).sum(2)
    return (edge * grad[:, None]).flatten(2).sum(2) / total.clamp(min=1)


@torch.inference_mode()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--root", default="/tmp/face")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: images per set")
    args = ap.parse_args()

    found = {os.path.basename(os.path.dirname(f)): f
             for d in args.runs for f in sorted(glob.glob(os.path.join(d, "**", "trainable.pt"), recursive=True))}
    runs = [f"{s}_{tag}_s{args.seed}" for s in adapt.GENERATORS for tag in ("base", "sbi")]
    missing = [r for r in runs if r not in found]
    if missing:
        raise SystemExit(f"missing runs {missing}; found {sorted(found)}")
    model, _ = probe.build(probe.SPECIALIST, lora=True)
    model.cuda().eval()
    model.input_size = SIZE
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    states = {"zero": [p.detach().clone() for _, p in named]}
    for run in runs:
        saved = torch.load(found[run], map_location="cuda", weights_only=True)
        alpha = 0.75 if "_sbi_" in run else 1.0
        states[run.rsplit("_", 1)[0]] = [torch.lerp(a, saved[n].to(a.dtype), alpha)
                                         for (n, _), a in zip(named, states["zero"])]

    sets = {}
    for split in ("valid", "test"):
        for gen in (*adapt.GENERATORS, "real"):
            rows = probe.load_rows(args.root, f"dolos:{split}:celebahq/{gen}")
            most = 300 if split == "valid" else 900
            if len(rows) > most:
                rows = random.Random(0).sample(rows, most)
            sets[f"{split}/{gen}"] = probe.Test(rows[:args.limit or None], SIZE, GT)
    sets["valid/pseudo"] = Pseudo(sets["valid/real"].rows)
    print("sets " + " ".join(f"{k}={len(v)}" for k, v in sets.items()), flush=True)

    cuts = torch.tensor(CUTS, dtype=torch.float32, device="cuda")[None, :, None, None]
    dtype = probe.amp_dtype()

    def logits(x):
        with torch.autocast("cuda", dtype=dtype):
            out = model(x)
        return F.interpolate(out.float(), size=(GT, GT), mode="bilinear", align_corners=False)

    store: dict = {}
    start = time.time()
    for name, data in sets.items():
        for x, y, _ in DataLoader(data, batch_size=args.batch, num_workers=args.workers):
            x, y = x.cuda(non_blocking=True), y.cuda().flatten(1)
            gray = F.interpolate(x.float().mean(1, keepdim=True), size=(GT, GT), mode="area")[:, 0]
            grad = torch.zeros_like(gray)
            grad[:, :-1] += (gray[:, 1:] - gray[:, :-1]).abs()
            grad[:, :, :-1] += (gray[:, :, 1:] - gray[:, :, :-1]).abs()
            anchor_masks = None
            for tag, state in states.items():
                for (_, p), v in zip(named, state):
                    p.copy_(v)
                z = logits(x)
                masks = z > cuts
                out = dict(zip(("pos", "neg"), histograms(z.flatten(1), y)))
                if tag == "zero":
                    anchor_masks = masks
                else:
                    out["zero"] = mask_iou(masks, anchor_masks).half().cpu().numpy()
                if not tag.endswith("_sbi"):
                    mirrored = logits(x.flip(-1)).flip(-1) > cuts
                    out["flip"] = mask_iou(masks, mirrored).half().cpu().numpy()
                    out["edge"] = boundary_gradient(masks, grad).half().cpu().numpy()
                for key, value in out.items():
                    store.setdefault(f"{tag}|{name}|{key}", []).append(value)
        print(f"done {name} {(time.time() - start) / 60:.1f} min", flush=True)
    np.savez_compressed(args.out + ".tmp.npz", **{k: np.concatenate(v) for k, v in store.items()})
    os.replace(args.out + ".tmp.npz", args.out)
    print("DUMP_DONE", flush=True)


if __name__ == "__main__":
    main()
