#!/usr/bin/env python
"""Cache per-image probability maps of one or more models on the MVSS-v1 protocol.

``sid-cross-eval`` only stores aggregates, so it cannot support paired tests or offline fusion.
This script runs the same data pipeline, sampler and precision path and stores, per image, the
ground truth and each model's probability map (uint8). ``scripts/probe_fuse.py`` scores them.

Two disjoint image sets:

* ``eval`` -- exactly the images ``sid-cross-eval --samples-per-dataset 120`` selects (1,660).
* ``dev``  -- other rows of the same sub-datasets (up to ``--dev-per-dataset``), never part of ``eval``.
  Use it to choose variants and thresholds; report on ``eval``.

Usage::

    python scripts/probe_cache.py --sets dev eval --out /content/probes \
        --model v5=KhangTruong/focal-v5-diverse-mix
"""
from __future__ import annotations

import argparse
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Iterator, List

import numpy as np
import torch

from sid_unet.dataset.loader import create_eval_dataloader, extract_domain_labels
from sid_unet.models.unet import UNet, build_model
from sid_unet.utils.config import load_config
from sid_unet.utils.precision import prepare_model_for_fp8_inference, resolve_precision_spec

PROTOCOL = "configs/cross-eval/MVSS-v1-protocol.yaml"


def save_atomic(path: str, **arrays) -> None:
    """A killed run must not leave a truncated file that a later run would treat as done."""
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def select_indices(labels: List[str], per_dataset: int, dev_per_dataset: int, seed: int) -> Dict[str, List[int]]:
    """Reproduce ``SIDMapDataset``'s stratified sample, then draw a disjoint dev set from the rest."""
    by_domain: Dict[str, List[int]] = {}
    for row, dom in enumerate(labels):
        by_domain.setdefault(str(dom), []).append(row)
    rng = random.Random(seed)
    dev_rng = random.Random(seed + 1)
    eval_idx: List[int] = []
    dev_idx: List[int] = []
    for dom in sorted(by_domain):
        pool = by_domain[dom]
        chosen = pool if len(pool) <= per_dataset else rng.sample(pool, per_dataset)
        eval_idx.extend(chosen)
        rest = sorted(set(pool) - set(chosen))
        dev_idx.extend(rest if len(rest) <= dev_per_dataset else dev_rng.sample(rest, dev_per_dataset))
    return {"eval": sorted(eval_idx), "dev": sorted(dev_idx)}


class ThreadedBatches:
    """Ordered batches loaded by threads (the parquet dataset is thread-safe but not fork-safe)."""

    def __init__(self, dataset, indices: List[int], batch_size: int, workers: int) -> None:
        self.dataset, self.indices, self.batch_size, self.workers = dataset, indices, batch_size, workers

    def __len__(self) -> int:
        return (len(self.indices) + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[dict]:
        with ThreadPoolExecutor(self.workers) as pool:
            for start in range(0, len(self.indices), self.batch_size):
                chunk = self.indices[start:start + self.batch_size]
                items = list(pool.map(self.dataset.__getitem__, chunk))
                yield {
                    "image": torch.stack([x["image"] for x in items]),
                    "mask": torch.stack([x["mask"] for x in items]),
                    "dataset": [x.get("dataset") for x in items],
                }


@torch.inference_mode()
def predict(model, loader, device, spec, want_gt: bool, out_size: int = 0, tta: bool = False):
    probs, gts, names = [], [], []
    use_amp = spec.amp_enabled and device.type == "cuda"
    t0 = time.time()
    for i, batch in enumerate(loader):
        images = batch["image"].to(device, non_blocking=True)
        def forward(x):
            with torch.amp.autocast(device_type=device.type, dtype=spec.amp_dtype, enabled=use_amp):
                out = model(x)
            y = out[0] if isinstance(out, (tuple, list)) else (out["mask_logits"] if isinstance(out, dict) else out)
            return torch.sigmoid(y[:, :1].float())

        p = forward(images)
        if tta:
            p = (p + forward(images.flip(-1)).flip(-1)) / 2
        if out_size and p.shape[-1] != out_size:
            p = torch.nn.functional.interpolate(p, size=(out_size, out_size), mode="bilinear", align_corners=False)
        # floor keeps ``stored >= 128`` equivalent to ``p >= 128/255`` (~0.502)
        probs.append(torch.round(p * 255.0).to(torch.uint8)[:, 0].cpu().numpy())
        if want_gt:
            gts.append((batch["mask"].float().reshape(p.shape) > 0.5)[:, 0].numpy())
            names.extend(str(d) for d in batch["dataset"])
        if i % 50 == 0:
            done = (i + 1) * images.shape[0]
            print(f"  batch {i + 1}/{len(loader)} ({done / max(1e-6, time.time() - t0):.2f} img/s)", flush=True)
    return (
        np.concatenate(probs),
        np.concatenate(gts) if want_gt else None,
        names,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", required=True, help="name=checkpoint, HF repo or config YAML (repeatable)")
    ap.add_argument("--sets", nargs="+", default=["dev", "eval"], choices=["dev", "eval"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-dataset", type=int, default=120)
    ap.add_argument("--dev-per-dataset", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument(
        "--image-size", type=int, default=0,
        help="load images at this size; probabilities are resized back to 512 so ground truth stays unchanged",
    )
    ap.add_argument("--tta", action="store_true", help="average with the horizontally flipped prediction")
    ap.add_argument("--precision", default=None, help="fp8 / fp16 / bf16 / fp32 (default: auto, as sid-cross-eval)")
    ap.add_argument(
        "--data-dir", default=None,
        help="local copy of the protocol dataset (flat cross_test-*.parquet); random access over the network thrashes",
    )
    ap.add_argument(
        "--upsample-to", type=int, default=0,
        help="set the model's `input_size`: it upsamples the loaded image itself, as the `routed` model does",
    )
    ap.add_argument("--raw-input", action="store_true", help="feed [0,1] images instead of ImageNet-normalized")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    overrides = ["data.batch_size=4", "data.num_workers=2"]
    if args.image_size:
        overrides.append(f"data.image_size=[{args.image_size},{args.image_size}]")
    if args.data_dir:
        overrides.append(f"data.dataset_name={args.data_dir}")
    if args.raw_input:
        overrides.append("data.normalize=false")
    config = load_config(PROTOCOL, overrides=overrides)
    dataset = create_eval_dataloader(config).dataset
    labels = [str(d) for d in extract_domain_labels(dataset, domain_column="dataset")]
    indices = select_indices(labels, args.per_dataset, args.dev_per_dataset, int(config.project.get("seed", 42)))
    print({k: len(v) for k, v in indices.items()}, "of", len(labels), "rows", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = resolve_precision_spec(config, mode=args.precision, device=device)
    for item in args.model:
        name, ckpt = item.split("=", 1)
        todo = [s for s in args.sets if not os.path.exists(f"{args.out}/prob_{name}_{s}.npz")]
        if not todo:
            continue
        # a YAML path means "pretrained expert built from its config" (sid-cross-eval --model-configs)
        model = build_model(load_config(ckpt)) if ckpt.endswith((".yaml", ".yml")) else UNet.from_checkpoint(ckpt)
        if args.upsample_to:
            if not hasattr(model, "input_size"):
                raise SystemExit(f"--upsample-to: {name} has no input_size setting")
            model.input_size = args.upsample_to
        model = model.to(device).eval()
        if spec.fp8_enabled:
            model, _ = prepare_model_for_fp8_inference(model, spec)
        for split in todo:
            need_gt = not os.path.exists(f"{args.out}/gt_{split}.npz")
            if need_gt and args.image_size not in (0, 512):
                raise SystemExit("create the 512px ground truth first (run any model without --image-size)")
            loader = ThreadedBatches(dataset, indices[split], args.batch_size, args.num_workers)
            print(f"[{name} / {split}] {len(indices[split])} images, precision={spec.mode}", flush=True)
            out_size = 512 if args.image_size else 0
            probs, gts, names = predict(model, loader, device, spec, need_gt, out_size=out_size, tta=args.tta)
            if need_gt:
                save_atomic(
                    f"{args.out}/gt_{split}.npz", gt=np.packbits(gts, axis=None), shape=gts.shape,
                    dataset=np.array(names), row=np.array(indices[split]),
                )
            save_atomic(f"{args.out}/prob_{name}_{split}.npz", prob=probs, row=np.array(indices[split]))
        del model
        torch.cuda.empty_cache()
    print("PROBE_CACHE_DONE", flush=True)


if __name__ == "__main__":
    main()
