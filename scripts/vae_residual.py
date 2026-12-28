#!/usr/bin/env python
"""D3 kill test: does the error of a diffusion-VAE round trip mark edits that no model sees?

"No evidence" images: routed IoU < 0.5 and routed pixel AUROC < 0.7. Sign and smoothing of the residual are chosen on
as many ordinary images (routed IoU >= 0.5) and then scored on the no-evidence ones.

    PYTHONPATH=$PWD python scripts/vae_residual.py --probes maps --data-dir crosstest --out d3.json
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.stats import rankdata

from probe_cache import PROTOCOL
from probe_fuse import image_stats, load_split, score
from sid_unet.dataset.loader import create_eval_dataloader
from sid_unet.dataset.mask_utils import ensure_rgb_image
from sid_unet.postprocessing import MaskPostProcessor
from sid_unet.utils.config import load_config

SIGMAS = (0, 2, 4, 8, 16)
MAX_SIDE = 1536  # the picture stays at its own resolution up to this size


def auroc(prob: np.ndarray, gt: np.ndarray) -> float:
    n_pos = int(gt.sum())
    n_neg = gt.size - n_pos
    if not n_pos or not n_neg:
        return float("nan")
    ranks = rankdata(prob.ravel())
    return float((ranks[gt.ravel()].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probes", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--vae", default="stabilityai/sd-vae-ft-mse")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from diffusers import AutoencoderKL

    gt, datasets, probs = load_split(args.probes, "dev", ["v5", "base"])
    rows = np.load(f"{args.probes}/gt_dev.npz")["row"]
    post = MaskPostProcessor(min_area=64, fill_holes=True, max_hole_size=256, morphology="open_close",
                             morph_kernel_size=3, threshold=0.5)
    weak, ordinary = [], []
    for i in range(len(gt)):
        if not gt[i].any() or gt[i].all():
            continue
        a, b = (probs[n][i].astype(np.float32) / 255.0 for n in ("v5", "base"))
        p = b if image_stats(b)[1] > image_stats(a)[1] else a
        if score(p[None], gt[i], post)["iou"] >= 0.5:
            ordinary.append(i)
        elif auroc(p, gt[i]) < 0.7:
            weak.append(i)
    ordinary = sorted(np.random.default_rng(42).choice(ordinary, len(weak), replace=False).tolist())
    print(f"no-evidence {len(weak)}, ordinary {len(ordinary)}", flush=True)

    config = load_config(PROTOCOL, overrides=[f"data.dataset_name={args.data_dir}", "data.batch_size=4",
                                              "data.num_workers=2"])
    dataset = create_eval_dataloader(config).dataset
    vae = AutoencoderKL.from_pretrained(args.vae, torch_dtype=torch.float32).cuda().eval()
    vae.enable_tiling()

    def residual(i: int) -> np.ndarray:
        image = ensure_rgb_image(dataset.data[int(rows[i])]["image"])
        w, h = image.size
        scale = min(1.0, MAX_SIDE / max(w, h))
        image = image.resize((max(8, round(w * scale / 8) * 8), max(8, round(h * scale / 8) * 8)), Image.BICUBIC)
        x = torch.from_numpy(np.array(image, dtype=np.float32) / 127.5 - 1).permute(2, 0, 1)[None].cuda()
        with torch.inference_mode():
            y = vae.decode(vae.encode(x).latent_dist.mode()).sample.clamp(-1, 1)
            r = (x - y).abs().mean(1, keepdim=True)
            r = torch.nn.functional.interpolate(r, size=(512, 512), mode="bilinear", align_corners=False)
        return r[0, 0].cpu().numpy()

    def scores(indices):
        out = []
        for n, i in enumerate(indices):
            r = residual(i)
            out.append([auroc(gaussian_filter(r, s) if s else r, gt[i]) for s in SIGMAS])
            if n % 20 == 0:
                print(f"  {n}/{len(indices)}", flush=True)
        return np.array(out)

    fit, test = scores(ordinary), scores(weak)
    # (sigma, sign): edited pixels may reconstruct better (sign -1) or worse (+1)
    candidates = [(float(np.median(fit[:, j] if sign > 0 else 1 - fit[:, j])), j, sign)
                  for j in range(len(SIGMAS)) for sign in (1, -1)]
    best_fit, j, sign = max(candidates)
    chosen = test[:, j] if sign > 0 else 1 - test[:, j]
    names = datasets[weak]
    result = {"vae": args.vae, "n_weak": len(weak), "sigma": SIGMAS[j], "sign": sign,
              "median_auroc_ordinary": best_fit, "median_auroc_no_evidence": float(np.median(chosen)),
              "share_no_evidence_over_0.65": float((chosen > 0.65).mean()),
              "per_dataset_median": {str(d): [int((names == d).sum()), float(np.median(chosen[names == d]))]
                                     for d in np.unique(names)},
              "drop": bool(np.median(chosen) < 0.65)}
    print(json.dumps(result, indent=1))
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
