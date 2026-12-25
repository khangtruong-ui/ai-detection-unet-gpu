#!/usr/bin/env python
"""Do the end-to-end ``routed`` models reproduce the offline per-image IoU of ``zoom_fuse.py``? (GPU)

Every 28th MVSS-v1 eval image (60 of 1,660). Expects a flat local copy of the protocol dataset in
``/content/crosstest``; the offline results are read from the (private) Hub repos.
"""
import json

import numpy as np
import torch
from huggingface_hub import hf_hub_download

from sid_unet.dataset.loader import create_eval_dataloader
from sid_unet.models.unet import build_model
from sid_unet.postprocessing import MaskPostProcessor
from sid_unet.utils.config import load_config
from sid_unet.utils.precision import prepare_model_for_fp8_inference, resolve_precision_spec

gt = np.load(hf_hub_download("KhangTruong/dino-hook-localizer", "evaluation/probes/gt_eval.npz"))
rows = gt["row"]
offline = {r["variant"]: r["per_image_iou"] for r in json.load(open(hf_hub_download(
    "KhangTruong/zoom-specialist", "evaluation/d1/eval_results.json")))}
pick = np.arange(0, len(rows), 28)

cfg = load_config("configs/cross-eval/MVSS-v1-protocol.yaml", overrides=[
    "data.dataset_name=/content/crosstest", "data.batch_size=4", "data.num_workers=4", "data.native_images=true"])
ds = create_eval_dataloader(cfg).dataset
post = MaskPostProcessor(min_area=64, fill_holes=True, max_hole_size=256, morphology="open_close",
                         morph_kernel_size=3, threshold=0.5)
device = torch.device("cuda")
spec = resolve_precision_spec(cfg, device=device)
for name, variant in (("tta", "routed"), ("native", "routed_full768"), ("zoom", "post:u2:replace:conf")):
    model = build_model(load_config(f"configs/experiments/routed/focal_dinov3_{name}.yaml")).to(device).eval()
    model, _ = prepare_model_for_fp8_inference(model, spec)
    ious = []
    for start in range(0, len(pick), 4):
        items = [ds[int(rows[i])] for i in pick[start:start + 4]]
        x = torch.stack([s["image"] for s in items]).to(device)
        kwargs = {"images_native": [s["image_native"] for s in items]} if model.needs_native_images else {}
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=spec.amp_dtype, enabled=spec.amp_enabled):
            out = model(x, **kwargs)
        mask, _ = post.process_batch(out.float(), is_logit=True)
        for s, p in zip(items, mask):
            p, t = p.reshape(512, 512).cpu() > 0.5, s["mask"].reshape(512, 512) > 0.5
            ious.append(float((p & t).sum()) / max(1.0, float((p | t).sum())))
    ref = np.array([offline[variant][i] for i in pick])
    d = np.abs(np.array(ious) - ref)
    print(f"PARITY {name:7s} n={len(pick)} end-to-end {np.mean(ious):.4f} offline {ref.mean():.4f} "
          f"mean|diff| {d.mean():.4f} max {d.max():.4f} images off by >0.02: {(d > 0.02).sum()}", flush=True)
    del model
    torch.cuda.empty_cache()
