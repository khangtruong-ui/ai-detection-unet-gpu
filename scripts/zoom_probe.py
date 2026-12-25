#!/usr/bin/env python
"""Re-decode crops of the MVSS-v1 images with the specialist (GPU); ``scripts/zoom_fuse.py`` scores them.

For every image of a split cached by ``scripts/probe_cache.py`` it cuts square crops out of the
*native* picture, runs the model on each (with horizontal-flip TTA) and stores the probabilities
resized to the crop's footprint in the 512 px evaluation frame.

Crop schemes (``--schemes``):

* ``full``      the whole image (control: native load at ``--crop-size``)
* ``u<f>``      one box, ``f`` times the bounding box of the coarse mask (e.g. ``u2``)
* ``u<f>low``   the same box cut from the 512 px loader image (control: no extra resolution)
* ``c<f>``      one box per connected component (largest three) of the coarse mask
* ``tiles``     2 x 2 overlapping tiles
* ``gt<f>``     ``f`` times the *true* box, jittered. Uses the labels: a ceiling, never a system.

The coarse mask is the routed system's (FOCAL v5 or specialist by confidence), post-processed as in the
protocol, and is read from cached probability maps, so no label enters any scheme except ``gt<f>``.

    python scripts/zoom_probe.py --probes probes --data-dir crosstest --sets dev --out zoom \
        --schemes full u2 tiles gt2
"""
from __future__ import annotations

import argparse
import os
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from scipy import ndimage

from sid_unet.postprocessing import MaskPostProcessor

FRAME = 512
MIN_SIDE = 0.25  # never zoom more than 4x
TILE_SIDE = 0.6
Box = Tuple[int, int, int]  # x0, y0, side in the FRAME x FRAME evaluation frame


def square_box(x0: float, y0: float, x1: float, y1: float, factor: float, min_side: float = MIN_SIDE) -> Box:
    """Square (in normalised coordinates) box ``factor`` times the given one, kept inside the image."""
    side = float(np.clip(max(x1 - x0, y1 - y0) * factor, min_side, 1.0))
    left = float(np.clip((x0 + x1) / 2 - side / 2, 0.0, 1.0 - side))
    top = float(np.clip((y0 + y1) / 2 - side / 2, 0.0, 1.0 - side))
    px = int(np.ceil(side * FRAME))
    return min(int(left * FRAME), FRAME - px), min(int(top * FRAME), FRAME - px), px


def mask_bbox(mask: np.ndarray) -> Tuple[float, float, float, float]:
    ys, xs = np.nonzero(mask)
    h, w = mask.shape
    return xs.min() / w, ys.min() / h, (xs.max() + 1) / w, (ys.max() + 1) / h


def component_boxes(mask: np.ndarray, factor: float, top: int = 3) -> List[Box]:
    labels, n = ndimage.label(mask)
    if not n:
        return []
    sizes = ndimage.sum(mask, labels, np.arange(1, n + 1))
    keep = np.argsort(sizes)[::-1][:top] + 1
    return list(dict.fromkeys(square_box(*mask_bbox(labels == k), factor) for k in keep))


def tile_boxes(side: float = TILE_SIDE) -> List[Box]:
    px = int(round(side * FRAME))
    return [(x, y, px) for y in (0, FRAME - px) for x in (0, FRAME - px)]


def jittered_box(truth: np.ndarray, factor: float, seed: int) -> Box:
    """About ``factor`` times the true box: random scale and off-centre, the true box stays inside."""
    rng = random.Random(seed)
    x0, y0, x1, y1 = mask_bbox(truth)
    side = max(x1 - x0, y1 - y0)
    grown = float(np.clip(side * factor * rng.uniform(0.8, 1.2), max(MIN_SIDE, side), 1.0))
    out = []
    for lo, hi in ((x0, x1), (y0, y1)):
        centre = (lo + hi) / 2 + rng.uniform(-0.25, 0.25) * side
        out.append(float(np.clip(centre, hi - grown / 2, lo + grown / 2)))
    cx, cy = out
    return square_box(cx - grown / 2, cy - grown / 2, cx + grown / 2, cy + grown / 2, 1.0, min_side=grown)


def scheme_boxes(scheme: str, coarse: np.ndarray, truth: np.ndarray, seed: int) -> List[Box]:
    if scheme == "full":
        return [(0, 0, FRAME)]
    if scheme == "tiles":
        return tile_boxes()
    m = re.fullmatch(r"(u|c|gt)([0-9.]+)(low)?", scheme)
    if not m:
        raise ValueError(f"unknown crop scheme {scheme!r}")
    kind, factor = m.group(1), float(m.group(2))
    if kind == "gt":
        return [jittered_box(truth, factor, seed)] if truth.any() else []
    if not coarse.any():
        return []
    return [square_box(*mask_bbox(coarse), factor)] if kind == "u" else component_boxes(coarse, factor)


def routed_map(primary: np.ndarray, expert: np.ndarray) -> np.ndarray:
    """The ``confidence`` rule of ``sid_unet.models.routed`` on two probability maps in [0, 1]."""

    def conf(p):
        fg = p >= 0.5
        return float(p[fg].mean()) if fg.any() else 0.0

    return expert if conf(expert) > conf(primary) else primary


def protocol_mask(prob: np.ndarray, post: MaskPostProcessor) -> np.ndarray:
    out, _ = post.process_batch_binary_np((prob >= 0.5).astype(np.uint8)[None, None], collect_stats=False)
    return out[0, 0].astype(bool)


def protocol_postprocessor() -> MaskPostProcessor:
    return MaskPostProcessor(min_area=64, fill_holes=True, max_hole_size=256, morphology="open_close",
                             morph_kernel_size=3, threshold=0.5)


def crop_image(native: Image.Image, frame: Image.Image, box: Box, size: int, low: bool) -> Image.Image:
    """``box`` of the picture, resized to ``size``; cut from the native file unless ``low``."""
    src = frame if low else native
    x0, y0, side = box
    sx, sy = src.width / FRAME, src.height / FRAME
    return src.resize((size, size), Image.BILINEAR, box=(x0 * sx, y0 * sy, (x0 + side) * sx, (y0 + side) * sy))


def pack(records: List[Tuple[int, Box, np.ndarray]]) -> Dict[str, np.ndarray]:
    return {
        "image": np.array([r[0] for r in records], dtype=np.int32),
        "box": np.array([r[1] for r in records], dtype=np.int16).reshape(-1, 3),
        "data": np.concatenate([r[2].ravel() for r in records]) if records else np.zeros(0, np.uint8),
    }


def unpack(path: str) -> Dict[int, List[Tuple[Box, np.ndarray]]]:
    """``{image position: [(box, uint8 [side, side]), ...]}``."""
    d = np.load(path)
    out: Dict[int, List[Tuple[Box, np.ndarray]]] = {}
    offset, data = 0, d["data"]
    for image, (x0, y0, side) in zip(d["image"].tolist(), d["box"].tolist()):
        out.setdefault(image, []).append(((x0, y0, side), data[offset:offset + side * side].reshape(side, side)))
        offset += side * side
    return out


def main(argv: Sequence[str] | None = None) -> None:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from probe_cache import PROTOCOL, save_atomic
    from probe_fuse import load_split

    from sid_unet.dataset.loader import create_eval_dataloader
    from sid_unet.dataset.mask_utils import ensure_rgb_image
    from sid_unet.dataset.transforms import JointToTensorAndNormalize
    from sid_unet.models.unet import UNet
    from sid_unet.utils.config import load_config
    from sid_unet.utils.precision import prepare_model_for_fp8_inference, resolve_precision_spec

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probes", required=True, help="gt_<split>.npz and coarse prob_*_<split>.npz")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--sets", nargs="+", default=["dev"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--schemes", nargs="+", required=True)
    ap.add_argument("--model", default="hf://KhangTruong/focal-v6-specialist:vitl_lora_ft768/checkpoint_best.pt")
    ap.add_argument("--primary-name", default="v5")
    ap.add_argument("--expert-name", default="up768tta")
    ap.add_argument("--crop-size", type=int, default=768)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--precision", default=None)
    args = ap.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)
    config = load_config(PROTOCOL, overrides=["data.batch_size=4", "data.num_workers=2",
                                              f"data.dataset_name={args.data_dir}"])
    dataset = create_eval_dataloader(config).dataset
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = resolve_precision_spec(config, mode=args.precision, device=device)
    model = UNet.from_checkpoint(args.model)
    model.input_size = args.crop_size
    model = model.to(device).eval()
    if spec.fp8_enabled:
        model, _ = prepare_model_for_fp8_inference(model, spec)
    use_amp = spec.amp_enabled and device.type == "cuda"
    to_tensor = JointToTensorAndNormalize(normalize=True)
    post = protocol_postprocessor()
    blank = np.zeros((1, 1), np.float32)

    @torch.inference_mode()
    def predict(crops: List[torch.Tensor]) -> torch.Tensor:
        x = torch.stack(crops).to(device)
        total = 0.0
        for flip in (False, True):
            with torch.amp.autocast(device_type=device.type, dtype=spec.amp_dtype, enabled=use_amp):
                y = model(x.flip(-1) if flip else x)
            p = torch.sigmoid((y[0] if isinstance(y, (tuple, list)) else y)[:, :1].float())
            total = total + (p.flip(-1) if flip else p)
        return total / 2

    for split in args.sets:
        todo = [s for s in args.schemes if not os.path.exists(f"{args.out}/crop_{s}_{split}.npz")]
        if not todo:
            continue
        gt, _, probs = load_split(args.probes, split, [args.primary_name, args.expert_name])
        rows = np.load(f"{args.probes}/gt_{split}.npz")["row"]

        def prepare(i: int):
            raw = dataset.data[int(rows[i])]
            native = ensure_rgb_image(raw["image"])
            frame = native.resize((FRAME, FRAME), Image.BILINEAR)
            coarse = protocol_mask(
                routed_map(probs[args.primary_name][i] / 255.0, probs[args.expert_name][i] / 255.0), post)
            jobs = []
            for scheme in todo:
                for box in scheme_boxes(scheme, coarse, gt[i], seed=int(rows[i])):
                    img = crop_image(native, frame, box, args.crop_size, low=scheme.endswith("low"))
                    jobs.append((scheme, box, to_tensor(img, blank)[0]))
            return i, native.size, jobs

        records: Dict[str, List] = {s: [] for s in todo}
        sizes = np.zeros((len(rows), 2), np.int32)
        pending: List[Tuple[str, int, Box, torch.Tensor]] = []

        def flush(minimum: int) -> None:
            while len(pending) >= max(1, minimum):
                chunk = pending[:args.batch_size]
                del pending[:args.batch_size]
                out = predict([c[3] for c in chunk])
                for (scheme, i, box, _), p in zip(chunk, out):
                    q = torch.nn.functional.interpolate(p[None], size=(box[2], box[2]), mode="bilinear",
                                                        align_corners=False)[0, 0]
                    records[scheme].append((i, box, torch.round(q * 255).to(torch.uint8).cpu().numpy()))

        # bounded look-ahead: prepared crops are ~7 MB each and must not pile up in RAM
        with ThreadPoolExecutor(args.num_workers) as pool:
            for start in range(0, len(rows), 2 * args.num_workers):
                for i, size, jobs in pool.map(prepare, range(start, min(len(rows), start + 2 * args.num_workers))):
                    sizes[i] = size
                    pending.extend((scheme, i, box, t) for scheme, box, t in jobs)
                    flush(args.batch_size)
                if start % (20 * args.num_workers) == 0:
                    print(f"  [{split}] {start}/{len(rows)} images", flush=True)
            flush(1)
        save_atomic(f"{args.out}/sizes_{split}.npz", size=sizes, row=rows)
        for scheme in todo:
            save_atomic(f"{args.out}/crop_{scheme}_{split}.npz", **pack(records[scheme]))
            print(f"[{split}] {scheme}: {len(records[scheme])} crops", flush=True)
    print("ZOOM_PROBE_DONE", flush=True)


if __name__ == "__main__":
    main()
