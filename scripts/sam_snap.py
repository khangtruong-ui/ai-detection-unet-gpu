#!/usr/bin/env python
"""D8: re-decode the routed mask with SAM 2.1, which may snap it to object boundaries. No training.

Fixed rule: take SAM's mask when its IoU with the routed mask is at least 0.5, else keep the routed one.
``whole`` (one box around the mask) is the primary variant, ``parts`` (one box per region) is exploratory.

    PYTHONPATH=$PWD python scripts/sam_snap.py --probes maps --data-dir crosstest --split dev --out d8.json
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import find_objects, label

from probe_cache import PROTOCOL
from probe_fuse import image_stats, load_split, paired_ci
from sid_unet.dataset.loader import create_eval_dataloader
from sid_unet.postprocessing import MaskPostProcessor
from sid_unet.utils.config import load_config

SIZE = 1024  # SAM 2's own input size, loaded from the native picture
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 1.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probes", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--split", default="dev", choices=["dev", "eval"])
    ap.add_argument("--primary", default="v5")
    ap.add_argument("--expert", default="base")
    ap.add_argument("--sam", default="facebook/sam2.1-hiera-large")
    ap.add_argument("--variants", nargs="+", default=["whole", "parts"], choices=["whole", "parts"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from sam2.sam2_image_predictor import SAM2ImagePredictor

    predictor = SAM2ImagePredictor.from_pretrained(args.sam)
    gt, datasets, probs = load_split(args.probes, args.split, [args.primary, args.expert])
    rows = np.load(f"{args.probes}/gt_{args.split}.npz")["row"]
    config = load_config(PROTOCOL, overrides=[f"data.dataset_name={args.data_dir}", "data.batch_size=4",
                                              "data.num_workers=2", f"data.image_size=[{SIZE},{SIZE}]"])
    dataset = create_eval_dataloader(config).dataset
    post = MaskPostProcessor(min_area=64, fill_holes=True, max_hole_size=256, morphology="open_close",
                             morph_kernel_size=3, threshold=0.5)

    def clean(mask: np.ndarray) -> np.ndarray:
        out, _ = post.process_batch_binary_np(mask.astype(np.uint8)[None, None], collect_stats=False)
        return out[0, 0].astype(bool)

    def load(i: int):
        image = dataset[int(rows[i])]["image"].numpy().transpose(1, 2, 0)
        return np.clip((image * STD + MEAN) * 255.0 + 0.5, 0, 255).astype(np.uint8)

    def decode(box: np.ndarray, prob: np.ndarray) -> np.ndarray:
        p = np.clip(prob, 1e-4, 1 - 1e-4)
        low = np.asarray(Image.fromarray(np.log(p / (1 - p)).astype(np.float32)).resize((256, 256), Image.BILINEAR))
        masks, _, _ = predictor.predict(box=box, mask_input=np.clip(low, -10, 10)[None], multimask_output=False)
        small = Image.fromarray((masks[0] > 0).astype(np.uint8) * 255).resize((512, 512), Image.BILINEAR)
        return np.asarray(small) >= 128

    def box_of(slices) -> np.ndarray:
        ys, xs = slices
        return np.array([xs.start, ys.start, xs.stop, ys.stop], dtype=np.float32) * (SIZE / 512)

    out = {v: {"rule": [], "sam": []} for v in args.variants}
    routed_iou = []
    todo = [i for i in range(len(gt)) if gt[i].any()]
    with ThreadPoolExecutor(8) as pool, torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for n, (i, image) in enumerate(zip(todo, pool.map(load, todo))):
            a, b = (probs[m][i].astype(np.float32) / 255.0 for m in (args.primary, args.expert))
            prob = b if image_stats(b)[1] > image_stats(a)[1] else a
            routed = clean(prob >= 0.5)
            routed_iou.append(iou(routed, gt[i]))
            if routed.any():
                predictor.set_image(image)
            for v in args.variants:
                snapped = routed
                if routed.any():
                    if v == "whole":
                        snapped = clean(decode(box_of(find_objects(routed.astype(np.uint8))[0]), prob))
                    else:
                        regions, _ = label(routed, structure=np.ones((3, 3)))
                        snapped = np.zeros_like(routed)
                        for k, slices in enumerate(find_objects(regions), 1):
                            # only this region's probabilities seed its own prompt
                            snapped |= decode(box_of(slices), np.where(regions == k, prob, 0.0))
                        snapped = clean(snapped)
                out[v]["sam"].append(iou(snapped, gt[i]))
                out[v]["rule"].append(iou(snapped if iou(snapped, routed) >= 0.5 else routed, gt[i]))
            if n % 50 == 0:
                print(f"  {n}/{len(todo)}", flush=True)

    base = np.array(routed_iou)
    names = datasets[todo]
    result = {"split": args.split, "n": len(base), "routed": float(base.mean()), "sam": args.sam}
    for v in args.variants:
        rule, sam = np.array(out[v]["rule"]), np.array(out[v]["sam"])
        result[v] = {}
        for key, values in (("rule", rule), ("sam_always", sam), ("oracle_choice", np.maximum(sam, base))):
            d = values - base
            result[v][key] = {"iou": float(values.mean()), "delta_iou": float(d.mean()), "delta_ci95": list(paired_ci(d))}
        result[v]["per_dataset_delta"] = {str(s): float((rule - base)[names == s].mean()) for s in np.unique(names)}
    print(json.dumps(result, indent=1))
    if args.out:
        result["per_image"] = {"row": rows[todo].tolist(), "routed": base.tolist(), **out}
        with open(args.out, "w") as f:
            json.dump(result, f)


if __name__ == "__main__":
    main()
