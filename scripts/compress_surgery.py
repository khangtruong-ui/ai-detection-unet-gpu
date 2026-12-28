#!/usr/bin/env python
"""Cut a trained ``dino_lora`` specialist down before distillation fine-tuning.

``--drop K``: greedily remove the K ViT blocks whose removal costs the least IoU on benchmark *dev* images.
``--mlp-keep f``: keep the fraction ``f`` of every MLP's units, ranked by mean |activation| x output weight norm.
The result is an ordinary checkpoint (model config ``drop_blocks`` / ``mlp_hidden``) for ``--init-from``.

    python scripts/compress_surgery.py --teacher hf://...:vitl_lora_512/checkpoint_best.pt \\
        --benchmark-dir crosstest --drop 6 --mlp-keep 0.5 --out outputs/surgery.pt
"""
from __future__ import annotations

import argparse
import json

import torch
import torch.nn as nn

from sid_unet.models.dino_lora import narrow_mlp
from sid_unet.models.unet import UNet
from train_specialist import benchmark_dev_set, mean_iou


def greedy_drop(model, k: int, x: torch.Tensor, y: torch.Tensor, device):
    """Indices (original numbering) of ``k`` blocks removed one at a time, each the cheapest given the others."""
    blocks = list(model.backbone.blocks)
    taps = list(model.layer_indices)
    gone, trace = set(), []

    def use(dropped):
        kept = [i for i in range(len(blocks)) if i not in dropped]
        model.backbone.blocks = nn.ModuleList(blocks[i] for i in kept)
        # each tap moves to the nearest block that is still there
        model.layer_indices = [min(range(len(kept)), key=lambda j: (abs(kept[j] - t), -kept[j])) for t in taps]
        return kept, list(model.layer_indices)

    for step in range(k):
        scores = {}
        for i in range(len(blocks)):
            if i not in gone:
                use(gone | {i})
                scores[i] = float(mean_iou(model, x, y, device, batch=16).mean())
        best = max(scores, key=scores.get)
        gone.add(best)
        trace.append({"step": step + 1, "drop": best, "iou": scores[best], "scores": scores})
        print(f"drop {step + 1}/{k}: block {best} -> dev iou {scores[best]:.4f}", flush=True)
    _, indices = use(gone)
    return sorted(gone), indices, trace


@torch.inference_mode()
def mlp_importance(model, x: torch.Tensor, device) -> list:
    """Per block, ``mean |unit activation| * ||outgoing weight||`` over the images ``x``."""
    totals = [0.0] * len(model.backbone.blocks)
    hooks = []
    for n, block in enumerate(model.backbone.blocks):
        def hook(_module, inputs, n=n):
            totals[n] = totals[n] + inputs[0].float().abs().flatten(0, -2).mean(0)

        hooks.append(block.mlp.fc2.register_forward_pre_hook(hook))
    for i in range(0, len(x), 8):
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            model(x[i:i + 8].to(device).float())
    for h in hooks:
        h.remove()
    return [t.cpu() * b.mlp.fc2.weight.float().norm(dim=0).cpu() for t, b in zip(totals, model.backbone.blocks)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--benchmark-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--drop", type=int, default=0)
    ap.add_argument("--mlp-keep", type=float, default=1.0)
    ap.add_argument("--images", type=int, default=260, help="dev images used (every other one of the 520)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = UNet.from_checkpoint(args.teacher, device=device, return_config=True)
    model.input_size = None
    cfg = cfg.to_dict() if hasattr(cfg, "to_dict") else dict(cfg)
    x, y, _ = benchmark_dev_set(args.benchmark_dir, args.size)
    tampered = y.flatten(1).any(1)
    x, y = x[tampered], y[tampered]
    step = max(1, len(x) // args.images)
    x, y = x[::step], y[::step]
    report = {"images": len(x), "full_iou": float(mean_iou(model, x, y, device).mean())}
    print(f"full model: dev iou {report['full_iou']:.4f} on {len(x)} images", flush=True)

    if args.drop:
        dropped, indices, report["greedy"] = greedy_drop(model, args.drop, x, y, device)
        cfg["model"]["drop_blocks"], cfg["model"]["layer_indices"] = dropped, indices
        report["drop_blocks"], report["layer_indices"] = dropped, indices
    if args.mlp_keep < 1.0:
        hidden = int(round(model.backbone.blocks[0].mlp.fc1.out_features * args.mlp_keep))
        for block, score in zip(model.backbone.blocks, mlp_importance(model, x[:64], device)):
            narrow_mlp(block.mlp, hidden, score.topk(hidden).indices)
        cfg["model"]["mlp_hidden"] = hidden
        report["mlp_hidden"] = hidden
    report["cut_iou"] = float(mean_iou(model, x, y, device).mean())
    print(f"after surgery, before fine-tuning: dev iou {report['cut_iou']:.4f}", flush=True)

    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"model_state_dict": state, "config": cfg, "global_step": 0, "epoch": 0}, args.out)
    with open(args.out + ".json", "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
