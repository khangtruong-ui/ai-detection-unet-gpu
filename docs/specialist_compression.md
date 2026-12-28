# Making the specialist smaller and cheaper

Question: how far can the DINOv3 ViT-L + LoRA specialist (`vitl_lora_ft768`,
[focal_v6_specialist_routing.md](focal_v6_specialist_routing.md)) be compressed without losing MVSS-v1 accuracy?
Run on 27 December 2026 on one Colab T4 (high-RAM shape, fp16).

## Verdict

* **Compress the input and the file, not the network.** Dropping flip TTA halves the compute for -0.005 IoU, and
  8-bit weights make the file 4x smaller (308 MB) for almost nothing. Together they pass the bar, with no training.
* **More compression is available by lowering resolution, at a price:** 3.1x less compute for -0.012 (640 px), 7x for
  -0.023 (448 px), 10x for -0.037 (384 px).
* **No smaller network beat simply lowering the resolution.** The two carried furthest (first 18 blocks, ViT-B) are both
  worse than the full model at a lower resolution that costs less. Narrower MLPs, dropped blocks, ViT-S+ and
  ConvNeXt-Small were only screened for 1,500 steps on dev, and were further behind.

**Bar, fixed before any run:** at least 2x less compute, and at most 0.01 IoU lost on the 1,660 eval images, both for
the specialist alone and routed with FOCAL v5. Choices were made on the 520 dev images.

The reference is the specialist as the current routed system uses it: the native picture at 768 px, averaged with its
mirror image (TTA): **0.6576 alone, 0.7084 routed** on eval, 1,954 GFLOPs per pass, two passes, a 1,234 MB file.

FLOPs are PyTorch `FlopCounterMode` counts for one image and one pass (`scripts/compress_profile.py`). "Compute saved"
is against the reference's two passes, 3,908 GFLOPs per image. Metrics are
mean IoU with the protocol post-processing from cached maps, with paired bootstrap 95 % CIs
(`scripts/compress_score.py`).

## 1. Without training (eval, 1,660 images)

| Setting | GFLOPs per image | Compute saved | T4 img/s | File | Alone, change [95 % CI] | Routed, change [95 % CI] | Bar |
|---|---:|---:|---:|---:|---|---|---|
| reference: 768 px, TTA | 3,908 | 1x | 3.0 | 1,234 MB | 0 (0.6576) | 0 (0.7084) | |
| 640 px, TTA | 2,496 | 1.6x | 5.0 | 1,234 MB | -0.0049 [-0.0083, -0.0016] | -0.0061 [-0.0100, -0.0022] | under 2x |
| **768 px, no TTA** | 1,954 | **2.0x** | 6.0 | 1,234 MB | -0.0053 [-0.0081, -0.0025] | -0.0040 [-0.0077, -0.0003] | **passes** |
| **same, 8-bit weights** | 1,954 | **2.0x** | 6.0 | **308 MB** | -0.0055 [-0.0083, -0.0026] | -0.0058 [-0.0101, -0.0018] | **passes** (CI touches -0.01) |
| 512 px, TTA | 1,486 | 2.6x | 8.4 | 1,234 MB | -0.0138 [-0.0189, -0.0088] | -0.0151 [-0.0204, -0.0099] | fails |
| 640 px, no TTA | 1,248 | 3.1x | 9.9 | 1,234 MB | -0.0116 [-0.0160, -0.0072] | -0.0111 [-0.0160, -0.0060] | fails, just |
| 448 px, no TTA | 551 | 7.1x | 21 | 1,234 MB | -0.0231 [-0.0296, -0.0164] | -0.0257 [-0.0318, -0.0194] | fails |
| 384 px, no TTA | 395 | 9.9x | 29 | 1,234 MB | -0.0369 [-0.0443, -0.0292] | -0.0399 [-0.0474, -0.0323] | fails |
| 320 px, no TTA | 269 | 14.5x | 42 | 1,234 MB | -0.0537 [-0.0625, -0.0447] | -0.0565 [-0.0655, -0.0477] | fails |

**End to end** (`sid-cross-eval`, MVSS-v1 protocol, 40 images per sub-dataset, 560, T4, fp16): the routed native
config scores 0.7164 with TTA (the value on record for it) and **0.7188 without**
(`focal_dinov3_native_notta.yaml`; F1 0.790, AUROC 0.950). Unpaired 95 % intervals are about ±0.025, so this shows the
config works and is level, not that it is better; the paired evidence is the offline -0.0040.

Throughput with TTA is the one-pass figure halved. The low sizes lose more on eval than on dev (448 px: -0.013 alone on
dev), so size them on eval-like data.

**The bar is met with no training**: drop the TTA (`configs/experiments/routed/focal_dinov3_native_notta.yaml`), and
ship the weights in 8 bits if size matters.

Storage, on dev (768 px, no TTA), against the same model in fp16:

| Weights | Size | Alone | Routed |
|---|---:|---:|---:|
| LoRA merged, fp16 | 614 MB | 0.6469 | 0.7071 |
| 8-bit, one scale per output channel | 308 MB | -0.0003 [-0.0013, +0.0007] | -0.0048 [-0.0105, -0.0004] |
| 6-bit (size computed, no file format written) | 230 MB | +0.0018 [-0.0044, +0.0076] | -0.0077 [-0.0166, +0.0012] |
| 4-bit (computed) | 153 MB | -0.1836 | -0.1707 |

Half of the 1,234 MB file is only fp32 storage. The 8-bit file (`quant/specialist_int8.pt` in
`KhangTruong/specialist-compress`) unpacks to exactly the weights scored here. It saves disk and download, **not**
compute or GPU memory.

## 2. Smaller networks: screening

Each arm: 1,500 steps at 512 px on the specialist's training mix, distilled from the 512 px specialist
(`vitl_lora_512`) unless stated. Dev IoU at 512 px from the trainer (no TTA, no post-processing). For scale: the full
specialist scored 0.507 after 1,500 steps and 0.608 after its 12,500.

| Arm | What it is | Dev IoU | GFLOPs at 768 (vs 1,954) | Parameters |
|---|---|---:|---:|---:|
| `cut18` | first 18 of 24 blocks, warm-started | 0.549 | 1,474 (1.3x) | 233M |
| `drop6` | 6 blocks chosen by greedy search, warm-started | 0.460 | 1,474 (1.3x) | 233M |
| `mlp50` | every MLP halved, warm-started | 0.449 | 1,489 (1.3x) | 208M |
| `vitb_lora` | DINOv3 ViT-B + LoRA r32 | 0.437 | 621 (3.1x) | 90M |
| `vitb_nokd` | ViT-B fine-tuned whole, **labels only** | 0.410 | 620 (3.2x) | 89M |
| `vitb` | ViT-B fine-tuned whole | 0.397 | 620 (3.2x) | 89M |
| `convs_lr2e5` | DINOv3 ConvNeXt-Small fine-tuned whole | 0.388 | 281 (7.0x) | 53M |
| `cut12` | first 12 blocks, warm-started | 0.381 | 993 (2.0x) | 157M |
| `vitsp` | DINOv3 ViT-S+ fine-tuned whole | 0.375 | 257 (7.6x) | 32M |

What the screen says, and does not:

* **Every part of the ViT-L is doing work.** One block can go for free (greedy search: block 20, 0.606 → 0.612 before
  any training), six cannot (0.33). Halving the MLPs drops it to 0.17 before training.
* **Importance before fine-tuning is a poor guide.** The greedy choice of six blocks recovered less (0.460) than
  cutting the last six (0.549).
* **Narrower MLPs barely pay:** half the MLP width saves only 24 % of the compute at this resolution.
* **Distillation did not help** ViT-B at this budget (0.397 against 0.410 with labels only) and made training about
  twice as slow, the teacher being the bottleneck on a T4. One seed, one loss weight, logit targets only.
* **The from-scratch arms were still climbing** at step 1,500, so their ranking says little about where they end.
* **ConvNeXt at backbone learning rate 1e-4 learned nothing** (0.07, the same output for every picture); 2e-5 works.
  ViT-B and ViT-S+ ran at 5e-5 and may also have been held back.

## 3. Longer runs

### ViT-B, fine-tuned whole, labels only

10,000 steps at 512 px (batch 12, backbone rate 3e-5), then 2,500 at 768 px (batch 6); about 3.6 hours on the T4.
No distillation: it had not helped in screening, and the run is about twice as fast without it.

Dev IoU during the 512 px stage: 0.423, 0.454, 0.466, 0.484, 0.491, 0.503 (step 6,000), 0.494, 0.491, 0.495, 0.495. On its
own held-out training sources it kept rising (0.42 → 0.60) while the benchmark stayed flat. At 768 px it reached 0.535.

| ViT-B on eval | GFLOPs per pass | Alone | Change | Routed | Change [95 % CI] |
|---|---:|---:|---:|---:|---|
| 768 px, no TTA | 620 (6.3x less than the reference) | 0.5253 | -0.1323 | 0.6174 | -0.0910 [-0.1029, -0.0795] |
| 768 px, TTA | 620 x 2 | 0.5275 | -0.1301 | 0.6208 | -0.0876 [-0.0991, -0.0760] |
| 640 px, TTA | 389 x 2 | 0.5104 | -0.1472 | 0.6078 | -0.1006 [-0.1125, -0.0883] |

89M parameters, a 178 MB fp16 file, 17 images/s against 6 at 768 px, 1.1 GB peak inference memory against 1.7.
**Fails the bar by an order of magnitude.** The full model at 448 px is cheaper (551 GFLOPs) and loses 0.023
instead of 0.132.

### First 18 blocks, longer

From the screening checkpoint, labels only, with a rule fixed before starting: continue only if dev IoU reaches 0.575
at step 2,000 (the full specialist was at 0.580 at step 2,500, and ended at 0.608). It reached 0.550 and **0.566**, so
it was stopped there. Its step-2,000 checkpoint, at native 768 px:

| `cut18` on eval | GFLOPs per image | Alone | Change | Routed | Change [95 % CI] |
|---|---:|---:|---:|---:|---|
| 768 px, no TTA | 1,474 (2.7x less) | 0.6106 | -0.0470 | 0.6851 | -0.0233 [-0.0308, -0.0158] |
| 768 px, TTA | 2,948 (1.3x) | 0.6155 | -0.0421 | 0.6880 | -0.0204 [-0.0277, -0.0130] |
| 640 px, TTA | 1,884 (2.1x) | 0.5985 | -0.0591 | 0.6796 | -0.0288 [-0.0368, -0.0208] |

It was not given a 768 px fine-tune, so it may be somewhat underrated; the full model at 640 px is still cheaper
(1,248) and four times closer (-0.012).

## 4. What this means for the routed system

FOCAL v5 runs at about 0.9 images/s on the same T4, so it sets the routed speed: about 0.69 images/s with the
reference specialist, 0.78 without TTA, 0.86 with the specialist at 448 px. Speeding the routed system up further
needs FOCAL replaced or removed, not a smaller specialist.

## 5. Reproduce

```bash
pip install -e ".[dino]"
# training sources, benchmark parquet files in crosstest/ (flat), cached maps gt_*, prob_v5_*, prob_base_* in probes/
# (KhangTruong/local-stats-localizer, evaluation/mvss)
T=hf://KhangTruong/focal-v6-specialist:vitl_lora_ft768/checkpoint_best.pt
python scripts/probe_cache.py --data-dir crosstest --out probes --sets dev eval --image-size 448 --model low448=$T
python scripts/compress_score.py --probes probes --split eval --reference base --variants low448
python scripts/compress_profile.py --sizes 448 768 --out profile.json teacher=$T

# end to end
sid-cross-eval --cross-configs configs/cross-eval/MVSS-v1-protocol.yaml \
  --model-configs configs/experiments/routed/focal_dinov3_native.yaml \
    configs/experiments/routed/focal_dinov3_native_notta.yaml \
  --samples-per-dataset 40 --override data.dataset_name=crosstest --no-detach --force

# 8-bit file, and back to a checkpoint
python scripts/compress_quant.py --model $T --bits 8 --pack specialist_int8.pt
python scripts/compress_quant.py --unpack specialist_int8.pt --out checkpoint.pt

# screening arm (here ViT-B, distilled; drop --teacher for labels only)
python scripts/train_specialist.py --config configs/experiments/dino_lora/dinov3l_mix.yaml \
  --benchmark-dir crosstest --data-root train_src --out outputs/vitb --steps 1500 --eval-every 750 \
  --teacher hf://KhangTruong/focal-v6-specialist:vitl_lora_512/checkpoint_best.pt \
  --override model.backbone_name=vit_base_patch16_dinov3.lvd1689m model.lora_r=0 model.train_backbone=true \
    training.backbone_learning_rate=0.00005
# other arms: model.depth=18 'model.layer_indices=[5,11,14,17]' with --init-from the teacher checkpoint;
# block dropping and narrow MLPs come from scripts/compress_surgery.py
```

Checkpoints, screening and result JSONs, probability maps, logs and the 8-bit file:
`KhangTruong/specialist-compress` (private). Weights derived from DINOv3 carry the
[DINOv3 licence](https://ai.meta.com/resources/models-and-libraries/dinov3-license/).

## 6. Limits

* One seed per arm. Screening differences of 0.01 to 0.02 mean little.
* Dev images of MVSS-v1 were used to choose; the 320 to 448 px rows were added after seeing 448 px on dev.
* The smaller networks had far less training than the specialist (at most about 3.6 hours). A much longer schedule,
  feature-level distillation or a better pretrained small backbone could change their ranking against resolution.
* Speed was measured on a T4. Compute ratios should carry over, images per second will not.
* FOCAL v5 is the slower half of the routed system (about 0.9 images/s on a T4 against 6 for one specialist pass), so
  none of this speeds the routed system up much. That needs FOCAL replaced or removed.
* Not tried: token merging or pruning, attention windows, feature-level distillation, INT8 activations (which would
  save compute), a clean-picture false-alarm check of the compressed settings.
