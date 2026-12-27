# Making the specialist smaller and cheaper

Question: how far can the DINOv3 ViT-L + LoRA specialist (`vitl_lora_ft768`,
[focal_v6_specialist_routing.md](focal_v6_specialist_routing.md)) be compressed without losing MVSS-v1 accuracy?
Run on 27 December 2026 on one Colab T4 (high-RAM shape, fp16).

**Bar, fixed before any run:** at least 2x less compute, and at most 0.01 IoU lost on the 1,660 eval images, both for
the specialist alone and routed with FOCAL v5. Choices were made on the 520 dev images.

The reference is the specialist as the current routed system uses it: the native picture at 768 px, averaged with its
mirror image (TTA): **0.6576 alone, 0.7084 routed** on eval, 1,954 GFLOPs per pass, two passes, a 1,234 MB file.

FLOPs are PyTorch `FlopCounterMode` counts for one image and one pass (`scripts/compress_profile.py`). Metrics are
mean IoU with the protocol post-processing from cached maps, with paired bootstrap 95 % CIs
(`scripts/compress_score.py`).

## 1. Without training (eval, 1,660 images)

| Setting | Compute saved | File | Alone, change [95 % CI] | Routed, change [95 % CI] | Bar |
|---|---:|---:|---|---|---|
| **768 px, no TTA** | 2.0x | 1,234 MB | -0.0053 [-0.0081, -0.0025] | -0.0040 [-0.0077, -0.0003] | **passes** |
| **same, 8-bit weights** | 2.0x | **308 MB** | -0.0055 [-0.0083, -0.0026] | -0.0058 [-0.0101, -0.0018] | **passes** (CI touches -0.01) |
| 640 px, TTA | 1.6x | 1,234 MB | -0.0049 [-0.0083, -0.0016] | -0.0061 [-0.0100, -0.0022] | under 2x |
| 640 px, no TTA | 3.1x | 1,234 MB | -0.0116 [-0.0160, -0.0072] | -0.0111 [-0.0160, -0.0060] | fails, just |
| 512 px, TTA | 2.3x | 1,234 MB | -0.0138 [-0.0189, -0.0088] | -0.0151 [-0.0204, -0.0099] | fails |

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
| 768 px, no TTA | 620 (3.2x less) | 0.5253 | -0.1323 | 0.6174 | -0.0910 [-0.1029, -0.0795] |
| 768 px, TTA | 620 x 2 | 0.5275 | -0.1301 | 0.6208 | -0.0876 [-0.0991, -0.0760] |
| 640 px, TTA | 389 x 2 | 0.5104 | -0.1472 | 0.6078 | -0.1006 [-0.1125, -0.0883] |

89M parameters, a 178 MB fp16 file, 17 images/s against 6 at 768 px, 1.1 GB peak inference memory against 1.7.
**Fails the bar by an order of magnitude.**

## 4. Limits

* One seed per arm. Screening differences of 0.01 to 0.02 mean little.
* Dev images of MVSS-v1 were used to choose; eval numbers are given for every setting listed in section 1.
* Speed was measured on a T4. Compute ratios should carry over, images per second will not.
* FOCAL v5 is the slower half of the routed system (about 0.9 images/s on a T4 against 6 for one specialist pass), so
  none of this speeds the routed system up much. That needs FOCAL replaced or removed.
* Not tried: token merging or pruning, attention windows, feature-level distillation, INT8 activations (which would
  save compute), a clean-picture false-alarm check of the compressed settings.
