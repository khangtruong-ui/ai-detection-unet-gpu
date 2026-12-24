# DINO-Hook: integrating the DINOv3 + LoRA + ViT-Hook localizer, and a benchmark ground-truth fix

## 1. The model

`dino_hook` (`sid_unet/models/dino_hook.py`): a frozen DINOv3 ViT-L/16 with rank-64 LoRA on every attention `qkv`,
four ViT-Hook modules that read its last block from a CNN pyramid at 1/8 to 1/32, an FPN over the 1/4 and 1/8
levels and a small convolutional decoder. ViT-Hook and the deformable attention are vendored under
`sid_unet/models/third_party/` with their Apache 2.0 licences. DINOv3 weights carry the DINOv3 licence.

Fidelity to the source code that was handed over:

* Outputs are identical to the original implementation (max absolute difference 0.0 at two input sizes, checked
  with a tiny DINOv3 and random trained weights).
* Checkpoints of the original training script load with `DinoHookLocalizer.load_original_checkpoint`.
* LoRA is a weight parametrization instead of PEFT's wrapper (same arithmetic; a test compares the two).
* The original boundary loss (BCE + 20 x BCE in a 7 x 7 square band) is available as `edge_weight: 20`,
  `edge_kernel_shape: square`.

Added for training here: LoRA warm start from a `dino_lora` checkpoint (`--lora-from`; the backbone then computes
exactly what the specialist's did), fp16 with loss scaling on GPUs without native bf16, resume, and checkpoints
that hold only the trained tensors.

## 2. Benchmark audit (MVSS-v1 protocol split, all 16,927 rows)

`scripts/audit_benchmark.py`.

| Finding | Effect | Action |
|---|---|---|
| `COCO_Inpaint`: 1,250 of 2,000 images are **mirror-padded** (to a multiple of 8) while the mask keeps the original size; the loader stretched the mask over the padding | ground truth misaligned: 75 of the 120 evaluated images, IoU between old and corrected mask 0.90 on average, 0.60 worst | **fixed** (`pad_mask_like_image`): the mask is mirror-padded like the image |
| Every row is a tampered image (`label = 1`) | false positives on authentic images are never measured | documented |
| `HiFi_IFDL`: 1,123 grey masks (face-swap blend weights) | binarizing at 128 gives the swapped face region | no change |
| Duplicates: 2 NIST16 pairs, 1 IMD2020_RealLife picture | negligible | no change |
| Empty / full / `{0,1}`-encoded ground truth | none found | - |

Effect of the fix on existing results (cached probability maps, `scripts/probe_fuse.py`):

| System | old ground truth | corrected |
|---|---:|---:|
| FOCAL v5 | 0.4454 | 0.4454 |
| DINOv3+LoRA specialist (768 px) | 0.6514 | 0.6516 |
| routed, confidence | 0.7026 | 0.7028 |
| routed, linear router | 0.7109 | 0.7111 |

The averages barely move because current models score about 0.45 on `COCO_Inpaint`; the old masks capped what
a perfect model could reach on the affected images at about 0.90.

## 3. Training

`scripts/train_specialist.py` with `configs/experiments/dino_hook/dinov3l_hook_mix.yaml`: 11 public sources, every
training picture whose perceptual hash is near a benchmark picture removed, loss BCE (positive weight 1.5) + Dice,
one Colab T4. LoRA is warm-started from the DINOv3+LoRA specialist of `docs/focal_v6_specialist_routing.md`
(its rank-16 weights embedded in the first 16 of 64 ranks), drop path 0.1. Checkpoints and histories:
`KhangTruong/dino-hook-localizer` (private).

| Stage | Trained | Input | Steps × batch | Dev IoU during training |
|---|---|---:|---|---|
| A | hook + decoder, LoRA frozen, lr 3e-4 | 448 | 3,400 × 8 (stopped: flat) | 0.543, 0.581, 0.579, 0.579 (steps 750 … 3000) |
| B | hook + decoder lr 1e-4, LoRA lr 2e-5, from A's best | 640 | 1,650 × 4 | 0.603, 0.598, 0.604, 0.600 (steps 400, 800, 1100, 1650) |

* Stage A stopped improving after 1,500 steps. Its best checkpoint scored 0.580 / 0.599 / 0.610 on dev at
  448 / 640 / 768 px, so inference size mattered more than further head-only steps.
* Stage B raised the mean IoU on held-out source images from 0.51 to 0.58, but moved the benchmark dev score far
  less.
* Inference size and checkpoint were chosen on dev: 0.598 (640), **0.612 (768)**, 0.613 (896); last checkpoint at
  768: 0.609.

**Not run:** the recipe the model came with (CASIA v2 only, BCE + 20 × boundary BCE). Its config is
`dinov3l_hook_casia.yaml`; no number here says how it performs.

Running this on a 12 GB host needed page-wise parquet reads, one loader worker, half-precision validation caches
and, for stage B, activation checkpointing in the backbone and the hooks.

## 4. Results

MVSS-v1 protocol, 1,660 evaluated images, corrected ground truth, protocol post-processing. Offline scores from
cached probability maps (`scripts/probe_cache.py`, `scripts/probe_fuse.py`). `Specialist` is the DINOv3+LoRA
linear-head model of PR #44, fed the loader's 512 px image upsampled to 768, as `dino_hook` is.
*AutoSplice* (italic in every table) is a separate set of 3,621 images, not part of the MVSS-v1 averages (section 6).

| System | IoU | F1 | IoU without CASIA_V2 | *AutoSplice IoU* | *AutoSplice F1* |
|---|---:|---:|---:|---:|---:|
| FOCAL v5 | 0.4454 | 0.5007 | 0.4104 | *0.5387* | *0.6584* |
| Specialist | 0.6377 | 0.7191 | 0.6298 | *0.7532* | *0.8454* |
| `dino_hook` | 0.6095 | 0.6942 | 0.6015 | *0.7347* | *0.8323* |
| mean of specialist and `dino_hook` | 0.6365 | 0.7159 | 0.6288 | *0.7525* | *0.8447* |
| routed FOCAL / specialist, confidence | 0.6893 | 0.7610 | 0.6728 | *0.7291* | *0.8228* |
| routed FOCAL / specialist, linear router | 0.6958 | 0.7678 | 0.6830 | *0.7100* | *0.8094* |
| routed FOCAL / `dino_hook`, confidence | 0.6687 | 0.7433 | 0.6510 | *0.7022* | *0.8026* |
| routed FOCAL / `dino_hook`, linear router | 0.6764 | 0.7511 | 0.6623 | *0.7077* | *0.8105* |
| routed FOCAL / mean of both, linear router | 0.6927 | 0.7651 | 0.6804 | *0.7261* | *0.8240* |
| routed among all three, linear router | 0.6969 | 0.7689 | 0.6842 | *0.7159* | *0.8153* |

**`dino_hook` did not improve the benchmark score.** Alone it is below the specialist (0.610 against 0.638).
Averaging it with the specialist adds nothing (0.637), and a three-way router is within noise of the two-way one
(0.697 against 0.696).

| Sub-dataset | FOCAL v5 | Specialist | `dino_hook` |
|---|---:|---:|---:|
| CASIA_V1 | 0.840 | 0.832 | 0.753 |
| CASIA_V2 | 0.894 | 0.739 | 0.711 |
| COCO_Inpaint | 0.020 | 0.434 | 0.393 |
| CocoGlide | 0.495 | 0.849 | 0.837 |
| Columbia_Gray | 0.946 | 0.674 | 0.641 |
| Coverage | 0.607 | 0.594 | 0.509 |
| HiFi_IFDL | 0.415 | 0.198 | 0.167 |
| IMD2020 | 0.057 | 0.560 | 0.619 |
| IMD2020_RealLife | 0.604 | 0.524 | 0.521 |
| NIST16 | 0.520 | 0.595 | 0.632 |
| OpenSDID_Flux.1 | 0.220 | 0.720 | 0.674 |
| OpenSDID_SD1.5 | 0.117 | 0.725 | 0.669 |
| OpenSDID_SDXL | 0.084 | 0.681 | 0.610 |
| SAGI-D | 0.443 | 0.795 | 0.781 |
| *AutoSplice* | *0.539* | *0.753* | *0.735* |

`dino_hook` is ahead on IMD2020 (+0.06) and NIST16 (+0.04). IMD2020 is one of its two training sources that the
specialist did not have (the other is inpainted COCO), so that gain is in-domain; it did not gain on
`COCO_Inpaint`. It is behind on the OpenSDID sub-datasets and `Coverage`.

This is not a like-for-like comparison of the two decoders: the specialist was trained for 16,000 steps with its
LoRA trainable, on an L4; the `dino_hook` checkpoint evaluated here saw 1,500 steps with its LoRA frozen and 1,100
with it trainable, on a T4.

## 5. What did improve: flip TTA on the specialist

The routed model now accepts `expert_flip_tta: true` (mean probability over the image and its mirror image; also a
list of experts to average). Chosen on dev (best routed score 0.698 without, 0.708 with), then measured on the
evaluation images:

| Offline IoU, corrected ground truth | without TTA | with TTA | *AutoSplice without TTA* | *AutoSplice with TTA* |
|---|---:|---:|---:|---:|
| Specialist alone | 0.6377 | 0.6438 | *0.7532* | *0.7577* |
| routed, confidence (default rule) | 0.6893 | 0.6933 | *0.7291* | *0.7293* |
| routed, linear router | 0.6958 | 0.6977 | *0.7100* | *0.7133* |

A small gain (+0.004 on the default rule) for one extra specialist pass per image.
Config: `configs/experiments/routed/focal_dinov3_tta.yaml`.

**Official run** (`sid-cross-eval`, that config, T4): IoU **0.6932** (95 % CI 0.6781–0.7084), F1 0.7634, AUROC 0.9454,
pixel accuracy 0.9361, 1,660 images; offline 0.6933. PR #44's official run without TTA, on the old ground truth,
was 0.6884. Reports: `evaluation/end_to_end/` of `KhangTruong/dino-hook-localizer`.

| Sub-dataset | IoU | Sub-dataset | IoU |
|---|---:|---|---:|
| CASIA_V1 | 0.867 | IMD2020 | 0.544 |
| CASIA_V2 | 0.902 | IMD2020_RealLife | 0.630 |
| COCO_Inpaint | 0.415 | NIST16 | 0.678 |
| CocoGlide | 0.833 | OpenSDID_Flux.1 | 0.714 |
| Columbia_Gray | 0.954 | OpenSDID_SD1.5 | 0.709 |
| Coverage | 0.683 | OpenSDID_SDXL | 0.669 |
| HiFi_IFDL | 0.318 | SAGI-D | 0.788 |

## 6. `dino_hook` alone, end to end, and AutoSplice

[`KhangTruong/AutoSplice`](https://huggingface.co/datasets/KhangTruong/AutoSplice): 3,621 DALL-E 2 edits with binary
masks, **all** of them evaluated, under the MVSS-v1 protocol settings
(`configs/cross-eval/AutoSplice-MVSS-protocol.yaml`: 512 px, same post-processing; the older `autosplice.yaml` uses
384 px, so its scores are not comparable). Nothing was chosen or fitted on it: inference size, checkpoint, TTA and
routers all come from the MVSS-v1 dev images.

Official `sid-cross-eval` runs of `dino_hook` alone at 768 px (T4, fp16; checkpoint `eval768/checkpoint_best.pt`, the
stage B weights with `input_size: 768` recorded). Both equal the offline scores of section 4.

| Set | Images | IoU (95 % CI) | F1 | AUROC | Pixel accuracy |
|---|---:|---:|---:|---:|---:|
| MVSS-v1 | 1,660 | 0.6095 (0.5939-0.6250) | 0.6942 | 0.9313 | 0.9148 |
| *AutoSplice* | *3,621* | *0.7347 (0.7289-0.7405)* | *0.8323* | *0.9296* | *0.8740* |

What AutoSplice shows:

* **Routing hurts here.** Every routed system is below its expert used alone: specialist with TTA 0.758, routed 0.729
  (confidence) or 0.713 (linear router); `dino_hook` 0.735, routed 0.702 or 0.708. The routers' gain on MVSS-v1 does
  not carry over to this set, so the routed default is the best choice on MVSS-v1 and not in general.
* The specialist stays ahead of `dino_hook` (0.753 against 0.735), and averaging the two adds nothing (0.753).

How to read the numbers:

* Edited regions are large (median 44 % of the image): marking **every pixel** as edited already scores IoU 0.409 and
  F1 0.539.
* Every image is tampered, so false positives on authentic images are not measured here either.
* No training mix of FOCAL v5, the specialist or `dino_hook` lists AutoSplice. No perceptual-hash audit of those mixes
  against AutoSplice was run.
* Fused and routed rows are offline scores from cached maps; no routed model was run end to end on this set.

Reports, logs and probability maps: `evaluation/autosplice/` (and `evaluation/end_to_end_dino_hook/` for MVSS-v1) in
`KhangTruong/dino-hook-localizer`.

## 7. Reproduction

```bash
pip install -e ".[all]"
# audit of the benchmark ground truth (flat directory of cross_test-*.parquet files)
python scripts/audit_benchmark.py --help

# stage A, then stage B from its best checkpoint
python scripts/train_specialist.py --config configs/experiments/dino_hook/dinov3l_hook_mix.yaml \
  --benchmark-dir crosstest --data-root train_src --out outputs/hookA --steps 7500 --eval-every 750 \
  --lora-from hf://KhangTruong/focal-v6-specialist:vitl_lora_ft768/checkpoint_best.pt \
  --override 'data.image_size=[448,448]' data.batch_size=8 data.num_workers=1 training.freeze_lora=true \
    model.drop_path=0.1
python scripts/train_specialist.py --config configs/experiments/dino_hook/dinov3l_hook_mix.yaml \
  --benchmark-dir crosstest --data-root train_src --out outputs/hookB --steps 1650 --eval-every 550 \
  --init-from outputs/hookA/checkpoint_best.pt \
  --override 'data.image_size=[640,640]' data.batch_size=4 data.num_workers=1 training.learning_rate=0.0001 \
    training.lora_learning_rate=0.00002 model.drop_path=0.1 'model.vit_checkpoint_blocks=[0,24]'

# end to end
sid-cross-eval --cross-configs configs/cross-eval/MVSS-v1-protocol.yaml \
  --model-configs configs/experiments/routed/focal_dinov3_tta.yaml --samples-per-dataset 120 --no-detach

# dino_hook alone (add --samples-per-dataset 120 for MVSS-v1; never for AutoSplice, which has no `dataset` column)
sid-cross-eval --cross-configs configs/cross-eval/AutoSplice-MVSS-protocol.yaml \
  --checkpoints hf://KhangTruong/dino-hook-localizer:eval768/checkpoint_best.pt --precision fp16 --no-detach

# AutoSplice probability maps (one call per model, see sections 4 and 5 for the models)
python scripts/probe_cache.py --data-dir autosplice --out probes_as --sets eval --per-dataset 100000 \
  --dev-per-dataset 0 --precision fp16 --upsample-to 768 \
  --model hook768=hf://KhangTruong/dino-hook-localizer:stageB_lora640/checkpoint_best.pt
# copy gt_dev.npz and prob_*_dev.npz of MVSS-v1 into probes_as, so routers are fitted on MVSS-v1 dev only
python scripts/probe_fuse.py --probes probes_as --baseline v5 --expert hook768 \
  --report hook768 hook768:route_confidence hook768:route
```
