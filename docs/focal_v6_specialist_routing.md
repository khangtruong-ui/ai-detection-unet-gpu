# FOCAL v6: route each image between FOCAL v5 and a generative-edit specialist

> **TL;DR** — HEADLINE_PLACEHOLDER

## 0. Why

FOCAL v5 scores 0.4458 on the MVSS-v1 protocol ([focal_v5_diverse_mix_adaptation.md](focal_v5_diverse_mix_adaptation.md)).
It is good on classical splicing and close to zero on generative edits (`COCO_Inpaint` 0.020, `IMD2020` 0.057,
OpenSDID SDXL 0.084), and eight variants of its refiner all landed within 0.405–0.451. So this work freezes v5,
trains a second detector for generative edits, and returns **one of the two masks per image**.
The pre-experiment plan is in [focal_v6_research_report.md](focal_v6_research_report.md).

## 1. The CASIA_V2 finding affects earlier FOCAL results too

`scripts/audit_casia_overlap.py`: of the 120 `CASIA_V2` test images, **104 show a picture that is in CASIA-v2.0
training data, and 93 are identical in picture and mask**. FOCAL v4/v5 (and #42's numbers) were trained on that
data, so their `CASIA_V2` score (0.89) is not a generalization result. `CASIA_V1` has 8 of 120 same-picture matches
and no identical pair. Every table below is therefore also given **without `CASIA_V2`**.

## 2. The specialist

| Part | Choice |
|---|---|
| Model (`dino_lora`) | DINOv3 ViT-L/16 (timm), frozen, LoRA r=16 on every attention `qkv`, decoder over 4 layers |
| Data (`configs/experiments/dino_lora/dinov3l_mix.yaml`) | OpenSDI/OpenSDID+ (SD1.5, SD2, SDXL, SD3, Flux partial edits), DEAL-300K, SID_Set, CASIA-v2.0, DEFACTO-84k |
| Loss / optimiser | BCE (pos. weight 1.5) + Dice, AdamW, decoder `3e-4`, LoRA `1e-4`, EMA 0.998 |
| Schedule | 12,500 steps at 512 px (batch 12), then a fine-tune at 768 px (best dev at step 2,625) |

Training images within 2 bits (64-bit difference hash) of any benchmark image are dropped (10 bits for CASIA-v2.0).

### Screening (1,500 steps each, same data and seed, dev IoU)

| Variant | dev IoU |
|---|---:|
| DINOv3 ViT-L + LoRA | **0.507** |
| + high-pass noise branch | 0.504 |
| ViT-L frozen, decoder only | 0.411 |
| DINOv2 ViT-B + LoRA | 0.377 |

Inference size on that checkpoint: 512 → 0.506, 768 → 0.542, 1024 → 0.547.
The longer runs reached 0.611 (512 px, step 11,250) and 0.648 (768 px fine-tune, step 2,625).

## 3. Routing

Unions and averages keep FOCAL's confident wrong regions (`max` 0.550 and `mean` 0.689 on dev, against 0.709 for
routing), so one mask is returned whole. Three label-light rules (`scripts/probe_fuse.py`):

* **confidence** — no parameters: take the specialist when its mean foreground probability exceeds FOCAL's.
* **linear router** — ridge regression on 13 label-free map statistics, fitted on 520 labelled benchmark *dev*
  images that are disjoint from the reported ones.
* **source router** — the same regression fitted only on held-out images of the training sources.

## 4. Results (MVSS-v1 protocol, 120 images per sub-dataset)

Metric: per-image IoU / F1 at 0.5 after the protocol post-processing, averaged over images with a non-empty mask.
Δ is paired per image, 95 % bootstrap CI.

### 4.1 Offline, from cached probability maps (specialist loads the original image at 768 px)

| System | IoU | F1 | Δ IoU vs v5 | IoU without CASIA_V2 |
|---|---:|---:|---:|---:|
| FOCAL v5 | 0.4454 | 0.5007 | — | 0.4104 |
| Specialist alone, 512 px training | 0.6581 | 0.7393 | +0.213 [+0.191, +0.234] | 0.6510 |
| Specialist alone, 768 px fine-tune | 0.6514 | 0.7304 | +0.206 [+0.184, +0.228] | 0.6444 |
| v5 ↔ specialist, source router | 0.6799 | 0.7539 | +0.234 [+0.214, +0.256] | 0.6712 |
| v5 ↔ specialist, confidence | 0.7026 | 0.7728 | +0.257 [+0.239, +0.275] | 0.6871 |
| v5 ↔ specialist, linear router | **0.7109** | **0.7809** | +0.266 [+0.247, +0.284] | **0.6982** |

The 768 px fine-tune won on dev (0.648 vs 0.611) and was kept for that reason. On test the 512 px run is slightly
better alone (0.658 vs 0.651) and slightly worse routed (0.701 vs 0.711): treat the two as equal.

### 4.2 End to end

END_TO_END_PLACEHOLDER

### 4.3 Per sub-dataset

PER_DATASET_PLACEHOLDER

## 5. Leak audit of the specialist

`scripts/audit_eval_overlap.py` hashes all 147,323 training images and compares every near match with the test
image. No test image's *edit* was trained on. The same *picture* (with a different edit or none) was trained on for
9 `COCO_Inpaint` and 4 `OpenSDID_SD1.5` test images. Dropping those 13 (1,647 left):

| System | IoU | without CASIA_V2 |
|---|---:|---:|
| FOCAL v5 | 0.4480 | 0.4129 |
| Specialist (768 px) | 0.6516 | 0.6447 |
| v5 ↔ specialist, confidence | 0.7033 | 0.6877 |
| v5 ↔ specialist, linear router | 0.7116 | 0.6988 |

No `CASIA_V2` test picture reached the specialist's training (the 10-bit filter removed 105 of them).

## 6. What this does and does not show

* The gain is measured on **known domains**: the training sources include the generators behind several
  sub-datasets (OpenSDID, SID_Set, CASIA). It says little about a generator neither model has seen.
* The linear router uses benchmark labels (from disjoint images). The confidence rule and source router use none.
* `HiFi_IFDL` gets worse with routing (0.415 → 0.385), and the specialist alone scores 0.22 there.
* The metric ignores authentic images, so false positives on clean images are not measured.
* Test results were computed for more than one specialist (512 and 768 px). Choices were made on dev.
* An earlier no-training baseline (FOCAL ↔ MaskCLIP ↔ TruFor router) reached 0.5051.

## 7. Reproduce

```bash
pip install -e ".[all]"
# routed model, end to end
sid-cross-eval --cross-configs configs/cross-eval/MVSS-v1-protocol.yaml \
  --model-configs configs/experiments/routed/focal_dinov3.yaml --samples-per-dataset 120 --no-detach

# train the specialist
python scripts/train_specialist.py --config configs/experiments/dino_lora/dinov3l_mix.yaml \
  --benchmark-dir crosstest --data-root train_src --out outputs/s512 --steps 12500
# 768 px stage: the same command with --init-from outputs/s512/checkpoint_best.pt and
#   --override 'data.image_size=[768,768]' (plus a smaller batch and learning rates)

# offline scoring of fusion rules
python scripts/probe_cache.py --sets dev eval --out probes \
  --model v5=KhangTruong/focal-v5-diverse-mix
python scripts/probe_cache.py --sets dev eval --out probes --image-size 768 \
  --model ft768=hf://KhangTruong/focal-v6-specialist:vitl_lora_ft768/checkpoint_best.pt
python scripts/probe_fuse.py --probes probes --baseline v5 --expert ft768 \
  --report ft768 ft768:route ft768:route_confidence
```

## 8. Checkpoints

`KhangTruong/focal-v6-specialist` on the Hugging Face Hub (currently **private**):

* `vitl_lora_ft768/checkpoint_best.pt` — the specialist used above
* `vitl_lora_512/checkpoint_best.pt` — the 512 px run
* `evaluation/` — cached probability maps, fusion logs, leak audit

FOCAL v5: `KhangTruong/focal-v5-diverse-mix`. The DINOv3 weights and anything derived from them carry the
[DINOv3 licence](https://ai.meta.com/resources/models-and-libraries/dinov3-license/).
