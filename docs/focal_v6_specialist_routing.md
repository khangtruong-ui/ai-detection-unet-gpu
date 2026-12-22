# FOCAL v6: route each image between FOCAL v5 and a generative-edit specialist

> **TL;DR** — On the MVSS-v1 protocol (1,660 test images), returning either FOCAL v5's mask or that of a
> DINOv3 + LoRA specialist, image by image, scores **0.688 IoU end to end** (F1 0.760, AUROC 0.946), against FOCAL v5's
> **0.445** (F1 0.501, AUROC 0.820), with a rule that uses no benchmark labels. Without the contaminated `CASIA_V2` set:
> 0.410 → 0.672. A linear router with the specialist reading the original image at 768 px reaches 0.711 offline.
> The gain is on domains close to the training data; it says little about unseen generators.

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
| Schedule | 12,500 steps at 512 px (batch 12), then 3,500 steps at 768 px (batch 5, decoder `1e-4`, LoRA `3e-5`; best dev at step 2,625) |

Training images within 2 bits (64-bit difference hash) of any benchmark image are dropped (10 bits for CASIA-v2.0).

### Screening (1,500 steps each, same data and seed, dev IoU)

| Variant | dev IoU |
|---|---:|
| DINOv3 ViT-L + LoRA | **0.507** |
| + high-pass noise branch | 0.504 |
| ViT-L frozen, decoder only | 0.411 |
| DINOv2 ViT-B + LoRA | 0.377 |

Inference size on that checkpoint: 512 → 0.506, 768 → 0.542, 1024 → 0.547.
During training the longer runs peaked at 0.611 (512 px run, scored at 512, step 11,250) and 0.648 (768 px stage, scored at 768, step 2,625).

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

Both checkpoints are scored at 768 px here, and they are close. On dev the 512 px run is marginally better alone
(0.651 vs 0.647) and the fine-tune better routed (linear 0.709 vs 0.704, confidence 0.709 vs 0.698), so the
fine-tune was kept. On test it is again slightly worse alone (0.651 vs 0.658) and slightly better routed
(0.711 vs 0.701).

### 4.2 End to end

The `routed` model (`configs/experiments/routed/focal_dinov3.yaml`) gets the protocol's 512 px image and upsamples
it to 768 px for the specialist. That loses detail compared with loading the original at 768 px, so the end-to-end
numbers are lower than section 4.1. Same scorer, specialist input upsampled (T4, fp16):

| System | dev IoU | test IoU | F1 | Δ IoU vs v5 | without CASIA_V2 |
|---|---:|---:|---:|---:|---:|
| Specialist alone | 0.6351 | 0.6375 | 0.7190 | +0.192 [+0.170, +0.213] | 0.6297 |
| v5 ↔ specialist, confidence (**default**) | **0.6977** | 0.6892 | 0.7609 | +0.244 [+0.226, +0.262] | 0.6727 |
| v5 ↔ specialist, linear router | 0.6923 | 0.6957 | 0.7677 | +0.250 [+0.232, +0.268] | 0.6829 |

The gap to section 4.1 is from upsampling alone: on the same T4, loading at 768 px gives 0.6521 (specialist),
0.7042 (confidence) and 0.7114 (linear), which matches the L4 numbers above.

The default is the confidence rule: it uses no benchmark labels and was the better rule on dev.
`rule: "linear"` with `configs/experiments/routed/router_focal_dinov3.json` selects the router.

**Official run** (`sid-cross-eval` on the routed config, default rule, T4, fp16, batch 2):

| Checkpoint | IoU | 95 % CI | F1 | AUROC | Pixel acc. | Precision | Recall |
|---|---:|---|---:|---:|---:|---:|---:|
| `routed_focal_v5_dinov3l` | **0.6884** | 0.6733–0.7036 | 0.7602 | 0.9456 | 0.9342 | 0.7668 | 0.8160 |

It matches the offline confidence-rule score (0.6892) to within 0.001, and every sub-dataset to within 0.01.
The logs and reports are in `evaluation/end_to_end/` of the checkpoint repo.

### 4.3 Per sub-dataset

Test IoU. The first four columns use the specialist upsampling the 512 px input (what the model does).

| Sub-dataset | FOCAL v5 | Specialist | Routed, confidence | Routed, linear | Routed, linear, 768 px load |
|---|---:|---:|---:|---:|---:|
| COCO_Inpaint | 0.020 | 0.432 | 0.418 | 0.430 | 0.445 |
| IMD2020 | 0.057 | 0.560 | 0.539 | 0.552 | 0.630 |
| OpenSDID_SDXL | 0.084 | 0.681 | 0.666 | 0.679 | 0.702 |
| OpenSDID_SD1.5 | 0.117 | 0.725 | 0.713 | 0.719 | 0.740 |
| OpenSDID_Flux.1 | 0.220 | 0.720 | 0.710 | 0.717 | 0.748 |
| HiFi_IFDL | 0.415 | 0.198 | 0.299 | 0.387 | 0.385 |
| SAGI-D | 0.443 | 0.795 | 0.776 | 0.792 | 0.813 |
| CocoGlide | 0.495 | 0.849 | 0.838 | 0.840 | 0.833 |
| NIST16 | 0.520 | 0.595 | 0.682 | 0.698 | 0.693 |
| IMD2020_RealLife | 0.604 | 0.524 | 0.613 | 0.607 | 0.591 |
| Coverage | 0.607 | 0.594 | 0.671 | 0.670 | 0.680 |
| CASIA_V1 | 0.840 | 0.832 | 0.867 | 0.871 | 0.868 |
| CASIA_V2 | 0.894 | 0.739 | 0.901 | 0.860 | 0.875 |
| Columbia_Gray | 0.946 | 0.674 | 0.953 | 0.914 | 0.945 |
| **mean over images** | **0.445** | **0.638** | **0.689** | **0.696** | **0.711** |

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
* `HiFi_IFDL` gets worse with routing (0.415 → 0.299 with the confidence rule, 0.387 with the linear router); the
  specialist alone scores 0.20 there. `Columbia_Gray` also dips with the linear router (0.946 → 0.914).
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
# 768 px stage (history: vitl_lora_ft768/history.json)
python scripts/train_specialist.py --config configs/experiments/dino_lora/dinov3l_mix.yaml \
  --benchmark-dir crosstest --data-root train_src --out outputs/ft768 --steps 3500 --eval-every 875 \
  --init-from outputs/s512/checkpoint_best.pt \
  --override 'data.image_size=[768,768]' data.batch_size=5 training.learning_rate=0.0001 training.lora_learning_rate=0.00003

# offline scoring of fusion rules
python scripts/probe_cache.py --sets dev eval --out probes \
  --model v5=KhangTruong/focal-v5-diverse-mix
python scripts/probe_cache.py --sets dev eval --out probes --image-size 768 \
  --model ft768=hf://KhangTruong/focal-v6-specialist:vitl_lora_ft768/checkpoint_best.pt
python scripts/probe_fuse.py --probes probes --baseline v5 --expert ft768 \
  --report ft768 ft768:route ft768:route_confidence
# the same with the specialist upsampling the 512 px input, as the routed model does; also refits the router
python scripts/probe_cache.py --sets dev eval --out probes --upsample-to 768 \
  --model up768=hf://KhangTruong/focal-v6-specialist:vitl_lora_ft768/checkpoint_best.pt
python scripts/probe_fuse.py --probes probes --baseline v5 --expert up768 \
  --report up768 up768:route up768:route_confidence --save-router router.json
```

## 8. Checkpoints

`KhangTruong/focal-v6-specialist` on the Hugging Face Hub (currently **private**):

* `vitl_lora_ft768/checkpoint_best.pt` — the specialist used above
* `vitl_lora_512/checkpoint_best.pt` — the 512 px run
* `evaluation/` — cached probability maps, fusion logs, leak audit

FOCAL v5: `KhangTruong/focal-v5-diverse-mix`. The DINOv3 weights and anything derived from them carry the
[DINOv3 licence](https://ai.meta.com/resources/models-and-libraries/dinov3-license/).
