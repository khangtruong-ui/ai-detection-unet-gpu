# FOCAL v5: Diverse Tamper-Mix Adaptation of FOCAL v4 (Colab L4 research session, Dec 2026)

- **Hugging Face weights & reports**: [`KhangTruong/focal-v5-diverse-mix`](https://huggingface.co/KhangTruong/focal-v5-diverse-mix) (`checkpoints/checkpoint_best.pt`, `versions/v1/`, `cross_evaluation/`)
- **Production config**: [`configs/experiments/focal/focal_v5_mix_e1.yaml`](../configs/experiments/focal/focal_v5_mix_e1.yaml)
- **Mix builder**: [`scripts/build_focal_mix.py`](../scripts/build_focal_mix.py) · **Warm start**: `training.init_from` · **Utilities**: [`scripts/wise_ft.py`](../scripts/wise_ft.py), [`scripts/model_soup.py`](../scripts/model_soup.py)
- **Tests**: [`tests/test_init_from_warm_start.py`](../tests/test_init_from_warm_start.py), [`tests/test_feature_residual_decoder.py`](../tests/test_feature_residual_decoder.py)
- **Hardware**: one Colab **L4** (23 GB), single GPU, ~10 h budget. Training 1.28 it/s at batch 2 (≈2.6 img/s), GPU util 95-100 % during train/eval.

> **TL;DR** — On the *repaired* benchmark (`Tampered-Images-Combined-Dataset-Fake`, 14 sub-datasets, 1,660 stratified samples) the PR #40 FOCAL v4 scores **0.4397 IoU**. A one-pass, 3,000-row fine-tune of v4's trainable head on a CASIA + DEAL300K + DEFACTO mix lifts it to **0.4458 IoU (+0.0061)**, F1 `0.4934 → 0.5010`, AUROC `0.8113 → 0.8204`, with **10 / 14 sub-datasets improving**. It is a *small, consistent* gain, **not** a step change: the 95 % CIs (±0.020) overlap. Eight further variants (LR sweeps, HRNet/ViT adaptation, relaxed refiner caps, a feature decoder, soups) all land in `0.405-0.451` and none beat the plain mix fine-tune. The diagnostic below explains why: the remaining error is dominated by **outright misses on generative-edit sets**, which a refiner on top of unsupervised clustering cannot fix.

---

## 1. The repaired benchmark changed the denominator, not v4's quality

PR #40 reported `0.4474` on 1,676 samples / 15 sub-datasets. The repaired `cross_test` has **14 sub-datasets** (`TGIF2_flux1dev` is gone; `SAGI-D` grew from 16 to 1,000 images, so it now contributes 120 samples instead of 16; `NIST16` was repaired). Re-evaluating the *unchanged* v4 checkpoint:

| v4 (re-evaluated, 1,660 samples, 120/sub-dataset) | Mean IoU | F1 | AUROC | Precision | Recall | Specificity |
|---|---:|---:|---:|---:|---:|---:|
| PR #40 report (old benchmark, T4 fp16) | 0.4474 | 0.5005 | 0.8237 | 0.5140 | 0.5828 | 0.9197 |
| **Repaired benchmark (L4)** | **0.4397** | **0.4934** | **0.8113** | 0.5166 | 0.5661 | 0.9261 |

The drop is explained by the sub-dataset mix: `SAGI-D` `0.7018 → 0.4137` (16 → 120 samples; the old 16 were evidently easier), `NIST16` `0.5287 → 0.5052`. Evaluation precision is **not** the cause: `--precision auto` selects **FP8 (e4m3)** on the L4 (SM 8.9), but a v4 FP16 re-run of the 40/sub-dataset probe gave `0.4464` vs `0.4463` in FP8.

> Always compare against the baseline re-measured on the *current* benchmark, never against the PR #40 number.

## 2. Method

1. **Diverse training mix** (`scripts/build_focal_mix.py`): `KhangTruong/MVSS-train-set` (CASIA-v2.0 train, DEFACTO-84k train, 16 evenly spaced shards) + `KhangTruong/DEAL300K-30K` (diffusion edits). ~~None of these is in the cross-test (leak-free).~~ **Correction:** 93 of the 120 CASIA_V2 test images are identical (picture and mask) to CASIA-v2.0 training images, so the CASIA_V2 score is contaminated; see [focal_v6_specialist_routing.md](focal_v6_specialist_routing.md#1-the-casia_v2-finding-affects-earlier-focal-results-too). Final train mix: `casia 4,354 / deal300k 7,987 / defacto 6,158 = 18,499` rows, validation 613; row-shuffled over 20 shards with a `dataset_source` column. `parquet-dataset-loader` only resolves splits for a local directory when files are **flat and split-prefixed** (`train-0000x-of-N.parquet`); sub-folders silently collapse into one split (train/val leakage).
2. **Warm start** (`training.init_from`): loads model weights only from a checkpoint / HF repo; optimizer, scheduler, epoch counter and best-score are fresh. (`--resume-repo` re-runs the stored epoch and *extends* `training.epochs`, so a clean single pass was impossible.)
3. **Recipe** (E1, shipped): v4 architecture unchanged (ViT + HRNet frozen; adapters, refiner, pre-neck, tap weights trainable), one pass over the first 3,000 rows of the mix, AdamW, LR `1.9e-5` (cosine-resume), fp16, batch 2 × accum 4, `prior_anchor_weight 1.5`. ≈ 19 min on an L4.

## 3. Main result (full protocol, identical 1,660 samples, `--samples-per-dataset 120`)

| Model | Mean IoU (95 % CI) | Dice/F1 | AUROC | Precision | Recall | Specificity |
|---|---|---:|---:|---:|---:|---:|
| FOCAL v4 (PR #40) | 0.4397 [0.4200, 0.4594] | 0.4934 | 0.8113 | 0.5166 | 0.5661 | **0.9261** |
| **FOCAL v5 (this PR, E1)** | **0.4458** [0.4262, 0.4654] | **0.5010** | **0.8204** | 0.5152 | **0.5911** | 0.9154 |
| Δ | **+0.0061** | +0.0076 | +0.0091 | −0.0014 | +0.0251 | −0.0107 |

| Sub-dataset | n | v4 IoU | v5 IoU | Δ IoU |
|---|---:|---:|---:|---:|
| CASIA_V1 | 120 | 0.8429 | 0.8413 | −0.0017 |
| CASIA_V2 | 120 | 0.8979 | 0.8909 | −0.0070 |
| COCO_Inpaint | 120 | 0.0188 | 0.0200 | +0.0012 |
| CocoGlide | 120 | 0.4909 | 0.5069 | +0.0161 |
| Columbia_Gray | 120 | 0.9460 | 0.9462 | +0.0002 |
| Coverage | 100 | 0.6241 | 0.6076 | −0.0164 |
| HiFi_IFDL | 120 | 0.3882 | 0.4184 | **+0.0302** |
| IMD2020 | 120 | 0.0506 | 0.0555 | +0.0049 |
| IMD2020_RealLife | 120 | 0.6181 | 0.6053 | −0.0128 |
| NIST16 (repaired) | 120 | 0.5052 | 0.5132 | +0.0080 |
| OpenSDID_Flux.1 | 120 | 0.2062 | 0.2173 | +0.0112 |
| OpenSDID_SD1.5 | 120 | 0.1090 | 0.1197 | +0.0107 |
| OpenSDID_SDXL | 120 | 0.0747 | 0.0857 | +0.0110 |
| SAGI-D | 120 | 0.4137 | 0.4403 | **+0.0266** |

Gains concentrate on the sets the mix is closest to (diffusion edits: HiFi, SAGI-D, OpenSDID ×3, CocoGlide); the small losses are on the classical splicing sets (Coverage, IMD2020_RealLife, CASIA_V2), at the cost of specificity (`0.926 → 0.915`).

**Honesty notes.** (i) Per-image IoU is not stored in the report, so a paired test is not possible; the 14-way sign pattern (10 up / 4 down) and the three-way agreement between the independent 40/sub-dataset probes E1/E2/E3 (+0.0044/+0.0038/+0.0027) are the evidence. (ii) The design choices (which variant ships) were made on the 40/sub-dataset probe, which is a subset of the full 120/sub-dataset set, so the headline is mildly optimistic. (iii) No threshold or post-processing was tuned.

## 4. Experiment log (40 / sub-dataset probe = 560 images, CI ±0.034; baseline v4 = 0.4463)

All variants: start from v4 `checkpoint_best.pt`, one pass over the first 3,000 mix rows unless noted.

| Exp | Change vs E1 | IoU | F1 | AUROC | Verdict |
|---|---|---:|---:|---:|---|
| v4 | — | 0.4463 | 0.5027 | 0.8147 | baseline |
| **E1** | `--resume-repo`, LR 1.9e-5 | **0.4507** | 0.5080 | 0.8228 | **shipped** (full: 0.4458) |
| E2 | `init_from`, LR 1e-4 | 0.4501 | 0.5074 | 0.8233 | = E1 |
| E3 | `init_from`, LR 3e-4 | 0.4490 | 0.5064 | 0.8274 | = E1, higher AUROC |
| E4 | + HRNet `stage4` trainable (`secondary_lr_multiplier` 0.25) | 0.4262 | 0.4863 | 0.8042 | **negative** (HiFi 0.415→0.281) |
| E5 | + LoRA r=8 on ViT blocks 20-23 (`qkv`,`proj`), 38 min/3k rows | 0.4450 | 0.5038 | 0.8210 | no gain, 2× slower |
| E6 | relaxed refiner caps (`cluster_residual_max_scale 4`, gain 1, no sep-gate), **no** bias/L2 reg | 0.4348 | 0.4870 | **0.8340** | bias drift: recall 0.52, spec 0.955 |
| E7 | E6 + restored `refiner_zero_mean_bias_weight 0.15`, `l2 0.03` | 0.4440 | 0.5034 | 0.8321 | COCO_Inpaint ×2.2 (0.029→0.063) but NIST16 −0.015 |
| soup | uniform soup of E1, E2, E3, E5, E7 | 0.4500 | 0.5078 | 0.8252 | = E1 |
| E9 | E7 + zero-init `feature_residual_decoder` (LR 5e-4, 6k rows) | 0.4051 | 0.4646 | 0.8098 | **negative** (recall 0.49, Columbia −0.05, NIST16 −0.11) |
| E8 | E7 recipe, 9k rows | aborted | | | stopped at 31 % to free the GPU for E9 |

Take-aways: (1) LR is irrelevant over 1.9e-5…3e-4 → the trainable head is saturated, not under-trained; (2) more capacity on the *feature* side (HRNet stage4, ViT LoRA, a feature decoder) does not help at this data/step scale and can hurt; (3) relaxing the refiner caps buys **AUROC** (+0.017) and generative-edit gains but loses on splicing sets, so IoU nets to zero — the caps and the zero-mean-bias penalty are load-bearing.

## 5. Why the headline barely moves (per-image diagnostic, v4, 20 images × 14 sub-datasets, threshold 0.5, no post-processing)

`miss` = IoU < 0.1 for the prediction **and** < 0.4 for its inverse; `flip` = IoU < 0.1 but inverse > 0.4 (polarity error).

| Sub-dataset | IoU | oracle-polarity IoU | flip % | **miss %** | GT area | pred area |
|---|---:|---:|---:|---:|---:|---:|
| COCO_Inpaint | 0.009 | 0.063 | 0 | **100** | 0.056 | 0.096 |
| IMD2020 | 0.013 | 0.023 | 0 | **100** | 0.013 | 0.134 |
| OpenSDID_SD1.5 | 0.073 | 0.169 | 0 | **85** | 0.100 | 0.138 |
| OpenSDID_Flux.1 | 0.123 | 0.263 | 10 | **60** | 0.209 | 0.169 |
| OpenSDID_SDXL | 0.230 | 0.322 | 5 | 40 | 0.212 | 0.133 |
| SAGI-D | 0.310 | 0.373 | 5 | 30 | 0.235 | 0.164 |
| classical sets (CASIA, Columbia, Coverage, IMD2020_RealLife) | 0.64-0.98 | ≈ IoU | ≤ 5 | ≤ 10 | | |
| **all (n = 280)** | **0.4586** | 0.5114 | **3.9** | **33.6** | | |

Polarity errors cost at most ≈ +0.05 IoU even with a perfect oracle; **34 % of images are plain misses**, concentrated in inpainting / diffusion-edit sets where the predicted region simply does not overlap the edit (e.g. `IMD2020`: GT covers 1.3 % of pixels, the prediction 13 %). A refiner that only sees detached *image-relative cluster descriptors* (bounded to ±0.55 logits and gated by cluster separability) cannot create evidence the clustering never found. A feature-level decoder (E9) did not learn that evidence either at this scale. Closing the gap probably needs supervised trace learning on the frozen features with far more data/steps, or a better unsupervised signal for small edits — see "Next steps".

### 5.1 No global threshold transfers (v4, IoU vs. binarisation threshold)

| threshold | 0.30 | 0.40 | 0.50 | 0.60 | 0.70 |
|---|---:|---:|---:|---:|---:|
| held-out mix validation (n = 613: CASIA / DEAL300K / DEFACTO) | 0.4376 | 0.4534 | 0.4660 | 0.4759 | **0.4820** |
| cross-test probe (n = 280, 20 / sub-dataset) | **0.4666** | 0.4634 | 0.4586 | 0.4432 | 0.4173 |

The two curves move in opposite directions (in-distribution wants a *higher* threshold, the cross-test a *lower* one), so a threshold tuned on validation data would hurt and one tuned on the test subset would be test-set tuning. All reported numbers use the protocol default `0.5`.

## 6. Engineering findings (reusable)

- **Colab L4**: `colab new --gpu L4` returned HTTP 503 for ≈ 17 min before succeeding (retry loop). VM: 12 vCPU, 52 GB RAM, 23 GB VRAM; Python 3.13, torch 2.14+cu130. Full install from `-e '.[all]'` ≈ 1 min.
- **GPU efficiency**: eval 95-100 % util (5.0 s/it at auto batch 4-6), training 100 % (1.28 it/s). A forgotten probe process halved eval speed for ~20 min — check `nvidia-smi --query-compute-apps` before each launch. `sid-train` ignores SIGTERM for minutes (use SIGKILL).
- **`sid-cross-eval` collision skip** also reads the checkpoint's HF-cache `cross_eval_reports/`: sub-sampled probes need `--force --output-dir <new>`.
- **`--override` is not repeatable** (last flag wins); pass several `key=value` after one flag.
- **HF lessons are recorded in** `.agents/skills/colab-gpu-ops/SKILL.md` (field notes).

## 7. Reproduce

```bash
# 1. Build the mix locally on the GPU VM (needs HF_TOKEN; ~10 GB temp)
python scripts/build_focal_mix.py --out /content/mix_C --n-deal 8000 --defacto-shards 16

# 2a. Exactly what shipped (E1): resume-based, LR 1.9e-5 after cosine-resume
sid-train --no-auto-resume --config configs/experiments/focal/focal_v5_mix_e1.yaml --output-dir outputs/e1 \
  --resume-repo hf://KhangTruong/focal-v4-manifold-casia:checkpoints/checkpoint_best.pt --resume-lr-mode reset --resume-lr 0.0001
# 2b. Clean equivalent with the new warm start (E2: same score, 0.4501 vs 0.4507 on the probe)
sid-train --no-auto-resume --config configs/experiments/focal/focal_v5_mix_e1.yaml --output-dir outputs/e2 --override \
  training.init_from=hf://KhangTruong/focal-v4-manifold-casia:checkpoints/checkpoint_best.pt \
  training.learning_rate=0.0001 data.train_samples_per_epoch=3000 data.val_samples_per_epoch=100 training.epochs=1

# 3. Standard evaluation (the numbers above)
sid-cross-eval --cross-configs configs/cross-eval/MVSS-v1-protocol.yaml \
  --checkpoints KhangTruong/focal-v5-diverse-mix --samples-per-dataset 120
```

## 8. Next steps (not attempted)

1. Train a supervised trace decoder with a *non-detached* path into adapters/LoRA **and** orders-of-magnitude more generative-edit data (full DEAL300K, BeyondTheBrush), evaluated per generator family — E9 shows a small decoder on detached features over-corrects.
2. Per-image calibration (cluster-separability-conditioned threshold) trained on the mix validation set, rather than a global threshold.
3. A dedicated small-edit proposal stage for `IMD2020`/`COCO_Inpaint` (GT < 6 % of pixels, prediction 10-13 %).
