# Local statistics (Wong & Ng, ICASSP 2025) on MVSS-v1: no gain

Question: does [Local Statistics for Generative Image Detection](https://arxiv.org/abs/2310.16684) improve our
localizer's MVSS-v1 cross-evaluation? Run on 26 December 2026 on one Colab T4 (fp16).

## Verdict

**No.** Adding the paper's statistics to the specialist gives no MVSS-v1 gain over the routed system without them
(FOCAL v5 or the specialist reading the native picture at 768 px), and is slightly worse than the same head without
them. The rule below failed on both counts, so the planned AutoSplice run
was not made.

## What the paper is, and what we had to adapt

The paper is an **image-level** camera-photo against diffusion-image detector: three hand-made features (Bayer
periodicity of the green channel, block variances, local correlation of those variances between colour channels) and a
classifier trained on 100 images per class. It has no localization output. It does not state its classifier,
high-pass filter or correlation window.

Our adaptation (`sid_unet/models/local_stats.py`): each feature is kept **per position** as a map (8 channels),
computed at the picture's native resolution. The 3 x 3 Laplacian and the 5 x 5-block window are our choices. So the
result below is about this adaptation, not about the paper's own detection claims.

## Method (`scripts/lsm_probe.py`, `scripts/lsm_score.py`)

* The specialist (`vitl_lora_ft768`, frozen) reads the native picture resized to 768 px, with flip TTA.
* Small residual heads on its decoder features are trained on the specialist's source mix (benchmark near-duplicates
  removed), 2,000 steps of 16, **all arms on the same batches**: `lsm` (8 maps, primary arm), `corr` (only the
  cross-channel correlation), `zero` (no statistics: the control). `base` has no head.
* Routed = FOCAL v5 or the arm, by foreground confidence.

**Rule fixed before training:** on the 1,660 eval images, routed `lsm` must beat both routed `zero` and routed `base`
with paired 95 % CIs above zero, and gain at least 0.005 IoU over `base`.

## Results, MVSS-v1 eval (1,660 images, protocol post-processing)

| Arm | Alone IoU | Routed IoU | Routed F1 |
|---|---:|---:|---:|
| base (no head, native 768 input) | 0.6576 | 0.7084 | 0.7774 |
| zero (head without statistics) | 0.6617 | 0.7093 | 0.7785 |
| corr (correlation maps only) | 0.6615 | 0.7085 | 0.7777 |
| **lsm (all statistics)** | 0.6609 | **0.7081** | 0.7771 |

| Paired difference, IoU [95 % CI] | Alone | Routed |
|---|---|---|
| lsm - zero | -0.0008 [-0.0011, -0.0004] | -0.0013 [-0.0028, -0.0002] |
| lsm - base | +0.0033 [+0.0022, +0.0045] | -0.0003 [-0.0019, +0.0010] |
| zero - base | +0.0041 [+0.0029, +0.0053] | +0.0010 [-0.0001, +0.0022] |

* The small gain of `lsm` over `base` when used alone comes from training an extra head, not from the statistics:
  the control gains more.
* The paper's **image-level features** as extra inputs of the linear FOCAL/specialist router: +0.0005
  [-0.0028, +0.0040].
* No edit-area bucket gains from the statistics. Among 14 sub-datasets only IMD2020 (+0.003) is more than 0.001 above
  the control.
* The `base` row reproduces the earlier native-768 routed score (0.7082 offline), a check on the pipeline.

## Why: each statistic alone, pixel AUROC on eval (0.5 is chance)

| Statistic | Mean AUROC |
|---|---:|
| block log-variance (R, G, B) | 0.58 |
| cross-channel correlation (RG, RB, GB), the paper's headline feature | 0.49, 0.49, 0.50 |
| Bayer periodicity (diagonal, anti-diagonal) | 0.49, 0.48 |

The one clear exception is Columbia_Gray (splices between camera pictures), where Bayer periodicity reaches about
0.67 with the sign reversed (AUROC 0.33); the head did not turn that into a gain there (-0.0015 against the control).
Likely reasons, not tested: most benchmark pictures and most training pictures have been JPEG-compressed or resampled,
which removes demosaicing traces, and a training mix with few camera originals gives a head little to learn from.

## Limits

* The specialist was frozen; statistics fed into an unfrozen or retrained model were not tried.
* One seed, one head design, one choice of window sizes and filter.
* Not tried: training or testing restricted to uncompressed camera originals, where the paper's signal should be
  strongest.

## AutoSplice

Not run for this method. For reference, from [dino_hook_integration.md](dino_hook_integration.md): `dino_hook` alone
scores 0.7347 IoU and the specialist with TTA 0.7577. That difference is unrelated to these statistics.

## Reproduce

Heads, probability maps, per-image statistic scores and the full report: `KhangTruong/local-stats-localizer`
(private).

```bash
# MVSS-v1 parquet files in crosstest/ (flat); gt_*, prob_v5_* from KhangTruong/dino-hook-localizer in probes/
python scripts/lsm_probe.py train --benchmark-dir crosstest --data-root train_src --out outputs/lsm \
  --steps 2000 --hf-repo KhangTruong/local-stats-localizer
python scripts/lsm_probe.py predict --heads outputs/lsm/heads.pt --probes probes --data-dir crosstest
python scripts/lsm_score.py --probes probes --extra up768tta --out probes/lsm_results.json
```
