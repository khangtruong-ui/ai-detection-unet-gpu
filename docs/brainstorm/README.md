# Brainstorm notes and research ledger

Procedure: `.agents/skills/research-brainstorm/SKILL.md`. Each dated note here is a set of proposals, not results.

| Note | Trigger |
|---|---|
| [2026-12-24, after the plateau](2026-12-24-after-the-plateau.md) | `dino_hook` did not beat the specialist |
| [2026-12-27, second plateau](2026-12-27-second-plateau.md) | zoom added little over native input; local statistics gained nothing |

## Ledger: paths already tried

MVSS-v1 protocol, mean IoU. The benchmark was repaired twice along the way, so numbers from different rows are
not always on the same images or ground truth.

| Lever | What was tried | Outcome | Conditions that limit the conclusion |
|---|---|---|---|
| Adapt FOCAL's head to CASIA (PR 24 to 40) | adapters, refiners, PEFT, anchoring, native 1024 px | 0.350 to 0.447, small steps | mostly single-domain training data |
| Broader data for FOCAL's head (v5, PR 42) | diverse mix, LR sweep, HRNet/ViT unfreezing, decoder, weight soups | 0.446; eight variants 0.405 to 0.451. **Closed** | 3,000 to 9,000 rows |
| DetectiveSAMv2 adapted to CASIA (PR 33) | L2-SP + WiSE-FT | probe 0.244 to 0.280 | older benchmark, different sample |
| Route FOCAL against downloaded experts | MaskCLIP, TruFor-DiffusionPrint | 0.505 | experts used as released |
| **New specialist on broad data (PR 44)** | DINOv3 ViT-L + LoRA, 16,000 steps | 0.638 alone, **0.689 routed**. The one large jump | training sources share generators with the benchmark |
| Specialist screening (PR 44) | frozen ViT-L; DINOv2 ViT-B; added noise branch | 0.411; 0.377; 0.504 against 0.507 | 1,500 steps, dev; the noise branch was one high-pass design |
| Heavier decoder (`dino_hook`, PR 46) | ViT-Hook + FPN, LoRA r64 | 0.610, below the specialist. Mean of both 0.637 | 1,500 frozen + 1,100 trainable steps on a T4; its CASIA-only recipe was **never run** |
| Routing variants (PR 44, 46) | max, noisy-OR, mean, confidence, linear router, three-way | routing 0.69 to 0.71; three-way equals two-way. Routing **hurts** on AutoSplice (0.729 against 0.758) | routers fitted on 520 benchmark dev images |
| Inference size and TTA (PR 46) | 768 px load, flip TTA | load at 768 against upsample: 0.652 against 0.638; flip TTA +0.004 | no tiling or crops tried |
| Zoom and re-decode (D1, [results](../zoom_redecode_and_clean_scorecard.md)) | crops at 1.5-3x the mask box, components, tiles | replace fails (-0.059); confidence gate +0.018, but +0.003 over the native 768 px input | gain over native input only on edits under 5 % (+0.009). A 3,000-step zoom-crop fine-tune was not adopted (dev -0.005). End to end on 560 images: 0.706 current, 0.716 native, 0.719 zoom |
| Authentic images (D2) | 1,800 FiveK / DIV2K pictures | routed marks a region on 99.7 %; a score gate costs 0.07 IoU at 10 % false alarms | one gate score family, no trained image head |
| Local statistics of Wong & Ng, ICASSP 2025 ([results](../local_statistics_experiment.md)) | dense maps (variance, cross-channel correlation, Bayer periodicity) as residual heads on the frozen specialist; image-level features in the router | **no gain**: routed -0.0013 against the same head without them, -0.0003 against the current system | specialist frozen; one head design; mostly JPEG or resampled data |
| Native picture to the specialist (PR 47) | specialist reads the file at 768 px instead of the loader's 512 px image | +0.016 on eval, no training. The only gain since routing | end-to-end run on 560 images only |
| Learned pixel fusion (2026-12-27 note) | boosted trees over FOCAL, specialist and `dino_hook` maps, 5-fold on dev | 0.702 against 0.712 routed. **Closed** | 520 dev images, one feature set |
| Region verification (2026-12-27 note) | oracle only: delete every predicted region that misses the edit | ceiling +0.006, **not built** | dev, current routed masks |
| Cheaper input and file (PR 53, [results](../specialist_compression.md)) | flip TTA off, lower resolution, 8-bit weights | 768 px without TTA: half the specialist compute, routed -0.004; 8-bit file 308 MB, routed -0.006. Config added, **default unchanged** | eval, 1,660 images; authentic-picture false alarms not checked; routed speed barely moves (FOCAL sets it) |
| Smaller specialist network (PR 53) | fewer blocks, narrower MLPs, ViT-B / ViT-S+ / ConvNeXt, distillation | first 18 blocks -0.047 alone, ViT-B -0.132: both worse than lowering the resolution. **Closed at these budgets** | at most about 3.6 h of training, one seed; narrower MLPs, dropped blocks, ViT-S+ and ConvNeXt only screened for 1,500 steps |
| Predicted per-image cut (D9, [results](../second_plateau_kill_tests.md)) | boosted trees on map statistics, 5-fold on dev | -0.0011. **Closed** | 520 dev images, label-free statistics only |
| SAM 2.1 mask snapping (D8) | routed mask and box as prompt, fixed agreement rule | -0.031; oracle choice of the two +0.022. **Closed as a fixed rule** | dev; no learned selector tried |
| Classic and face data to retire FOCAL (D7) | step 0 only: held-out loss by edit size | 88 % of the loss under 5 %: **not run** | step 0 does not cover the benchmark gap, which is in edits of 5 % or more (`HiFi_IFDL`, Columbia) |
| VAE reconstruction residual (D3) | SD 1.5 VAE round trip on the 42 no-evidence dev images | median pixel AUROC 0.539: **dropped** | one VAE, absolute residual |
| Unused sets (D6) | TICDF, TFIF, authentic sets; 1,957 pictures after a duplicate audit | routed +0.051 on tampered; marks over 1 % of 75 % of authentic pictures (specialist 43 %) | about 100 per set |
| Gate authentic pictures (rule-based) | consult FOCAL only when the specialist marks over 1 % | dev -0.015 against routed (bar -0.01): **failed**; on D6, authentic over 1 % drops 75 % to 42 % | one threshold, not tuned; no trained image head |

Idle models: Hub reports on the full 17,929-row split, before the ground-truth fix (not comparable with the rows above,
but far below them): Noise-RAG 0.124, ForensicMoE v2 0.256. The DiffusionDiff and IML checkpoint repos hold no
cross-evaluation report; no model repo was found for GAP-SAM, SAM3 or the VAE fine-tune.
