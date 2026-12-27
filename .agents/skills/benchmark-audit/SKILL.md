---
name: benchmark-audit
description: >-
  Audits dataset integrity, annotations, train/val/test separation, data
  leakage, preprocessing consistency, evaluation metric code, empty-mask
  handling, threshold sensitivity, authentic-image false-positive behavior,
  cross-dataset generalization, and reproducibility. Use before trusting any
  benchmark score, comparing against published numbers, adding a dataset/model,
  or running final evaluations. Never silently modifies an evaluation protocol.
---

# Benchmark Audit

Ensure reported numbers measure what the research claims they measure.
**Verify the actual implementation** in `sid_unet/` and `scripts/` — never trust
`README.md`, config comments, or prior reports without reading the code.

## Hard Constraints

- **Never silently modify an evaluation protocol**: Do not edit
  `configs/cross-eval/*.yaml`, splits, masks, thresholds, post-processing, or
  `sid_unet/metrics/` to improve scores. Report flaws, quantify their impact
  separately, and propose any protocol revision explicitly for user approval.
- **Inference-only / read-only audit**: Prefer static code inspection, metadata
  scans, and CPU checks (on a remote runtime, AGENTS.md §0). Do not run expensive GPU scans or training without
  approval.
- **Separate authentic from manipulated performance**: Always surface whether
  authentic/pristine images are present and how false alarms are scored.
- **Zero fabrication**: Quote exact file paths, line numbers, config values,
  script outputs, and retrieval dates (`YYYY-MM-DD`). Mark unchecked items
  *Not Audited* rather than assuming they pass.

## 10-Point Audit Checklist (Anchored in `ai-detection-unet-gpu`)

Inspect each item directly against code and data artifacts; record **Pass / Fail / Risk / Not Audited** + evidence:

1. **Dataset integrity & annotations**
   - Check image-mask spatial mismatches using
     `check_image_mask_mismatch()` in
     [mask_utils.py](../../../sid_unet/dataset/mask_utils.py) (known issue:
     historical `COCO_Inpaint` ~65% mod-8 padding mismatch).
   - Check all-zero/blank masks vs. positive metadata labels (historical
     `TGIF2_flux1dev` had 1,986/1,986 blank PNG masks before benchmark repair).
   - Check mask polarity inversions (tampered = `0`, pristine = `255`, as seen
     historically in `NIST16`).
   - Check mask binarization thresholds (`>= 0.5` in `mask_utils.py`,
     `>= 128/255` in `JointResize` in
     [transforms.py](../../../sid_unet/dataset/transforms.py)).

2. **Train / validation / test separation**
   - Verify `dev` vs. `eval` row disjointness in
     [probe_cache.py](../../../scripts/probe_cache.py) (`select_indices()`).
   - Check local Parquet directory layout: `parquet-dataset-loader` requires
     flat split-prefixed shards (`train-*.parquet`, `validation-*.parquet`) or
     splits can collapse together (documented in
     [focal_v5_diverse_mix_adaptation.md](../../../docs/focal_v5_diverse_mix_adaptation.md)).
   - Verify benchmark revision matches across compared baselines (e.g., old
     15-set vs. repaired 14-set `MVSS-v1-protocol`).

3. **Data leakage & checkpoint provenance**
   - Audit image and mask overlap via
     [audit_casia_overlap.py](../../../scripts/audit_casia_overlap.py),
     [audit_eval_overlap.py](../../../scripts/audit_eval_overlap.py), and
     [audit_leakage.py](../../../scripts/audit_leakage.py).
   - Account for **known contaminations**: `CASIA_V2` (`104/120` same picture,
     `93/120` identical pair in `KhangTruong/MVSS-train-set`); MS-COCO source
     lineage across `tampCOCO`/`CocoGlide`/`COCO_Inpaint`/`SAGI-D`; check
     `TruFor-DiffusionPrint` (`tgif2sagid`) vs. `SAGI-D`.
   - Record near-duplicate hash threshold used (e.g., 2-bit vs. 10-bit dHash)
     and test metrics **both with and without** contaminated subsets.

4. **Preprocessing consistency**
   - Check `data.normalize` default in
     [loader.py](../../../sid_unet/dataset/loader.py) (`True` = ImageNet
     mean/std) vs. each model's actual handling:
     - [mask_clip.py](../../../sid_unet/models/mask_clip.py#L1575-L1589) only
       applies CLIP normalization for `[-0.05, 1.05]` inputs (**trap** under
       default ImageNet normalization!).
     - [focal.py](../../../sid_unet/models/focal.py#L3017-L3019) auto-denormalizes.
     - [sparsevit.py](../../../sid_unet/models/sparsevit.py#L712-L717) expects
       ImageNet normalization.
     - [predict.py](../../../sid_unet/predict.py#L127-L135) unconditionally
       applies ImageNet normalization regardless of config.
   - Check cross-eval resolutions: `MVSS-v1-protocol.yaml` = `[512, 512]`,
     `autosplice.yaml` = `[384, 384]`, other 5 configs in `configs/cross-eval/`
     = `[256, 256]`.
   - Check resize interpolation (`BILINEAR` image, `NEAREST` mask) and
     in-model upsampling (`512->768`) vs. native loading.

5. **Evaluation implementation correctness**
   - Inspect [cross_eval.py](../../../sid_unet/cross_eval.py),
     [evaluate.py](../../../sid_unet/evaluate.py),
     [segmentation.py](../../../sid_unet/metrics/segmentation.py), and
     [postprocessing.py](../../../sid_unet/postprocessing.py).
   - Confirm AUROC uses **continuous raw scores**, never post-processed binary
     masks (historical `-0.11` drop & ranking reversal bug).
   - Check `sid-cross-eval` collision-skip cache (reads HF-cache
     `cross_eval_reports/` too) and `probe_cache.py` rounding (`torch.round`
     vs. comment mentioning `floor`).
   - Check `MaskPostProcessor` defaults (`min_area=64`, `fill_holes=True`,
     `max_hole_size=256`, `morphology="open_close"`, `morph_kernel_size=3`) for
     silent erasure of tiny tampered masks.

6. **Empty-mask handling**
   - Check `filter_zero_positive=True` default in
     [cross_eval.py](../../../sid_unet/cross_eval.py#L881) and `pos = gt.any(1)`
     in [probe_fuse.py](../../../scripts/probe_fuse.py).
   - Check `compute_binary_metrics()`
     ([segmentation.py](../../../sid_unet/metrics/segmentation.py#L139-L144)):
     `union == 0` yields `iou=1.0, dice=1.0`, dropping discontinuously to `0.0`
     on a single false-positive pixel.
   - Check `compute_binary_auroc()`
     ([segmentation.py](../../../sid_unet/metrics/segmentation.py#L61-L70)):
     for `n_pos == 0`, returns `1.0 if mean_p < 0.5 else max(0.0, 1.0 - mean_p)`
     — can award `1.0` despite localized high-confidence false alarms!

7. **Threshold sensitivity**
   - Verify whether headline scores use the fixed protocol threshold (`0.5`) or
     a tuned threshold.
   - Check for threshold inversion across domains (e.g., FOCAL v4 preferred
     `0.70` on in-dist val vs. `0.30` on cross-test) and interaction with
     `MaskPostProcessor`.

8. **Authentic-image false-positive behavior**
   - Explicitly flag that `MVSS-v1-protocol.yaml`
     (`KhangTruong/Tampered-Images-Combined-Dataset-Fake`) contains **only
     manipulated images** — it measures **zero** authentic false-alarm rate.
   - When authentic images are included, report **separately**: image-level FPR
     (raw & post-processed), false-alarm pixel-area distribution (mean/median/p95),
     specificity, `iou_all`, and `iou_positive` (plus exact `n_auth` / `n_manip`).

9. **Cross-dataset generalization**
   - Report per-sub-dataset metrics and unweighted vs. sample-weighted means.
   - Separate **known-domain / shared-generator** subsets from **unseen
     generator / outside** sets (e.g., `AutoSplice`).
   - Note sample-cap weighting (e.g., `Coverage` has 100 images vs. 120 in
     other repaired sub-datasets).

10. **Reproducibility & random seeds**
    - Verify `project.seed` propagation in `loader.py` / `probe_cache.py`,
      deterministic sampling order, precision parity (`fp8` vs. `fp16` vs. `bf16`
      vs. `fp32`), hardware differences, and non-deterministic ops (e.g.,
      k-means seeding or HFlip corner seeds).

## Protocol Comparison Matrix (Local vs. Published Papers)

When comparing against any external paper, fill this table before drawing conclusions:

| Protocol Element | Local (`sid-unet`) | Paper / Upstream Repo (URL + path) | Comparable? | Expected Bias Direction |
| :--- | :--- | :--- | :---: | :--- |
| Metric definition (FG F1 vs. Macro F1, IoU vs. AUC) | | | | |
| Authentic / empty-mask handling | | | | |
| Resolution & rescaling (`512` vs. `ori_size`) | | | | |
| Normalization | | | | |
| Post-processing & threshold | | | | |
| Dataset splits, sample caps & contamination | | | | |

End every audit with: **Severity-Ranked Findings** (`Critical` / `High` / `Medium` / `Low`), **Estimated Impact** (measured vs. inferred), and **Non-Invasive Mitigations** (without silently editing the canonical protocol).

## Interoperability & Handoffs

- **Need to inspect an upstream repo's exact eval script** → `paper-code-investigation`
- **Audit explains a confusing score drop or ranking flip** → `failure-analysis`
- **Audit identifies confounders to control in a new test** → `experimental-design`
- **Audit exposes a scientific question about metrics/invariants** → `hypothesis-generation`
