---
name: paper-code-investigation
description: >-
  Bridges academic papers and actual implementations by locating official
  repositories, independent implementations, and forks, inspecting source code
  and commit history, verifying pretrained weights, dependencies, licenses, and
  training-data provenance, and comparing real code against paper descriptions.
  Use before integrating, benchmarking, or relying on any external paper, model,
  checkpoint, or existing wrapper inside sid_unet/models/.
---

# Paper-Code Investigation

Verify what a published method *actually does in code*, not what its abstract
claims or how popular its repository is.

## Hard Constraints

- **Inference-only by default**: Focus on inference paths, weight loading,
  preprocessing, and reusable readouts. Do not trigger training or fine-tuning
  without explicit user authorization.
- **Popularity ≠ validity**: Never equate GitHub stars, forks, or social media
  attention with scientific correctness or reproducibility.
- **Verify directly in code & artifacts**: Record exact repository URLs,
  branch/commit SHAs or tags, file paths, line ranges, and retrieval dates
  (`YYYY-MM-DD`). If a file or weight cannot be inspected, mark it *Unverified*.
- **Zero fabrication**: Never guess omitted hyperparameters, weight schemas,
  licenses, or training datasets.
- **Do not edit existing research code** during an investigation unless
  explicitly authorized.

## Why This Matters in `ai-detection-unet-gpu`

Past code audits in this repository caught silent discrepancies that looked like
weak models:

- **Unused head / readout mismatch**: `FOCAL_HRNet_weights.pth` contained an
  unused `module.fc` layer; upstream uses unsupervised 2-means clustering, while
  an early wrapper predicted 100% foreground (see
  [cross_evaluation_focal_pim_mismatch_investigation.md](../../../docs/cross_evaluation_focal_pim_mismatch_investigation.md)).
- **Normalization trap**: In
  [mask_clip.py](../../../sid_unet/models/mask_clip.py#L1575-L1589),
  `_preprocess_image()` only applies CLIP normalization when inputs lie in
  `[-0.05, 1.05]`; ImageNet-normalized tensors (`[-2.1, +2.6]`) from the
  default loader bypass CLIP normalization. Compare with
  [focal.py](../../../sid_unet/models/focal.py#L3017-L3019) (auto-denormalizes)
  and [sparsevit.py](../../../sid_unet/models/sparsevit.py#L712-L717) (expects
  ImageNet normalization).
- **Resolution/window breakage**: Downscaling Swin-based `PIM` from `512` to
  `256` broke `7×7` window partitioning and erased high-frequency traces.
- **Provenance mismatch**: Paper descriptions and released checkpoint names can
  diverge (e.g., `TruFor-DiffusionPrint` run name referencing `tgif2sagid` vs.
  paper text; see
  [forensic_moe_v2_requirements.md](../../../docs/forensic_moe_v2_requirements.md)).

## Workflow

1. **Locate primary and secondary artifacts**:
   - Official repository linked from paper/project page.
   - Independent re-implementations, notable forks, and `sid-unet` wrappers
     (if already integrated under `sid_unet/models/`).
   - GitHub issues, PRs, and commit history mentioning bugs, wrong weights,
     broken metrics, missing files, or updated checkpoints.
2. **Audit pretrained weights, dependencies, and licensing**:
   - Exact download URL / Hugging Face repo + filename, file size, hash (if
     published), gating status, and checkpoint keys (check for unexpected or
     silently missing keys vs. `strict=True`).
   - Exact training datasets / generator families and any overlap with
     `configs/cross-eval/MVSS-v1-protocol.yaml` sub-datasets (`CASIA_V2`,
     `IMD2020`, `OpenSDID`, `COCO_Inpaint`, `CocoGlide`, `SAGI-D`, `HiFi_IFDL`,
     etc.) — including shared base datasets like MS-COCO.
   - Code license and weight license separately (they often differ, e.g.,
     DINOv3 weights carry a custom license distinct from `timm`).
   - Optional/heavy dependencies vs. `pyproject.toml` extras.
3. **Compare paper vs. code line by line** using the verification matrix below.
4. **Catalog omitted details & reusable components**:
   - Flag undocumented tricks (padding modes, border masking, TTA, temperature
     scaling, connected-component filtering, dtype/autocast guards).
   - Identify self-contained inference-only modules (e.g., residual extractors,
     noise filters, calibration heads, affinity propagators) reusable inside
     `sid-unet`.
   - Record disagreements across paper, official code, forks, and local
     wrappers.

## Paper-vs-Code Verification Matrix (Required)

| Dimension | Paper Description | Official Code (URL + path) | Local Wrapper (`sid_unet/`) | Match / Conflict & Risk |
| :--- | :--- | :--- | :--- | :--- |
| Input range & normalization (`[0,1]`, `[-1,1]`, ImageNet, CLIP) | | | | |
| Input resolution, resizing, padding, windowing | | | | |
| Inference readout / head (logits, clustering, prompt, multi-mask) | | | | |
| Classical preprocessing / perturbation streams (JPEG, blur, noise, DCT) | | | | |
| Post-processing & binarization threshold | | | | |
| Evaluation metric & empty-mask handling (FG F1 vs. Macro F1, pristine=1.0 vs. filtered) | | | | |
| Evaluation scale (`ori_size` vs. resized mask) | | | | |
| Pretrained weights, key loading & silent random init guard | | | | |
| Training data provenance & benchmark overlap | | | | |
| License (code vs. weights) & key dependencies | | | | |

Finish with:
- **Omitted implementation details** (bulleted, with file/line citations).
- **Reusable inference-only components** (with licensing & dependency notes).
- **Disagreements / unresolved questions** (items needing author clarification or a small verification test).

## Interoperability & Handoffs

- **Code reveals a metric, normalization, or leakage discrepancy** → `benchmark-audit`
- **Mechanism suggests competing causal explanations** → `hypothesis-generation`
- **Needs a cheap parity check (CPU/synthetic/pilot)** → `experimental-design`
- **Looking for alternative repos or transferable methods** → `research-intelligence`
