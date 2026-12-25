# Research Intelligence & Scientific Investigation Skills

This guide documents the six reusable scientific investigation skills added to
this repository under `.agents/skills/` (exposed identically at `.claude/skills/`
via the existing symlink `.claude/skills -> ../.agents/skills`). Together they
turn an AI coding agent into a disciplined, inference-only research group for
`ai-detection-unet-gpu` (`sid-unet`).

> **Scope note**: Adding these skills does **not** change any training,
> inference, dataset, config, or evaluation code in `sid_unet/`, `configs/`,
> `scripts/`, or `tests/`.

---

## 1. Non-Negotiable Research Constraints

Every skill enforces the following guardrails:

1. **Inference-only by default**: Do not introduce or run model fine-tuning
   without explicit user authorization.
2. **Preserve evaluation protocols**: Never silently modify
   `configs/cross-eval/*.yaml`, dataset splits, thresholds (`0.5`),
   post-processing, or preprocessing to raise scores.
3. **Separate authentic false alarms from manipulated localization**: Report
   image-level false-positive rate, false-alarm pixel area, specificity, and
   `iou_all` separately from manipulated-image `iou_positive` / Dice / F1.
4. **Code over documentation**: Verify actual behavior in `sid_unet/` and
   `scripts/` (or upstream official code) instead of trusting `README.md`,
   stale docs, comments, or paper abstracts.
5. **Zero fabrication & epistemic discipline**: Never invent papers, arXiv IDs,
   repository URLs, checkpoints, metrics, or code details. Record source URLs
   and retrieval dates (`YYYY-MM-DD`). Separate **Direct Evidence**, **Author
   Claims**, and **Hypotheses / Inferences**. Never claim novelty without a
   literature check, and never launch expensive GPU experiments without an
   explicit approved plan.

---

## 2. How the Six Skills Cooperate

```mermaid
flowchart LR
    RI["research-intelligence<br/>(Literature, repos, adjacent fields)"]
    PCI["paper-code-investigation<br/>(Paper vs. code, weights, licenses)"]
    HG["hypothesis-generation<br/>(Competing falsifiable rivals)"]
    ED["experimental-design<br/>(Cost ladder, controls, stats)"]
    BA["benchmark-audit<br/>(Integrity, leakage, metrics, auth FP)"]
    FA["failure-analysis<br/>(Taxonomy, transforms, root causes)"]

    OPS["Existing operational skills<br/>(research-experiment, gpu-ops-and-debugging,<br/>colab-gpu-ops, kaggle-ops, hf-hub-ops)"]

    RI -->|"promising method / repo"| PCI
    RI -->|"cross-field mechanism / prior art"| HG
    PCI -->|"code quirks / provenance"| BA
    PCI -->|"reusable readout / rival idea"| HG
    HG -->|"competing predictions"| ED
    ED -->|"pre-flight reliability check"| BA
    BA -->|"confounders & audit findings"| ED
    BA -->|"data/metric bug explains drop"| FA
    ED -->|"approved plan only"| OPS
    OPS -->|"eval outputs / anomalies"| FA
    FA -->|"new failure mode"| RI
    FA -->|"structured rivals"| HG
    FA -->|"suspect protocol artifact"| BA
```

The operational skills (`research-experiment`, `gpu-ops-and-debugging`,
`colab-gpu-ops`, `kaggle-ops`, `hf-hub-ops`, `controller-machine-guard`,
`gpu-capacity-wait`, `model-and-dataflow-dev`, `testing-and-pr-workflow`,
`session-start-sync`, `skill-authoring`) handle *execution and engineering*,
while these six skills govern *scientific discovery, verification, reasoning,
and reliability*.

---

## 3. Skill Directory & Invocation Reference

| Skill | Path (shared via `.claude/skills`) | Purpose | Invoke When | Key Output |
| :--- | :--- | :--- | :--- | :--- |
| **`research-intelligence`** | [SKILL.md](../.agents/skills/research-intelligence/SKILL.md) | Discover external papers, repos, forks, issues, and adjacent-field mechanisms | Scouting new ideas, pretrained checkpoints, or non-forgery mechanisms | 8-field Discovery Report + search coverage log |
| **`paper-code-investigation`** | [SKILL.md](../.agents/skills/paper-code-investigation/SKILL.md) | Audit official repos, forks, commit history, weights, licenses, and paper-vs-code parity | Before trusting, comparing, or using any external model or local wrapper | Paper-vs-Code Verification Matrix + omitted details + reusable modules |
| **`hypothesis-generation`** | [SKILL.md](../.agents/skills/hypothesis-generation/SKILL.md) | Generate multiple competing, falsifiable explanations (plus artifact/null rival) | Moving from an observation, contradiction, or failure to research questions | 7-field Hypothesis Cards + Rival Contrast Matrix |
| **`experimental-design`** | [SKILL.md](../.agents/skills/experimental-design/SKILL.md) | Design lowest-cost decisive experiments with controls, baselines, and stats | Before running any analysis, classical-transform sweep, pilot, or eval | 4-stage Cost Ladder + 8-section Experimental Blueprint |
| **`benchmark-audit`** | [SKILL.md](../.agents/skills/benchmark-audit/SKILL.md) | Audit dataset integrity, leakage, preprocessing, metrics, empty masks, and authentic FPR | Before trusting scores, comparing papers, or running final evaluation | 10-point Audit Report + Protocol Comparison Matrix |
| **`failure-analysis`** | [SKILL.md](../.agents/skills/failure-analysis/SKILL.md) | Turn misses, FPs/FNs, boundary errors, and transform sensitivity into science | After failed, plateaued, or regressed runs (never just dump more metrics) | 5-part Structured Failure Taxonomy + opportunity ranking |

---

## 4. How to Invoke Skills

Because `.claude/skills` is a symlink to `../.agents/skills`, a single file in
`.agents/skills/<name>/SKILL.md` is automatically discoverable by both
**Claude Code** (start a fresh session to pick up newly added skills) and
**Antigravity**.

- **Natural language (recommended)**: Describe the task clearly — the agent
  matches the skill's YAML `description` and loads `SKILL.md` on demand.
- **Explicit invocation (Claude Code)**: Use `/<skill-name>` (e.g.,
  `/benchmark-audit`, `/failure-analysis`) followed by the target scope.
- **Note**: Newly added skills are picked up when starting a fresh session.

### Example Prompts (Single Skills)

1. **`research-intelligence`**
   - *"Use `research-intelligence` to search arXiv, CVPR/ICLR/ECCV, GitHub, and adjacent fields (classical signal processing, computational imaging, diffusion inversion, OOD abstention) for inference-only methods that distinguish authentic images from small localized generative inpainting edits (<2% area). Record URLs and retrieval dates."*
   - *"Scout recent self-supervised vision-transformer feature-centering, whitening, or test-time calibration techniques that could counter cosine-cone compression in frozen localization backbones."*

2. **`paper-code-investigation`**
   - *"Use `paper-code-investigation` to compare the official `OpenSDI` MaskCLIP repository and checkpoint against `sid_unet/models/mask_clip.py` — especially input normalization, resolution, text prompts, and evaluation metrics. Verify licenses and training data overlap with `MVSS-v1-protocol.yaml`."*
   - *"Audit `FUSED` or `DinoLizer` official code vs. their papers: inspect checkpoint keys, preprocessing, omitted inference tricks, and whether pretrained weights carry licensing or overlap caveats."*

3. **`hypothesis-generation`**
   - *"Use `hypothesis-generation` to propose competing hypotheses (including an artifact/null rival) explaining why `routed_focal_v5_dinov3l` improves overall IoU from `0.445` to `0.688` while regressing `HiFi_IFDL` from `0.415` to `0.299` under confidence routing."*
   - *"Generate rival hypotheses for why `FOCAL v4/v5` shows `0.94–0.99` AUROC in oracle intermediate-layer probes on generative sets yet misses 100% of sampled `COCO_Inpaint` and synthetic `IMD2020` images."*

4. **`experimental-design`**
   - *"Use `experimental-design` to design the cheapest inference-only experiment (starting at Stage 0/1 CPU) to distinguish JPEG/blur/resampling fragility from genuine semantic blindness in `FOCAL v5` and the DINOv3 specialist. Include authentic-image false-alarm metrics and wait for approval before any GPU run."*
   - *"Design a controlled paired evaluation plan testing whether correcting `MaskCLIP` input normalization changes its `OpenSDID` and authentic-image FPR scores without modifying `MVSS-v1-protocol.yaml`."*

5. **`benchmark-audit`**
   - *"Use `benchmark-audit` to audit `sid_unet/cross_eval.py`, `sid_unet/metrics/segmentation.py`, and `configs/cross-eval/MVSS-v1-protocol.yaml` for empty-mask handling, authentic-image blind spots, threshold sensitivity, normalization traps, and reproducibility."*
   - *"Audit the training-data provenance and benchmark overlap of `SparseViT`, `TruFor-DiffusionPrint`, and `MaskCLIP` against every sub-dataset in `MVSS-v1-protocol.yaml`."*

6. **`failure-analysis`**
   - *"Use `failure-analysis` to build a structured failure taxonomy for `routed_focal_v5_dinov3l`'s `HiFi_IFDL` regression and `COCO_Inpaint` errors using cached probability maps in `probe_fuse.py`, checking classical transform sensitivity and mask-area correlation."*
   - *"Analyze why global threshold tuning flips from `0.70` (in-distribution validation) to `0.30` (cross-test probe) in `docs/focal_v5_diverse_mix_adaptation.md`, and propose discriminating inference-only tests."*

### Combining Skills in Multi-Skill Research Chains

- **External idea → verified test plan**:
  `research-intelligence` → `paper-code-investigation` → `hypothesis-generation` → `experimental-design` → `benchmark-audit`
- **Score regression / plateau → root cause & next direction**:
  `benchmark-audit` (rule out artifacts) → `failure-analysis` (build taxonomy) → `research-intelligence` (check literature) → `hypothesis-generation` → `experimental-design`
- **New benchmark / paper comparison**:
  `paper-code-investigation` (upstream eval code) → `benchmark-audit` (Protocol Comparison Matrix) → `experimental-design` (reproducible paired re-eval)

---

## 5. Initial Repository Research Inventory (Code-Verified Snapshot)

Verified directly from repository files (no pipeline changes made):

- **Registered architectures (`sid_unet/models/unet.py` `build_model()`, `sid_unet/models/__init__.py`)**: `UNet`, `EfficientNetSegmentation` (UNet & Sacrifice-of-Pixel), `DiffusionVAEFinetune`, `DiffusionDiffModel`, `DiffusionDiffV2Model`, `DiffusionDiffMinimizedModel` (`segmind/tiny-sd`), `SAM3QLoRA`, `SAM2Segmenter`/`SAM2QLoRA`, `SAM3DistilLoRA`, `GAPSAM`, `IMLMaskformer` (SAM 2.1 Hiera), `DetectiveSAM` & `DetectiveSAMv2` (uses classical perturbation streams `gaussian_blur+jpeg_compression+gaussian_noise` in [detective_sam_v2.py](../sid_unet/models/detective_sam_v2.py)), `OpenSDIMaskCLIP`, `FOCAL` (HRNet-W32 & SAM ViT-L, unsupervised 2-means clustering + v1–v5 adapters/refiners), `PIM`, `MSCCNet` (2D DCT + GCN), `OmniFD` (Swin3D + Perceiver), `SparseViT`, `TruFor` (Noiseprint++ & DiffusionPrint), `ForensicMoE` / `ForensicMoEv2`, `NoiseRAGPrototypeV1`, `DinoLoRALocalizer` ([dino_lora.py](../sid_unet/models/dino_lora.py)), and `RoutedLocalizer` ([routed.py](../sid_unet/models/routed.py), inference-only per-image confidence or linear router).
- **Data loading & classical transforms ([sid_unet/dataset/](../sid_unet/dataset/))**:
  - `loader.py` (`create_eval_dataloader()`): defaults `normalize = bool(config.data.get("normalize", True))` (ImageNet mean/std).
  - `transforms.py`: `JointResize` uses `Image.BILINEAR` (images) and `Image.NEAREST` (masks, `>= 128/255`). Classical transforms (`JointRandomJPEGCompression`, `JointSoftBoundaryFeather`, `JointMaskZoomCrop`, flips, 90° rotations) apply only when `is_train=True`.
  - `mask_utils.py`: `process_sample_mask()` (2-column and 3-class specs) and `check_image_mask_mismatch()`.
- **Inference, probing & post-processing pipelines**:
  - `sid-cross-eval` ([cross_eval.py](../sid_unet/cross_eval.py)), `sid-eval` ([evaluate.py](../sid_unet/evaluate.py)), `sid-predict` ([predict.py](../sid_unet/predict.py)), `sid-illu` ([illustration.py](../sid_unet/illustration.py)).
  - `MaskPostProcessor` ([postprocessing.py](../sid_unet/postprocessing.py)): `min_area=64`, `fill_holes=True` (`max_hole_size=256`), `morphology="open_close"`, `morph_kernel_size=3`.
  - Inference-only probe & audit scripts: [probe_cache.py](../scripts/probe_cache.py), [probe_fuse.py](../scripts/probe_fuse.py), [audit_casia_overlap.py](../scripts/audit_casia_overlap.py), [audit_eval_overlap.py](../scripts/audit_eval_overlap.py), [audit_leakage.py](../scripts/audit_leakage.py).
- **Code-level discrepancies & pitfalls identified**:
  1. `mask_clip.py:1575-1589` only applies CLIP normalization when inputs lie in `[-0.05, 1.05]`; under `MVSS-v1-protocol.yaml` (default ImageNet normalization), it skips CLIP normalization.
  2. `predict.py:127-135` unconditionally applies ImageNet normalization regardless of checkpoint `data.normalize`.
  3. Authentic-image blind spot: `MVSS-v1-protocol.yaml` (`KhangTruong/Tampered-Images-Combined-Dataset-Fake`, 14 sub-datasets) contains only manipulated images; `cross_eval.py:881` defaults to `filter_zero_positive=True`; `probe_fuse.py` filters `pos = gt.any(1)`; `segmentation.py:61-70` uses a heuristic single-class AUROC (`1.0 if mean_p < 0.5 else max(0.0, 1.0 - mean_p)`); `segmentation.py:139-144` jumps discontinuously from `1.0` (`union == 0`) to `0.0` on one false-positive pixel.
  4. `configs/cross-eval/*.yaml` use inconsistent resolutions (`512` for `MVSS-v1-protocol.yaml`, `384` for `autosplice.yaml`, `256` for the other five).
  5. `probe_cache.py` uses `torch.round(p * 255.0)` while its inline comment claims `floor`.
- **Key prior findings & rejected approaches (`docs/`)**:
  - FOCAL unused `module.fc` 100% FP saturation & PIM 256 px window failure ([cross_evaluation_focal_pim_mismatch_investigation.md](cross_evaluation_focal_pim_mismatch_investigation.md)).
  - FOCAL ViT `blk_23` + `neck[0..3]` cone compression, HRNet `stage4.2.branches.0.{1..3}` dead subnormal BNs, binary-AUROC overwrite bug (fixed), removed blank `TGIF2_flux1dev` masks, `COCO_Inpaint` mod-8 padding mismatch, dead `cluster_separability_threshold=0.0015` gate ([focal_pr34_pr35_cross_dataset_failure_forensic_report.md](focal_pr34_pr35_cross_dataset_failure_forensic_report.md)).
  - FOCAL v5 plateau across 8 variants (`0.405–0.451`), 33.6% plain misses on generative edits, global threshold inversion (`0.70` val vs. `0.30` cross-test) ([focal_v5_diverse_mix_adaptation.md](focal_v5_diverse_mix_adaptation.md)).
  - `CASIA_V2` train/test overlap (`104/120` same picture, `93/120` identical), rejection of max/mean fusion, routed `routed_focal_v5_dinov3l` (`0.6884` IoU; `0.672` without `CASIA_V2`), zero-training router (`0.5051`), `HiFi_IFDL` routing regression (`0.415 -> 0.299`), `512->768` upsampling loss (~`0.015` IoU), open unseen-generator and authentic-FPR gaps ([focal_v6_specialist_routing.md](focal_v6_specialist_routing.md)).
  - MS-COCO source lineage across `tampCOCO`/`CocoGlide`/`COCO_Inpaint`/`SAGI-D` and `TruFor-DiffusionPrint` (`tgif2sagid`) provenance ([forensic_moe_v2_requirements.md](forensic_moe_v2_requirements.md)).

---

## 6. Suggested First Investigations (Inference-Only)

1. **`benchmark-audit` + `paper-code-investigation`**: Verify the `MaskCLIP` normalization trap (`mask_clip.py:1575-1589`) against `OpenSDI` official code and test `[0, 1]` vs. ImageNet input on a small disjoint `dev` subset alongside the unmodified protocol.
2. **`benchmark-audit` + `experimental-design`**: Design an **authentic-image false-alarm scorecard** (disjoint from `MVSS-v1-protocol.yaml`) that reports image-level FPR, false-alarm pixel area, specificity, and `iou_all` without relying on `compute_binary_auroc`'s `mean_p < 0.5` heuristic.
3. **`failure-analysis` + `hypothesis-generation`**: Build a structured failure taxonomy for **`HiFi_IFDL` routing regression** (`0.415 -> 0.299`) and **`COCO_Inpaint` / `IMD2020` tiny-edit misses** using cached probability maps (`probe_fuse.py`) before touching any model code.
4. **`experimental-design` + `failure-analysis`**: Probe **classical image transformation sensitivity** (JPEG recompression, Gaussian blur, downscale-upscale resampling, horizontal flip, crop/zoom) on frozen `FOCAL v5`, `DinoLoRALocalizer`, `SparseViT`, `TruFor`, and `DetectiveSAMv2` to separate true forensic invariants from brittle shortcuts.
5. **`research-intelligence` + `paper-code-investigation`**: Scout inference-only **selective prediction / abstention / OOD calibration** and **frequency / computational-imaging residual** methods applicable to unseen generators and authentic-image false-alarm control.
