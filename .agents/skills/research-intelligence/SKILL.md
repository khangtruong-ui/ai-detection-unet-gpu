---
name: research-intelligence
description: >-
  Discovers research opportunities beyond existing project knowledge by scanning
  arXiv and conference publications, GitHub repositories/forks/issues, community
  resources, and adjacent fields (classical image processing, signal/frequency
  analysis, computational imaging, generative modeling, self-supervised
  representation learning, OOD detection, and calibration). Use when scouting new
  methods, transferable mechanisms, pretrained checkpoints, or underexplored
  research directions for image manipulation localization and AI detection.
---

# Research Intelligence

Systematically discover external research, transferable mechanisms, and open
opportunities beyond image forgery detection and UNet-family architectures.

## Hard Constraints

- **Inference-only by default**: Prioritize mechanisms usable with frozen
  pretrained models, classical image transformations, test-time analysis, or
  zero-training routing. Flag anything requiring fine-tuning as *out of scope
  unless explicitly authorized*.
- **Zero fabrication**: Never invent papers, arXiv IDs, authors, benchmark
  numbers, repository URLs, or pretrained weights. Verify every referenced item
  exists before citing it.
- **Provenance & epistemic discipline**: Record source URLs and retrieval dates
  (`YYYY-MM-DD`). Separate **Established Knowledge**, **Author Claims**, and
  **Agent Hypotheses / Inferences**.
- **No premature novelty claims**: Never declare an idea novel simply because a
  search returned no matches; record queries used and residual uncertainty.
- **No pipeline edits or expensive runs**: Do not modify `sid_unet/`,
  `configs/`, `scripts/`, or `tests/` or launch GPU jobs during discovery.

## Scope: Search Beyond Forgery Detection

Always expand queries across at least two adjacent domains relevant to the
project question:

1. **Core forensics & AI detection**: manipulation localization, inpainting
   detection, camera ISP / noiseprint / frequency forensics, authentic-image
   false-positive control.
2. **Classical image & signal processing**: wavelet/DCT/SRM residuals,
   recompression/JPEG physics, resampling traces, edge/gradient coherence,
   multi-scale pyramids, morphological/CRF/graph-cut post-processing.
3. **Computational imaging**: demosaicing, sensor noise modeling, deconvolution,
   blur/sharpening kernel estimation, photometric consistency, optical
   aberrations.
4. **Generative modeling**: diffusion/flow-matching inversion, score-based
   residuals, VAE reconstruction bias (e.g., global background re-rendering),
   latent-space anomaly detection.
5. **Representation learning & vision foundation models**: self-supervised
   features (DINOv2/v3, MAE, CLIP), intermediate-layer probing, anisotropy /
   cone compression, whitening, feature centering, token registers.
6. **OOD detection, calibration & test-time inference**: selective prediction /
   abstention, conformal risk control, routing/gating under shift, test-time
   augmentation (TTA), test-time normalization, energy/Mahalanobis scoring.

## Workflow

1. **Anchor in project state**: Read the relevant local context first (e.g.,
   [focal_v6_specialist_routing.md](../../../docs/focal_v6_specialist_routing.md),
   [focal_v5_diverse_mix_adaptation.md](../../../docs/focal_v5_diverse_mix_adaptation.md),
   [forensic_moe_v2_requirements.md](../../../docs/forensic_moe_v2_requirements.md))
   so discoveries target verified bottlenecks (e.g., small generative edits,
   unseen generators, authentic false alarms, classical transform sensitivity)
   rather than rediscovering approaches already rejected here.
2. **Design multi-angle queries**: Combine mechanism terms (not just task names)
   across papers (arXiv, CVPR/ICCV/ECCV/NeurIPS/ICLR/ICASSP/IEEE TIFS), code
   (GitHub repos, forks, open/closed issues, PRs), and model hubs (Hugging Face).
3. **Verify primary sources**: Open the actual paper/abstract/HTML, official
   repository, or model card. Note conflicts between papers, benchmarks, and
   community issue reports instead of smoothing them over.
4. **Filter for transferability**: Assess whether each finding can be probed
   inference-only on existing `sid-unet` assets (`FOCAL`, `MaskCLIP`, `TruFor`,
   `SparseViT`, `DetectiveSAMv2`, `DinoLoRALocalizer`, `RoutedLocalizer`,
   `scripts/probe_cache.py`).
5. **Record discoveries** using the template below, including retrieval date
   and exact search queries so future sessions can reproduce or extend the scan.

## Discovery Report Template (Required for Every Entry)

Use all 8 fields for every candidate discovery:

```markdown
### Discovery: <Short Title>
- **Sources & Retrieved**: <primary URL(s)> (retrieved YYYY-MM-DD)
- **Domain**: <core forensics | signal processing | computational imaging | generative | representation learning | OOD/calibration>

1. **What was discovered**: <concise factual summary of mechanism or finding>
2. **Why it is relevant**: <link to a verified project observation or open gap>
3. **What is genuinely novel or interesting**: <specific mechanism, invariant, or failure reversal — note if incremental>
4. **Evidence supporting its claims**:
   - *Established knowledge*: <textbook/replicated facts with citations>
   - *Author claims*: <paper-reported numbers, datasets, conditions>
   - *Agent hypotheses / inferences*: <extrapolations not yet verified here>
5. **Available implementations & pretrained weights**: <official repo URL, forks, HF weights, size, license, or "none found">
6. **Potential application to this project**: <concrete inference-only usage in `sid-unet`; mark fine-tuning separately as unauthorized>
7. **Limitations & unresolved questions**: <domain shift, authentic FPR gap, resolution/compute cost, provenance/leakage risks, conflicting sources>
8. **Suggested next investigation**: <smallest check or next skill to invoke>
```

Close every report with a short **Search Coverage & Gaps** note listing queries
run, date, and areas not yet covered.

## Interoperability & Handoffs

Recommend the next skill when appropriate:

- **Promise needs code/weight verification** → `paper-code-investigation`
- **Discovery motivates testable competing explanations** → `hypothesis-generation`
- **Discovery highlights metric/protocol/leakage discrepancies** → `benchmark-audit`
- **Discovery explains an observed local failure pattern** → `failure-analysis`
