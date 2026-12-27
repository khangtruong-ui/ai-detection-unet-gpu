---
name: failure-analysis
description: >-
  Converts failed, plateaued, or anomalous predictions and experiments into a
  structured failure taxonomy and testable research opportunities. Investigates
  misses, false positives/negatives, authentic false alarms, boundary errors,
  per-category breakdowns, classical image transformation sensitivity, and
  correlations with image properties. Use after evaluations, ablations, or
  unexpected regressions — never stop at just reporting more metrics.
---

# Failure Analysis

Explain **why** a model fails scientifically and turn those failures into
competing hypotheses and discriminating experiments. Never settle for dumping
more summary metrics.

## Hard Constraints

- **Inference-only by default**: Diagnose using saved/cached outputs, error
  maps, metadata correlations, classical transform probes, and representation
  inspection. Do not launch fine-tuning or expensive GPU jobs without explicit
  approval.
- **Preserve evaluation protocols**: Analyze failure slices *without*
  modifying canonical splits, thresholds, or metrics to hide weak cases.
- **Separate authentic false alarms from localization errors**: Never merge
  empty-mask false positives into manipulated-image miss rates.
- **Zero fabrication & epistemic rigor**: Distinguish **Direct Evidence**
  (observed counts, error slices, code lines, verified URLs + retrieval dates)
  from **Hypotheses / Inferences**. Always include artifact/protocol defects
  as candidate mechanisms.
- **Do not edit existing research code** during analysis unless authorized.

## Investigation Dimensions (Check All That Apply)

1. **Failed prediction modes**
   - *Plain misses* (e.g., IoU `< 0.1` and inverse IoU `< 0.4` — 33.6% of images
     in [focal_v5_diverse_mix_adaptation.md](../../../docs/focal_v5_diverse_mix_adaptation.md)).
   - *Polarity flips* (low IoU, high inverted IoU — common in unsupervised
     clustering like `FOCAL`).
   - *Saturation / collapse* (all-0 empty masks, all-1 full-frame masks, or
     constant-bias outputs).
   - *Routing / fusion errors* (e.g., confidence routing choosing the weaker
     model on `HiFi_IFDL`: `0.415 -> 0.299` in
     [focal_v6_specialist_routing.md](../../../docs/focal_v6_specialist_routing.md)).

2. **False positives vs. false negatives**
   - *Authentic-image false alarms*: image-level FPR, connected-component count,
     spatial area, peak confidence, trigger texture/edges/compression.
   - *Manipulated-image background spillover*: high recall, low precision/IoU
     (e.g., `FOCAL` marking 13.4% of `IMD2020` on a 1.3% edit).
   - *False negatives*: localized edit completely missed, or partial interior
     only.

3. **Localization boundary errors**
   - Band-wise precision/recall near ground-truth contours vs. deep interior.
   - Blur/feathering displacement, resize/upsampling aliasing (`512->768`),
     mod-8 padding offsets (`COCO_Inpaint`), and `MaskPostProcessor` erosion of
     small components (`min_area=64`, `open_close` kernel `3`).

4. **Performance across manipulation categories**
   - Classical splicing vs. copy-move vs. real-life web edits.
   - Diffusion/flow inpainting vs. fully regenerated vs. pasted-back edits
     (background VAE re-rendering shortcut!).
   - Generator family (`SD1.5`, `SDXL`, `Flux.1`, `GLIDE`, etc.) and domain
     (natural scenes vs. facial `HiFi_IFDL`).
   - Known-domain vs. unseen-generator subsets (report excluding contaminated
     `CASIA_V2`).

5. **Sensitivity to classical image transformations**
   - Re-JPEG compression (quality factor sweep), Gaussian blur / sharpening,
     resizing / downscale-upscale (matching `512->768` findings), crop/zoom
     around edits, horizontal/vertical flips and 90° rotations (equivariance
     check — e.g., corner-pixel seeding breaks HFlip equivariance), additive
     Gaussian noise, color/gamma shifts.
   - Track whether failures are *invariance loss* (score drops monotonically),
     *artifact injection* (false alarms rise on authentic images), or
     *boundary drift*.

6. **Relationships with image & feature properties**
   - Edit area ratio (tiny `<2%` vs. medium vs. large `>40%`), aspect ratio and
     native resolution, compression/sharpness/entropy, border contact, color
     contrast at edit seam.
   - Internal/score properties where cached or already logged: foreground
     confidence, ambiguous-pixel share (`0.2 < p < 0.8`), cluster separability,
     cosine cone concentration (`cone_cos`), `GTsep/KMsep`.

## Workflow

1. **Verify integrity first**: Rule out obvious protocol/data bugs (e.g., blank
   masks, wrong normalization, inverted polarity, upsampling mismatch, binary
   AUROC overwrite) — delegate to `benchmark-audit` if uncertain.
2. **Stratify & inspect concrete examples**: Slice errors on a remote CPU runtime (AGENTS.md §0) using cached
   probability maps (`scripts/probe_fuse.py` or saved eval outputs) and inspect
   representative worst/borderline images (e.g., via `sid-illu` output) — do
   not reason solely from aggregate means.
3. **Build the Structured Failure Taxonomy** below. Aim for 3–7 sharply
   defined categories ranked by benchmark impact or scientific leverage.
4. **Cross-check literature & prior repo findings**: Search for published
   explanations of each failure mode (citing verified URLs + retrieval dates)
   and check prior local forensics (e.g.,
   [focal_pr34_pr35_cross_dataset_failure_forensic_report.md](../../../docs/focal_pr34_pr35_cross_dataset_failure_forensic_report.md)).
5. **Convert top categories into competing explanations and decisive tests.**

## Structured Failure Taxonomy Template (Required)

Summarize all categories first in a compact table (`Category | Affected Subsets / Freq. | Authentic vs. Manipulated | Impact | Leading Mechanisms`), then complete **all 5 fields** for each category:

```markdown
### Failure Category F<k>: <Short Descriptive Name>
*(Type: miss | polarity flip | authentic FP | background spillover | boundary error | routing error | transform sensitivity | data/protocol artifact)*

1. **Observable behavior**: <what happens quantitatively AND visually, which subsets/images, frequency, and exact source evidence>
2. **Possible mechanisms**: <architectural, representational, forensic-physics, training-domain, classical-transform, or protocol/data causes>
3. **Related findings in literature**: <verified papers/issues with URLs + retrieval dates YYYY-MM-DD, noting disagreements; write "none verified yet" if unsearched>
4. **Competing explanations**: <at least 2 distinct rivals, including an artifact/data null explanation where plausible>
5. **Discriminating experiment**: <cheapest inference-only test that cleanly distinguishes the competing explanations, with refutation criterion>
```

Close with a **Research Opportunity Ranking** (highest scientific insight per
unit compute) and explicit handoffs.

## Interoperability & Handoffs

- **Suspect data corruption, leakage, normalization, or metric bug** → `benchmark-audit`
- **Need external literature on a newly named failure mode** → `research-intelligence`
- **Need to verify whether upstream code handles this failure mode** → `paper-code-investigation`
- **Turn top failure categories into formal competing hypotheses** → `hypothesis-generation`
- **Design a decisive discriminating test** → `experimental-design`
