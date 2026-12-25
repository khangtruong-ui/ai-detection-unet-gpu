---
name: hypothesis-generation
description: >-
  Generates multiple competing, falsifiable scientific hypotheses from project
  observations, literature contradictions, unexplained failure cases,
  underexplored mechanisms, and cross-field connections. Use when moving from
  an observation, audit finding, or literature discovery to concrete research
  questions before designing experiments.
---

# Hypothesis Generation

Turn anomalies, contradictions, and cross-field clues into **competing,
falsifiable explanations** — not minor variations of a single favorite idea.

## Hard Constraints

- **Inference-only focus**: Prioritize hypotheses testable without model
  fine-tuning (representation probing, classical image transforms, normalization
  or resolution swaps, post-processing, calibration, zero-training routing).
  Mark any fine-tuning hypothesis explicitly as *requires authorization*.
- **No unverified novelty claims**: Always check related literature (directly
  or via `research-intelligence`) before claiming a hypothesis or mechanism is
  novel. State residual novelty uncertainty honestly.
- **No single-hypothesis tunnel vision**: Generate at least **2–3 genuinely
  distinct competing causal hypotheses**, plus a **null / artifact
  explanation** (e.g., preprocessing mismatch, data leakage, padding bug,
  threshold shift, or metric artifact) whenever applicable.
- **Evidence discipline**: Tag every supporting claim as **Direct Evidence**
  (verified code/data/measurement with path or URL + date), **Author Claim**,
  or **Inference / Hypothesis**. Never fabricate citations or results.
- **Do not edit existing research code or run expensive experiments.**

## Starting Triggers

Draw hypotheses from at least one grounded source:

1. **Verified repository observations**: e.g., why `FOCAL` plateaus at
   `0.405–0.451` while oracle-GT probes reach `0.94–0.99` AUROC in intermediate
   ViT blocks; why confidence routing regresses `HiFi_IFDL` (`0.415 -> 0.299`);
   why 512→768 upsampling costs ~0.015 IoU vs. native 768 px loading; why
   authentic false alarms remain unmeasured by `MVSS-v1-protocol.yaml`.
2. **Literature contradictions**: e.g., papers disagreeing on `DinoLizer`
   CocoGlide IoU (`0.74` vs. `0.57` cited in
   [focal_v6_research_report.md](../../../docs/focal_v6_research_report.md)) or
   classical vs. generative detector rankings across benchmarks.
3. **Unexplained failure cases**: e.g., `COCO_Inpaint` and synthetic `IMD2020`
   100% miss rate under `FOCAL v4/v5`, threshold inversion (`0.70` in-dist val
   vs. `0.30` cross-test).
4. **Underexplored mechanisms**: e.g., classical image transformation
   invariance/equivariance (JPEG, blur, resampling, color/frequency residuals),
   layer-selection / cone-centering, authentic-image abstention.
5. **Cross-field connections**: e.g., OOD scoring, anomaly detection, camera ISP
   consistency, diffusion/VAE reconstruction residuals, selective prediction.

## Workflow

1. **State the exact phenomenon**: Quantify what happened, on which model,
   dataset/split, preprocessing, and metric (separating authentic false alarms
   from manipulated localization). Link the primary local file or report.
2. **Check prior art & ruled-out ideas**: Confirm the explanation has not
   already been falsified in `docs/` (e.g., global threshold tuning,
   max/noisy-OR fusion, `soft_kmeans` collapse, PR #35 refiner drift) and
   search literature for prior tests of the mechanism.
3. **Diverge across distinct causal levels** — aim for rivals spanning:
   - *Artifact / protocol level* (normalization, padding, resolution, leakage,
     empty-mask or threshold metric artifact).
   - *Feature / representation level* (missing signal vs. buried/collapsed
     signal, cone anisotropy, frequency loss).
   - *Decision / calibration / fusion level* (polarity, confidence
     miscalibration, routing error, spatial post-processing).
   - *Data / transform level* (compression history, edit-area ratio,
     regenerated vs. pasted-back background shortcut, classical transform
     sensitivity).
4. **Sharpen separation**: Ensure each hypothesis makes at least one
   **observable prediction that contradicts at least one rival**. If two
   hypotheses predict the exact same outcome under every planned test, merge
   them or sharpen the discriminating condition.
5. **Document every hypothesis** with the 7-field template below and end with a
   compact **Prediction Contrast Table** comparing the rivals.

## Hypothesis Card Template (Required for Each Rival)

```markdown
### H<k>: <Short Mechanism Title>
*(Axis: artifact | representation | decision/calibration | data/transform | cross-field)*
*(Scope: inference-only | requires fine-tuning authorization)*

1. **Scientific motivation**: <why this mechanism could plausibly explain the phenomenon>
2. **Existing supporting evidence**:
   - *Direct evidence*: <file path, line, measurement, or verified URL (retrieved YYYY-MM-DD)>
   - *Author claims*: <cited claims clearly marked as unverified locally>
   - *Inference*: <reasoning linking evidence to this hypothesis>
3. **Counterarguments & alternative explanations**: <strongest evidence or logic against H<k>>
4. **Testable predictions**: <concrete, directional predictions — including authentic-image false alarms where relevant>
5. **Falsifiable experiment**: <cheapest inference-only test and exact outcome that REFUTES H<k>>
6. **Expected scientific contribution if validated**: <what new understanding, diagnostic, or capability it unlocks>
7. **Novelty uncertainty & related prior work**: <prior papers/repos checked, search date, and what remains uncertain>
```

Close with a **Rival Contrast Matrix** (`Test / Observable` × `H0 (artifact/null)` × `H1` × `H2` × `H3`)
so downstream experimental design directly targets the differentiating cells.

## Interoperability & Handoffs

- **Need prior-art check or cross-field mechanisms** → `research-intelligence`
- **Rival involves an external method's implementation** → `paper-code-investigation`
- **Null/artifact rival (`H0`) could be a benchmark or code bug** → `benchmark-audit`
- **Ready to turn rival predictions into a cost-tiered test plan** → `experimental-design`
