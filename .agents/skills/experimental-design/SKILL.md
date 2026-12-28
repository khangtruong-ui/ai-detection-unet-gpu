---
name: experimental-design
description: >-
  Designs controlled, falsifiable, cost-tiered experiments that discriminate
  competing scientific hypotheses while preserving inference-only constraints
  and existing evaluation protocols. Use after hypothesis generation, before
  running any analysis, pilot, or cross-evaluation — especially to prioritize
  CPU/synthetic checks over GPU runs and prevent unapproved expensive compute.
---

# Experimental Design

Design the **cheapest decisive experiment** that separates competing hypotheses
without violating project protocols or burning GPU quota unnecessarily.

## Hard Constraints

- **Explicit approval gate**: **NEVER** launch expensive GPU experiments, full
  benchmark sweeps, or model fine-tuning without an explicit user-approved plan
  (report estimated runtime, hardware, disk, and quota cost first).
- **Inference-only by default**: Do not design training/fine-tuning steps as
  the primary test unless the user explicitly authorized fine-tuning.
- **Preserve evaluation protocols**: Never silently alter
  `configs/cross-eval/*.yaml`, dataset splits, `threshold=0.5`, post-processing,
  or preprocessing to improve numbers. Any controlled perturbation (e.g.,
  classical transform sweep, `--raw-input`, native resolution) runs *alongside*
  the unmodified protocol as a clearly labeled diagnostic variant.
- **Authentic vs. manipulated separation**: Whenever false alarms are possible,
  include **both** manipulated localization metrics and authentic-image
  false-alarm metrics — never combine or hide empty-mask behavior.
- **Zero fabrication & reproducibility**: Record exact commands, seeds,
  checkpoint IDs/hashes, git SHA, precision mode, and retrieval dates. Never
  invent pilot numbers or expected CIs.

## The 4-Stage Cost Ladder (Always Start at the Lowest Decisive Stage)

| Stage | Compute | Allowed Work | Exit Gate to Next Stage |
| :--- | :--- | :--- | :--- |
| **Stage 0: Static & Synthetic** | CPU, seconds | Source inspection, config diff, checkpoint key/norm check, synthetic tensor invariance/shape tests (e.g., flip, constant mask, `[0,1]` vs. ImageNet input). | Mechanism is not explained by a code/normalization/loading bug. |
| **Stage 1: Cached CPU Analysis** | CPU, minutes | Re-score existing cached probability maps (`scripts/probe_fuse.py`), paired bootstrap CIs, threshold/post-processing sweeps on `dev`, small classical-transform tests on synthetic or tiny sample sets. | Rival hypotheses still predict diverging outcomes and Stage 1 narrows the plan. |
| **Stage 2: Small Pilot (GPU)** | Low GPU, minutes | Disjoint `dev` split (e.g., `probe_cache.py --sets dev`), single factor changed at a time, capped samples. **Confirm plan approval if non-trivial GPU cost.** | Pilot effect direction matches a rival hypothesis and signal exceeds noise/CI width. |
| **Stage 3: Full Confirmation** | Full GPU | Unmodified `sid-cross-eval` (`MVSS-v1-protocol.yaml`, `eval` split) + authentic-image cohort + outside/unseen set (e.g., `AutoSplice`). **Requires explicit approved plan.** | Pre-registered decision rule evaluates cleanly with full paired CIs. |

> "CPU" in this table means a CPU-only Colab/Kaggle runtime, not the host VM (AGENTS.md §0).
>
> **Before requesting any GPU**, remind yourself to prepare scripts/configs
> locally and review `controller-machine-guard` / `gpu-capacity-wait` if using
> Colab or Kaggle.

## Prune by results (drop what the evidence no longer supports)

Order the queue so that the cheapest result that could cancel a more expensive run comes first, and re-read the queue
after every result.

- Fix each experiment's drop rule **before** it runs, and name what else its outcome cancels.
- Before launching the next one, ask: do the results so far still support it? If its premise failed (a ceiling is below
  the bar, a diagnostic says the cause is elsewhere, a parent kill test failed), **do not run it**.
- Cheap is not a reason to run it: an experiment whose outcome changes no decision is skipped.
- Report every skipped experiment with the result that cancelled it, so it is not mistaken for "not done yet".
- Do not prune on a weak signal: a short or underpowered run that found nothing does not cancel a different mechanism.
- A diagnostic may cancel a run only if it measures **the loss that run targets**. If it turns out not to (seen in
  2026-12: held-out loss was in tiny edits, the benchmark gap in large ones), keep the fixed rule's outcome, say what it
  does not cover, and let the owner decide.
- Before fixing a threshold, look at the baseline's value and check the rule **can fire** ("20 points more pictures
  marked" cannot when the baseline already marks 91 %).

## Experimental Blueprint Template (Required — 8 Sections)

```markdown
## Experimental Plan: <Title>

### 1. Research Question & Competing Hypotheses
- Primary question: <single testable sentence>
- Competing hypotheses: <H0 (artifact/null), H1, H2, ... with links to cards>

### 2. Variables
- **Independent variables** (manipulated, one factor per arm): <e.g., input normalization, classical transform & severity, readout layer, routing rule>
- **Dependent variables — Manipulated localization**: <IoU, Dice/F1, AUROC (continuous raw scores), precision, recall, boundary/area error, per-sub-dataset breakdown>
- **Dependent variables — Authentic-image false alarms**: <image-level FPR at threshold & post-processed, mean/p95 predicted foreground area, specificity, `iou_all` alongside `iou_positive`, abstention rate if applicable>
- **Diagnostic covariates**: <GT mask area ratio, image resolution, JPEG QF/compression estimate, foreground confidence, cluster separability>

### 3. Controls & Confounding Variables
- Held fixed across arms: <checkpoint bytes, split rows, seed, post-processing, threshold, precision, batching>
- Known repo confounders to control or stratify:
  - `CASIA_V2` train/test overlap (report **with and without** `CASIA_V2`).
  - `COCO_Inpaint` mod-8 padding/size mismatch & tiny-patch `IMD2020` (~1.3% area).
  - MS-COCO source-image lineage across `tampCOCO`/`CocoGlide`/`COCO_Inpaint`/`SAGI-D`.
  - Input normalization drift (`mask_clip.py` vs. `focal.py` vs. `sparsevit.py` vs. `predict.py`).
  - Upsampling vs. native-resolution loading (`512->768` vs. `768` native).
  - Precision (`fp8` vs. `fp16` vs. `bf16` vs. `fp32`) and T4 vs. L4 hardware differences.
  - Known-domain vs. unseen-generator split.

### 4. Baselines
- <Exact checkpoint/config re-evaluated under the SAME protocol & sample rows — never copy stale report numbers from older benchmark revisions>

### 5. Ablation & Arm Matrix
| Arm | Stage | Single Factor Changed | Fixed Controls | Dataset / Split | Est. Cost |
| :--- | :---: | :--- | :--- | :--- | :--- |

### 6. Statistical Considerations
- **Selection vs. reporting split**: Tune/choose on disjoint `dev` (e.g., `probe_cache.py --sets dev`), evaluate **once** on `eval` (and an outside set if available).
- **Paired comparisons**: Use per-image paired differences + bootstrap 95% CIs (`scripts/probe_fuse.py` `paired_ci`), not overlapping marginal CIs.
- **Sample size & power**: Check minimum detectable effect (MDE) relative to historical noise (note: 560-image probe CI is roughly ±0.034 IoU; 1,660-image protocol CI is roughly ±0.015–0.020 IoU).
- **Multiple comparisons**: Pre-specify the primary comparison; flag exploratory subgroup/transform slices and adjust or label accordingly (e.g., Holm-Bonferroni).

### 7. Expected Outcomes & Decision Matrix
| Observable Outcome | Supports | Refutes | Follow-up Action |
| :--- | :--- | :--- | :--- |

### 8. Reproducibility Requirements
- Exact CLI commands (dry-run checked where possible).
- Git SHA, random seed (`project.seed`), exact row-selection rule, HF repo + checkpoint filename, precision flag, output directory (watch `sid-cross-eval` collision-skip cache).
- Protocol preservation confirmation: <state that canonical YAML/split/threshold files remain untouched>.
```

## Interoperability & Handoffs

- **Pre-flight reliability check before spending compute** → `benchmark-audit`
- **Verify external code parity before designing ablations** → `paper-code-investigation`
- **Interpret unexpected outcomes after execution** → `failure-analysis`
- **Only after explicit user approval of a GPU plan** → `research-experiment`, `gpu-ops-and-debugging`, `colab-gpu-ops`, or `kaggle-ops`
