---
name: novelty-hunting
description: >-
  Improve a metric with an idea that is new, not with a known recipe: diagnose the failure, invent
  mechanisms, check prior art before spending GPU, and keep only what beats the boring baseline that
  would explain the same gain. Use when asked for novelty, a novel method or a publishable idea, when
  the owner says a result is "low novelty", or before presenting any method as new.
---

# Novelty Hunting

Goal: a **simple, effective and new** method. Simple and new beats complex and new; complex and new is
acceptable; a known trick that scores well is a baseline, not the result.

`research-brainstorm` finds *directions* (any that might gain). This skill adds a novelty bar to them.

## 1. The novelty scale (label every idea and every result)

| Level | Meaning | Example |
|---|---|---|
| N0 | known technique, used as intended | longer schedule, TTA, a published augmentation |
| N1 | known technique in a new setting, or two known ones together | self-blended pseudo-fakes + weight blending (PR 55) |
| N2 | a mechanism, training signal or inference rule not found in prior work | — |
| N3 | a new framing: what is predicted, what is assumed, what is measured | — |

Aim for N2 or N3. An N1 may be kept only as an arm or a baseline. Never write "novel" without the
prior-art record of section 4; write "not found in N searches" instead of "first".

## 2. Diagnose before inventing
New ideas come from a specific failure, not from a list of architectures. Measure, per failing case:

* pixel AUROC (is the evidence there?) against IoU at the fixed cut (is it only calibration?);
* IoU at the best cut per image (calibration ceiling);
* what differs between the cases that work and those that fail, in the **data** (is the region pasted onto
  untouched pixels, or is the whole picture re-rendered? size, place, codec);
* what a person would look at to solve a failed image.

Write the failure as one sentence with a number. An idea that does not target that sentence is skipped.

## 3. Generate at least 8 mechanisms, then judge
Use several of these generators; each tends to leave the literature's beaten path:

1. **Invert an assumption.** Fakes reconstruct *worse* → what if they are *too predictable*? Adapt more →
   adapt less in some directions. Bigger input → what does a smaller one reveal?
2. **Use the test picture against itself:** its own statistics, its own regions as references, edits applied
   to it whose answer is known.
3. **Exploit a free label.** Which transformation yields exact ground truth and imitates the failure?
4. **Borrow from another field** (anomaly detection, change detection, camera forensics, causal inference,
   conformal prediction, speech or LLM decoding) and name the source.
5. **Read your negative results and controls.** A control that hurts badly shows which cue the model uses.
6. **Delete something** and see what was load-bearing.
7. **Change the question:** what is predicted, which pixels count, what the model may see at test time.

For each, one line: mechanism, which failure it targets, cost of the cheapest test.

## 4. Prior-art gate (before any training)
For each survivor run at least two searches phrased by **mechanism**, not by your name for it, plus one in
the neighbouring field it was borrowed from. Open the closest paper (not only the snippet). Record:

```markdown
| Idea | Closest prior work (URL) | What they do | Our delta, one sentence | Level |
```

Drop or demote when the delta is empty. Search again before reporting: recent months are thinly indexed.
Never put project, repository or personal names into a query.

## 5. Kill test with a novelty-isolating control
* **Cheapest first:** inference on existing weights, then a linear probe, then a short fine-tune.
* **Name the boring baseline** that would explain the gain (more augmentation, a lower threshold, TTA, a
  plain ensemble, the unprocessed pictures added as extra data, a shorter schedule). Run it. If it matches
  the idea within the paired CI, the new part is not doing the work.
* **Name the ablation** that removes only the new part.
* **For any IoU or F1 gain, also report a threshold-free score (pixel AUROC) and both models under the same
  label-free cut**, before running variants. A method that only shifts confidence looks like better generalization at
  a fixed 0.5 cut. In 2026-12 this removed most of a merged result (`docs/dolos_novelty.md`) and of a new idea.
* Fix the drop threshold before the run. Select on valid, report on test, three seeds for the headline.
* A method that needs something the baseline does not get (unlabeled target pictures, a second model, more
  data, more compute at test) changes the protocol: say so, and give the baseline the same where possible.

## 6. Report
State the level, the prior-art table, the delta, the gain over the **strongest** baseline (not the first
one), the cost, and the ideas that failed with their conditions. A negative result with a clean test is a
result; a renamed known method is not.

## Field notes
* Prior art already found for localization (checked by search, July to December 2026 papers; re-verify):
  per-image prototype refinement (GIFTBench), test-time training (ForgeryTTT), perturbation token drift
  without training (TRAIL, arXiv 2608.18968), MAE reconstruction error as realness prior (IFA-Net),
  VAE-background artifacts and exchanging the background back (INP-X, arXiv 2602.00192). These four ideas
  are **not** new on their own.
* Dolos cross-generator, one seed, 2026-12-30 (inference tests on valid; conditions matter):
  - Cells that fail are often **not** missing evidence: a linear probe with true target labels on the source model's
    own tokens beat the model by up to 2x. Run this oracle probe first; it separates "no signal" from "wrong readout".
  - Dead: cutting each picture at the threshold that recovers degraded regions pasted on it; pasting test cells into
    authentic faces with a placebo; combining sequential linear directions, weighted by how well they separate
    pseudo-fakes; self-training a linear probe on the target set (no better than per-image prototypes).
* A kill test must include the unchanged starting model and its ensemble with the trained one: on some unseen
  generators they beat the adapted model.
  - Dominant-cue erasure (removing the forged-minus-authentic token direction in training) and evidence dilution did
    not survive that control.
  - Scripts: `scripts/face/score_runs.py` (every run and model pair under several cuts), `novelty_report.py`.
* Decision cuts on Dolos (one seed, 31 Dec 2026, `docs/dolos_calibration.md`): known per-picture cuts need no target
  data and match the whole-test-set cut; all of them flag authentic faces. Report the authentic flag rate with any cut.

