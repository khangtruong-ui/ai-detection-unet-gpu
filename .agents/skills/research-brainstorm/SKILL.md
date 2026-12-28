---
name: research-brainstorm
description: >-
  Brainstorm new research directions for ai-detection-unet-gpu and deliver them as a docs-only
  draft PR (insights, directions, kill tests; no training). Use when asked to brainstorm, suggest
  a new path or rethink the approach, and when the current path stalls: the last experiments gain
  less than 0.01 IoU, are negative, or a new model does not beat the previous best.
---

# Research Brainstorm

A thinking session. It ends in a PR that a human can steer (draft while you work on it, ready when the note is
finished). Running a direction is a separate task (`research-experiment`); when the owner asks for it, continue on the
same PR.

## Rules
- No training, no GPU allocation, no changes to `sid_unet/` or `configs/`. A Colab/Kaggle **CPU** runtime for analysis is
  fine; stop it when the analysis is done.
- CPU analysis of cached results is encouraged, on a Colab/Kaggle CPU runtime (AGENTS.md §0). Diagnose on **dev** images; the 1,660 test images do
  not choose directions.
- Every ceiling comes from a measurement or is labelled a guess. A paper's score is not our gain.
- Never pitch a closed path as new. If you reopen one, say what condition has changed.

## 1. Is the path stalled?
Name the **lever** the last few experiments pulled (decoder, training mix, routing, ...). It is stalled if:
- two experiments in a row on it gain < 0.01 IoU, or their paired CI includes zero;
- a new model does not beat the best existing one; or
- the gain that did arrive came from somewhere other than the hypothesis.

Stalled does not mean impossible. It means the next idea must pull a **different lever**.

## 2. Rebuild the record
Read `docs/brainstorm/README.md` (ledger), then anything newer than it: `docs/*.md`,
`gh pr list --state all`, `gh pr view <n>`, and the `evaluation/` folders of the Hugging Face repos.
Record negative results **with their conditions** (steps, data, frozen or not): "failed with 1,500
frozen steps" is weaker than "failed".

## 3. Measure before proposing
Run these on a remote CPU runtime, not on the host VM (`colab new -s diag --high-mem`, no `--gpu`).
```bash
hf download KhangTruong/dino-hook-localizer --include 'evaluation/probes/*_dev.npz' --local-dir <hub>/hook
hf download KhangTruong/local-stats-localizer --include 'evaluation/mvss/prob_base_dev.npz' --local-dir <hub>/lsm
# copy gt_dev, prob_v5_dev, prob_hook768_dev and prob_base_dev into one folder <maps>
PYTHONPATH=$PWD python .agents/skills/research-brainstorm/scripts/diagnose_probes.py \
  --probes <maps> --baseline v5 --expert base --extra hook768
PYTHONPATH=$PWD python .agents/skills/research-brainstorm/scripts/stack_probe.py \
  --probes <maps> --baseline v5 --expert base --extra hook768
```
Use the newest probe repo and model names (ledger; `base` is the specialist on the native picture at 768 px). No cached
maps: `scripts/probe_cache.py` needs a GPU, so say the diagnosis is missing. `stack_probe.py` answers whether a learned
pixel combiner beats routing; run it again when the set of models changes.

Each model alone by sub-dataset (shows where one model still needs another), and paired CIs for a kill test:
```bash
PYTHONPATH=$PWD python scripts/compress_score.py --probes <maps> --split dev --primary v5 --reference base \
  --variants v5 hook768 --out per_dataset.json
```

Also compare the training `history.json` of the newest checkpoint: `dev_iou` over steps (still rising?) and
`source_val_iou` per training source (does it fit its own data?).

| Reading | Meaning |
|---|---|
| `routed` close to `oracle_pick_*` | choosing between masks is used up |
| `oracle_pixel_*` far above `oracle_pick_*` | room for spatial fusion (an upper bound, rarely near reachable) |
| per-image oracle threshold far above fixed 0.5 | calibration / mask-size problem |
| `oracle_drop_regions` close to `routed`, many far false positives | spill attached to the edit: a region verifier cannot help |
| lost IoU mostly at pixel AUROC >= 0.9 | the model sees it, the cut is wrong |
| lost IoU mostly at AUROC < 0.7, or missed by every model | needs a new **signal or data**, not a new head |
| small-area buckets hold much of the lost IoU | resolution / view problem |

## 4. Diverge
Write at least 8 raw ideas before judging any.

**Levers:** data · input signal · resolution and views · architecture · objective and labels ·
combining and calibration · inference-time procedure · what is being measured.

**Distances** (bring at least two ideas of each):
- *Refine*: same lever as the last experiments, tweaked.
- *Shift*: same system, different lever.
- *Jump*: different framing of the problem.

**Provocations**, when every idea looks like the last one:
- Delete a component. Does anything get worse?
- Drop an assumption: one forward pass, 512 px, pixel labels, every image is edited.
- Which images does every model fail on, and what would a person look at to solve them?
- What can be generated for free that gives the exact label (real image + controlled edit)?
- What would an adjacent field do (camera forensics, anomaly detection, change detection)?

Literature search is optional. Use generic queries (no project, repo or user names), read a paper
before quoting its numbers, and mark anything seen only as a search snippet.

## 5. Converge: one card per surviving direction
```markdown
### D<n>. <name>  (Refine | Shift | Jump)
- Hypothesis: <falsifiable sentence>
- Targets: <diagnosis reading>; ceiling: <measured number, or "guess">
- Why it may differ from what failed: <ledger entry>
- Kill test: <cheapest experiment, ideally <= 1 GPU-hour>; drop it if <threshold fixed in advance>
- Cost if it passes: <GPU-hours, data>
- Risks: <leakage, licence, overlap with the benchmark>
```
Rank by ceiling x plausibility / cost. Recommend a **portfolio**: at least one Shift and one Jump.
If the path is stalled, Refine gets at most a third of the proposed budget.

## 6. Ship as a PR
1. Reuse an open brainstorm PR if there is one; otherwise branch `research/brainstorm-<topic>`.
2. Write `docs/brainstorm/<YYYY-MM-DD>-<topic>.md` and update the ledger in `docs/brainstorm/README.md`.
3. `gh pr create --draft`. Body: what is stalled and the evidence, the ranked directions, the first
   kill test, and what was **not** checked. Documents only (skill scripts are fine). Do not merge it.
   When the note is complete, `gh pr ready <n>` (draft and body-vs-comment rules: `testing-and-pr-workflow`).
4. Ask the owner which direction to fund. Do not start one unasked.

## Field notes
- `KhangTruong/local-stats-localizer` is private: put the HF token on the runtime before downloading
  (`colab upload -s <name> ~/.cache/huggingface/token /root/.cache/huggingface/token`).
- `diagnose_probes.py` needs `PYTHONPATH=$PWD` when `sid_unet` is not installed on the runtime.
- The Hub holds more than the repo mentions: list `KhangTruong` models and datasets (`HfApi().list_models(author=...)`;
  `hf repos ls` answered 403 with this token) and read their reports and cards before proposing a new benchmark or model.
- `diagnose_probes.py` imports `scipy.ndimage.label` as `label_regions`: `main()` has its own `label` variable.
