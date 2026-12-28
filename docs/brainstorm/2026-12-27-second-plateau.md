# Second plateau: what is left (2026-12-27)

**Update 2026-12-28: the kill tests below have been run** ([results](../second_plateau_kill_tests.md)). D8, D9 and D3
failed their rules and D7 was stopped at step 0; D6 found that routing helps on unseen sets and marks many more
authentic pictures, and a gate added against that missed its bar on dev. The rest of this note is the proposal as written before those runs.

Proposals only. Nothing was trained and no GPU was used for this note. The numbers in section 1 come from cached
probability maps, analysed on a Colab CPU runtime, **dev images only** (520 with an edit, 40 per sub-dataset).

Updated 2026-12-28 with the [specialist compression study](../specialist_compression.md) (PR 53): measured
throughput for D6 and D7, its paired-CI scorer for D7, and a per-sub-dataset split of each model alone.

## Short version

* **Stalled on four levers since routing:** decoder (`dino_hook`, -0.028), views (zoom, +0.003 over the native
  input, CI includes zero), hand-made signals (local statistics, -0.0003) and now learned pixel fusion (-0.010). The
  one gain (+0.016) came from feeding the native image, not from a hypothesis under test.
* **More steps will not do it.** The specialist's dev IoU was 0.602 at step 6,250 and 0.608 at 12,500.
* **The specialist is weak even on its own training sources** (held-out IoU: DEFACTO 0.44, CASIA-v2 0.57,
  DEAL-300K 0.60, against 0.71 to 0.83 on OpenSDI).
* **False positives are 56 % of the lost IoU**, mostly spill attached to the true edit: deleting every wrong region
  outright would gain only +0.006.
* **FOCAL still beats the specialist on six of the 13 sets**, all classic manipulation or face editing
  (`HiFi_IFDL` by 0.33, Columbia by 0.19).
* **A smaller specialist would not speed up the routed system much** (PR 53): FOCAL sets its speed, so retiring FOCAL
  (D7) is the route to a large speed-up.
* **The owner's Hub holds evaluation sets no file in this repository mentions**, including authentic pictures from the
  benchmark's own sources.
* Proposed: an **unused-sets scorecard** (D6) and **mask snapping with SAM 2** (D8), both inference only, then a
  **data fine-tune** aimed at what FOCAL is still needed for (D7).

## 1. Diagnosis

"Routed" is the confidence rule between FOCAL v5 and the specialist reading the native picture at 768 px with flip
TTA (`base` in `KhangTruong/local-stats-localizer`). Its 0.7119 agrees with the 0.7125 in
[zoom_redecode_and_clean_scorecard.md](../zoom_redecode_and_clean_scorecard.md).

| System or ceiling | Mean IoU | Reading |
|---|---:|---|
| FOCAL v5 / specialist / `dino_hook` | 0.453 / 0.648 / 0.612 | dropping FOCAL costs 0.064 |
| **routed** | **0.7119** | current system |
| oracle choice between the routed pair | 0.7462 | +0.034 for a perfect router |
| oracle choice among four models | 0.7657 | +0.054 |
| oracle per-pixel combination of four | 0.8642 | loose upper bound |
| **learned pixel stacker, 5-fold on dev** | **0.7018** | -0.010 [-0.024, +0.004]: **fails** the bar set before the run (+0.01, CI above zero) |
| oracle threshold per image (11 cuts) | 0.7489 | at most +0.037, flattering |
| best single global threshold | 0.7119, at 0.4 to 0.5 | nothing to tune globally |
| oracle deletion of predicted regions that miss the edit | 0.7178 | **+0.006: a region verifier is not worth building** |
| routed, ignoring a 5 px band at the true boundary | 0.7661 | boundary error is at most about +0.054 |

These ceilings overlap and do not add up.

| Where the lost IoU is (1 - IoU, summed) | Share |
|---|---:|
| false positives (more than 16 px from the edit) | 55.8 % (33.4 %) |
| false negatives | 44.2 % |
| IoU < 0.5 and pixel AUROC < 0.7: no evidence in the map (42 images) | 26.4 % |
| IoU < 0.5 and AUROC >= 0.9: ranked right, cut wrong (39 images) | 18.8 % |
| images where all four models score below 0.1 (30) | 19.7 % |
| edits under 5 % of the image (182 images) | 50.7 % |

The 42 no-evidence images are mostly `COCO_Inpaint` (11), `HiFi_IFDL` (10), `NIST16` (6) and `OpenSDID_SDXL` (5).
Weakest sets, routed: `COCO_Inpaint` 0.440, `HiFi_IFDL` 0.447, `OpenSDID_SDXL` 0.651, `NIST16` 0.656. The router
takes FOCAL on 165 of 520 images; far false positives are 42 % of the lost IoU there and 30 % where it takes the
specialist.

### Each model alone, by sub-dataset

Same maps and post-processing, scored with `scripts/compress_score.py` from PR 53. 40 images per set.

| Sub-dataset | FOCAL v5 | Specialist | `dino_hook` | Specialist - FOCAL |
|---|---:|---:|---:|---:|
| HiFi_IFDL | 0.522 | 0.195 | 0.174 | -0.326 |
| Columbia_Gray | 0.972 | 0.781 | 0.733 | -0.192 |
| CASIA_V2 | 0.846 | 0.729 | 0.733 | -0.117 |
| CASIA_V1 | 0.836 | 0.721 | 0.633 | -0.115 |
| IMD2020_RealLife | 0.620 | 0.524 | 0.505 | -0.097 |
| NIST16 | 0.545 | 0.504 | 0.608 | -0.041 |
| CocoGlide | 0.478 | 0.812 | 0.834 | +0.334 |
| SAGI-D | 0.470 | 0.825 | 0.800 | +0.355 |
| COCO_Inpaint | 0.024 | 0.479 | 0.391 | +0.455 |
| OpenSDID_SDXL | 0.187 | 0.674 | 0.601 | +0.487 |
| OpenSDID_Flux.1 | 0.207 | 0.727 | 0.678 | +0.519 |
| OpenSDID_SD1.5 | 0.130 | 0.730 | 0.594 | +0.600 |
| IMD2020 | 0.053 | 0.721 | 0.677 | +0.668 |

A specialist that matched FOCAL on the first six sets and lost nothing elsewhere would score about 0.716 alone, against
0.712 routed. `HiFi_IFDL` is over a third of that difference. This is a target, not a measured ceiling.

### In-domain against benchmark

From `vitl_lora_ft768/history.json` at its best step (2,625); 48 held-out images per source.

| Held-out source | IoU | Held-out source | IoU |
|---|---:|---|---:|
| OpenSDI SD3 | 0.827 | DEAL-300K | 0.598 |
| SID_Set | 0.780 | CASIA-v2.0 | 0.568 |
| OpenSDI SD1.5 / Flux / SDXL / SD2 | 0.777 / 0.768 / 0.740 / 0.713 | DEFACTO-84k | 0.443 |

So part of the gap is not transfer to the benchmark: on three training sources the model does not fit its own
held-out data. Whether this is edit size, capacity or the objective is **not known**.

### Sets on the Hub that nothing here uses

Counts from the dataset cards. None were downloaded or audited.

| Set (`KhangTruong/…`) | Rows | Content |
|---|---:|---|
| `TICDF` | 23,549 tampered | MVSS-v1 families plus CIMD, DIS25k, Defacto, Diffseg30k, DiverseInp, TAMPCOCO, TGIF |
| `Tampered-Images-Combined-Dataset-Real` | 27,534 authentic | authentic pictures from the benchmark's sources and others |
| `TFIF` / `TFIR` | 12,000 tampered / 11,815 authentic | faces (SEED, OpenForensics, FaceForensics++, DFD; FFHQ, CelebA) |

The D2 caveat (clean and tampered images come from different sources) can be removed with the second set.

### Idle models (ledger clean-up)

Hub reports on the full 17,929-row split, before the ground-truth fix, so not comparable with the table above but far
below it: Noise-RAG 0.124, ForensicMoE v2 0.256, its SparseViT and TruFor experts 0.14 to 0.20. The DiffusionDiff and
IML repos hold no cross-evaluation report. No model repo for GAP-SAM, SAM3 or the VAE fine-tune was found.

## 2. Raw ideas

| Idea | Distance | Disposition |
|---|---|---|
| Longer LoRA run on the same mix | Refine | dropped: the curve is flat from step 6,250 |
| Better router or pixel fusion | Refine | **closed today**: stacker -0.010 |
| Per-image cut predictor | Refine | **D9** (CPU only) |
| Higher LoRA rank, unfreeze last blocks | Refine | parked: `dino_hook` used rank 64 with little training |
| Classic and face manipulation data, to retire FOCAL | Shift | **D7** (absorbs D4) |
| Snap the mask to object boundaries with SAM 2 | Shift | **D8** |
| Boundary-weighted loss (`edge_weight`) | Shift | parked behind D8, which tests the same error without training |
| Exchange-paired training (D5) | Shift | parked: needs source originals |
| Score on the unused sets | Jump | **D6** |
| Reconstruction residual (D3) | Jump | kept, prior lowered |
| Smaller or cheaper specialist | Shift | **closed by PR 53**: no smaller network beat lowering the resolution |
| Region verifier (small model or VLM re-inspects regions) | Jump | dropped: deletion ceiling +0.006 |
| Trained image-level head to gate authentic pictures | Jump | after D6 measures the same-source rate |

## 3. Directions

### D6. Score the system on what it has never been scored on (Jump: what is measured)
* **Hypothesis:** outside MVSS-v1, routing is no better than the specialist alone, and it marks more authentic
  pictures.
* **Targets:** not the MVSS-v1 number. Known signs: on AutoSplice routing loses 0.028 (upsampled-input system); on
  FiveK/DIV2K it marks over 1 % of the picture on 73 %
  of clean pictures, against 36 % for the specialist.
* **Why it may differ:** D2 used authentic pictures from other sources, and its unseen-generator half was never run.
* **Kill test (about 1 GPU-hour on a T4):** hash-audit against the training sources first. Then about 100 tampered
  images each from CIMD, DIS25k, Diffseg30k, DiverseInp, TAMPCOCO and TGIF, about 700 authentic ones matched to the
  benchmark's sources, and 400 each from TFIF and TFIR; FOCAL, specialist and routed. At PR 53's routed rate on a T4
  (0.69 images/s) these 2,100 images take about 51 minutes of inference.
* **Also report, outside the decision rule:** the specialist without flip TTA (about 6 more minutes). PR 53 passed it
  on MVSS-v1 but did not check its false alarms on authentic pictures.
* **Decision rule, fixed now:** if the specialist alone beats routed on the pooled tampered images (paired CI above
  zero), or routed marks at least 20 points more authentic pictures, the routed default is reconsidered and D7 moves up.
* **Cost if it matters:** evaluation configs only.
* **Risks:** `Defacto` in TICDF is a training source; overlap of the other sets with training and with MVSS-v1 is
  unaudited. These sets are for evaluation, never for training.

### D7. Teach the specialist what FOCAL is still needed for (Shift: data)
* **Hypothesis:** adding spliced, copy-moved and face-blended pictures with exact masks raises the specialist alone
  by at least 0.02 on dev without costing the other sets more than 0.01.
* **Targets:** the 0.064 that FOCAL is worth, mostly `HiFi_IFDL`, Columbia and CASIA. Ceiling: **guess**. Break-even with routing
  needs the whole 0.064; if reached, one model replaces two (fewer false alarms, and on a T4 by PR 53's rates 4.3x
  faster with flip TTA, 0.69 to 3.0 images/s, or 7.7x without, 0.78 to 6.0).
* **Why it may differ:** broad data gave the only large jump. The trainer has no splice or copy-move synthesis, and
  no mix has a dedicated face source. `HiFi_IFDL` is face swapping (FaceShifter, per the TICDF card for its copy).
  It has the largest gap to FOCAL, so report it and the other five sets where FOCAL wins (section 1) separately.
* **Step 0 (minutes, inference only):** split the held-out CASIA-v2 and DEFACTO IoU by edit area. If the loss is all
  in tiny edits, more data of this kind is unlikely to help; say so and stop.
* **Kill test (about 1 GPU-hour on an L4):** 1,500 steps from `vitl_lora_ft768` with synthesized edits added. **Drop
  if** specialist-alone dev IoU gains under 0.02 or the paired CI includes zero.
* **Scoring:** run `scripts/probe_cache.py --image-size 768 --tta --sets dev` on the current and the new checkpoint,
  then `scripts/compress_score.py --split dev --primary v5 --reference <current> --variants <new>`. It prints the paired
  CI alone and routed, and `--out` saves the per-sub-dataset IoU.
* **Cost if it passes:** a full fine-tune, about 2 to 4 GPU-hours (guess).
* **Risks:** DEFACTO and CASIA are already in the mix and still fit badly; synthetic splices may teach the synthesis
  and not the forgery; face sources have licence terms, and FFHQ/CelebA overlap `HiFi_IFDL` sources. One seed: PR 53
  found 1,500-step differences of 0.01 to 0.02 mean little, and the paired CI covers image sampling, not the seed.

### D8. Snap the mask to object boundaries (Shift: inference procedure)
* **Hypothesis:** much of the spill and of the wrong cuts goes away when the routed mask is re-decoded by a
  promptable segmenter, because many edits are whole objects.
* **Targets:** false positives attached to the edit, boundary error (at most +0.054) and cut errors (at most
  +0.037). The gain is a **guess**.
* **Why it may differ:** no external object prior has been applied to the current output. SAM-based models here (IML,
  SAM3 variants, GAP-SAM) have no MVSS-v1 score in the docs.
* **Kill test (under 1 GPU-hour, no training):** prompt SAM 2.1 with the routed mask and its box on the 520 dev
  images. Fixed rule: take SAM's mask when its IoU with the routed mask is at least 0.5, else keep the routed one.
  Also report the oracle choice between the two. **Drop if** the gain is under 0.01 or its CI includes zero.
* **Cost if it passes:** a post-processing option and one more model at inference.
* **Risks:** spliced or blended regions need not be objects; small edits may snap to the surrounding object.

### D9. Predict each image's cut (Refine: calibration)
* **Hypothesis:** label-free statistics of the map predict a threshold that gains at least 0.01 over 0.5.
* **Targets:** the per-image threshold ceiling, +0.037 (flattering: truth picks the best of 11).
* **Why it may differ:** only global thresholds were tried. The stacker saw image statistics but used one cut per
  fold, and failed, which lowers the prior.
* **Kill test (CPU only):** 5-fold on dev. **Drop if** the gain is under 0.01 or its CI includes zero.
* **Cost if it passes:** none.
* **Risks:** 520 images overfit easily.

### D3 (carried over). Reconstruction residual (Jump: input signal)
Unchanged from [the previous note](2026-12-24-after-the-plateau.md); never run. It is still the only proposal aimed at
the no-evidence images (26.4 % of lost IoU), but the null result for
[local statistics](../local_statistics_experiment.md), another low-level cue on recompressed pictures, lowers its
prior. Drop rule as before: median pixel AUROC on those images under 0.65.

## 4. Recommended portfolio

Ranked by ceiling x plausibility / cost: **D8, D6, D7, D9, D3.**

1. One inference-only session: **D8** and **D6** (about 2 GPU-hours).
2. **D7** step 0 and kill test, with D6's result deciding how much to spend after it.
3. **D9** whenever convenient (no GPU). D3 only if D8 and D7 both fail.

Refinements get only D9, which costs no GPU time.

## 5. Not checked

* The unused sets: contents beyond their cards, overlap, licences.
* No literature search in this round.
* Zoom crops were not part of the diagnosed system.
* 40 images per sub-dataset on dev: per-set figures are rough.

## Reproduce section 1

```bash
H=hub; M=maps; mkdir -p $M
hf download KhangTruong/dino-hook-localizer --include 'evaluation/probes/*_dev.npz' --local-dir $H/hook
hf download KhangTruong/local-stats-localizer --include 'evaluation/mvss/prob_base_dev.npz' --local-dir $H/lsm
hf download KhangTruong/zoom-specialist --include 'evaluation/probes/prob_ftzoom_dev.npz' --local-dir $H/zoom
cp $H/hook/evaluation/probes/{gt_dev,prob_v5_dev,prob_hook768_dev}.npz $H/lsm/evaluation/mvss/prob_base_dev.npz \
   $H/zoom/evaluation/probes/prob_ftzoom_dev.npz $M/
S=.agents/skills/research-brainstorm/scripts
PYTHONPATH=$PWD python $S/diagnose_probes.py --probes $M --baseline v5 --expert base --extra hook768 ftzoom
PYTHONPATH=$PWD python $S/stack_probe.py --probes $M --baseline v5 --expert base --extra hook768
PYTHONPATH=$PWD python scripts/compress_score.py --probes $M --split dev --primary v5 --reference base \
   --variants v5 hook768 --out dev_per_dataset.json   # per-sub-dataset table
```
