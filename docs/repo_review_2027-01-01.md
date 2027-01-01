# Repository review (2027-01-01)

What to improve, what was built here, and one proposed direction. No GPU was used and nothing was trained; the
checks ran on Modal CPU containers (free credit).

## What to do, in order

| # | Action | Why | Cost |
|---|---|---|---|
| 1 | Enable the test workflow (`scripts/ci/tests.yml`) | nothing ran the suite on a change; `main` had failing tests | one `gh auth refresh -s workflow`; free on a public repo |
| 2 | Decide PR 52 (open draft since 2026-12-27) | its measurements on unedited and unseen pictures are not on `main` | a read |
| 3 | Measure false alarms of the current system with the new config | every headline number is blind to them | inference only |
| 4 | Fund the fine-tune below, or decline it | cheapest test of a likely cause | about 1 GPU-hour (estimate from PR 52) |
| 5 | Bring README and CHANGELOG up to date | README never mentions the DINOv3 specialist or the routed system; CHANGELOG stops at 2026-12-21 | docs |
| 6 | Archive closed research code | `sid_unet/models/` is about 29,000 lines; several models have no MVSS-v1 score (see the brainstorm ledger) | a cleanup PR |

## 1. Tests

First full run on `main`'s code (4 cores, `pytest -n 4`, 19 minutes): **854 passed, 9 failed, 2 files did not
import, 27 skipped.** Causes:

| Failures | Cause | Fixed here by |
|---|---|---|
| 3 in `test_detach.py` | `SID_UNET_NO_DETACH`, which the Modal launcher exports, made "detaches" tests run real training and caching in-process (one for 17 minutes) | clearing the variables in the tests |
| `test_sam2_query_slot_parameter_sizes` | knock-on: the above left torch operators registered twice | same |
| 2 collection errors, `test_trainer_cudnn_benchmark_config_for_sam_and_unet` | `import sam3` needs OpenCV, `decord` or `torchcodec`; `sam3-distil` declares none (Colab and Kaggle ship OpenCV, which would hide it) | `opencv-python-headless` in the `sam3-distil` and `all` extras |
| `test_download_hf_checkpoint_mock` | stale: the code also fetches optional forensic-memory files | asserting the checkpoint comes first |
| live Hub check | needs a write token for your repository | opt-in with `SID_LIVE_HF_TESTS=1` |
| `test_quantization_fp16_bf16` | 332 s on CPU, over the 240 s default | its own 900 s limit |
| `test_all_experiment_configs_validity` | allowed a fixed list of dataset names and batch sizes that 19+ configs had outgrown; behind that, building every model takes 366 s on CPU against its own 240 s limit | checking invariants; a 1500 s limit (all experiment models do build) |
| hidden behind the collection errors: 2 more | a path hard-coded to `/workspace/ai-detection-unet-gpu`; the same stale download count | relative path; as above |

**After the fixes:** a full run gave 896 passed, 2 failed, 30 skipped (16 minutes). The 2 were process-list tests
that picked up another test's live child process; they are isolated now and pass with such a process running. The
full suite was not run again after that last change.

Still slow on CPU: the config test (about 8 minutes inside the parallel run), `test_quantization_fp16_bf16`
(6 minutes) and the deep debug-diagnostics test (3.5 minutes, close to the 240 s limit).

## 2. Unedited pictures

**Headline scores never count false alarms.** The MVSS-v1 protocol holds only edited pictures, and
`filter_zero_positive` averages over edited ones by default. Where it was measured, the rate is high:

* the routed system marks more than 1 % of the area on 75 % of 986 unedited pictures, the specialist alone on
  43 % (PR 52, not merged);
* the Dolos face models flag 75 to 93 % of unedited faces ([calibration study](dolos_calibration.md)).

The metrics also flatter unedited pictures in mixed sets: an empty prediction on one scores IoU 1.0 and **pixel
AUROC 1.0** (there are no positive pixels to rank), which raises the mean AUROC.

Two causes of the false alarms are visible without a GPU.

**The router can only add detections.** It takes the model with the higher mean probability inside its
foreground, and an empty map scores 0 there. So, before post-processing, the routed map is non-empty whenever
either model's is (`sid_unet/models/routed.py`, `map_stats`).

**The specialist rarely saw an unedited picture.** `scripts/audit_mix.py` on `dinov3l_mix.yaml` (labels and masks
of up to 4 row groups per shard; the near-duplicate filter is not applied):

| Source | Config weight | Actual share | Unedited rows in the source | Fully generated rows |
|---|---:|---:|---:|---:|
| OpenSDI SD1.5 | 14.0 % | 10.4 % | 53.5 % | 2.1 % |
| OpenSDI Flux | 14.0 % | 16.8 % | 2.7 % | 0 % |
| OpenSDI SDXL | 10.0 % | 11.7 % | 6.2 % | 0 % |
| OpenSDI SD3 | 7.0 % | 7.9 % | 12.0 % | 0 % |
| OpenSDI SD2 | 7.0 % | 7.8 % | 12.4 % | 0 % |
| DEAL-300K | 14.0 % | 12.4 % | 39.2 % | 0 % |
| SID_Set | 12.0 % | **6.0 %** | 34.5 % | 32.8 % |
| CASIA-v2.0 | 12.0 % | 14.7 % | **0 %** | 0 % |
| DEFACTO | 10.0 % | 12.3 % | **0 %** | 0 % |

* **6.8 % of training items have an empty target;** 93.1 % are edited pictures.
* Rows rejected by `keep_real` / `keep_synthetic` are redrawn from any source, so a source's real share is not
  its configured weight.
* The two classic-forgery sources contain no unedited picture at all.

That the low share *causes* the false alarms is a **hypothesis**. It has not been tested.

## 3. Proposed direction: make "was it edited at all?" something that is trained and scored

1. **Measure** the current routed system and the specialist with `configs/cross-eval/authentic-false-alarms.yaml`.
2. **Baseline fine-tune.** From `vitl_lora_ft768`, 1,500 steps with about 30 % unedited items. Keeping every
   unedited row (`keep_real: 1.0`) only reaches about 21 %, so the weights of sources that have them must rise too.
   Rule to fix before the run: keep it only if the flagged rate on unedited pictures falls by 15 points or more
   and tampered dev IoU loses at most 0.01.
3. Only then consider an image-level head or a router that may answer "neither".

**This is not a novel method.** It is the boring baseline that any novel idea here would have to beat, and it has
apparently not been run. No literature search was done. A cheaper stop-gap with a known price is PR 52's gate
(mark nothing unless the specialist does): flagged 75 % to 42 %, MVSS-v1 eval IoU 0.708 to 0.700, but it missed
its own bar on dev.

Risks: unedited pictures and edits that come from different sources can teach the model the source, not the
edit; the authentic evaluation set holds pictures from the benchmark's families, so keep it out of training.

## 4. Built here

| Utility | Use |
|---|---|
| `authentic_flagged_rate`, `authentic_any_region_rate`, `authentic_marked_area` in every evaluation with unedited pictures | no more one-off scripts for false alarms |
| `configs/cross-eval/authentic-false-alarms.yaml` | 27,534 unedited pictures, per sub-dataset (about 12 GB download) |
| `scripts/audit_mix.py` | what a data mix really puts in a batch, before spending GPU on it |
| `SID_GPU=none` in `modal_job.py` | tests and CPU analysis on Modal |
| `scripts/ci/tests.yml` | the GitHub Actions workflow, ready to move to `.github/workflows/` |

`.gitignore`'s `.*` rule also hid `.github/`; it is now excepted.

## 5. Not checked

* No model was run on the authentic set, so there is no new false-alarm number. The config was only run with a tiny random model on 42 pictures, to check the pipeline.
* The GitHub Actions workflow has never run.
* The proper fix for the `sam3` import is upstream: [sam3-distil PR 1](https://github.com/khangtruong-ui/sam3-distil/pull/1) declares
  OpenCV and `psutil` (a clean-environment import fails on its `main` and works on that branch; its own tests were
  not run).
* The review read the evaluation, routing and data-mix code, not the whole package.
