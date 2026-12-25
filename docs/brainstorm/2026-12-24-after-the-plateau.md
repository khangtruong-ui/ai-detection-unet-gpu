# After the plateau: where to look next (2026-12-24)

Proposals only, as written before any of them was run (D1 and D2 have since been run:
[results](../zoom_redecode_and_clean_scorecard.md)). Nothing below was trained or run on a GPU. The measurements come from cached probability maps
(`KhangTruong/dino-hook-localizer`, `evaluation/probes/*_dev.npz`).

## Short version

* Two levers have stopped paying: a **heavier decoder** did not beat the specialist (0.610 against 0.638, though
  it was trained far less), and more **routing** adds little (a three-way router equals the two-way one).
* **Images with edits under 5 % of the area hold 53 % of the lost IoU** (182 of 520 dev images), and no crop or
  tiled inference exists in the repository.
* Proposed next: **zoom and re-decode** (D1) and an **authentic-image scorecard** (D2), neither needing training,
  then a **reconstruction-residual probe** (D3).

## 1. Diagnosis (dev, 520 images, 40 per sub-dataset, CASIA_V2 included)

"Routed" is the confidence rule between FOCAL v5 (`v5`) and the specialist with flip TTA (`up768tta`). Its
0.7075 agrees with the 0.708 recorded in [dino_hook_integration.md](../dino_hook_integration.md) section 5.

| System or ceiling | Mean IoU | Reading |
|---|---:|---|
| routed | 0.7075 | current system |
| oracle choice between those two masks | 0.7362 | a better router is worth at most +0.029 |
| oracle choice among four models (adds `hook768`, `ft768`) | 0.7644 | at most +0.057 with more experts to choose from |
| oracle per-pixel combination of four | 0.8616 | loose upper bound; max, noisy-OR and mean all did worse than routing |
| oracle threshold per image (11 cuts) | 0.7434 | at most +0.036; flattering, since truth picks the best of 11 |
| one global threshold, best of 11 | 0.7075, at 0.5 | **no global threshold to tune** |
| routed, ignoring a 5 px band at the true boundary | 0.7599 | boundary error is at most about +0.05; flattering for thin edits |

Where the lost IoU (1 − IoU, summed over images) sits:

| Failure | Images | Share of lost IoU |
|---|---:|---:|
| IoU < 0.5 and pixel AUROC < 0.7 (the map carries no evidence) | 8.1 % | 25.8 % |
| IoU < 0.5 and pixel AUROC ≥ 0.9 (ranked right, cut wrong) | 9.6 % | 23.0 % |
| IoU < 0.5 and in between | 3.5 % | 9.6 % |
| IoU ≥ 0.5 (imperfect masks) | 78.8 % | 41.6 % |
| *of all images:* missed by all four models (best IoU < 0.1) | 5.6 % | 18.7 % |

| Edited area | Images | Routed IoU | Best-of-four ceiling | Share of lost IoU |
|---|---:|---:|---:|---:|
| under 2 % | 98 | 0.514 | 0.582 | 31.3 % |
| 2 to 5 % | 84 | 0.607 | 0.690 | 21.7 % |
| 5 to 15 % | 145 | 0.769 | 0.810 | 22.1 % |
| 15 to 40 % | 145 | 0.845 | 0.886 | 14.8 % |
| over 40 % | 48 | 0.678 | 0.763 | 10.2 % |

Weakest sub-datasets: `COCO_Inpaint` 0.436 (22 % of images missed by all four), `HiFi_IFDL` 0.469 (20 %, AUROC
0.79). Forty images each, so per-set figures are rough. Test images were not used.

## 2. Raw ideas

| Idea | Distance | Disposition |
|---|---|---|
| Better router (more features, a small net) | Refine | dropped: ceiling +0.029 |
| Global threshold or post-processing sweep | Refine | dropped: 0.5 is already the best global cut |
| Train `dino_hook`'s unrun CASIA + boundary-loss recipe | Refine | parked: earlier CASIA-only adaptations moved the benchmark little |
| Bigger backbone or longer LoRA run on the same mix | Refine | parked: likely small gains, costs the most GPU time |
| Learned per-pixel gate over cached maps (CPU) | Shift | parked: simple pixel rules already lost to routing |
| Zoom and re-decode | Shift | **D1** |
| Face-manipulation training data | Shift | **D4** |
| Exchange-paired training (original pixels outside the edit) | Shift | **D5** |
| Full-resolution mask refiner | Shift | parked until D1 shows resolution matters |
| Authentic-image and unseen-generator scorecard | Jump | **D2** |
| Reconstruction residual as an independent signal | Jump | **D3** |
| Propose-then-verify agent (multimodal model re-inspects regions) | Jump | parked: heavy, hard to evaluate here |
| Test-time training per image | Jump | parked: no evidence yet on these failures |

## 3. Directions

### D1. Zoom and re-decode (Shift: resolution and views)
* **Hypothesis:** small edits are missed or badly cut because the model sees them in a whole-image resize;
  re-running the specialist on a native-resolution crop around the coarse region raises their IoU.
* **Targets:** the under-5 % rows. Each +0.05 on those 182 images is +0.018 overall.
* **Why it may differ from what failed:** larger whole-image inference (768, 896) was tried; crops and tiles were
  not. Loading at 768 already beat upsampling (0.652 against 0.638).
* **Kill test (≤ 1 GPU-hour):**
  0. CPU: record native sizes of the dev images. If most are 768 px or less, crops only upsample: lower the hopes.
  1. Ceiling: jittered crop of about twice the true box, under-5 % images. **Drop if** that bucket gains < 0.05.
     This leaks location and size, so it is only a ceiling.
  2. Real: crop from the coarse mask, 2 × 2 tiles when it is empty, all 520 dev images. **Pass if** overall IoU
     gains ≥ 0.01 with a paired CI above zero.
* **If it passes:** add crop augmentation (the specialist was not trained on crops), then consider a refiner.
* **Risks:** crops remove the context that shows what is unusual; large edits could get worse, so report every
  area bucket. 2 × 2 tiling costs about five passes per image.

### D2. Score what the benchmark cannot see (Jump: what is measured)
* **Hypothesis:** the current best system marks regions on many authentic images, and routing raises that rate.
* **Targets:** not the MVSS-v1 number. Every benchmark image is tampered, so this error is invisible to every
  decision made so far. On AutoSplice, routing already lost to the specialist alone (0.729 against 0.758).
* **Kill test (≤ 1 GPU-hour):** run FOCAL v5, the specialist and routed on about 1,000 authentic images from a
  source in no training mix. Report the share with any predicted region and the mean predicted area.
* **Decision rule, fixed now:** if more than 30 % of clean images get a region, image-level gating becomes a
  priority and every later report carries this rate next to IoU.
* **Cost if it matters:** mostly new evaluation code; gating may reuse the SID_Set real-image classes.
* **Risks:** "authentic" web images may have been edited; keep a camera-original subset.

### D3. Reconstruction residual as independent evidence (Jump: input signal)
* **Hypothesis:** where no model has evidence, the error of a frozen diffusion-VAE round trip still separates
  edited from untouched pixels (regenerated content tends to reconstruct better).
* **Targets:** 25.8 % of lost IoU has AUROC < 0.7; `COCO_Inpaint` is the clearest case.
* **Why it may differ:** the failed noise branch was a fixed high-pass filter (0.504 against 0.507). Related code
  exists (`diffusion_diff`, `gap_sam`, `vae_finetune`) with no MVSS-v1 score in the docs; check their Hub repos
  and reuse what loads.
* **Kill test (≤ 1 GPU-hour, no training):** residual maps for the no-evidence dev images plus as many ordinary
  ones. Fix the sign and smoothing on the ordinary ones. **Drop if** median pixel AUROC on the no-evidence images
  is < 0.65.
* **Cost if it passes:** an input channel for the specialist or a third expert, one training run.
* **Risks:** regions pasted back from real photos give no residual. [GAP-SAM](https://arxiv.org/abs/2608.20929)
  uses the image and its VAE reconstruction as a **global** prior, not a per-pixel map; its reported gains say
  nothing about this probe.

### D4. Fill the face hole (Shift: data)
* **Hypothesis:** `HiFi_IFDL` is weak partly because neither training mix has a dedicated face-manipulation
  source (whether DEFACTO-84k contains face edits was not checked).
* **Targets:** `HiFi_IFDL` holds roughly 14 % of dev lost IoU (FFHQ/CelebA images, per
  [forensic_moe_v2_requirements.md](../forensic_moe_v2_requirements.md)).
* **Kill test:** first split that set's failures by manipulation type (CPU). Then fine-tune the specialist for
  about 1,000 steps with a face source mixed in. **Drop if** dev `HiFi_IFDL` gains < 0.05 or the other sets lose
  more than 0.005 on average.
* **Risks:** licences of face datasets; identity and source overlap with the benchmark.

### D5. Train so that global generator traces cannot help (Shift: data and objective)
* **Hypothesis:** the specialist partly relies on traces that the diffusion VAE leaves over the whole image;
  pasting original pixels back outside the mask during training forces it to use local evidence.
* **Targets:** generalization (AutoSplice, unseen generators) more than the headline number.
* **Kill test:** CPU plus a few GPU minutes first: paste originals back outside the true mask on dev images that
  have originals, and measure how much IoU drops. **Drop if** < 0.03.
* **Evidence:** [Inpainting Exchange](https://arxiv.org/html/2602.00192) reports large detector drops on such
  images; its localization gains from training on them looked small (about 0.01 to 0.02 mIoU, from a tool summary
  of its Table 4; verify before quoting).
* **Risks:** needs source originals, which not every mix provides.

## 4. Recommended portfolio

1. **D1 stages 0 and 1** and **D2**: two short GPU sessions at most, no training.
2. **D3 kill test.**
3. Fund training only for what passed; D4 is the fallback training run.

Refinements get no budget in this round.

## 5. Not checked

* Checkpoint repos of the idle models; native image sizes; `HiFi_IFDL` manipulation types.
* [ForgeryTTT](https://arxiv.org/abs/2410.04032) (test-time training) and
  [ForenAgent](https://arxiv.org/html/2512.16300) (tool-using agent) were seen as search snippets only.
* GIFTBench was not read for this note (the PDF was too large to fetch).

## Reproduce section 1

```bash
hf download KhangTruong/dino-hook-localizer --include 'evaluation/probes/*_dev.npz' --local-dir probes_dl
PYTHONPATH=$PWD python .agents/skills/research-brainstorm/scripts/diagnose_probes.py \
  --probes probes_dl/evaluation/probes --baseline v5 --expert up768tta --extra hook768 ft768
```
