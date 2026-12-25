# D1 zoom and re-decode, D2 authentic-image scorecard

Directions D1 and D2 of [brainstorm/2026-12-24-after-the-plateau.md](brainstorm/2026-12-24-after-the-plateau.md),
run on one Colab L4. Metric: MVSS-v1 mean IoU with the protocol post-processing, offline from per-image maps, paired
bootstrap 95 % CI. "Routed" is the current system (FOCAL v5 or the specialist with flip TTA, by confidence): 0.7075 on
the 520 dev images, 0.6927 on the 1,660 eval images.

## Verdicts

* **D1: the rule fixed in advance failed; a gated variant passes, but most of its gain is not zoom.** Giving the
  specialist the native file at 768 px (instead of the loader's 512 px image) gains +0.016 on eval by itself.
  Zooming adds a little on small edits and nothing measurable overall. A fine-tune on zoomed crops was not adopted.
* **D2: the system marks a region on 99.7 % of authentic photographs** (over 1 % of the picture on 73 %). The decision
  rule (more than 30 %) is met, so image-level gating is a priority.

## D1. Method

`scripts/zoom_probe.py` cuts crops from the native file, decodes each with the specialist at 768 px with flip TTA, and
`scripts/zoom_fuse.py` pastes them back into the 512 px frame.

**Primary variant, fixed before any crop was decoded:** crop twice the bounding box of the routed mask (2 x 2 tiles
if empty) and replace the routed map inside it. Pass: dev gain >= 0.01 with a CI above zero.

### Kill test

| Stage | Result | Reading |
|---|---|---|
| 0. Native sizes | long side, median: dev 995 px, eval 757 px; at most 768 px on 46 % (dev), 51 % (eval) | crops only upsample half of the images |
| 1. Ceiling (true box x2, edits under 5 %) | dev +0.023 replacing inside the box, +0.067 also zeroing outside; eval +0.033 / +0.095 | threshold was 0.05: below it on the strict reading; the second reading uses the box's location |
| 2. Primary variant, dev | **-0.059** [-0.082, -0.037]; edits under 5 %: +0.031 [+0.003, +0.060] | **fails** |

Why it fails: it overwrites FOCAL's large regions with the specialist's (buckets above 5 % lose 0.07 to 0.14). The
routed mask was never empty, so the tiles fallback was never used. A side note on the hypothesis: the specialist *had*
seen crops in training (random 0.5-1.0 crops, half the time), though not crops around the edit.

### Gated variants (chosen on dev, then scored once on eval)

The candidate keeps a crop's prediction only if it is more confident than the routed map (the router's own rule, no
parameter). It was the best of about 70 dev variants, so the eval column is the test.

| Variant | Dev IoU | Dev gain | Eval IoU | Eval gain [95 % CI] | Eval gain, edits < 5 % |
|---|---:|---:|---:|---:|---:|
| routed (current) | 0.7075 | | 0.6927 | | |
| **zoom x2, confidence gate** (candidate) | 0.7228 | +0.0153 | **0.7108** | **+0.0181** [+0.0135, +0.0229] | +0.042 |
| no zoom: specialist reads native 768, routed as usual | 0.7125 | +0.0050 | 0.7082 | +0.0156 [+0.0102, +0.0209] | +0.033 |
| no zoom: whole native image, same confidence gate | 0.7144 | +0.0070 | 0.7072 | +0.0145 [+0.0102, +0.0190] | +0.032 |
| control: crop cut from the 512 px image, gate | 0.7065 | -0.0009 | 0.6962 | +0.0035 [+0.0010, +0.0059] | +0.006 |
| zoom x3, into the specialist then route, no gate | 0.7188 | +0.0113 | 0.7141 | +0.0214 [+0.0157, +0.0271] | +0.049 |

Paired on eval, **what zoom adds over the native whole image**:

| Difference | all 1,660 | edits < 5 % (550) | edits < 2 % (323) |
|---|---:|---:|---:|
| candidate - native 768 | +0.0026 [-0.0011, +0.0064] | +0.0088 [+0.0009, +0.0165] | +0.0161 [+0.0038, +0.0284] |
| x3 no gate - native 768 (exploratory) | +0.0058 [+0.0035, +0.0086] | +0.0156 [+0.0099, +0.0214] | +0.0200 [+0.0113, +0.0292] |

The last row is larger than the candidate on eval but was not the dev choice, so it is a lead, not a result.

## D1. Zoom fine-tune of the specialist

The plan's next step for a passing D1. Warm start from `vitl_lora_ft768`, 3,000 steps of batch 5 at 768 px (decoder
`5e-5`, LoRA `2e-5`), same nine sources and leak filter, with 60 % of pictures cut to a window 1.5-3x their edit
(`data.zoom_crop_prob`, `configs/experiments/dino_lora/dinov3l_mix_zoom.yaml`). The final EMA weights are used.

**Rule, fixed before the run finished:** adopt the new crop decoder only if the candidate gains over the same variant
with the old decoder on dev, paired CI above zero. The routed base map keeps the old specialist in both.

| Candidate variant, crops decoded by | Dev IoU | Eval IoU | Whole-image specialist, dev / eval |
|---|---:|---:|---|
| `vitl_lora_ft768` | 0.7228 | 0.7108 | 0.6393 / 0.6433 |
| zoom fine-tune | 0.7177 | 0.7131 | 0.6391 / 0.6440 |

| Fine-tuned - old, paired | all | edits < 5 % | edits < 2 % |
|---|---:|---:|---:|
| dev | -0.0050 [-0.0129, +0.0009] | +0.0027 [-0.0023, +0.0079] | +0.0041 [-0.0032, +0.0119] |
| eval | +0.0023 [-0.0013, +0.0059] | +0.0056 [+0.0014, +0.0098] | +0.0063 [+0.0002, +0.0128] |

**Not adopted.** The small-edit gain on eval does not show on dev. Whole-image quality did not move either way. No
run without the zoom augmentation was made, since there was no gain to attribute.

## D2. Authentic photographs

`scripts/build_clean_set.py`: 500 MIT-Adobe FiveK as-shot renderings (camera originals) and 400 DIV2K photographs,
each also re-compressed at JPEG 75: 1,800 images, all masks empty. Neither source is in the listed training mixes of
FOCAL v5 or the specialist. Predictions use the protocol post-processing; `scripts/clean_report.py`.

| System | Any region | Region > 1 % of the image | Mean area marked | FiveK / DIV2K, > 1 % |
|---|---:|---:|---:|---|
| FOCAL v5 | 100 % | 99.7 % | 16.8 % | 99.8 / 99.2 % |
| Specialist (TTA) | 88.4 % | 36.0 % | 2.4 % | 15.0 / 55.5 % |
| **routed** (current) | **99.7 %** | **73.3 %** | **9.9 %** | 63.2 / 82.0 % |
| zoom candidate | 98.8 % | 66.1 % | 8.6 % | 56.2 / 74.5 % |

* JPEG 75 copies behave much like the originals (within 8 points).
* FOCAL splits every image into two groups, so it always marks something. The router takes its map on **50 % of clean
  images** (31 % of tampered ones), which is where the routed system's large false areas come from.

**Can a score gate fix it?** Call an image clean if a score of its probability map is below a threshold set on the clean
set; an image judged clean gets an empty mask (IoU 0 if it was tampered). Best score: the mean of the specialist's top
1 % probabilities (image AUROC 0.93 clean against tampered eval images).

| Clean images still marked | Tampered eval images kept | routed IoU | zoom candidate IoU |
|---:|---:|---:|---:|
| no gate (99.7 %) | 100 % | 0.6927 | 0.7108 |
| 30 % | 93.6 % | 0.6732 | 0.6889 |
| 10 % | 81.0 % | 0.6188 | 0.6326 |
| 5 % | 69.0 % | 0.5557 | 0.5648 |

A threshold on the map is therefore too costly: even a 10 % false-alarm rate gives up 0.07 to 0.08 IoU. A trained
image-level head (SID_Set real images are already in the data) is the next thing to try.

**Every later report should carry the clean-image rate next to IoU.**

The "unseen generators" half of D2 was not run here; the one existing measurement is AutoSplice (DALL-E 2), where
routing already loses to the specialist alone ([dino_hook_integration.md](dino_hook_integration.md) section 6).

Caveats: clean and tampered images come from different sources and resolutions, so the AUROC and gate numbers are
optimistic; "authentic" web photographs may have been retouched (FiveK is the camera-original subset); FiveK originals
are WebP, DIV2K PNG.

## End to end with `sid-cross-eval`

The tables above are offline, from cached maps. To run the two changes for real, `routed` gained
`model.expert_native` and `model.zoom_factor` (both off by default), and the eval loader and `sid-cross-eval` pass the
pictures at their own resolution to models that ask (`data.native_images`, one GPU, batch 4).

**Parity** (`scripts/zoom_parity.py`, 60 eval images, end to end against offline per-image IoU):

| System | End to end | Offline | Mean abs. difference | Images off by > 0.02 |
|---|---:|---:|---:|---:|
| current | 0.6529 | 0.6523 | 0.0023 | 0 |
| native 768 | 0.6658 | 0.6651 | 0.0023 | 1 |
| zoom x2 | 0.6712 | 0.6715 | 0.0071 | 3 |

**`sid-cross-eval`, MVSS-v1 protocol, 40 images per sub-dataset (560), T4, fp16:**

| System (`configs/experiments/routed/`) | IoU [95 % CI] | F1 | AUROC |
|---|---|---:|---:|
| current (`focal_dinov3_tta`) | 0.7056 [0.680, 0.731] | 0.7742 | 0.9389 |
| native 768 (`focal_dinov3_native`) | 0.7164 [0.691, 0.742] | 0.7842 | 0.9412 |
| zoom x2 (`focal_dinov3_zoom`) | 0.7192 [0.694, 0.745] | 0.7848 | 0.9395 |

The order agrees with the offline result, with smaller gains (+0.011 and +0.014 against +0.016 and +0.018 on 1,660).
**This run alone does not separate the systems:** the intervals are unpaired, about +/-0.025 wide, and overlap; the
paired evidence is the offline one above.

| Sub-dataset (40 each) | current | native 768 | zoom x2 |
|---|---:|---:|---:|
| CASIA_V1 | 0.870 | 0.868 | 0.871 |
| CASIA_V2 | 0.895 | 0.892 | 0.901 |
| COCO_Inpaint | 0.492 | 0.489 | 0.507 |
| CocoGlide | 0.834 | 0.826 | 0.831 |
| Columbia_Gray | 0.945 | 0.945 | 0.945 |
| Coverage | 0.728 | 0.727 | 0.721 |
| HiFi_IFDL | 0.255 | 0.255 | 0.224 |
| IMD2020 | 0.667 | 0.709 | 0.709 |
| IMD2020_RealLife | 0.631 | 0.642 | 0.638 |
| NIST16 | 0.644 | 0.660 | 0.674 |
| OpenSDID_Flux.1 | 0.771 | 0.794 | 0.809 |
| OpenSDID_SD1.5 | 0.721 | 0.749 | 0.759 |
| OpenSDID_SDXL | 0.694 | 0.714 | 0.712 |
| SAGI-D | 0.732 | 0.760 | 0.768 |

```bash
sid-cross-eval --cross-configs configs/cross-eval/MVSS-v1-protocol.yaml \
  --model-configs configs/experiments/routed/focal_dinov3_tta.yaml \
    configs/experiments/routed/focal_dinov3_native.yaml configs/experiments/routed/focal_dinov3_zoom.yaml \
  --samples-per-dataset 40 --override data.dataset_name=crosstest --no-detach --force
```

Reports: `evaluation/cross_eval_40/` of `KhangTruong/zoom-specialist`. The clean-image rate of D2 was not re-measured
end to end.

### AutoSplice

The zoom config on all 3,621 images of [`KhangTruong/AutoSplice`](https://huggingface.co/datasets/KhangTruong/AutoSplice)
(DALL-E 2 edits, not part of MVSS-v1), `sid-cross-eval` with `AutoSplice-MVSS-protocol.yaml`, T4, fp16. The other rows
are from [dino_hook_integration.md](dino_hook_integration.md) section 4, scored offline from cached maps.

| System | IoU | F1 | How |
|---|---|---:|---|
| specialist alone, flip TTA | 0.7577 | | offline |
| **routed + zoom x2** | 0.7360 [95 % CI 0.729-0.743] | 0.8279 | `sid-cross-eval` (AUROC 0.9440) |
| routed (current) | 0.7293 | 0.8228 | offline |

* Zoom is **+0.007** over the current routed system. The two were not scored by the same tool and no paired test was
  run, so treat it as about level.
* **Routing still hurts here:** the specialist alone is 0.022 ahead of the zoom system.
* The images are small (long side, median 384 px in a sample of 150, at most about 620), so zoom has almost no extra
  detail to read.

Reports: `evaluation/cross_eval_autosplice/` of `KhangTruong/zoom-specialist`.

```bash
sid-cross-eval --cross-configs configs/cross-eval/AutoSplice-MVSS-protocol.yaml \
  --model-configs configs/experiments/routed/focal_dinov3_zoom.yaml --no-detach   # no --samples-per-dataset
```

## What this suggests next

1. **Feed the specialist the native image.** +0.016 on eval, no training: `focal_dinov3_native.yaml`. Worth making
   the default routed config after a full 1,660-image `sid-cross-eval`.
2. **Image-level gate** trained on real images, scored with the table above.
3. Zoom only where the edit is small; the x3 no-gate form is worth a pre-registered retry.

## Reproduction

Results, crop predictions and clean-set maps: `evaluation/` of `KhangTruong/zoom-specialist` (private). The eval maps
of the specialist with TTA were not cached before; they are included.

```bash
hf download KhangTruong/dino-hook-localizer --include 'evaluation/probes/*' --local-dir hub
H=hub/evaluation/probes   # crosstest/: flat cross_test-*.parquet of the protocol dataset
python scripts/probe_cache.py --data-dir crosstest --out $H --sets eval --upsample-to 768 --tta \
  --model up768tta=hf://KhangTruong/focal-v6-specialist:vitl_lora_ft768/checkpoint_best.pt
python scripts/zoom_probe.py --probes $H --data-dir crosstest --sets dev eval --out zoom \
  --schemes full u1.5 u2 u3 c2 tiles u2low gt2
python scripts/zoom_fuse.py --probes $H --zoom zoom --set dev
python scripts/zoom_fuse.py --probes $H --zoom zoom --set eval --report post:u2:replace:conf

python scripts/build_clean_set.py --out clean
python scripts/probe_cache.py --data-dir clean --out probes_clean --sets eval --per-dataset 100000 \
  --dev-per-dataset 0 --model v5=KhangTruong/focal-v5-diverse-mix
python scripts/probe_cache.py --data-dir clean --out probes_clean --sets eval --per-dataset 100000 \
  --dev-per-dataset 0 --upsample-to 768 --tta \
  --model up768tta=hf://KhangTruong/focal-v6-specialist:vitl_lora_ft768/checkpoint_best.pt
python scripts/zoom_probe.py --probes probes_clean --data-dir clean --sets eval --out zoom_clean --schemes u2
python scripts/clean_report.py --clean probes_clean --clean-zoom zoom_clean --tampered $H --tampered-set eval \
  --tampered-zoom zoom --variant post:u2:replace:conf

# zoom fine-tune (L4, about 55 minutes), then its crops and whole-image maps
python scripts/train_specialist.py --config configs/experiments/dino_lora/dinov3l_mix_zoom.yaml \
  --init-from vitl_lora_ft768/checkpoint_best.pt --benchmark-dir crosstest --data-root train_src \
  --out outputs/zoomft --steps 3000 --eval-every 750 --hf-repo KhangTruong/zoom-specialist --hf-subdir zoomft768
python scripts/zoom_probe.py --probes $H --data-dir crosstest --sets dev eval --out zoom_ft --schemes full u2 \
  --model hf://KhangTruong/zoom-specialist:zoomft768/checkpoint_latest.pt
```

The paired differences between two variants or two crop decoders come from the `per_image_iou` lists that
`zoom_fuse.py --out` writes (tampered images only, in the order of `gt_<split>.npz`); size buckets use the mask area
from the same file:

```python
a = {r["variant"]: r for r in json.load(open("eval_results.json"))}
d = np.array(a["post:u2:replace:conf"]["per_image_iou"]) - np.array(a["routed_full768"]["per_image_iou"])
from probe_fuse import paired_ci   # scripts/; bootstrap 95 % CI
print(d.mean(), paired_ci(d))
```
