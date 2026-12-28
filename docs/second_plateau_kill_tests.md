# Kill tests for the second-plateau directions

Run on 28 December 2026 on one Colab T4 (high-RAM, fp16; about 3.3 compute units) and a short CPU runtime. Proposals:
[brainstorm/2026-12-27-second-plateau.md](brainstorm/2026-12-27-second-plateau.md). Order and drop rules were posted on
PR 52 before any run.

## Verdict

* **No direction passed; no default changes.** D9 and D8 failed their rules, D3 is at chance, D7 was stopped by its
  step 0, and a gate added after D6 missed its bar on dev.
* **Routing does help outside MVSS-v1** (+0.051 IoU on 971 unseen tampered pictures), **but it marks authentic pictures
  much more often**: over 1 % of the picture on 75 % of them, against 43 % for the specialist alone.
* **Two checks were weaker than planned** and are the owner's call: D7's step 0 measured a different loss from the one
  D7 targets (section 3), and the D6 rule's definition of "marks" could not fire (section 4).

| Run | Result | Rule | Outcome |
|---|---|---|---|
| D9, predicted per-image cut | -0.0011 [-0.0057, +0.0036] | gain >= 0.01 | **dropped** |
| D8, SAM 2.1 mask snapping | -0.0311 [-0.0394, -0.0230] | gain >= 0.01 | **dropped** |
| D7 step 0 | edits >= 5 % reach 0.78 on held-out data | stop at >= 0.75 | **D7 not run** |
| D6, unused sets | routed +0.051; authentic +32 points (over 1 %) | see section 4 | measurement |
| D3, VAE residual | median pixel AUROC 0.539 | drop under 0.65 | **dropped** |
| Gate on the specialist's mask (added) | dev -0.015; authentic 75 % to 42 % | lose <= 0.01 | **failed**, section 5 |

## 1. D9: predicted per-image cut

Boosted trees predict each threshold's IoU change from label-free statistics of the two maps, 5-fold on the 520 dev
images. 0.7119 at 0.5, 0.7107 with the predicted cut; an oracle cut would give 0.7489. The statistics moved 475 images
off 0.5 and gained nothing.

## 2. D8: snap the routed mask with SAM 2.1 large

Box of the routed mask plus its probability map as mask prompt, on the 1,024 px picture. Fixed rule: take SAM's mask
when its IoU with the routed one is at least 0.5.

| Variant (dev, routed 0.7119) | Rule | SAM always | Oracle choice |
|---|---:|---:|---:|
| one box (primary) | -0.031 | -0.047 | +0.022 |
| one box per region (exploratory) | -0.030 | -0.034 | +0.012 |

The rule helps `HiFi_IFDL` (+0.043), `IMD2020_RealLife` (+0.040) and `CASIA_V2` (+0.027) and hurts the generative sets
(`OpenSDID_Flux.1` -0.102, `OpenSDID_SD1.5` -0.095, `IMD2020` -0.086). The idea that edits are whole objects does not
hold on average. The oracle's +0.022 is a per-image best of two, which any second mask inflates; no selector was tried.

## 3. D7 step 0: is the held-out loss a matter of edit size?

`vitl_lora_ft768` at 768 px on one held-out shard per source.

| Source | Images | IoU, edits under 5 % | IoU, 5 % or more | Share of lost IoU under 5 % |
|---|---:|---:|---:|---:|
| CASIA-v2.0 | 185 | 0.53 | 0.76 | 70 % |
| DEFACTO-84k | 251 | 0.42 | 0.84 | 97 % |
| both | 436 | 0.45 | 0.78 | 88 % |
| OpenSDI SD1.5 (control) | 400 | 0.61 | 0.83 | 48 % |

The rule fired, so no synthesis code was written and no fine-tune run. **What it does not cover:** on the benchmark, the
gap to FOCAL is not in small edits. Over the six sets where FOCAL wins (dev, 240 images):

| Edited area | Images | FOCAL v5 | Specialist | Share of the gap |
|---|---:|---:|---:|---:|
| under 5 % | 52 | 0.606 | 0.559 | 7 % |
| 5 to 15 % | 77 | 0.737 | 0.639 | 21 % |
| 15 to 40 % | 82 | 0.838 | 0.615 | 52 % |
| 40 % or more | 29 | 0.572 | 0.325 | 20 % |

`HiFi_IFDL` (median edit 39 % of the picture) and `Columbia_Gray` (28 %) are mostly large edits. The training mix has no
dedicated face source and nothing like Columbia's uncompressed splices. So step 0 says that **more CASIA- or DEFACTO-like data** is unlikely to help. It says nothing about
face-swap or uncompressed-splice data.

## 4. D6: sets nothing here had scored

2,102 pictures sampled with seed 42 from `KhangTruong/TICDF` (CIMD, DIS25k, Diffseg30k, DiverseInp, TAMPCOCO, TGIF),
`TFIF` (faces), `Tampered-Images-Combined-Dataset-Real` (54 per benchmark sub-dataset) and `TFIR` (faces). 145 were
dropped as near-duplicates (64-bit dHash distance <= 2) of 196,997 training images: 971 tampered and 986 authentic
remain. Specialist at 768 px with flip TTA unless stated.

### Tampered (mean IoU)

| Set | n | FOCAL v5 | Specialist | Routed | Specialist - routed [95 % CI] |
|---|---:|---:|---:|---:|---|
| **all** | 971 | 0.445 | 0.594 | **0.645** | **-0.051 [-0.065, -0.037]** |
| TICDF | 572 | 0.464 | 0.694 | 0.727 | -0.033 [-0.049, -0.018] |
| faces (TFIF) | 399 | 0.419 | 0.451 | 0.528 | -0.078 [-0.103, -0.053] |
| TAMPCOCO | 92 | 0.852 | 0.710 | 0.878 | -0.168 |
| DIS25k | 93 | 0.743 | 0.757 | 0.817 | -0.060 |
| FaceForensics++ | 100 | 0.678 | 0.390 | 0.633 | -0.243 |
| DeepFakeDetection | 100 | 0.527 | 0.587 | 0.597 | -0.010 |
| CIMD | 99 | 0.294 | 0.570 | 0.587 | -0.017 |
| OpenForensics | 99 | 0.375 | 0.441 | 0.514 | -0.073 |
| DiverseInp | 100 | 0.338 | 0.614 | 0.621 | -0.007 |
| TGIF | 99 | 0.237 | 0.655 | 0.626 | +0.029 |
| Diffseg30k | 89 | 0.351 | 0.881 | 0.863 | +0.018 |
| SEED | 100 | 0.097 | 0.385 | 0.370 | +0.016 |

### Authentic (share of pictures marked)

| | n | FOCAL v5 | Specialist | Routed |
|---|---:|---:|---:|---:|
| any region | 986 | 100 % | 91 % | 100 % |
| **over 1 % of the picture** | 986 | 100 % | **43 %** | **75 %** |
| over 1 %, benchmark sources | 588 | 99 % | 39 % | 69 % |
| over 1 %, faces | 398 | 100 % | 49 % | 83 % |

FOCAL marks something on every authentic picture. FOCAL is built on two-way clustering of pixel features, which is the
likely reason; this was not checked.

### The decision rule

"Reconsider routing if the specialist alone beats routed on tampered pictures, or routed marks at least 20 points more
authentic ones."

* First half: **no**. Routed is better.
* Second half: **it depends on a definition, and the one fixed before the run was a mistake.** "Marks" was fixed as "any
  region". The specialist already marks 91 %, so the gap could be at most 9 points (measured 8). At "over 1 % of the
  picture", the measure the note's own motivating numbers used, the gap is **32 points** and the rule fires.

**Flip TTA off** (PR 53's open check): IoU on tampered pictures 0.587 against 0.594, authentic pictures over 1 % 46 %
against 43 %. Slightly more false alarms.

**CASIA authentic pictures overlap training:** 39 of 54 `CASIA_V1` and 15 of 54 `CASIA_V2` authentic pictures are
near-duplicates of training images. Audit before using them as clean negatives.

## 5. Gate: consult FOCAL only when the specialist marks something

Added after D6, with its rule posted before the run; CPU only on cached maps. Consult FOCAL only when the
specialist's post-processed mask covers more than 1 % of the picture, else keep the specialist's mask. Pass: at most
0.01 IoU lost against routed on MVSS-v1 dev.

| | Specialist | Routed | Gated | Gated - routed [95 % CI] |
|---|---:|---:|---:|---|
| MVSS-v1 dev IoU (520) | 0.648 | 0.712 | 0.697 | **-0.015 [-0.025, -0.006]** |
| MVSS-v1 eval IoU (1,660) | 0.658 | 0.708 | 0.700 | -0.009 [-0.014, -0.004] |
| D6 tampered IoU (971) | 0.594 | 0.645 | 0.633 | -0.012 [-0.018, -0.006] |
| D6 authentic, over 1 % marked (986) | 43 % | 75 % | 42 % | |

**Fails the rule** (dev -0.015). Eval would have been inside the bar, but it does not overturn a rule set on dev. The
trade, for the owner: the specialist's false-alarm rate, for about 0.01 IoU of the 0.05 that routing adds. The one
threshold was not tuned.

## 6. D3: VAE reconstruction residual

SD 1.5 VAE (`sd-vae-ft-mse`) round trip at the native size (capped at 1,536 px). "No evidence" images: routed IoU < 0.5
and pixel AUROC < 0.7 (42). Sign and smoothing were chosen on 42 ordinary images, where the residual is already near
chance (0.530). On the no-evidence images the median pixel AUROC is **0.539**, with 19 % of them above 0.65. Dropped.
This is one VAE and a plain absolute residual.

## Reproduce

```bash
pip install -e ".[all]"
# benchmark parquet files in crosstest/ (flat); maps/ holds gt_dev, prob_v5_dev, prob_base_dev
export PYTHONPATH=$PWD
python scripts/cut_predict.py --probes maps --out d9.json
python scripts/sam_snap.py --probes maps --data-dir crosstest --split dev --out d8.json
python scripts/vae_residual.py --probes maps --data-dir crosstest --out d3.json

# training sources (also used by the D6 audit), then step 0
python scripts/train_specialist.py --config configs/experiments/dino_lora/dinov3l_mix.yaml \
  --benchmark-dir crosstest --data-root train_src --out outputs/fetch --steps 1 --fetch-only
T=hf://KhangTruong/focal-v6-specialist:vitl_lora_ft768/checkpoint_best.pt
python scripts/heldout_area.py --data-root train_src --model $T --out step0.json

# D6
python scripts/unused_sets.py build --out d6
C="--data-dir d6 --out d6_probes --sets eval --per-dataset 100000 --dev-per-dataset 0"
python scripts/probe_cache.py $C --model v5=KhangTruong/focal-v5-diverse-mix
python scripts/probe_cache.py $C --image-size 768 --tta --model base=$T
python scripts/probe_cache.py $C --image-size 768 --model nott=$T
python scripts/unused_sets.py audit --data d6 --train-dirs train_src --out d6_audit.json
python scripts/unused_sets.py score --probes d6_probes --audit d6_audit.json --out d6.json

# section 5: maps/ also needs the eval maps and the D6 maps renamed to gt_d6, prob_v5_d6, prob_base_d6
python scripts/gate_route.py --probes maps --splits dev eval --out gate.json
python scripts/gate_route.py --probes maps --splits d6 --audit d6_audit.json --out gate_d6.json
```

The D6 audit also covered `KhangTruong/DEAL300K-30K` (FOCAL v5's mix), downloaded into `train_src/`. Probability maps,
result JSONs and logs: `KhangTruong/second-plateau-killtests` (private).

## Limits

* Kill tests ran on the 520 dev images; nothing passed, so nothing was confirmed on eval.
* D6 sets have about 100 images each; per-set intervals are wide. Licences were not audited.
* The duplicate audit is a perceptual hash. It misses crops and heavy edits of the same picture.
* One seed everywhere; paired intervals cover image sampling only.
