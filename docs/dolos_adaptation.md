# Dolos cross-generator: can LoRA with attachments beat plain `dino_lora`?

Follow-up to [the face-protocol report](face_protocol_headroom.md). Target: the Dolos metrics where the plain
`dino_lora` probe already leads the published methods, above all the **mean IoU over the 12 unseen-generator cells**
(42.6 against DeCLIP's 34.7). The bar to beat is now that probe itself.

> **Correction (2026-12-30, [dolos_novelty.md](dolos_novelty.md)):** about two thirds of the gain below is threshold
> placement. Under a label-free cut applied to both models, unseen IoU goes 46.8 → 48.1 (three seeds), and pixel AUROC
> does not change.

## Result

**Yes, on unseen generators: mean IoU 43.2 → 47.3 (+4.1, 95 % over test images [+3.8, +4.5]), three seeds
(+4.4, +4.3, +3.8). It costs 4.7 IoU when the test generator is the training generator.**

The method is `dino_lora` plus two attachments, both in [`scripts/face/adapt.py`](../scripts/face/adapt.py):

1. **Pseudo-fakes** (`--selfblend 0.25`): a quarter of the training items are authentic faces in which one or a few
   random regions are locally degraded (resampling, blur, sharpening, noise, JPEG, colour) and feather-blended back.
   The region is the target. No generator is involved.
2. **Anchor blend** (`--alphas 0.75`): after training, weights = specialist + 0.75 × (trained − specialist). Free.

| Mean IoU, % (3 seeds) | plain `dino_lora` | + blend only | + pseudo-fakes only | **both** | best published |
|---|---:|---:|---:|---:|---:|
| unseen generator (12 cells) | 43.2 | 44.3 | 45.5 | **47.3** | 34.7 (DeCLIP) |
| 9 cells the probe led | 54.6 | 56.0 | 53.9 | **56.6** | |
| same generator (4 cells) | **75.5** | 72.5 | 73.8 | 70.8 | 81.0 (PSCC-Net) |

The two attachments roughly add up: +1.1 and +2.3 alone, +4.1 together.

### What it costs

* **Same-generator IoU drops** from 75.5 to 70.8. The probe was above DeCLIP's 73.8 there; the method is below it.
  Without the blend the drop is 1.7 (73.8) and the unseen gain 2.3.
* **Two of the 9 leads are lost**, both same-generator: LDM → LDM 51.3 → 47.3 (DeCLIP 49.1) and
  Pluralistic → Pluralistic 87.2 → 85.2 (Patch Forensics 86.4). LDM → LaMa (−2.3) and P2 → LDM (−1.1) also fall but
  stay ahead.
* Unseen cells where we are above every published number go from 8 of 12 (three-seed plain model) to 10 of 12.

### Selection check

The variant and blend were chosen on the LDM- and LaMa-trained rows. The rows that played no part gain more:

| Trained on | used to select | plain, unseen mean | method | gain |
|---|---|---:|---:|---:|
| LDM | yes | 58.9 | 60.6 | +1.7 |
| LaMa | yes | 45.9 | 49.5 | +3.6 |
| Pluralistic | no | 27.4 | 32.4 | +5.0 |
| Repaint-P2 (9k) | no | 40.5 | 46.7 | +6.2 |

### Cell by cell (test, IoU %, mean of 3 seeds)

`*` marks the 9 cells where the PR 54 probe was above every published number. The interval is the gain over test
images (paired bootstrap), not over seeds.

| train → test | plain | + blend | + pseudo-fakes | both | gain of both [95 %] |
|---|---:|---:|---:|---:|---:|
| LDM → LDM* | 51.3 | 49.1 | 49.6 | 47.3 | −4.1 [−4.7, −3.5] |
| LDM → LaMa* | 53.6 | 50.0 | 50.0 | 51.4 | −2.3 [−3.1, −1.5] |
| LDM → Pluralistic* | 64.0 | 67.4 | 68.1 | 70.6 | +6.6 [+5.9, +7.3] |
| LDM → P2* | 59.0 | 59.8 | 58.0 | 59.8 | +0.8 [+0.1, +1.5] |
| LaMa → LDM | 22.2 | 21.8 | 21.0 | 24.2 | +2.0 [+0.7, +3.4] |
| LaMa → LaMa | 86.2 | 80.2 | 84.2 | 77.8 | −8.4 [−9.1, −7.7] |
| LaMa → Pluralistic* | 68.7 | 74.3 | 70.2 | 74.6 | +5.9 [+5.0, +6.8] |
| LaMa → P2* | 46.9 | 51.6 | 38.9 | 49.8 | +2.9 [+1.4, +4.4] |
| Pluralistic → LDM | 9.5 | 12.9 | 15.4 | 17.2 | +7.8 [+6.7, +8.8] |
| Pluralistic → LaMa | 48.2 | 37.8 | 53.4 | 44.1 | −4.1 [−5.3, −2.9] |
| Pluralistic → Pluralistic* | 87.2 | 86.0 | 86.5 | 85.2 | −2.0 [−2.3, −1.8] |
| Pluralistic → P2* | 24.6 | 30.2 | 29.6 | 36.0 | +11.4 [+10.1, +12.7] |
| P2 → LDM* | 35.8 | 35.5 | 34.6 | 34.6 | −1.1 [−1.8, −0.4] |
| P2 → LaMa | 29.0 | 28.9 | 35.9 | 34.2 | +5.1 [+3.9, +6.3] |
| P2 → Pluralistic | 56.6 | 61.4 | 70.9 | 71.3 | +14.7 [+13.2, +16.2] |
| P2 → P2 | 77.1 | 74.6 | 74.9 | 72.9 | −4.2 [−4.8, −3.6] |

### Caveats

* **The method sees data the plain model does not:** 9,000 authentic CelebA-HQ faces from the Dolos train split. No
  generator or unseen-generator output is used. Adding those faces *without* degradation is harmful (see screening), so
  the gain is not from the extra pictures as such.
* The blend factor was picked using **unseen-generator valid images**, so it is tuned for that metric.
* 900 test images per generator; one model family; CelebA-HQ faces only.

## Reproduce

On a GPU runtime with the repository installed:

```bash
python scripts/face/prep_data.py dolos --root /content/face
for seed in 42 43 44; do for src in ldm lama pluralistic repaint-p2-9k; do
  python scripts/face/adapt.py --run c_${src}_base_s$seed --source $src --seed $seed --splits test --alphas 1 0.75 --checkpoints
  python scripts/face/adapt.py --run c_${src}_sbi_s$seed  --source $src --seed $seed --splits test --alphas 1 0.75 --checkpoints --selfblend 0.25
done; done
python scripts/face/adapt_report.py --seeds 42 43 44
```

One training run takes about 25 minutes on a T4. Weights: `KhangTruong/dolos-adapter` on Hugging Face (private).
`ckpt_<source>_sbi_s42/checkpoint.pt` is the full blended model for each training generator;
`<run>/trainable.pt` holds only what training changes (score it with `adapt.py --load`).

## Protocol (fixed before any result)

* Same data, warm start, schedule and budget as the baseline: train on one generator (900 steps, batch 16, 384 px),
  score all four (masks at 256 px, threshold 0.5). Baseline and candidates run on the same GPU type.
* **Candidates** (`scripts/face/adapt.py`), each alone first: relative-context side path, DSU feature-statistics
  perturbation, self-inconsistency pseudo-fakes, and a blend of the trained weights back toward the warm start
  (`alpha` in 0.5, 0.75, 1).
* **Selection** uses the **valid** splits only (300 images per generator), seed 42: highest unseen-generator mean IoU
  over (candidate, alpha). To fit one T4, screening trains on **LDM and LaMa** only (6 of the 9 cells we lead), so the
  Pluralistic- and Repaint-P2-trained rows are untouched by selection. The valid splits of unseen generators are a mild form of target information; it is the
  same for every candidate.
* **Confirmation** uses the **test** splits with seeds 42, 43 and 44 for the baseline and the selected method.
* Early-stopped models (300, 600 steps) are scored as a control: a method that only wins by adapting less should be
  matched by just training less.

## Screening result (valid splits, seed 42, LDM- and LaMa-trained rows)

Unseen-generator mean IoU, percent. `alpha` is the blend (1 = the trained model).

| Candidate | alpha 0.5 | 0.75 | 1 |
|---|---:|---:|---:|
| plain `dino_lora` | 53.1 | 53.9 | 51.6 (baseline) |
| + relative-context side path | 51.6 | 51.0 | 49.6 |
| + DSU (LDM row only, then dropped) | 51.2 | 50.1 | 47.3 |
| + pseudo-fakes, share 0.25 | 54.0 | **55.2** | 50.6 |
| + pseudo-fakes, share 0.5 | 53.2 | 54.2 | 48.7 |
| control: plain real faces, empty mask | 45.4 | 39.2 | 31.0 |

The DSU row is the LDM row alone, so compare it with the plain LDM-row values (56.5 / 58.4 / 57.6). The combination of
pseudo-fakes and the side path was not run once the side path lost on the LaMa row. **Selected: pseudo-fakes at share
0.25, alpha 0.75.** Plain LoRA stopped at 300 or 600 steps scored 51.0 and 51.4, so training less does not explain it.
