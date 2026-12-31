# Dolos cross-generator: setting the decision cut (2026-12-31)

Follow-up to [the novelty study](dolos_novelty.md) (PR 56), which found that much of the cross-generator gap is the
cut, and measured one label-free cut that needs the whole test set. Question here: **how much target data does the cut
need?**

**One seed (42).** Seeds 43/44 were lost with a Colab runtime (see the end). Inference only, no training.

## Result

* **No target data is needed to match the whole-test-set cut.** A cut chosen per picture reaches 46.2 unseen IoU on the
  plain model, against 42.6 at 0.5 and 46.4 for the cut computed from all 900 target pictures.
* **On the PR 55 model calibration adds little:** 47.0 at 0.5, 48.3 with the best per-picture rule, 48.0 with the
  whole set.
* **The cuts that gain flag most authentic faces** (the per-picture ones up to 100 %). 0.5 already flags 75 % (plain)
  and 93 % (PR 55). Holding that to 5 % costs much of the localization: 28.3 on the plain model at best.
* **The room left is per picture:** 58.3 with the best cut for each picture, 47.8 with the best single cut per test
  set. No rule tried gets near the former.
* **Nothing here is a new method.** The rules are known or small variants of known ones.

## Setup

Models: the specialist fine-tuned on one Dolos CelebA-HQ generator (plain `dino_lora`, or PR 55's pseudo-fakes and
0.75 blend). Scores are means over the 12 unseen-generator cells and the 4 same-generator cells, test split, 900
pictures each, percent. **flagged** = authentic test faces with more than 1 % of their area marked.

Each rule that has a parameter takes the value that scores best on pictures available without the target generator:
300 source-generator valid pictures and 300 pseudo-fakes (authentic faces with a locally degraded region).

Check against PR 56, seed 42: whole-set cut 46.4 (plain) and 48.0 (PR 55), there 46.4 and 48.1.

## No target data

| Rule | plain: unseen | same | flagged | #55: unseen | same | flagged |
|---|---:|---:|---:|---:|---:|---:|
| fixed 0.5 | 42.6 | 75.4 | 75 | 47.0 | 70.9 | 93 |
| fixed 0.2 | 43.4 | 73.9 | 80 | 47.1 | 69.7 | 99 |
| fixed 0.1 | 43.2 | 72.1 | 82 | 45.1 | 68.0 | 99 |
| constant tuned on source valid | 42.1 | 75.4 | 73 | 46.2 | 71.1 | 88 |
| constant tuned on pseudo-fakes | 34.7 | 50.3 | 99 | 47.1 | 70.7 | 94 |
| constant tuned on both | 44.4 | 73.4 | 84 | 47.0 | 71.0 | 93 |
| per picture: a set distance below the peak | 46.2 | 74.0 | 100 | 47.6 | 70.9 | 99 |
| per picture: best expected IoU (RankSEG-like) | 46.2 | 72.1 | 100 | 47.3 | 71.0 | 98 |
| per picture: share of peak probability | 44.9 | 73.4 | 96 | 47.6 | 71.0 | 98 |
| per picture: agrees with untrained specialist | 45.9 | 71.4 | 96 | 47.3 | 69.4 | 98 |
| per picture: learned mask-quality predictor | 44.9 | 73.0 | 97 | 47.4 | 71.1 | 99 |
| per picture: most stable mask | 45.1 | 74.2 | 87 | 48.3 | 70.5 | 97 |
| per picture: Otsu | 44.4 | 71.3 | 98 | 46.0 | 68.7 | 100 |
| per picture: agrees with mirrored picture | 44.7 | 71.4 | 91 | – | – | – |
| per picture: halfway median to 99th percentile | 42.6 | 72.0 | 100 | 44.6 | 68.6 | 100 |
| per picture: mask edges on image edges | 43.2 | 74.2 | 78 | – | – | – |
| per picture: above the noise floor | 40.9 | 74.6 | 75 | 47.0 | 71.1 | 93 |

Paired bootstrap over test pictures, unseen IoU, points [95 %]:

| Rule | model | minus fixed 0.5 | minus whole-set cut (k = 900) |
|---|---|---|---|
| below the peak | plain | +3.6 [+3.3, +4.0] | -0.2 [-0.5, +0.1] |
| expected IoU | plain | +3.6 [+3.3, +3.9] | -0.3 [-0.5, +0.0] |
| most stable mask | PR 55 | +1.3 [+1.1, +1.6] | +0.3 [+0.0, +0.6] |

These intervals cover picture sampling only, not training seeds, and the rules shown are the best of the list above
(the valid split ranks them the same way at the top: 46.2 and 46.0 on the plain model).

## k unlabeled target pictures

The cut at which the marked share of the k pictures equals the training generator's forged share (0.183). 100 random
draws per k. Shrunk: `(k · cut_k + 8 · source cut) / (k + 8)`.

| Rule | plain: unseen | same | flagged | #55: unseen | same | flagged |
|---|---:|---:|---:|---:|---:|---:|
| k = 1 | 33.7 | 37.0 | 71 | 34.0 | 36.3 | 68 |
| k = 4 | 41.3 | 56.9 | 75 | 41.7 | 54.3 | 69 |
| k = 8 | 43.5 | 63.3 | 75 | 44.3 | 59.6 | 69 |
| k = 16 | 45.0 | 67.2 | 80 | 45.9 | 63.3 | 73 |
| k = 64 | 46.0 | 72.0 | 81 | 47.3 | 67.6 | 75 |
| k = 900 | 46.4 | 74.8 | 82 | 48.0 | 69.9 | 76 |
| k = 1, shrunk to source cut | 44.7 | 73.2 | 85 | 47.1 | 70.7 | 93 |
| k = 8, shrunk to source cut | 45.7 | 72.8 | 86 | 47.2 | 68.7 | 84 |
| k = 64, shrunk to source cut | 46.3 | 73.2 | 82 | 47.7 | 68.4 | 77 |
| k = 900, half of them authentic | 44.0 | 61.8 | 99 | 46.6 | 67.5 | 98 |
| k = 900 from all four generators mixed | 45.3 | 72.1 | 95 | 46.8 | 69.9 | 91 |
| k = 900, assumed forged area ×0.5 | 30.7 | 37.0 | 29 | 29.8 | 33.5 | 23 |
| k = 900, assumed forged area ×0.75 | 41.7 | 57.3 | 58 | 41.0 | 52.5 | 42 |
| k = 900, assumed forged area ×1.5 | 43.8 | 58.9 | 97 | 45.7 | 59.2 | 97 |
| k = 900, assumed forged area ×2 | 37.5 | 46.0 | 100 | 40.5 | 46.9 | 99 |
| k = 900, pooled Otsu (no area assumed) | 44.7 | 72.5 | 90 | 46.8 | 68.9 | 99 |

* About 8 pictures beat 0.5 on the plain model, about 64 come within 0.4 of the whole set. The PR 55 model needs about
  64 just to match 0.5. Shrinking to the source cut avoids the loss at small k, but that cut alone already gives most of
  the small-k score (44.4 plain).
* The gain depends on the pictures being forged and on the assumed area: half authentic leaves +1.4 of +3.8, and an
  area wrong by 2x is worse than 0.5. The per-picture rules use neither.

## Authentic pictures

| Rule | plain: unseen | same | flagged | #55: unseen | same | flagged |
|---|---:|---:|---:|---:|---:|---:|
| fixed 0.5 | 42.6 | 75.4 | 75 | 47.0 | 70.9 | 93 |
| cut set for 20 % of authentic pictures flagged | 31.5 | 65.7 | 19 | 36.9 | 63.7 | 20 |
| cut set for 5 % flagged | 22.3 | 58.0 | 4 | 30.2 | 58.1 | 4 |
| mark nothing below a peak gate (20 %), then expected IoU | 33.9 | 70.0 | 16 | 39.4 | 66.8 | 20 |
| same, 5 % | 28.3 | 67.0 | 4 | 34.0 | 63.3 | 5 |

The picture's peak separates fakes from authentic faces with AUROC 0.89 for the training generator
and only 0.75 for unseen ones (PR 55: 0.92 and 0.78). These models were trained on
forged pictures only. A cut, per picture or global, cannot supply the missing image-level decision.

## Ceilings

| Rule | plain: unseen | same | flagged | #55: unseen | same | flagged |
|---|---:|---:|---:|---:|---:|---:|
| ceiling: one cut per test set (uses labels) | 47.8 | 75.5 | 90 | 49.8 | 71.1 | 91 |
| ceiling: one cut per picture (uses labels) | 58.3 | 79.7 | – | 59.0 | 77.1 | – |

## Prior art

Checked by a few web searches by mechanism; "none found" is not proof of novelty.

| Rule here | Prior work | Level |
|---|---|---|
| Scalar cut from a few unlabeled target pictures | [calibration of AI-image detectors](https://arxiv.org/html/2602.01973v1) (image-level, about 100 pictures) | N1 |
| Per-picture cut maximising expected IoU | [RankSEG](https://arxiv.org/abs/2206.13086) | N0/N1 |
| Learned per-picture cut from score statistics | [AutoThreshold](https://arxiv.org/abs/2611.14279) | N1 |
| Cut from authentic pictures at a set false-alarm rate | CFAR, conformal and healthy-image thresholding ([segmentation example](https://arxiv.org/pdf/2511.15406)) | N0 |
| Stability, agreement with a second view or model, cut relative to the peak | SAM's stability score, test-time augmentation agreement | N1 |

## Caveats

* One seed. PR 56 measured ±0.4 between seeds for the plain model; the +3.6 is well above that, the +1.3 on PR 55
  is not far above it.
* For the plain model the source-side choice often lands on the edge of the parameter grid (distance 8 below the
  peak, temperature 3), so a wider grid might change those rows.
* The per-picture rules that match the whole-set cut also flag 100 % of authentic faces: use them only where the
  picture is already known to be forged.
* One model family, CelebA-HQ faces.

## Reproduce

```bash
python scripts/face/prep_data.py dolos --root /tmp/face
python scripts/face/calib_dump.py --root /tmp/face --runs RUNS --seed 42 --out dump_s42.npz   # GPU, about 1 h on a T4
python scripts/face/calib_analyze.py dump_s42.npz --out calib.json                             # CPU, needs scikit-learn
```

`RUNS` holds `<source>_{base,sbi}_s42/trainable.pt` (PR 55 / 56 runs). The histograms and `calib.json` of this report
are in the private model repository `KhangTruong/dolos-adapter`, folder `calibration_2026-12-31/`.

**Lost run:** seeds 43/44 were about 40 % scored on a Colab T4 when the runtime was released, roughly 25 minutes after
the local client had timed out on a silent cell. Results were only written at the end of each seed, and the watcher
waited for a finish or an error, so a vanished runtime looked like a job still running.
