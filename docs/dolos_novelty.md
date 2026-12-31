# Dolos cross-generator: novelty hunting (2026-12-30)

Follow-up to [the adaptation study](dolos_adaptation.md) (PR 55), which combined two known techniques. Goal: a
method that is new and beats it. Procedure: [`novelty-hunting`](../.agents/skills/novelty-hunting/SKILL.md).

## Result

**No new method beat the baselines once the decision threshold was controlled for.** The work instead found that a
large part of the cross-generator gap at the fixed cut of 0.5, and about two thirds of PR 55's gain, is threshold
placement.

Mean IoU on the 12 unseen-generator cells, %, test, mean ± sd over seeds 42/43/44:

| Model | cut 0.5 | label-free cut | best cut per picture (ceiling) | pixel AUROC |
|---|---:|---:|---:|---:|
| plain `dino_lora` | 43.2 ± 0.5 | 46.8 ± 0.4 | 56.3 | 91.8 |
| PR 55 (pseudo-fakes + 0.75 blend) | 47.3 ± 0.3 | 48.1 ± 0.2 | 58.2 | 91.8 |
| dominant-cue erasure (new here) | 44.9 ± 0.2 | 46.7 ± 0.2 | 56.9 | 91.7 |
| plain + PR 55, probabilities averaged | 46.0 ± 0.4 | 48.7 ± 0.2 | 59.7 | 92.3 |

Same-generator IoU:

| Model | cut 0.5 | label-free cut |
|---|---:|---:|
| plain | 75.5 | 74.7 |
| PR 55 | 70.8 | 69.8 |
| erasure | 74.5 | 73.7 |
| plain + PR 55 | 74.3 | 72.4 |

* **Label-free cut** (`area_set`): one threshold per unlabeled test set, chosen so that the mean marked area equals the
  mean forged area of the *training* generator. It needs the whole target set at once, so it is **transductive** and
  not comparable with published fixed-cut numbers.
* It is not uniformly better: trained on Repaint-P2 and tested on LDM it lowers IoU from 35.4 to 27.0 (seed 42).
* The averaged-probability ensemble is a known technique (two forward passes), listed because it is the best model
  under the label-free cut and in AUROC, not as a contribution.

**What this says about PR 55:** its gain per seed is +4.4 / +4.3 / +3.8 at cut 0.5 and +1.6 / +1.3 / +0.9 under the
label-free cut, and pixel AUROC does not move (+0.1 / +0.1 / -0.1). Its same-generator cost stays under both cuts.
The gain that remains is real but small.

## Why the cross-generator cells fail

Trained on one generator, scored on the others (plain model, valid split):

* **The pictures are often ranked right.** Pixel AUROC is 0.79 to 0.99 on unseen generators.
* **Confidence is low, background is clean.** Trained on Pluralistic, the mean probability inside an LDM edit is 0.10
  and outside 0.01, so the 0.5 cut marks almost nothing.
* **The features hold more than the head reads.** A linear probe on the source model's own backbone tokens, fitted
  with true target labels on half the images and scored on the other half, is far above the model in the worst cells
  (Pluralistic → Repaint-P2: 61 IoU against 25 at cut 0.5, and 37 at the model's best single cut). So the threshold
  is not the whole gap.
* **The untrained specialist looks better than the trained model only because of the cut.** The generic specialist,
  never trained on Dolos, beats the Pluralistic-trained model on LDM and Repaint-P2 at 0.5 (test: 22.6 vs 8.0, 38.9
  vs 23.3), but loses under the label-free cut (13.4 vs 23.8, 36.9 vs 39.7) and in AUROC.

## Ideas, prior art and outcome

"Not found" means a few web searches by mechanism found no match, not that none exists. Level: N0 known, N1 known
technique in a new setting, N2 new mechanism.

| Idea | Closest prior work | Level | Outcome |
|---|---|---|---|
| Paste test cells into authentic faces, subtract a placebo paste | not found | N2 | **dead**: unseen AUROC falls to 0.45-0.65 |
| Choose each picture's cut on regions degraded in that picture | not found; [APSC-Net](https://arxiv.org/html/2603.01433) adapts a cut from an image score | N2 | **dead**: mostly worse than 0.5 |
| How predictable a region is from its surroundings | [IFA-Net](https://arxiv.org/pdf/2602.18842), [AEROBLADE](https://arxiv.org/pdf/2401.17879) | N1 | **too weak**: AUROC 0.54-0.66 after inverting |
| Per-position normality of aligned authentic faces | PaDiM-style anomaly detection | N1 | **dead** |
| Linear probe self-trained on the unlabeled target set | [prototype refinement (GIFTBench)](https://arxiv.org/pdf/2610.01778), [ForgeryTTT](https://arxiv.org/abs/2410.04032) | N1 | **no better** than per-picture prototypes |
| Sequential linear directions, weighted by how well they separate pseudo-fakes | [S³](https://arxiv.org/html/2606.01843v1), [Forensic Reserve](https://arxiv.org/abs/2610.08639) | N2 | **dead**: far below one direction |
| **Dominant-cue erasure** | [concept ablation fine-tuning](https://www.lesswrong.com/posts/BxeZNpiTvoEqTXndJ/steering-out-of-distribution-generalization-with-concept) (language models), adversarial erasing | N1 | **gain at cut 0.5 only** |
| Mix forged tokens with authentic ones, keep the label | [relative patch response](https://arxiv.org/html/2610.11876v1) | N1 | **dead** |

Related work also seen: [INP-X](https://arxiv.org/html/2602.00192v1) (VAE background artifacts),
[TRAIL](https://arxiv.org/pdf/2608.18968) (training-free perturbation drift).

### Dominant-cue erasure

In training, for half the pictures, remove from each tapped token map its component along the running
forged-minus-authentic mean direction, so the decoder and LoRA must also carry other evidence
(`adapt.py --erase 0.5`). Nothing changes at test time.

Screening on the two sources where it helped most (trained on Pluralistic and on LaMa, cut 0.5, test, seed 42):

| | unseen | same |
|---|---:|---:|
| plain | 35.9 | 86.7 |
| control: erase a random direction | 35.9 | 86.6 |
| control: channel dropout 0.1 | 37.5 | 86.6 |
| control: positive-class weight 4 (Pluralistic only) | no change | |
| **erasure** | **40.9** | 86.0 |
| erasure on every picture | 39.9 | 76.2 |
| erasure of four directions | 38.7 | 85.8 |
| erasure + pseudo-fakes | 41.9 | 84.5 |
| PR 55 | 40.5 | 81.6 |

The random-direction control shows the effect belongs to the direction. Over all four sources it shrinks to +1.7
(three seeds; it helps from Pluralistic and LaMa, not from Repaint-P2 or LDM), and under the label-free cut to -0.1.
On the two screening sources its AUROC gain (89.3 → 90.0) is the same as channel dropout's (90.0). **Not adopted.**

One lead, not pursued: erasing on every picture and training on Pluralistic raises unseen AUROC (LDM 0.78 → 0.82,
Repaint-P2 0.88 → 0.92), but the same setting wrecks LaMa-trained transfer to Pluralistic (0.98 → 0.91).

## Caveats

* The headline tables are three seeds; the screening table, per-idea outcomes and diagnostics are one seed (42).
* One model family, CelebA-HQ faces, 900 test images per generator.
* The label-free cut uses the unlabeled target set and the training generator's mean forged area.
* Kill tests and screening used the valid or test split as stated; erasure's variant was chosen after seeing test
  numbers of one seed, so its screening row is optimistic.

## Reproduce

GPU runtime with the repository installed (Kaggle T4 x2 and Colab T4 were used; plain runs agree with PR 55's
within 0.001 IoU):

```bash
python scripts/face/prep_data.py dolos --root /tmp/face
python scripts/face/adapt.py --run lama_base_s42 --source lama --root /tmp/face --out /tmp/out --alphas 1 --calib
python scripts/face/adapt.py --run lama_erase_s42 --source lama --root /tmp/face --out /tmp/out --alphas 1 --calib --erase 0.5
python scripts/face/novelty_diag.py --root /tmp/face --runs /tmp/out --out /tmp/diag --stages maps mine swap selfcal readout normal context
python scripts/face/score_runs.py --root /tmp/face --runs /tmp/out --out scores.json
python scripts/face/novelty_report.py scores.json
```

Seeds 43 and 44 of PR 55's runs were re-scored from their weights in the private model repository
`KhangTruong/dolos-adapter` (`c_<source>_{base,sbi}_s{43,44}/trainable.pt`) with `score_runs.py --seed 43` / `44`.
Raw score files (every run, cut and cell) and the Colab logs are in the same repository under
`novelty_2026-12-30/`. No checkpoint of this study was uploaded to the Hub because none beat the baselines; the trained
weights of seeds 42 and 44 remain only in the outputs of the private Kaggle kernels
`khangtruong1108/dolos-novelty-{diag,r2,r3,s44}`.
