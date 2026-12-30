# Face protocols: which published metrics can we beat? (2026-12-29)

Follow-up to [the human-face brainstorm](brainstorm/2026-12-28-human-faces-pivot.md): published numbers were checked
against the papers, and each open protocol was probed with a short fine-tune on one Colab T4.

## Answer: ranking by how likely a published number is to be beaten

"Ours" is a plain fine-tune (no new method) unless marked. Scores are per-image on forged images, in percent.

| Rank | Protocol and published bar | Ours | Status | Main thing that could undo it |
|---:|---|---|---|---|
| 1 | **MMTT** localization (P5): IML-ViT IoU 77.9 | valid **88.3**, test **83.0** | **Beaten** | every image is forged, so no false alarm is ever counted |
| 2 | **DDL-I** paper baselines (P1): IoU 53.1, F1 69.4 | **67.8 / 78.2** without any DDL training | **Beaten** | 1/12 subset of the test archive; the paper's averaging rule is not confirmed |
| 3 | **Dolos cross-generator** (P2): DeCLIP unseen-generator IoU 34.7 | **42.6** | **Beaten** on the mean (+7.9) | one seed; behind the best published cell in 5 of 12 |
| 4 | **OpenForensics** pixel IoU / F1 (P3): Omni-IML 92.3 / 95.7 | 92.0 / 95.7 (pooled 94.2 / 97.0) | **Parity**; very likely with more data or steps | the bar does not state its split or averaging |
| 5 | **Dolos in-domain** (P2): PSCC-Net 81.0 (mean; DeCLIP 73.8); Repaint-P2 84.5 (Patches), 89.0 (PSCC-Net) | 75.4; 83.0 | **Not beaten**: above DeCLIP, below PSCC-Net | validation had flattened at 81.8 |
| 6 | **DDL-I challenge winner** (P1): Loupe overall 84.6 (IoU 81.9, F1 75.6) | overall 79.7 (IoU 67.8) | **Not reached** | needs training on DDL itself |
| 7 | **FaceForensics++** localization (P4): ForMa cross-dataset F1 81.9, IoU 71.8; MSCCNet cross-manipulation F1 65.3 | not run | **Unknown** (literature only) | in-domain is close to saturated |
| - | OpenForensics mask AP (COMICS 92.3), SEED | not comparable / no numbers | Not a target | AP needs instance outputs; SEED publishes no localization score |

**What to do with this.** Ranks 1 to 3 are already cleared by ordinary fine-tuning, so they are not evidence for a new
method: a MIL or other contribution has to beat **our fine-tuned baseline**, not the published number. The best place
to show a method is **Dolos cross-generator**: it is controlled, cheap (26 minutes a cell) and has the most room
(IoU 8 to 35 on the hardest transfers). The most ambitious score target is the **DDL-I challenge winner**.

**How much is the model rather than the training.** The warm start is a ViT-L localizer with about 304 M parameters.
Unchanged, it already scores 60.6 IoU on DDL (above the paper baselines) but 28.2 on OpenForensics, 47.2 on MMTT and
19 to 55 on Dolos.

**Follow-up (29 Dec):** on Dolos cross-generator, `dino_lora` with generator-free pseudo-fakes and a blend toward the
warm start raises the unseen-generator mean from 43.2 to 47.3 over three seeds, at a same-generator cost. See
[dolos_adaptation.md](dolos_adaptation.md).

## How it was measured

* **Model:** `dino_lora` (frozen DINOv3 ViT-L/16, LoRA r=16, convolutional decoder), warm-started from the
  generic-object specialist `KhangTruong/focal-v6-specialist:vitl_lora_512`. About 304 M parameters, larger than most of
  the published baselines: part of every margin below is backbone size.
* **Training:** fixed step budgets chosen before looking at test scores, BCE + Dice, one seed, no threshold tuning
  (0.5 everywhere). Validation curves were logged, never used to pick a checkpoint.
* **Code:** `scripts/face/{prep_data,probe,audit}.py`. Checkpoints and score files:
  `KhangTruong/face-protocol-probes` (private).
* **Two averaging rules** are reported, because papers differ and often do not say: *per-image* (mean of each image's
  score) and *pooled* (pixel counts summed over the test set).
* **"Zero-shot"** is the unchanged generic specialist.

## Results

Training times are on one T4. Intervals are 95 % bootstrap over forged test images.

### P5: MMTT

Train split, 2,500 steps at 512 px (105 min). Test numbers use 8,000 sampled images per split.

| | IoU | F1 | pooled IoU |
|---|---:|---:|---:|
| IML-ViT, trained on MMTT (paper Table 6) | 77.9 | | |
| ForgeryTalker (repository: valid / test) | 73.7 / 66.1 | | |
| every pixel forged (floor) | 30.9 | 44.4 | |
| zero-shot, valid / test | 53.1 / 47.2 | 62.6 / 55.7 | 53.6 / 47.5 |
| **fine-tuned, valid** | **88.3** [88.0, 88.6] | 93.0 | 89.7 |
| **fine-tuned, test** | **83.0** | 87.5 | 86.0 |

* 17 % of valid and test rows share a source picture with a training row. Without them: 88.6 valid, 82.4 test.
* By manipulation family (valid / test): face swap 96.8 / 96.7, SD2 91.2 / 90.7, GAN 82.1 / 82.5, `image` 74.0 / 41.9.
  The last family is what pulls test below valid.
* The interval on test (over the 7,959 images with a non-empty mask) is 82.9 to 84.0.

### P1: DDL-I

Every 12th image of the test archive (15,306 forged, 4,896 real), scored on a seeded sample of 6,000
(4,539 forged). No run trained on DDL images.

| | IoU | F1 | AUC | ACC | overall = (AUC+F1+IoU)/3 |
|---|---:|---:|---:|---:|---:|
| IML-ViT (paper Table 5, trained on DDL) | 41.9 | 45.8 | 86.5 | 80.4 | |
| Mesorch | 35.5 | 52.4 | 89.2 | 80.2 | |
| MSCCNet | 49.7 | 66.4 | 88.9 | 78.2 | |
| SparseViT | 53.1 | 69.4 | 92.5 | 85.5 | 71.7 |
| Loupe, challenge winner (their Table 1) | 81.9 | 75.6 | 96.3 | | 84.6 |
| every pixel forged (floor) | 15.3 | 22.9 | | | |
| zero-shot | 60.6 [59.8, 61.4] | 71.3 | 94.0 | 78.1 | 75.3 |
| trained on MMTT only | 64.9 [64.3, 65.6] | 76.0 | 96.6 | 79.9 | 79.2 |
| trained on OpenForensics only | 53.0 | 64.8 | 91.7 | 83.0 | 69.8 |
| **trained on MMTT + OpenForensics + Dolos** (97 min) | **67.8** [67.2, 68.5] | **78.2** | 93.1 | 81.8 | 79.7 |

* Ours is averaged over forged images only, as Loupe states for its IoU. Table 5 of the DDL paper was not read as
  saying how it averages.
* Pooled IoU / F1 for the last row: 68.0 / 81.0. Counting false alarms on real images too, pooled IoU is 62.8.
* **AUC here depends on a choice of ours.** The model has no classification head; the image score is the mean of the
  top 1 % of pixel probabilities. The plain mean probability gives 77 to 82.
* **Real images are flagged often:** 52 % to 75 % of them have more than 1 % of pixels marked (46 % for the
  OpenForensics-only model).
* ACC (threshold 0.5) does not beat SparseViT.
* Loupe's F1 below its IoU is impossible if both are per-image means, so their two columns follow different rules or
  are swapped. Ranks 2 to 5 of the challenge scored 81.5 to 81.6 overall. Version 2 of the Loupe paper is marked
  withdrawn. Whether the leaderboard used this same test archive is not confirmed.

### P2: Dolos

Generator-against-generator: train on one (900 steps at 384 px, 26 min), test on all four. Masks at 256 px, 900 test
images per cell.

| train \ test | LDM | LaMa | Pluralistic | Repaint-P2 (9k) |
|---|---:|---:|---:|---:|
| LDM | **51.3** | 52.8 | 63.7 | 58.6 |
| LaMa | 21.9 | **86.1** | 68.4 | 47.4 |
| Pluralistic | 8.0 | 46.7 | **87.2** | 23.3 |
| Repaint-P2 (9k) | 35.4 | 29.3 | 55.7 | **77.1** |
| zero-shot | 22.6 | 19.2 | 54.8 | 41.6 |

* **Mean of the diagonal 75.4, of the other twelve 42.6** (pooled: 85.0 and 48.4). Published cells and means are in
  [the cross-evaluation tables](#published-cross-evaluation-vs-ours-the-three-beaten-bars).
* Training on all four at once (the face-mix run) gives 39.1 / 82.0 / 85.7 / 68.1. That is not the cross-generator
  protocol.

Repaint-P2 in-domain, full test set (8,472 images):

| | IoU | pooled IoU |
|---|---:|---:|
| Patches, full supervision (Dolos Table 2) | 84.5 | |
| PSCC-Net (Dolos Table 4) | 89.0 | |
| 1,500 steps at 384 px (44 min) | 78.9 [78.5, 79.4] | 90.5 |
| + 1,800 steps at 512 px (75 min) | **83.0** [82.6, 83.4] | 92.8 |

Validation went 80.8, 81.6, 81.8 during the second run, so more of the same recipe is unlikely to reach 89.

### P3: OpenForensics

Trained on two of the training archives (19,881 images), tested on a sample of 6,000 Test-Dev images.

| | IoU | F1 | pooled IoU | pooled F1 |
|---|---:|---:|---:|---:|
| MoNFAP (as cited by Omni-IML) | 90.2 | 94.9 | | |
| Omni-IML | 92.3 | 95.7 | | |
| every pixel forged (floor) | 5.8 | 10.4 | | |
| zero-shot (3,000 images) | 28.2 | 34.8 | 33.9 | 50.6 |
| 2,500 steps at 512 px (101 min) | 88.7 | 93.7 | 91.8 | 95.7 |
| + 600 steps at 768 px (28 min) | **92.0** [91.9, 92.2] | **95.7** | 94.2 | 97.0 |

### P4: FaceForensics++ (not run)

No new experiment. The repository's [36-image pilot](msccnet_and_omnifd_integration.md) has the released OmniFD
spatial checkpoint at IoU 94.5 to 96.2 on forged FF++ images and 28.5 on another face set, on 8 forged images a split.
That suggests the room is in cross-manipulation and cross-dataset tests, not in-domain. Our ability to beat those bars
is untested.

### Leakage checks

Nearest training image by 64-bit difference hash, 2,000 sampled test images: exact matches 0.55 % (Dolos), 1.9 %
(MMTT), 0 % (OpenForensics); within 2 bits 8.3 %, 12.2 %, 0 %. Aligned faces collide by chance at this hash size,
and test is no higher than valid. DDL was not checked because nothing trained on it.

## Published cross-evaluation vs ours (the three beaten bars)

IoU / F1 in percent. **Bold** is the highest value in its column (tables 1a, 2, 3) or marks a row where ours is highest
(1b). Numbers were read from the papers' own tables and figures on 2026-12-29. Our numbers are the probes below: one
seed, threshold 0.5.

### 1. Dolos cross-generator

**1a. Means over the 4×4 matrix** ([DeCLIP](https://arxiv.org/abs/2409.08849) Table 2). In-domain = 4 diagonal cells,
unseen = the other 12.

| Method | In-domain IoU | Unseen-generator IoU |
|---|---:|---:|
| Xception patch classifier, linear | 69.3 | 20.4 |
| Xception patch classifier, conv-20 | 70.4 | 12.6 |
| CLIP ViT-L/14, linear | 36.2 | 18.5 |
| PSCC-Net | **81.0** | 21.6 |
| CAT-Net | 18.5 | 17.9 |
| DeCLIP ViT-L/14 | 67.9 | 32.6 |
| DeCLIP RN50 | 71.0 | 32.0 |
| DeCLIP ViT-L/14 + RN50 | 73.8 | 34.7 |
| **Ours** (`dino_lora` ViT-L, 900 steps) | 75.4 | **42.6** |

**1b. Cell by cell.** Sources: DeCLIP Figure 5 (Patch Forensics, DeCLIP; the Patch Forensics matrix equals Figure 6 of the
[Dolos paper](https://arxiv.org/abs/2311.04584)) and DeCLIP Table 5 (PSCC-Net, published for LDM training only).
"P2" is Repaint-P2 (9k).

| Train → test | Patch Forensics | DeCLIP ViT-L | DeCLIP RN50 | PSCC-Net | Ours | Ours − best published |
|---|---:|---:|---:|---:|---:|---:|
| LDM → LDM | 18.1 | 49.1 | 44.1 | 41.5 | **51.3** | +2.2 |
| LDM → P2 | 11.5 | 43.7 | 37.8 | 23.6 | **58.6** | +14.9 |
| LDM → LaMa | 7.5 | 42.6 | 23.5 | 26.2 | **52.8** | +10.2 |
| LDM → Pluralistic | 11.5 | 55.5 | 35.4 | 27.6 | **63.7** | +8.2 |
| P2 → LDM | 19.5 | 29.7 | 24.0 | | **35.4** | +5.7 |
| P2 → P2 | 84.1 | 66.4 | 73.8 | | 77.1 | −7.0 |
| P2 → LaMa | 38.0 | 30.7 | 50.0 | | 29.3 | −20.7 |
| P2 → Pluralistic | 41.4 | 59.1 | 34.6 | | 55.7 | −3.4 |
| LaMa → LDM | 11.4 | 13.6 | 22.0 | | 21.9 | −0.1 |
| LaMa → P2 | 10.3 | 20.1 | 33.8 | | **47.4** | +13.6 |
| LaMa → LaMa | 88.7 | 75.6 | 84.4 | | 86.1 | −2.6 |
| LaMa → Pluralistic | 48.5 | 50.3 | 40.5 | | **68.4** | +18.1 |
| Pluralistic → LDM | 0.5 | 9.5 | 10.6 | | 8.0 | −2.6 |
| Pluralistic → P2 | 0.2 | 16.4 | 10.5 | | **23.3** | +6.9 |
| Pluralistic → LaMa | 44.9 | 20.3 | 60.9 | | 46.7 | −14.2 |
| Pluralistic → Pluralistic | 86.4 | 80.4 | 81.6 | | **87.2** | +0.8 |

* **The unseen-generator win is a win on the mean, not on every cell.** Of the 12 unseen cells we are highest in 7 and
  behind the best published one in 5. Against DeCLIP ViT-L alone it is 9 of 12.
* DeCLIP's Table 5 and Figure 5 disagree on Patch Forensics trained on LDM. The figure is used here. If the table is
  right and that matrix is transposed, we also lose Pluralistic → P2; no mean changes.

**1c. Localizers never trained on Dolos**, tested on Repaint-P2 / CelebA-HQ (Dolos paper Table 4).

| Method | IoU |
|---|---:|
| MantraNet | 4.8 |
| Noiseprint | 18.2 |
| PSCC-Net | 14.3 |
| TruFor | 23.1 |
| HiFi-Net | 0.0 |
| **Ours**, unchanged generic specialist (1,500 test images; marks 94 % of real faces) | **40.4** |

**1d. Leave-one-generator-out** (Dolos paper Figure 6, Patches: train on three, test on the fourth): P2 1.1, LDM 19.7,
LaMa 42.6, Pluralistic 41.9. **We have no matching run**, so there is no comparison.

### 2. DDL-I, test set

Published rows were trained on DDL; **none of ours were**, so ours are cross-dataset results. Overall =
(AUC + F1 + IoU) / 3.

| Method | Trained on | ACC | AUC | F1 | IoU | Overall |
|---|---|---:|---:|---:|---:|---:|
| IML-ViT ([DDL paper](https://arxiv.org/abs/2506.23292) Table 5) | DDL | 80.4 | 86.5 | 45.8 | 41.9 | 58.1 † |
| MSCCNet (same) | DDL | 78.2 | 88.9 | 66.4 | 49.7 | 68.3 † |
| SparseViT (same) | DDL | **85.5** | 92.5 | 69.4 | 53.1 | 71.7 † |
| Mesorch (same) | DDL | 80.2 | 89.2 | 52.4 | 35.5 | 59.0 † |
| [Morphology fusion](https://arxiv.org/abs/2509.13776), challenge entry | DDL + extra data | | **97.9** | 77.6 | 69.0 | 81.5 |
| [Loupe](https://arxiv.org/abs/2506.16819v1), challenge winner | DDL | | 96.3 | 75.6 | **81.9** | **84.6** |
| Ours, unchanged specialist | generic objects | 78.1 | 94.0 | 71.3 | 60.6 | 75.3 |
| Ours, OpenForensics only | OpenForensics | 83.0 | 91.7 | 64.8 | 53.0 | 69.8 |
| Ours, MMTT only | MMTT | 79.9 | 96.6 | 76.0 | 64.9 | 79.2 |
| Ours, face mix | MMTT + OpenForensics + Dolos | 81.8 | 93.1 | **78.2** | 67.8 | 79.7 |

† Computed here from the published AUC, F1 and IoU.

* We beat the four paper baselines on F1 and IoU. **Both challenge systems are above us on IoU and on the overall score.**
* Ours is a 6,000-image sample of every 12th test-archive image; that the challenge entries used the same test images is
  not confirmed.

### 3. MMTT

Published rows were trained on MMTT ([ForgeryTalker paper](https://arxiv.org/abs/2412.19685) Tables 2 and 8; split not
stated there).

| Method | Trained on → split | IoU | Precision | Recall |
|---|---|---:|---:|---:|
| PSCC-Net | MMTT | 32.3 | 70.3 | 37.4 |
| SCA | MMTT | 46.7 | 48.5 | 92.1 |
| FakeShield | MMTT | 47.4 | 58.4 | 66.4 |
| LISA-7B | MMTT | 52.5 | 73.3 | 71.5 |
| InstructBLIP | MMTT | 64.0 | 87.9 | 78.5 |
| ForgeryTalker | MMTT | 73.7 | 91.4 | 86.2 |
| IML-ViT | MMTT | 77.9 | 83.8 | 90.0 |
| Ours | MMTT → valid | **88.3** | **94.3** | 93.0 |
| Ours | MMTT → test | 83.0 | 86.2 | **94.9** |
| Ours, face mix | MMTT + OpenForensics + Dolos → test | 79.4 | 83.9 | 91.3 |
| Ours, unchanged specialist (cross-dataset) | generic objects → valid | 53.1 | 66.5 | 68.5 |
| Ours, unchanged specialist (cross-dataset) | generic objects → test | 47.2 | 60.0 | 64.2 |

* No published cross-dataset result with MMTT as the test set was found. The paper's leave-one-forgery-type-out study
  (Table 11) has no matching run of ours.

**Left out:** [a weakly supervised study](https://arxiv.org/abs/2609.36882) reports cross-dataset Dolos F1 for TruFor,
IML-ViT and MaskCLIP, but over a subset definition that does not map onto the splits above.

## Corrections to the brainstorm note

| Note said | Checked |
|---|---|
| DeCLIP 4×4 matrix, `LDM`-trained row 49.1 / 29.7 / 13.6 / 9.5 | **Transposed.** DeCLIP Tables 4-5 give the LDM-trained row as 49.1 / 43.7 / 42.6 / 55.5 (test LDM / Repaint-P2 / LaMa / Pluralistic). All 16 cells were later read from Figure 5 and match the note |
| MMTT core archive under 5 GB | About 46 GB (`LianJC/MMTT-Dataset`) |
| MMTT has ~23,914 real images | The paper's appendix says the dataset holds only manipulated images and masks; the splits used here are all fake |
| MMTT bar: ForgeryTalker IoU 73.67 | IML-ViT, trained on MMTT, scores **77.89** (paper Table 6). The authors' repository also gives 66.06 for ForgeryTalker on the test split |
| OpenForensics is "academic purpose only" | The repository README says so; the Zenodo record is CC BY 4.0 |
| Omni-IML OpenForensics 92.3 | Confirmed (IoU .923, F1 .957). Split (Test-Dev or not) and averaging are not stated in what was read |

DDL-I Table 5, the Dolos Table 2 setups, the MoNFAP Table II numbers and ForMa's FF++ column were confirmed as written.

## Data access

| Set | Source used | Terms |
|---|---|---|
| Dolos | authors' server, 16 GB zip | CC BY-NC-SA 4.0 |
| OpenForensics | Zenodo 5528418 (two train parts, Test-Dev) | CC BY 4.0 (README: academic use) |
| MMTT | `LianJC/MMTT-Dataset` on Hugging Face | MIT tag; built on FFHQ / CelebAMask-HQ |
| DDL-I | ModelScope `DDLteam/DDL_dataset`, every 12th image of the test archive | EULA: academic, non-commercial, **no redistribution**. Used with the owner's approval; images never left the runtime |
| FaceForensics++ | not downloaded (owner's choice) | official access needs a signed form; `scripts/build_face_domain_dataset.py` pulls an unofficial mirror |

## Sources

Numbers not already cited in [the brainstorm note](brainstorm/2026-12-28-human-faces-pivot.md):
[DDL, arXiv 2506.23292](https://arxiv.org/abs/2506.23292) ·
[Loupe, arXiv 2506.16819v1](https://arxiv.org/abs/2506.16819v1) and [its repository](https://github.com/Kamichanw/Loupe) ·
[ForMa, arXiv 2502.09941](https://arxiv.org/abs/2502.09941) ·
[Dolos](https://github.com/bit-ml/dolos) ·
[SEED](https://github.com/Zeus1037/SEED)
