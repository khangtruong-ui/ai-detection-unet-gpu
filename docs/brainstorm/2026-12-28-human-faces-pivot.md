# Human-Face Manipulation Localization Pivot: Datasets, Protocols, Metrics, and Directions (2026-12-28)

Proposals only. Nothing in this note was trained, evaluated, or run on a GPU; `sid_unet/` and `configs/` are untouched.
Source evidence combines: (a) Tables III, IV, and VI of the GIMD/MIL survey draft (2026), (b) published primary
papers and repositories retrieved via web search on `2026-12-28`, and (c) existing repository assets
([msccnet_and_omnifd_integration.md](../msccnet_and_omnifd_integration.md),
[msccnet_omnifd_domain_metrics.json](../msccnet_omnifd_domain_metrics.json)).

## Short version

* **Why pivot now.** On generic objects (MVSS-v1 protocol), four levers have stalled since routing (PR `#52` kill tests),
  while this repository already includes pure-PyTorch `MSCCNet` and `OmniFD` implementations plus a 36-image face pilot
  (`KhangTruong/face-forgery-domain-eval`).
* **Do human faces have standard protocols?** **Yes**, though unlike generic-object IML (where MVSS-v1 / CAT-Net /
  IMDL-BenCo dominate), human-face MIL splits into **five community protocols** depending on manipulation family and
  scene layout: unified 61-method benchmarks (`DDL-I`), controlled 4×4 diffusion/inpainting matrices (`Dolos`),
  multi-face in-the-wild robustness (`OpenForensics` / `MoNFAP`), classic video-frame/attribute sets (`P-FF++` / `FMLD` /
  `DFFD` / `ForgeryNet`), and emerging XAI/sequential diffusion (`MMTT` / `SEED`).
* **Recommended dataset portfolio.** Start with **Portfolio A** (`DDL-I` + `Dolos` + `OpenForensics` + an explicit
  disjoint authentic-face split, with `FaceForensics++` C23/C40 as an optional classic swap anchor). Use **Portfolio B**
  (`Dolos` + `OpenForensics` + `FFHQ-FM` + `KhangTruong/face-forgery-domain-eval`) if you want a zero-request-form,
  no-ModelScope pilot first.
* **First kill test.** **F1**: zero-shot cross-protocol baseline audit of existing `sid-unet` checkpoints (no training,
  ≤ 1–2 GPU-hours) before committing any training budget.

---

## 1. Complete Audit of Human-Face MIL Datasets (Survey Tables III & IV)

All 15 partially manipulated human-face datasets with pixel-level ground-truth annotations (or planned/partial masks)
from Tables III and IV of the GIMD/MIL survey draft, annotated with verified download locations and license notes
checked on `2026-12-28`:

| # | Dataset | Year | Scale (Fake / Total) | Resolution | Generators / Methods (Table IV) | Authentic Source | Survey Release | Verified Hub / Repo & License Notes |
|---:|---|---:|---|---|---|---|---|---|
| 1 | **FaceForensics++ (FF++)** | 2019 | 4,000 videos | Various | 4 methods: Deepfakes, Face2Face, FaceSwap, NeuralTextures | YouTube videos | By request | Academic form required; standard C23/C40 compression splits |
| 2 | **DFFD** | 2020 | 240,336 imgs *(incl. full synth)* | Various | FF++ (ID/expr), FaceApp, StarGAN, PGGAN, StyleGAN | FFHQ, CelebA, FF++ | Partial *(masks unverified)* | Images available; mask availability not verified in survey |
| 3 | **OpenForensics** | 2021 | 70,325 fake *(multi-face; 18,895 Test-Dev / 45,000 Test-Challenge)* | 256×256 / 512×512 | 2 GANs: InterFaceGAN, ALAE | Open Images | **Yes** | [ltnghia/openforensics](https://github.com/ltnghia/openforensics) + Zenodo; **Academic purpose only** |
| 4 | **ForgeryNet** | 2021 | ~2.9M imgs overall *(masked count NR)* | Various | 15 methods (7 image-level, 8 video-level) | Multi-source image/video | Yes | Local note: GDrive `public_test_images.tar` hits download quota limits |
| 5 | **FFIW-10K** | 2021 | 10,000 multi-person videos | Various | 3 methods: DeepFaceLab, FaceSwap, FSGAN | Multi-person videos | By request | Request-gated |
| 6 | **FFHQ-FM (in-the-wild)** | 2022 | 1,411 imgs | Various | Stitch It in Time GAN (6 attribute settings: smile, age, gender) | Uncropped FFHQ | **Yes** | Compact in-the-wild GAN attribute test set |
| 7 | **FMLD** | 2022 | 40,000 partial *(+40K full synth excl.)* | NR | 2 GANs: StarGAN, AttGAN (hair, glasses) | FFHQ, CelebA-HQ | Yes | Local note: upstream SharePoint returned **HTTP 404** |
| 8 | **Dolos** | 2024 | ~106,900 imgs | 256×256 | 4 inpainting models: Repaint-P2, LDM, LaMa, Pluralistic | CelebA-HQ, FFHQ | **Yes** | [bit-ml/dolos](https://github.com/bit-ml/dolos); **CC BY-NC-SA 4.0** (weights/data via external links) |
| 9 | **GenFace** | 2024 | 10,000+ *(partial count NR)* | Various | 5 GAN + 1 Diff: StyleGAN2, StyleGAN3, MaskFaceGAN, Latent Transformer, GAN face-swap, DDPM | CelebA-HQ, FFHQ | **Yes** | [Jenine-321/GenFace](https://github.com/Jenine-321/GenFace); **Non-commercial research only** |
| 10 | **MMTT** | 2024 *(ACL 2026)* | 128,303 imgs *(>150K image-text-mask triplets in ACL 2026)* | 512×512 | 2 GAN + 1 Diff: E4S, MAT, SDXL | CelebAMask-HQ, FFHQ | **Yes** *(per ACL 2026 report)* | Paired mask + attribution text reports; direct download link not yet verified |
| 11 | **OpenForensics-V2 (OFV2)** | 2025 *(MoNFAP)* | 128,550 total real/fake | Various | Inherits OpenForensics GANs + adds authentic Open Images | OpenForensics, Open Images | Unverified | Overlaps with OpenForensics |
| 12 | **Manual-Fake (MoNFAP subset)** | 2025 | 19,794 test imgs | Various | 5 deepfake methods + social-media recompression (FB, WhatsApp, TikTok, YouTube, WeChat) | Manual-Fake video frames | Unverified | Social platforms are post-processing, not generators |
| 13 | **DDL-I** | 2025 *(IJCAI 2025)* | >1.5M imgs overall *(category counts NR)* | NR | **61 methods** (face swap, reenactment, attribute editing, full synth) | FFHQ, FF++, FFIW, Manual-Fake | **Yes** | [inclusionConf/DDL](https://github.com/inclusionConf/DDL) (Apache-2.0 repo); data on ModelScope `DDLteam/DDL_dataset` |
| 14 | **SEED** | 2025 | >90K imgs *(~20K partial)* | NR | Sequential 1–4 step diffusion edits: LEdits, SDXL, UltraEdit/SD3 | NR | Partial | Sequential provenance + step-wise spatial masks |
| 15 | **DiffFMD** | 2026 *(ICLR under review)* | 272K train + 7K test | Various | 6 Diff: Paint-by-Example, RePaint, SD1.5, SD2, SDXL, Realistic Vision | FFHQ, CelebA, YouTube | Unverified | Under review; do not depend on it yet |

### Structural gaps observed in the survey

1. **Source-image concentration.** 8 of 15 datasets draw from `FFHQ` and/or `CelebA`/`CelebA-HQ`/`CelebAMask-HQ`
   (`DFFD`, `FFHQ-FM`, `FMLD`, `Dolos`, `GenFace`, `MMTT`, `DDL-I`, `DiffFMD`). Cross-dataset claims between two
   `CelebA-HQ`/`FFHQ`-based benchmarks risk source and identity leakage unless splits are audited first.
2. **Single-face cropped vs. multi-face in-the-wild gap.** `Dolos`, `GenFace`, `MMTT`, and `FF++` crops center a single
   face; `OpenForensics`, `OFV2`, `FFIW-10K`, and parts of `DDL-I` contain multiple faces against cluttered backgrounds.
   Generic-object models collapse heavily on `OpenForensics` (12–16% F1 zero-shot; see P3 below).
3. **Missing authentic-image evaluation.** In Survey Table VI (30 human-face MIL models), **23 of 30 mark
   `Authentic Test = NR`** (only 5 `Yes`, 1 `No`, 1 `Task-dependent`).
4. **Inconsistent metric and mask reporting.** Most Table VI entries leave pixel F1 or IoU as `NR`, mix fixed vs. oracle
   thresholds, or fail to state whether localization metrics are computed on forged-only images or mixed real+fake sets.

---

## 2. Standard Human-Face MIL Protocols & Existing Published Metrics

### How face protocols differ from generic-object MVSS-v1

| Aspect | Generic-Object MVSS-v1 (`configs/cross-eval/MVSS-v1-protocol.yaml`) | Human-Face MIL Protocols (P1–P5) |
|---|---|---|
| Core benchmarks | CASIA, Coverage, Columbia, NIST16, IMD2020, COCO-Glide, HiFi_IFDL (+ AutoSplice) | `DDL-I`, `Dolos`, `OpenForensics` (`OFV2`/`Manual-Fake`), `P-FF++`/`FMLD`/`ForgeryNet`, `MMTT`/`SEED` |
| Task coupling | Mostly **tampered-only MIL** (pixel IoU/F1/AUC; authentic images absent) | Frequently **joint MID + MIL** (image AUC/ACC on real+fake + pixel F1/IoU on forged samples) |
| Generalization axis | Cross-dataset traditional + diffusion editing | **Cross-generator** (4×4 matrix on Dolos), **OOD 61-method pool** (`DDL-I`), **social-media recompression** (`Manual-Fake`), **multi-face perturbations** (`OpenForensics`) |
| Legacy metric hazard | Empty masks undefined in tampered-only IoU | Legacy **`PBCA`** (pixel accuracy) looks deceptively high (>0.80–0.98) even when predicted masks are nearly empty |

*(Note: All-domain frameworks such as **ForensicHub** and **DeepfakeBench** also exist; DeepfakeBench focuses primarily
on image/video detection on FF++/Celeb-DF/DFDC, while ForensicHub unifies Deepfake, IMDL, AIGC, and Document tasks via
IFF-Protocol and includes FF++ / OpenForensics / Dolos-style adapters.)*

---

### Protocol P1 — `DDL-I` / IJCAI 2025 Unified Real-World Protocol

Closest modern equivalent to MVSS-v1 for human faces: large-scale, multi-generator (61 methods), explicit OOD test split,
and a single headline ranking formula.

* **Headline metric:** $\text{Overall Score} = (\text{AUC} + \text{F1} + \text{IoU}) / 3$
  * Image-level `ACC` and `AUC` computed on real + fake.
  * Pixel-level `F1` and `IoU` computed **exclusively on forged samples**.
* **Published baselines** (*DDL paper Table 5, arXiv:2506.23292, retrieved 2026-12-28 via search summary*):

| Model | Val ACC | Val AUC | Val F1 | Val IoU | **OOD Test ACC** | **OOD Test AUC** | **OOD Test F1** | **OOD Test IoU** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `IML-ViT` | 90.39 | 95.07 | 73.45 | 69.28 | 80.35 | 86.52 | **45.77** | **41.93** |
| `MSCCNet` | 99.83 | 99.95 | 98.14 | 96.79 | 78.17 | 88.88 | **66.39** | **49.69** |
| `SparseViT` | 99.70 | 99.98 | 97.93 | 95.94 | **85.47** | **92.53** | **69.40** | **53.13** |
| `Mesorch` | 99.48 | 99.98 | 98.25 | 96.56 | 80.15 | 89.17 | **52.43** | **35.52** |

* *Additional Table VI reference:* IJCAI 2025 DDL-I Challenge Mesoscopic system (Li et al., Table VI #25) reported a
  comprehensive challenge score of **0.805** (individual F1/IoU `NR`).
* **Takeaway:** Every localization backbone hits **96–97% IoU on validation** and drops **43–61 IoU points on OOD test**
  (best baseline `SparseViT` = **53.13% OOD IoU**).

---

### Protocol P2 — `Dolos` Cross-Generator Diffusion & Inpainting Protocol

Cleanest controlled protocol for studying **in-domain vs. cross-generator transfer** across modern inpainting/diffusion
models at fixed `256×256` resolution (fixed threshold `0.5` IoU).

* **Subsets:** `LDM`, `Repaint-P2`, `LaMa`, `Pluralistic` (CelebA-HQ / FFHQ).
* **Supervision regimes** (*Tantaru et al., WACV 2024*): Setup A (full image label, weak), Setup B (partial image label,
  weak), Setup C (full pixel mask, supervised).
* **Published baselines** (*retrieved 2026-12-28 via search summary + Survey Table VI*):
  * **Tantaru et al. (WACV 2024, `Repaint-P2` / CelebA-HQ):**
    * Setup A (full image label): IoU **64.9%**, PBCA 96.7%, AP 95.3%
    * Setup B (partial image label): IoU **37.7%**, PBCA 79.8%, AP 95.3%
    * Setup C (full mask supervision): IoU **84.5%**, PBCA 98.6%
  * **MSCCNet (ACM TOMM 2025, Survey Table VI #10):** Dolos test split **F1 58.71% / mIoU 45.64%**.
  * **DeCLIP (WACV 2025, Survey Table VI #8 summary):** **ID IoU 73.8% / OOD IoU 34.7%** (fixed threshold `0.5`).
  * **DeCLIP (WACV 2025, ViT-L/14 + conv-20 decoder) 4×4 Cross-Generator IoU Matrix (%):**

| Train \ Test | `LDM` | `Repaint-P2` | `LaMa` | `Pluralistic` |
|---|---:|---:|---:|---:|
| **`LDM`** | **49.1** | 29.7 | 13.6 | 9.5 |
| **`Repaint-P2`** | 43.7 | **66.4** | 20.1 | 16.4 |
| **`LaMa`** | 42.6 | 30.7 | **75.6** | 20.3 |
| **`Pluralistic`** | 55.5 | 59.1 | 50.3 | **80.4** |

*(With combined ViT-L/14 + RN50 features, DeCLIP's in-domain diagonal rises to `51.1` LDM / `74.0` Repaint-P2 /
`86.5` LaMa / `83.7` Pluralistic.)*

---

### Protocol P3 — Multi-Face In-The-Wild Protocol (`OpenForensics` / `MoNFAP` / `Omni-IML`)

Tests detection and pixel localization when **multiple faces** appear in unconstrained scenes and under heavy visual
perturbations.

* **Original OpenForensics (ICCV 2021) splits:**
  * `Test-Dev`: **18,895** images (21,071 real / 28,670–28,679 forged faces; standard in-the-wild distribution).
  * `Test-Challenge`: **45,000** images (49,218 real / 68,452 forged faces; 6 distortion types — color/edge, block-wise,
    compression, blur/sharpen, weather/environmental — across easy/medium/hard). Original detection/segmentation metrics:
    COCO-style `AP`/`mAP` and `oLRP`.
* **Pixel-MIL evaluation (`OpenForensics` / `OFV2` / `FFIW` / `Manual-Fake`):** Metrics are fake-class pixel `F1_f` and
  `IoU_f` plus image-level `AUC` and `ACC`.
* **Published baselines** (*Survey Table VI + MoNFAP arXiv/ACM MM 2025 via search summary*):

| Regime | Model | Eval Set | Image AUC / ACC | Pixel F1 / F1_f | Pixel IoU / IoU_f | Provenance |
|---|---|---|---|---:|---:|---|
| Zero-shot (generic-object trained) | `DiffForensics` | OpenForensics | — | **12.2%** | NR | Survey Table VI #3 |
| Zero-shot (generic-object trained) | `ForgeryGPT` | OpenForensics | AUC 70.1% | **13.8%** | NR | Survey Table VI #7 |
| Zero-shot (generic-object trained) | `FMAE` | OpenForensics | AUC 84.4% | **16.3%** | NR | Survey Table VI #22 |
| Multi-domain (incl. OpenForensics train) | `Omni-IML` (ICLR 2026) | OpenForensics test | — | NR | **92.3%** | Survey Table VI #27 |
| Intra-dataset (`OFV2`) | `HiFi-Net` | `OFV2` | — | NR | 74.85% | MoNFAP Table II (search) |
| Intra-dataset (`OFV2`) | `MoNFAP-C` | `OFV2` | 99.91% / 99.10% | **94.82%** | **90.15%** | MoNFAP Table II (search) |
| Intra-dataset (`OFV2`) | `MoNFAP-R` | `OFV2` | 99.71% / 95.54% | **94.85%** | **90.20%** | MoNFAP Table II (search) |
| Intra-dataset (`FFIW`) | `HiFi-Net` | `FFIW` | — | NR | 74.24% | MoNFAP Table II (search) |
| Intra-dataset (`FFIW`) | `MoNFAP-C` | `FFIW` | 98.03% / 92.15% | **90.80%** | **83.15%** | MoNFAP Table II (search) |
| Intra-dataset (`FFIW`) | `MoNFAP-R` | `FFIW` | 98.27% / 92.86% | **91.62%** | **84.54%** | MoNFAP Table II (search) |

*(Exact cross-dataset `Manual-Fake` cells from MoNFAP Table III were not retrieved verbatim; see Section 5.)*

---

### Protocol P4 — Classic Video-Frame & Attribute Localization (`P-FF++` / `FMLD` / `DFFD` / `ForgeryNet`)

Legacy backbone benchmark useful mainly as a **cross-method sanity check** rather than the sole target.

* **Cross-domain `FaceForensics++` (1,000 images, independent evaluation by ForMa, Survey Table VI #4, #5, #23, #24):**

| Model | Training Data | FF++ Pixel F1 | FF++ Pixel IoU |
|---|---|---:|---:|
| `EITLNet` | Authors' synthetic set | 15.1% | 10.7% |
| `SparseViT` | *(not listed in Table VI)* | 42.3% | 34.3% |
| `IML-ViT` | *(not listed in Table VI)* | 56.4% | 47.6% |
| `ForMa` | CAT-Net training dataset | **81.9%** | **71.8%** |

* **`MSCCNet` (`P-FF++`, unseen manipulation):** **F1 65.25% / mIoU 53.68%** (*arXiv:2305.10794 via search summary*).
* **Local `sid-unet` pilot** ([msccnet_omnifd_domain_metrics.json](../msccnet_omnifd_domain_metrics.json), `N=36` on
  `KhangTruong/face-forgery-domain-eval`):

| Checkpoint | Input | `model1_in_domain` (FF++ C23) | `model2_in_domain` (FF++ C23) | `out_of_domain` (CelebA / Celeb-DF-v2) | Overall (`N=36`) |
|---|---|---|---|---|---|
| `OmniFD Swin-S FF++-Spatial-20k` | 299×299 | Tampered IoU **0.945** / F1 **0.971** | Tampered IoU **0.962** / F1 **0.981** | Tampered IoU **0.285** / F1 **0.435** | Tampered IoU **0.820** / F1 **0.868** |
| `OmniFD Swin-S FMLD-Spatial-20k` | 299×299 | Pixel Acc 0.809 *(IoU 0.010)* | Pixel Acc 0.796 *(IoU 0.007)* | Pixel Acc 0.900 *(IoU 0.019)* | **Pixel Acc 0.835 / Tampered IoU 0.011** |
| `OmniFD Swin-S FF++-Image-20k` | 224×224 | Img Cls ACC **1.000** | Img Cls ACC **0.917** | Img Cls ACC **0.833** | Img Cls ACC **0.917** |
| `MSCCNet` (ResNet-50) | 512×512 | *Blocked* (no upstream `epoch_best.pth`; strict zero-random-init policy) | — | — | — |

* **Legacy metric specs:** `ForgeryNet` Task 2 uses `IoU`, `IoU_diff`, and `L1`; `DFFD` uses `PBCA`, `IoU`, `AUC/AP`;
  `FMLD` (Kong et al., TIFS 2022) uses `PBCA` and `IINC`.

---

### Protocol P5 — Emerging Interpretable & Sequential Diffusion (`MMTT` / `SEED` / `DiffFMD`)

* **`MMTT` / `ForgeryTalker` (ACL 2026, Survey Table VI #28):** Joint localization ("where") and natural-language
  attribution report generation ("why"). Published baseline: **IoU 73.67%**, Precision **91.43%**, Recall **86.22%**,
  CIDEr **59.3**.
* **`SEED` (2025):** Three downstream tracks for sequential 1–4 step diffusion facial edits: (1) Authenticity,
  (2) Editing Trace / sequence-order prediction, and (3) Step-wise spatial localization (`IoU`/`mIoU`/`AP`).
* **`DiffFMD` (2026, under review):** 6 diffusion inpainting methods; release unverified.

---

### Metric & audit pitfalls (mandatory rules for any face benchmark we adopt)

1. **Never report `PBCA` / pixel accuracy alone.** Our own `OmniFD Swin-S FMLD-Spatial-20k` pilot hits **0.835 pixel
   accuracy** while scoring **0.011 tampered IoU** because most pixels are background.
2. **Always report Authentic-Face FPR + Image AUC/ACC alongside tampered-only IoU/F1.** Carrying forward generic-object
   lessons D2/D6 (PR `#52`), every scorecard should include the fraction of authentic faces with **> 1% predicted area**
   (23 of 30 Table VI models skip authentic tests).
3. **Fix threshold rules and scene regime explicitly.** Always state fixed `0.5` vs. per-image oracle thresholds, and
   report single-face cropped scores separately from multi-face in-the-wild scores.
4. **Audit source/identity overlap before claiming cross-dataset generalization.** `CelebA-HQ` and `FFHQ` appear in 8 of
   15 Table III datasets.

---

## 3. Recommended Dataset Portfolios

| Portfolio | Datasets Included | Best For | Access & Licensing | Main Trade-off |
|---|---|---|---|---|
| **Portfolio A (Recommended Default)** | **`DDL-I`** + **`Dolos`** + **`OpenForensics`** (`Test-Dev` & `Test-Challenge`) + **disjoint Authentic-Face split** *(optional `FF++` C23/C40 classic anchor)* | Paper-grade modern benchmark spanning 61 methods, controlled 4×4 diffusion transfer, multi-face perturbations, and authentic FPR | `DDL-I`: ModelScope (Apache-2.0 repo); `Dolos`: CC BY-NC-SA 4.0; `OpenForensics`: Academic only; `FF++`: request form | Largest prep effort (ModelScope mirror + license check for HF storage) |
| **Portfolio B (Fastest Zero-Friction Pilot)** | **`Dolos`** + **`OpenForensics`** + **`FFHQ-FM`** (1,411 in-the-wild) + existing **`KhangTruong/face-forgery-domain-eval`** | Fast end-to-end pilot and first kill tests without ModelScope downloads or academic request forms | All accessible via GitHub/Zenodo/HF; non-commercial / academic licenses | Covers fewer generators than `DDL-I` (weak on modern video swaps/reenactment) |
| **Portfolio C (XAI & Multi-Step Differentiation)** | Portfolio A or B + **`MMTT`** (512×512 E4S/MAT/SDXL + reports) and/or **`SEED`** (sequential 1–4 step edits) | Stand-out differentiation on explainability (`XAI`) and multi-turn diffusion provenance | `MMTT` link & `SEED` full masks still need download verification | Higher complexity; premature before localization backbone is strong |

**Proposed `Face-MIL-v1` cross-eval wrapper:** Keep exact upstream protocol configs (`dolos_4x4.yaml`,
`openforensics.yaml`, `ddl_i.yaml`) for apples-to-apples comparisons against published numbers, and add one unified
`Face-MIL-v1` scorecard reporting: `Image AUC`, `Authentic FPR (>1% area)`, `Single-Face IoU/F1`, `Multi-Face IoU/F1`,
and `DDL-I Overall = (AUC + F1 + IoU) / 3`.

**Deprioritize for now:** `DiffFMD`, `OFV2`, `Manual-Fake` (release unverified), `FMLD` (SharePoint HTTP 404),
`ForgeryNet` full dump (GDrive quota limits; use only if a clean mirror is found), and `DFFD` (masks unverified).

---

## 4. Raw Ideas & Ranked Research Directions

### Raw ideas (diverge before ranking)

| Idea | Lever | Distance | Disposition |
|---|---|---|---|
| Zero-shot audit of existing `sid-unet` checkpoints across P1/P2/P3 + Authentic FPR | What is measured | Jump | **F1** |
| Face-aware detect → native-resolution crop → localize → project back | Resolution & views | Shift | **F2** |
| Leave-one-generator-out face training + self-blended images + social-media degradations | Data & augmentation | Shift | **F3** |
| Joint MID+MIL calibration & authentic-face gating head | Objective & calibration | Shift | **F4** |
| Head-to-head `MSCCNet` / `OmniFD` vs. `DINOv3-LoRA` / `DeCLIP` on identical splits | Architecture | Refine | **F5** |
| Facial-region parsing attribution + lightweight XAI report head | Output framing | Jump | **F6** |
| Longer LoRA schedule / larger decoder on single dataset (`Dolos` or `FF++`) | Architecture / compute | Refine | Parked: ID scores already saturate (80–96% IoU) |
| Tuning global threshold on `PBCA` | Calibration | Refine | Dropped: `PBCA` hides empty-mask collapse |
| Multi-turn temporal tracking on `FFIW-10K` video | Framing / modality | Jump | Parked: out of scope for image-first `sid-unet` |

### Surviving direction cards

#### F1. Standardized Face Cross-Eval & Zero-Shot Baseline Audit  (Jump: what is measured)
- **Hypothesis:** Existing `sid-unet` models (`DINOv3-LoRA`, `FOCAL v5`, `Routed`, `OmniFD`, `SparseViT`, `TruFor`,
  `MaskCLIP`) exhibit sharply different failure modes on single-face diffusion (`Dolos`), multi-face in-the-wild
  (`OpenForensics`), and authentic faces — measuring them first prevents training on the wrong bottleneck.
- **Targets:** Unknown local baseline across P1–P3 and Authentic-Face FPR; ceiling: guess (published zero-shot generic
  models get only 12–16% F1 on OpenForensics).
- **Why it may differ from what failed:** Generic-object PR `#52` suffered from an opaque benchmark without authentic
  images; F1 builds the clean face scorecard and authentic-FPR gate on day one.
- **Kill test (≤ 1–2 GPU-hours, no training):** Run existing checkpoints on balanced dev slices of `Dolos`,
  `OpenForensics Test-Dev`, `DDL-I` (if mirrored), and disjoint authentic faces. Record `(AUC, FPR@1%, F1, IoU)` and
  area buckets. **Gate:** Do not launch any training run until at least one clean baseline row exists per dataset.
- **Cost if it passes:** Mostly dataset prep + cross-eval YAML configs (CPU + short GPU run).
- **Risks:** `CelebA-HQ`/`FFHQ` overlap with generic-object `HiFi_IFDL` training data; license limits on public HF mirrors.

#### F2. Face-Aware Detect–Crop–Localize Inference  (Shift: resolution & views)
- **Hypothesis:** Whole-image resizing destroys subtle manipulation cues on multi-face in-the-wild scenes
  (`OpenForensics`, `DDL-I` multi-face); detecting each face, running the localizer on native-resolution crops, and
  projecting masks back substantially improves multi-face IoU/F1 without retraining.
- **Targets:** Multi-face gap (generic models collapse to 12–16% F1 on `OpenForensics`).
- **Why it may differ from what failed:** Generic zoom-redecode (D1, PR `#46`/`#52`) gained only `+0.003` over native
  768 px because it needed a non-empty coarse mask to zoom in. Faces have a **reliable geometric prior (face detector)**
  even when the initial manipulation map is completely empty.
- **Kill test (≤ 1 GPU-hour, inference only):** Compare whole-image vs. detect–crop–localize on `OpenForensics Test-Dev`
  and `Test-Challenge` subsets using the best model from F1. **Drop if** multi-face tampered IoU gains `< 0.03` (or
  paired CI includes zero) or authentic-face FPR rises by `> 10` points.
- **Cost if it passes:** Small inference wrapper + face-detector dependency; optional crop-aligned fine-tuning.
- **Risks:** Misses non-face manipulations outside detected boxes (e.g., hair/neck/background edits); face-detector failures
  under heavy `Test-Challenge` distortions.

#### F3. Generator-Agnostic Cross-Domain Face Training  (Shift: data & augmentation)
- **Hypothesis:** Combining self-blended / boundary-agnostic face augmentations, multi-generator mixing, and aggressive
  social-media degradations (JPEG/WebP, resize, blur, platform recompression) closes a large share of the 40–45 IoU point
  ID→OOD collapse seen on `Dolos` and `DDL-I`.
- **Targets:** `Dolos` OOD IoU (`DeCLIP` 34.7% vs. ID 73.8%) and `DDL-I` OOD IoU (`SparseViT` 53.1% vs. Val 95.9%).
- **Why it may differ from what failed:** Generic-object D7 stopped because held-out edits ≥ 5% were already at 0.78 IoU;
  on faces, OOD transfer across generators and compression levels is explicitly broken across all published baselines.
- **Kill test (≤ 2 GPU-hours):** `Dolos` leave-one-generator-out (train on 3 generators, test on the 4th held-out +
  `OpenForensics` zero-shot). **Drop if** mean OOD IoU fails to beat standard fine-tuning by `>= 0.03`.
- **Cost if it passes:** 1–2 full training runs on Portfolio A (`DDL-I` + `Dolos` + `OpenForensics`).
- **Risks:** Over-aggressive augmentations can erase fragile diffusion/noiseprint cues; monitor in-domain regression.

#### F4. Joint MID+MIL Calibration & Authentic-Face Gating  (Shift: objective & calibration)
- **Hypothesis:** Adding a jointly trained image-level real/fake head and calibrated mask gate on balanced real+forged
  faces lowers authentic-face FPR dramatically while directly optimizing `DDL-I`'s `(AUC + F1 + IoU) / 3`.
- **Targets:** Authentic-face FPR (generic-object default marked `>1%` area on 75% of authentic images in D6, PR `#52`)
  and `DDL-I` image AUC/ACC.
- **Why it may differ from what failed:** Generic-object gating (D2/PR `#52`) used heuristic/post-hoc scores without a
  trained balanced authentic-vs-manipulated head.
- **Kill test (≤ 1 GPU-hour):** Train a lightweight classification + gating head on frozen F1/F3 features over balanced
  real+forged dev images. **Drop if** authentic FPR (`>1%` area) remains `> 15%` at `< 0.02` tampered IoU loss.
- **Cost if it passes:** Integrated multi-task loss & gating threshold config.
- **Risks:** Class-balance mismatch between validation and deployment ratios; requires disjoint real faces.

#### F5. Head-to-Head Face-Native (`MSCCNet`, `OmniFD`) vs. Foundation (`DINOv3-LoRA`, `DeCLIP`)  (Refine: architecture)
- **Hypothesis:** On standardized face splits, either frequency-aware face-native architectures (`MSCCNet`, `OmniFD`) or
  foundation backbones (`DINOv3-LoRA`, `DeCLIP`-style CLIP decoder) dominate OOD transfer, resolving `MSCCNet`'s current
  untrained status in this repo.
- **Targets:** Architecture selection on Portfolio B/A; ceiling: guess (on `DDL-I` OOD, `SparseViT` 53.13% > `MSCCNet`
  49.69% > `IML-ViT` 41.93% > `Mesorch` 35.52%).
- **Why it may differ from what failed:** Prior `sid-unet` `MSCCNet` integration was blocked from evaluation by missing
  upstream `epoch_best.pth`.
- **Kill test (1,500–3,000 steps per model):** Train `MSCCNet` (ImageNet `resnet50_v1c`), fine-tune `OmniFD`, and train
  `DINOv3-LoRA` on identical Portfolio B splits. **Drop** any backbone trailing the leader by `> 0.03` OOD IoU at equal compute.
- **Cost if it passes:** One winning backbone scaled to full Portfolio A training.
- **Risks:** Fair hyperparameter budget; `MSCCNet` uses DCT features sensitive to resizing.

#### F6. Facial-Region Attribution & Lightweight XAI  (Jump: output framing)
- **Hypothesis:** Pairing localization masks with structured facial-part parsing (eyes, nose, mouth, skin, hair) and
  manipulation-cue summaries provides verifiable, faithful explanations addressing the survey's XAI gap (only 4 of 30
  Table VI entries are marked `Yes` for explicit XAI; 3 `No`, 23 `NR`).
- **Targets:** Survey XAI gap and `MMTT` attribution track (`ForgeryTalker` baseline: 73.67% IoU, 59.3 CIDEr).
- **Why it may differ from what failed:** Not previously tried in `sid-unet`.
- **Kill test:** Parked until F1–F4 deliver a strong, calibrated localization backbone.
- **Cost if it passes:** Facial-parsing post-processor or `MMTT` fine-tuning run.
- **Risks:** Post-hoc text can hallucinate forensic cues unless strictly grounded in predicted masks.

### Recommended portfolio

1. **First session (no training):** **F1** (zero-shot baseline audit across `Dolos` + `OpenForensics` + authentic faces)
   plus **F2** (inference-only detect–crop–localize kill test on `OpenForensics`).
2. **Next (after F1 diagnoses the real bottleneck):** Fund **F3** (cross-generator robustness) and **F4** (authentic-face
   gating).
3. **Architecture refine (`F5`)** gets budget only after the benchmark protocol and baseline rows are fixed; **F6** stays
   parked until localization is solid.

---

## 5. Not Checked & Decisions for the Owner

### Not checked
- Direct download / checksum verification of `DDL-I` on ModelScope (`DDLteam/DDL_dataset`), `MMTT` official release
  links, and `SEED` mask completeness (only paper/repo metadata checked via web search on `2026-12-28`).
- Exact per-cell cross-dataset numbers in `MoNFAP` Table III (`OFV2`/`FFIW` → `Manual-Fake`) and `OmniFD` Table 5
  (`PBCA`/`IINC` on `FF++`/`FMLD`/`ForgeryNet`) — PDFs were not downloaded or parsed locally for those tables.
- Legal/license terms for mirroring `Dolos` (`CC BY-NC-SA 4.0`) or `OpenForensics` (`Academic purpose only`) on Hugging
  Face (assume **private** repos unless verified otherwise).
- Near-duplicate / identity overlap between `CelebA-HQ`/`FFHQ` splits across `Dolos`, `GenFace`, `MMTT`, `DDL-I`, and
  existing `HiFi_IFDL` training data.

### Decisions needed from the owner
1. **Which dataset portfolio to adopt first?** **Portfolio A** (`DDL-I` + `Dolos` + `OpenForensics` + authentic split),
   **Portfolio B** (faster zero-friction pilot: `Dolos` + `OpenForensics` + `FFHQ-FM` + existing 36-face set), or
   **Portfolio C** (add `MMTT`/`SEED`)?
2. **Mirroring & configs:** Approve mirroring the chosen eval splits as **private** Hugging Face datasets (respecting
   non-commercial/academic terms) and adding `configs/cross-eval/Face-MIL-v1-protocol.yaml` plus exact upstream configs
   (`dolos_4x4.yaml`, `openforensics.yaml`, `ddl_i.yaml`)?
3. **First GPU session:** Approve funding **F1** (zero-shot audit) and **F2** (detect–crop–localize kill test on
   `OpenForensics`) before any training run?
