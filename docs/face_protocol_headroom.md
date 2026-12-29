# Face protocols: which published metrics can we beat? (2026-12-29)

Follow-up to [the human-face brainstorm](brainstorm/2026-12-28-human-faces-pivot.md): published numbers were checked
against the papers, and each open protocol was probed with a short fine-tune on one Colab T4.

<!-- VERDICT -->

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

<!-- RESULTS -->

## Corrections to the brainstorm note

| Note said | Checked |
|---|---|
| DeCLIP 4×4 matrix, `LDM`-trained row 49.1 / 29.7 / 13.6 / 9.5 | **Transposed.** DeCLIP Tables 4-5 give the LDM-trained row as 49.1 / 43.7 / 42.6 / 55.5 (test LDM / Repaint-P2 / LaMa / Pluralistic). The other rows are only in a figure and were not checked |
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
