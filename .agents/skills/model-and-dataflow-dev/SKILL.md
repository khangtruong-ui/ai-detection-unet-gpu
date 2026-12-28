---
name: model-and-dataflow-dev
description: >-
  Implementation runbook for integrating new models from research papers and
  modifying dataset/data-flow pipelines in ai-detection-unet-gpu. Use when
  adding a new architecture under sid_unet/models/, wiring build_model and
  experiment configs, or adding filtering conditions, sampling logic, masks,
  or transforms in sid_unet/dataset/.
---

# Model Integration & Data-Flow Modification Guide

Use this runbook when integrating a model from a paper or modifying dataset pipelines in `ai-detection-unet-gpu`.

## Part A: Integrating a New Model from a Paper

### 1. Implement the Architecture (`sid_unet/models/<model_name>.py`)
- Follow the repository's forward/output conventions:
  - Input: RGB tensor `(B, 3, H, W)` (document clearly whether `[0, 1]` unnormalized or ImageNet-normalized inputs are expected, and set `data.normalize` accordingly in the YAML config).
  - Output: Segmentation logits `(B, 1, H, W)` (or dict/tuple compatible with `Trainer` when returning auxiliary classification logits, multi-scale deep supervision outputs, or custom auxiliary losses). Check `sid_unet/training/trainer.py` for how model outputs and custom losses are unpacked.
- **Pretrained Weight Integrity**:
  - When integrating a paper with official pretrained weights (Hugging Face Hub, direct URL, or Google Drive), load them cleanly with caching and support `allow_random_init: false` by default so silent random initialization never masks a broken download or mismatched state dict.
  - Log missing/unexpected keys clearly when loading checkpoints.
- **DDP & Device Safety**:
  - Register all module buffers in `__init__` (never call `self.register_buffer(...)` lazily inside `forward()`).
  - Ensure all dynamically constructed tensors in `forward()` inherit `device=x.device` and appropriate `dtype`.

### 2. Wire Factory & Exports
- Register the model name/aliases and config kwargs inside `build_model()` in `sid_unet/models/unet.py`.
- Export public classes and constants from `sid_unet/models/__init__.py`.
- If the model supports direct pretrained cross-evaluation without a local `--checkpoint`, verify compatibility with `sid_unet/cross_eval.py`'s `--model-configs` checkpoint/pretrained inference path.

### 3. Add Configs, Dependencies & Docs
- Create experiment YAML config(s) under `configs/experiments/<model_name>/` (e.g., `default.yaml`) with verified `data.image_size`, `data.normalize`, `model.*`, `loss.*`, and `training.*` settings.
- Add any new packages to `pyproject.toml` (under an appropriate `[project.optional-dependencies]` extra and `all`; lazy-import in code).
- Document architecture details, weight sources, and run commands in `configs/experiments/README.md` and (for complex integrations) a dedicated doc in `docs/`.

### 4. Verify with Tests
- Create `tests/test_<model_name>.py` covering:
  - `build_model(config)` construction from the real YAML config (with `allow_random_init=True` or mocked weights for offline/fast unit tests).
  - Forward pass output shapes, dtype, and finiteness.
  - Backward pass / gradient flow to all intended trainable parameters (and confirming frozen parameters remain frozen).
  - Checkpoint save/reload parity if custom state-dict logic is used.

### Field notes: making a model smaller (`docs/specialist_compression.md`, Dec 2026)
- Try the cheap levers first: TTA off, then input size, then 8-bit weight storage (`scripts/compress_quant.py`). On the
  DINOv3 specialist they beat every network cut (fewer blocks, narrower MLPs, ViT-B / S+ / ConvNeXt students).
- Screens of 1,500 steps rank warm-started cuts, not from-scratch students (those are still climbing).
- A loss that stays flat with a near-zero spread of predictions **between images** is collapse: full fine-tuning of
  DINOv3 ConvNeXt-Small did that at backbone rate 1e-4 and trained at 2e-5. A synthetic two-image overfit did not show
  it; probe with real training batches.
- Distilling from a large teacher online doubled step time on a T4 and did not help ViT-B at 1,500 steps.

---

## Part B: Modifying Data Flows & Dataset Conditions

Key files:
- `sid_unet/dataset/loader.py` — Dataset wrappers (streaming `IterableDataset` & map-style `Dataset`), `PDLDataLoader` (`parquet-dataset-loader`), `CUDAPrefetcher`, balanced domain sampling, split resolution, and dataset filtering.
- `sid_unet/dataset/mask_utils.py` — Mask synthesis and binarization rules (`label 0 -> all zeros`, `label 1 -> all ones`, `label 2 -> binarized GT mask`, 2-column image/mask inference).
- `sid_unet/dataset/transforms.py` — Synchronized image/mask augmentations (resize, crop, flip, JPEG compression, normalization).

### Checklist for Data-Flow Changes
1. **Make conditions config-driven**: Expose new filters, domain weights, augmentation toggles, or split rules via `config.data.*` with backward-compatible defaults so existing configs and tests do not break.
2. **Preserve both streaming and non-streaming modes**: Check whether your condition applies to `IterableDataset` (`streaming: true`), map-style `Dataset` (`streaming: false`), and `parquet-dataset-loader` (`PDLDataLoader`) paths—do not silently break one path while updating another.
3. **Preserve 2-column & 3-class taxonomy compatibility**: Ensure datasets like `KhangTruong/IMD2020`, `saberzl/SID_Set`, `KhangTruong/Casia-v2.0-Fake`, and `KhangTruong/Tampered-Images-Combined-Dataset-Fake` (`MVSS-v1-protocol`) retain accurate label/mask mapping and per-dataset metadata columns (`dataset`, `method`, etc.).
4. **Watch throughput & worker safety**:
   - Avoid pickling issues across `DataLoader` multiprocessing workers (use top-level functions/classes).
   - Avoid heavy per-sample host work that causes 0%/100% GPU starvation.
   - Ensure filtering conditions handle empty/small splits gracefully without infinite loops.
5. **Add tests**: Update or add tests in `tests/test_dataset.py`, `tests/test_balanced_domain_sampling.py`, `tests/test_transforms.py`, `tests/test_mask_utils.py`, or a dedicated `tests/test_<feature>.py` covering edge cases (missing columns, truncated images, streaming vs. map-style, and filter match/non-match behavior).
