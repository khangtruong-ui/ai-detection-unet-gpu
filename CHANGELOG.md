# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased] - 2027-01-01

### Added
- False alarms on unedited pictures in every evaluation (`authentic_flagged_rate`, `authentic_any_region_rate`, `authentic_marked_area`) and `configs/cross-eval/authentic-false-alarms.yaml`.
- `scripts/audit_mix.py`: what a `train_specialist.py` data mix actually puts in a batch.
- `SID_GPU=none` CPU mode in the Modal launcher, and a CI workflow template (`scripts/ci/tests.yml`).
- `docs/repo_review_2027-01-01.md`.

### Fixed
- Tests that failed on a clean install or started real training jobs; `opencv-python-headless` declared for `sam3-distil`.

## 2026-12-21

### Added
- **FOCAL v5 diverse tamper-mix adaptation (`scripts/build_focal_mix.py`, `sid_unet/training/trainer.py`, `sid_unet/train.py`, `sid_unet/models/focal.py`, `configs/experiments/focal/focal_v5_mix_*.yaml`, `docs/focal_v5_diverse_mix_adaptation.md`)**
  - Re-baselined FOCAL v4 on the repaired `Tampered-Images-Combined-Dataset-Fake` (14 sub-datasets, 1,660 samples): **`0.4397` IoU** (PR #40 reported `0.4474` on the old 15-sub-dataset benchmark).
  - Added `training.init_from` (weights-only warm start; fresh optimizer/scheduler/epoch/best-score) via `Trainer.init_weights_from_checkpoint`.
  - Added `scripts/build_focal_mix.py` (CASIA-v2.0 + DEAL300K + DEFACTO-84k mix, leak-free vs. the cross-test), `scripts/wise_ft.py`, `scripts/model_soup.py`.
  - Added optional zero-init `feature_residual_decoder` for FOCAL hybrid mode (negative result at this scale; off by default).
  - `KhangTruong/focal-v5-diverse-mix`: one-pass mix fine-tune of v4 -> **`0.4458` IoU / `0.5010` F1 / `0.8204` AUROC** (+0.0061 / +0.0076 / +0.0091), 10/14 sub-datasets improved. Eight further variants (LR sweep, HRNet stage4, ViT LoRA, relaxed refiner caps, feature decoder, soups) documented as negative/neutral.
  - Added `tests/test_init_from_warm_start.py` and `tests/test_feature_residual_decoder.py`.

- **FOCAL v4 Native-1024 Manifold Adaptation & Self-Border k-NN Memory Bank (`sid_unet/models/focal.py`, `sid_unet/models/unet.py`, `sid_unet/dataset/transforms.py`, `configs/experiments/focal/focal_v4_manifold_casia.yaml`, `docs/focal_v4_manifold_casia_adaptation.md`, `tests/test_focal_v4_innovations.py`)**:
  - Restored ViT-Large native **`1024×1024`** input resolution (`64×64` tokens, eliminating 2D positional embedding & `14×14` window distortion from `768×768`) paired with `vit_tap_cluster_size=64`.
  - Added per-image shift-gated dead-channel-guarded **`ShiftGatedAdaBN`** (`hrnet_adabn_lambda=0.16`, `hrnet_adabn_shift_floor=0.38`, `hrnet_adabn_shift_scale=0.25`, `running_var > 1e-5` guard) for HRNet `stage4`.
  - Added compact-grid vectorized **Markov Affinity Graph Diffusion** (`_build_affinity_matrix`, `_diffuse_logits_on_graph`, `affinity_diff_beta=0.35`, `tau=0.08`, `steps=2`), detached **1D Otsu Valley Logit Calibration** (`_apply_otsu_calibration`, `otsu_cal_alpha=0.45`), and orthogonal zero-bias **`PreNeckForensicProjector`** (`preneck_proj_dim=256`, `preneck_ortho_weight=0.10`, `preneck_contrastive_weight=0.50`) plus `adapter_ortho_weight=0.05`.
  - Upgraded `ImageRelativeClusterRefiner` with non-local affinity-graph feature propagation (`refiner_use_affinity_prop`), fixed SRM high-frequency energy descriptors (`refiner_use_srm_desc`), and **Intra-Image Self-Border k-NN Memory Bank** descriptors (`refiner_use_border_knn_desc`, `_border_knn_descriptors`).
  - Added opt-in curriculum augmentations `JointMaskZoomCrop` and `JointSoftBoundaryFeather` in `sid_unet/dataset/transforms.py`.
  - Trained `focal_v4_manifold_casia` for 3 epochs on `KhangTruong/Casia-v2.0-Fake` (`0.22%` trainable params, `0` backbone params) followed by WiSE-FT (`α=0.65` with `KhangTruong/focal-v3-multitap-casia`), lifting the official 1,676-sample `MVSS-v1-protocol.yaml` Mean IoU from **`0.4304`** (`v3`, PR #40) / `0.4131` (PR #35) / `0.3503` (`KhangTruong/FOCAL`) to **`0.4474`** (`[0.4270, 0.4679]`, `+0.0170` IoU, `0.5005` F1, `0.8734` Pixel Acc, `0.4907` Loss), with large gains on `SAGI-D` (`+0.0896`), `IMD2020_RealLife` (`+0.0881`), `Coverage` (`+0.0682`), `NIST16` (`+0.0517`), `CASIA_V2` (`+0.0243`), `CocoGlide` (`+0.0194`), `IMD2020` (`+0.0131`), and `OpenSDID_Flux.1` (`+0.0108`). Published weights and reports to [`KhangTruong/focal-v4-manifold-casia`](https://huggingface.co/KhangTruong/focal-v4-manifold-casia).
  - Added 8 unit/integration tests in `tests/test_focal_v4_innovations.py`.

- **FOCAL v3 Multi-Tap Pre-Neck, Polarity-Aware & Separability-Gated CASIA-v2.0 Adaptation (`sid_unet/models/focal.py`, `sid_unet/models/unet.py`, `configs/experiments/focal/focal_v3_multitap_casia.yaml`, `docs/focal_v3_multitap_casia_adaptation.md`, `tests/test_focal_v3_multitap_polarity.py`)**:
  - Added `ImageEncoderViT.forward_with_taps()` / `FOCALViTNet.forward_with_taps()` and `vit_feature_taps` (`[22, 23]`) with `dual_logit` clustering at compact `vit_tap_cluster_size=48` and learnable `tap_logit_weights`.
  - Added flip-equivariant `clustering_mode="kmeans_robust"`, `cluster_polarity_mode` (`"minority"`, `"border_aware"`, `"learned"` via antisymmetric `ClusterPolarityHead`), `BranchBalancedSpatialAdapter` (`feature_adapter_type="branch_balanced"`) with `0.5/0.5` per-branch prior drift anchoring, and `refiner_sep_gate_tau`, `refiner_zero_mean_bias_weight`, and `refiner_ortho_weight` regularization for `ImageRelativeClusterRefiner`.
  - Trained `focal_v3_multitap_casia` for 4 epochs on `KhangTruong/Casia-v2.0-Fake` (`222,872 / 337,046,492 = 0.07%` trainable params, `0` trainable backbone params), lifting `MVSS-v1-protocol.yaml` (`1,676` samples, `--samples-per-dataset 120`) from `0.3503` IoU / `0.4155` F1 / `0.7759` AUROC (`KhangTruong/FOCAL`) and `0.4131` IoU / `0.4647` F1 / `0.8049` AUROC (PR #35) to **`0.4304` IoU / `0.4856` F1 / `0.8248` AUROC** (`HiFi_IFDL +0.1221` IoU, `CocoGlide +0.0599` IoU, `OpenSDID_SD1.5 +0.0330` IoU over PR #35) without catastrophic forgetting, and published weights + reports to [`KhangTruong/focal-v3-multitap-casia`](https://huggingface.co/KhangTruong/focal-v3-multitap-casia).
  - Added 5 unit/integration tests in `tests/test_focal_v3_multitap_polarity.py` and companion `clustering_polarity_diagnostic` in `nn-toolbox`.

## [Unreleased] - 2026-11-26

### Added
- **Automatic GPU-Saturating Batch Size Inference (`batch_size: -1`) (`sid_unet/utils/memory.py`, `sid_unet/dataset/loader.py`, `sid_unet/train.py`, `sid_unet/training/trainer.py`, `sid_unet/evaluate.py`, `sid_unet/cross_eval.py`, `configs/cross-eval/MVSS-v1-protocol.yaml`, `docs/auto_batch_size_inference.md`)**:
  - Added `is_auto_batch_size()`, `is_auto_batch_size_config()`, and `infer_optimal_batch_size()` using exponential doubling + bounded binary search to saturate GPU VRAM safely (`75%` train / `78%` eval target, including `CUDAPrefetcher` and optimizer state reserves) plus host-RAM concurrency guardrails (`_get_available_host_ram_bytes()`).
  - Added `SIDMapDataset.close()`, explicit dataset/prefetcher teardown between checkpoints in `evaluate.py` / `cross_eval.py`, and PyArrow + Linux `malloc_trim(0)` cleanup in `clear_memory_cache()`.
  - Preserved `-1` intent through `resolve_batch_size()` via `_auto_infer_batch_size` and wired automatic batch size inference into `Trainer`, `evaluate_single_checkpoint`, and per-model `evaluate_checkpoint_on_config` in `sid-cross-eval`.
  - Updated `configs/cross-eval/MVSS-v1-protocol.yaml` to `batch_size: -1` and re-evaluated `KhangTruong/FOCAL` (`batch_size=36`, IoU `0.2333`, F1 `0.2944`, AUROC `0.7230`) and `KhangTruong/PIM` (`batch_size=9`, IoU `0.1675`, F1 `0.2019`, AUROC `0.7176`) across all 17,929 `MVSS-v1` samples, pushing updated reports to both HF Hub repositories.
- **Tests (`tests/test_memory.py`, `tests/test_cross_eval.py`, `tests/test_checkpoint_sync.py`, `tests/test_config.py`, `tests/test_postprocessing.py`, `tests/test_metrics.py`)**:
  - Added unit and integration tests covering `batch_size: -1` detection, train/eval exponential+binary probing, CUDA model differentiation, `Trainer` / `sid-eval` / `sid-cross-eval` `-1` resolution, `sid-pull` directory resolution, `process_batch_binary_np` parity, `precomputed_auroc` deduplication, and `AsyncPostProcessPipeline` sync parity / error propagation.
- **GPU Utilization & Post-Processing Pipeline Optimization (`sid_unet/postprocessing.py`, `sid_unet/metrics/segmentation.py`, `sid_unet/evaluate.py`, `sid_unet/cross_eval.py`, `docs/auto_batch_size_inference.md`)**:
  - Vectorized `MaskPostProcessor` with native-device thresholding, single contiguous `uint8` D2H/H2D transfers, pure-`uint8` morphological helpers (`_remove_small_components_u8`, `_fill_mask_holes_u8`, `_apply_morphology_u8`), and an empty-mask fast path.
  - Added `AsyncPostProcessPipeline` to overlap CPU morphological post-processing, tracker updates, and sample collection concurrently with GPU forward passes in `sid-eval` and `sid-cross-eval` (reducing `FOCAL HRNet` `bs=36` steady-state batch latency by `29.7%` from `584.0 ms` to `410.6 ms` on RTX 3060 Ti).
  - Added `precomputed_auroc` support to `compute_binary_metrics_batch()` and `SegmentationMetricTracker.update()` and reused `raw_auroc` / `sam_auroc` across downstream evaluation trackers to eliminate redundant threshold-free ROC-AUC pixel sorts.

### Fixed
- **Eliminated Stray `outputs/RUN/default` Checkpoints on `sid-pull` (`sid_unet/checkpoint_sync.py`)**:
  - Removed the legacy copy block in `pull_checkpoint()` that duplicated every pulled `.pt` checkpoint into `outputs/RUN/default/checkpoints/`.
  - Added `_resolve_repo_output_dir()` to resolve target directories from local experiment configs, remote `config.yaml` `project.output_dir`, or `outputs/RUN/<repo_name>` instead of `outputs/RUN/default`.

## [Unreleased] - 2026-11-25

### Added
- **FOCAL PR #34 / #35 Cross-Dataset Failure Forensic Report ([`docs/focal_pr34_pr35_cross_dataset_failure_forensic_report.md`](docs/focal_pr34_pr35_cross_dataset_failure_forensic_report.md))**:
  - Audited pretrained `FOCAL_ViT_weights.pth`, `FOCAL_HRNet_weights.pth`, PR #34 (`focal-vit-hrnet-hybrid-casia`), PR #35 (`focal-v2-image-relative-casia`), and the 36-shard `MVSS-v1-protocol` benchmark (`17,929` samples) via layer-wise split-half CV probing, spectral weight/BatchNorm analysis, causal ablation, and companion [`khangtruong-ui/nn-toolbox#1`](https://github.com/khangtruong-ui/nn-toolbox/pull/1).
  - Documented the ViT `blocks[23] -> neck[0..3]` OOD bottleneck, HRNet `stage4.2.branches.0.{1,2,3}` subnormal collapse (`5.605e-45`) & 292-BN covariate shift, `ImageRelativeClusterRefiner` rank-1 collapse (`cos=-0.9942`) & negative OOD bias (`-0.205`), `SpatialCrossScaleAdapter` `2.09x` HRNet RMS asymmetry, `CocoGlide`/`HiFi_IFDL` polarity inversion, and `TGIF2_flux1dev` blank PNG masks (`1,986/1,986`).
- **Regression Tests (`tests/test_focal_forensic_audit_fixes.py`)**:
  - Added 5 regression tests covering continuous AUROC preservation through post-processing/SAM thresholding, single-class binary AUROC fast-path parity, `GroupNorm` gamma anchoring under `cluster_refiner_l2_weight`, and per-sample batch-independent `_ensure_raw_rgb`.

### Fixed
- **Continuous AUROC Preservation Under Post-Processing & Single-Class Binary Parity (`sid_unet/metrics/segmentation.py`, `sid_unet/evaluate.py`, `sid_unet/cross_eval.py`)**:
  - Forwarded continuous `mask_logits` as `score_masks` to `post_seg_tracker`, binary `sam_seg_tracker`, and `both_seg_tracker` so post-processing no longer overwrites threshold-free ROC-AUC with binary balanced accuracy (fixing `-0.1067` / `-0.1130` drops on MVSS-v1), while recording `binary_auroc` alongside continuous `auroc`.
  - Fixed `compute_binary_metrics_batch` single-class (`n_pos == 0` / `n_neg == 0`) binary AUROC fast-path to match `compute_binary_auroc_batch`.
- **Normalization Scale Anchor & Per-Sample RGB Normalization (`sid_unet/models/focal.py`, `docs/focal_v2_image_relative_casia_adaptation.md`)**:
  - Anchored 1D normalization scales (`GroupNorm`/`BatchNorm`/`LayerNorm`) in `cluster_refiner_l2_weight` toward `1.0` (`(p - 1.0)^2`) instead of `0.0`.
  - Updated `FOCAL._ensure_raw_rgb()` to normalize per-sample rather than across an entire batch, and corrected the `tta_hflip` feature-averaging note in `docs/focal_v2_image_relative_casia_adaptation.md`.

## [Unreleased] - 2026-11-22

### Added
- **FOCAL v2 Domain-Invariant Image-Relative Dual-Backbone Adaptation (`sid_unet/models/focal.py`, `sid_unet/models/unet.py`, `configs/experiments/focal/focal_vit_hrnet_image_relative_casia.yaml`)**:
  - Added `SpatialCrossScaleAdapter` (`feature_adapter_type: "spatial"`) with `1x1 -> depthwise 3x3 -> dilated depthwise 3x3 (d=2) -> zero-init 1x1` residual refinement.
  - Added `ImageRelativeClusterRefiner` (`cluster_refiner_type: "image_relative"`) and `_DilatedResBlock` operating purely on rotation- and domain-invariant clustering/geometric statistics (10 channels single-branch or 24 channels multi-branch) with zero-init `(raw_bias, raw_scale)` output.
  - Added `vit_input_size` (e.g., `768`), `tta_hflip`, `multi_branch_logit_fusion` (`branch_logit_weights`), `cluster_residual_scale_gain`, `clustering_mode: "soft_kmeans"` (with diagnostic verification), and `contrastive_boundary_ratio` boundary-aware MyInfoNCE sampling.
  - Added `tests/test_focal_v2_image_relative.py` (6 unit/integration tests covering mathematical channel-rotation invariance, `SpatialCrossScaleAdapter` zero-init identity, multi-branch fusion, `tta_hflip`, and `build_model` config wiring) and `docs/focal_v2_image_relative_casia_adaptation.md`.

### Fixed
- **Multi-GPU `DataParallel` & DDP Training/Eval Stability**:
  - Added `_SIDDataParallel(nn.DataParallel)` in `sid_unet/training/trainer.py` to preserve non-tensor scalar/boolean batch metadata (`skip_mask_loss`) during `gather()`.
  - Reduced vector `raw_prior_anchor` across GPU replicas with `.mean()` in `sid_unet/losses/auxiliary.py` (`SIDTotalLoss`).
  - Updated `reduce_dict()` in `sid_unet/utils/distributed.py` to skip non-numeric metadata (`filter_zero_positive_mode`, booleans) instead of crashing DDP reduction.
  - Froze unused `fused_fc` / `domain_fc` heads in `hybrid`/`contrastive` modes and aligned `_anchor_neck` / `_anchor_hrnet_stage4` devices in `sid_unet/models/focal.py` for multi-GPU `DataParallel` and DDP compatibility.

## [Unreleased] - 2026-11-20

### Added
- **FOCAL Dual-Backbone Clustering-Anchored Hybrid Adaptation (`sid_unet.models.focal`, `sid_unet.models.unet`, `sid_unet.losses.auxiliary`, `configs/experiments/focal/focal_vit_hrnet_hybrid_casia.yaml`, `docs/focal_hybrid_casia_adaptation.md`, `tests/test_focal_hybrid_and_dual_anchor.py`)**:
  - Added `ClusterResidualRefiner` and `finetune_mode="hybrid"` in `FOCAL` combining image-relative `MyInfoNCE` + detached clustering prior logits with a zero-initialized, tanh-bounded (`cluster_residual_max_scale`) spatial residual refiner (`detach_refiner_feats`, `cluster_refiner_l2_weight`), preserving exact bit-identical step-0 parity with unsupervised clustering.
  - Added `learnable_fusion_scale: bool = False` in `DualBackboneFusionModule` (`concat` mode) and fixed `prior_anchor_weight` for dual-backbone setups by anchoring `secondary_net` necks, `secondary_net.stage4` (`_anchor_secondary_hrnet_stage4`), and `feature_adapter` parameters via `_forward_vit_base_no_grad()` and `_forward_hrnet_with_stage4_no_grad()`.
  - Enabled `"hybrid"` alignment loss routing in `SIDTotalLoss` (`sid_unet/losses/auxiliary.py`) and wired all new kwargs in `build_model()`.
  - Trained `focal_vit_hrnet_hybrid_casia` for 3 epochs on `KhangTruong/Casia-v2.0-Fake` (`357,669 / 337,176,103` = `0.11%` trainable params, `0` backbone params trainable), improving `configs/cross-eval/MVSS-v1-protocol.yaml` (`--samples-per-dataset 120`, 1,676 samples) IoU from `0.3502` (`KhangTruong/FOCAL`) to **`0.3980`** (F1 `0.4584`, AUROC `0.7153`, Pixel Acc `0.8584`, Loss `0.5357` vs `0.8735`) without catastrophic forgetting, and published weights + cross-eval artifacts to [`KhangTruong/focal-vit-hrnet-hybrid-casia`](https://huggingface.co/KhangTruong/focal-vit-hrnet-hybrid-casia).
  - Added 6 unit/integration tests in `tests/test_focal_hybrid_and_dual_anchor.py`.
- **DetectiveSAMv2 Integration & Anti-Forgetting CASIA-v2.0 Adaptation (`sid_unet.models.detective_sam_v2`, `sid_unet.models.unet`, `sid_unet.models.__init__`, `configs/experiments/sam2/detective_sam_v2*.yaml`, `pyproject.toml`, `tests/test_detective_sam_v2.py`)**:
  - Integrated `Gertlek/DetectiveSAMv2` (`SAM2.1-Hiera-Large` + `StreamEvidenceBuilder` + `SpatialCrossAttentionSharedAdapter` + `TransformerEvidenceMaskAdapter`) into `build_model()`, `UNet.from_checkpoint()`, and `sid_unet.models`, reproducing upstream demo IoU (`0.8592` / `0.8748` / `0.8448`) and adding `sam2>=1.1.0` to `pyproject.toml`.
  - Implemented sum-normalized L2-SP starting-point anchor regularization (`compute_l2sp_loss`, `0.5 * sum((p - anchor)^2)`), selective `trainable_modules` gating, and multi-scale supervision hooks (`SIDTotalLoss.prior_anchor_penalty`), plus a WiSE-FT (`alpha=0.5`) adapted checkpoint published to [`KhangTruong/detective-sam-v2-casia`](https://huggingface.co/KhangTruong/detective-sam-v2-casia).
  - Added `--samples-per-dataset` stratified sub-dataset sampling to `SIDMapDataset`, `create_eval_dataloader()`, and `sid-cross-eval`, plus `PRETRAINED_SELF_RESOLVING_MODELS` registration for `detective_sam_v2` so `sid-cross-eval --model-configs` resolves directly from Hugging Face without local checkpoints.
  - Added 7 unit/integration tests in `tests/test_detective_sam_v2.py` and documented both configs in `configs/experiments/README.md`.

## [Unreleased] - 2026-11-19

### Added
- **ForensicMoE v2 (Multi-Scale Feature-Pyramid MoE & Random JPEG Augmentation) (`sid_unet.models.forensic_moe`, `sid_unet.models.sparsevit`, `sid_unet.models.trufor`, `sid_unet.models.unet`, `sid_unet.dataset.transforms`, `configs/experiments/moe/forensic_moe_v2.yaml`)**:
  - Exposed `return_features: bool = False` in `SparseViT` (`h8`, `lff` taps) and `TruFor` (`h4`, `h8`, `h16`, `h32`, `dncnn` taps) with zero extra backbone compute and full backward compatibility with `return_dict=True` contracts and existing checkpoints.
  - Added `ForensicMoEv2` and `ForensicMoEv2Gate` (`6,656,561` trainable params, `3.42%` of the `194.4M` ensemble) combining a Multi-Scale Cross-Expert Attention Router (`H/16 -> H/4`), an Uncertainty/Disagreement Gate $g_{\text{unc}}(x, y)$ (`bias = -1.5`), and a zero-initialized Top-Down Multi-Scale Residual FPN Decoder (`H/32 -> H/16 -> H/8 -> H/4 -> H`) operating strictly on frozen forensic features with mild residual L2 regularization (`1e-4`).
  - Added `JointRandomJPEGCompression` (`QF 65–100`) to `sid_unet/dataset/transforms.py` and wired `random_jpeg` / `jpeg_qf_min` / `jpeg_qf_max` into `get_transforms()`.
  - Added `configs/experiments/moe/forensic_moe_v2.yaml` (`epochs=20`, `lr=2e-4`, `weight_decay=0.01`, `batch_size=32`, `grad_accum=2`, `0.4*BCE + 0.4*Dice + 0.2*Focal(gamma=2.0)`, `bf16`), updated `build_model()` / `UNet.from_checkpoint()` auto-detection, and added unit/integration tests in `tests/test_forensic_moe.py` and `tests/test_transforms.py`.

### Fixed
- **TorchAO FP8 Inference `128x128` Blockwise Collision & `in_features == 1` Weight-Only Fix (`sid_unet.utils.precision`, `tests/test_fp8_precision.py`, `docs/fp8_and_ci_metrics.md`)**:
  - Fixed `AssertionError: input_tensor must be 1x128 scaled` during `sid-cross-eval` / `prepare_model_for_fp8_inference()` on `ForensicMoE` / `ForensicMoEv2` / `TruFor` (stage-2 `128x128` `nn.Linear` layers): TorchAO's default `PerTensor()` granularity produces `block_size=[128, 128]` on `(128, 128)` weights, triggering `_is_128_128_scaled()` in `torchao.float8.inference`. Routed `(128, 128)` `nn.Linear` layers to `Float8DynamicActivationFloat8WeightConfig(granularity=PerRow())` under `bfloat16` (falling back to `Float8WeightOnlyConfig()` otherwise) and `in_features == 1` weight-only layers to `Float8WeightOnlyConfig(granularity=PerTensor())`.
- **SparseViT / ForensicMoE cuDNN `bfloat16` Depthwise Conv2d Engine Failure & Native BF16 Detection (`sid_unet.models.sparsevit`, `sid_unet.utils.precision`, `sid_unet.utils.compatibility`, `sid_unet.utils.memory`, `sid_unet.training.trainer`, `sid_unet.models.noise_rag`, `sid_unet.models.sam2`, `sid_unet.models.sam3_qlora`)**:
  - Added `.contiguous()` in `SparseViT` `_DWConv.forward()` and `SABlock.forward()` (`sid_unet/models/sparsevit.py`) so token-to-spatial reshapes emit contiguous NCHW tensors rather than transposed NHWC views, fixing `RuntimeError: GET was unable to find an engine to execute this computation` in cuDNN depthwise `Conv2d` under `bfloat16` autocast.
  - Added `is_bf16_supported()` in `sid_unet/utils/precision.py` using `torch.cuda.is_bf16_supported(including_emulation=False)` (with SM >= 8.0 fallback) and routed precision resolution, compatibility checks, auto-batch probing, Trainer, Noise-RAG, SAM2, and SAM3 QLoRA through it so pre-Ampere GPUs (e.g. Tesla T4 SM 7.5) cleanly select native `fp16` instead of emulated `bf16`.
  - Added regression tests in `tests/test_forensic_moe.py` and `tests/test_fp8_precision.py`, and updated `docs/fp8_and_ci_metrics.md`.

## [Unreleased] - 2026-11-17

### Added & Updated
- **FOCAL Domain-Split (4-Class / 4-Cluster) & Dual-Backbone Fusion (`sid_unet.models.focal`, `sid_unet.dataset.loader`, `sid_unet.training.trainer`, `sid_unet.models.unet`, `configs/experiments/focal/*.yaml`)**:
  - **Domain-Split 4-Class / 4-Cluster Finetuning (`domain_split_mode=True`)**:
    - Added `dataset_source` column support in `process_raw_sample()` (`sid_unet/dataset/loader.py`) and tensorized `domain_ids` forwarding in `Trainer._step_batch_train()` for `KhangTruong/IMD2020-CASIAv2-Joint` (`"casia"` and `"imd2020"`).
    - Splits training targets/clusters into 4 domain-specific classes (`0: casia_pristine`, `1: casia_tampered`, `2: imd_pristine`, `3: imd_tampered`) across both Mode 1A Supervised (`FOCALSupervisedHead` 4-channel + 4-class CE + collapsed binary loss) and Mode 1B Contrastive (`domain_prototypes` 4-cluster InfoNCE + 4-class SupCon + intra-image `MyInfoNCE`), while collapsing strictly to 2 classes (`pristine` vs `tampered`) at inference via exact log-sum-exp without requiring `dataset_source`.
    - Added 4 domain-split YAML configs (2 per existing backbone): `focal_hrnet_domain_split.yaml`, `focal_hrnet_contrastive_domain_split.yaml`, `focal_vit_domain_split.yaml`, and `focal_vit_contrastive_domain_split.yaml`.
  - **Independent Dual-Backbone Fusion (`secondary_backbone`, `freeze_primary_backbone=True`)**:
    - Added support for pairing a frozen primary FOCAL backbone (`hrnet` or `vit`) with an independent secondary backbone (`vit`, `hrnet`, or `timm:*` via `SecondaryTimmBackbone`) using `DualBackboneFusionModule` (`"concat"`, `"proj_concat"`, `"zero_gated"`) and configurable spatial alignment (`"primary"` or `"max"`).
    - Preserves frozen primary weights and `BatchNorm2d` running statistics across `train(True)` and `set_backbone_trainable()`, and provides `focal_hrnet_vit_fusion.yaml` and `focal_vit_hrnet_fusion_contrastive.yaml`.
  - **Documentation & Tests**:
    - Added `docs/focal_domain_split_and_dual_backbone.md`, updated `configs/experiments/README.md`, and added `tests/test_focal_domain_split_and_fusion.py`.
- **MSCCNet Integration (`sid_unet.models.msccnet`, `sid_unet.models.unet`, `configs/experiments/msccnet/*.yaml`)**:
  - Added pure-PyTorch `MSCCNet` (ACM TOMM 2025, `miaoct/MSCCNet`) featuring dilated ResNet-50/101 (`outstride=8`, `use_stem=True`) backbone, image-level `MSCCClassifier` branch, multi-level feature bottlenecks, and `MSCCModule` (2D `MultiSpectralDCTLayer` with dynamic resolution interpolation, frequency-residual `decoder_map`, `MSCCGCN`, and spectral attention fusion).
  - Supports ImageNet-pretrained `resnet50_v1c` / `resnet101_v1c` initialization and explicit `checkpoint_path` loading (since official upstream repo does not release task-trained MSCCNet checkpoints).
- **OmniFD Integration (`sid_unet.models.omnifd`, `sid_unet.models.unet`, `configs/experiments/omnifd/*.yaml`, `pyproject.toml`)**:
  - Added pure-PyTorch `OmniFD` (arXiv:2512.01128, `haotianll/OmniFD`) featuring `SwinTransformerOmni` (`SwinTransformer3D` for Swin-T / Swin-S / Swin-B), Perceiver-style `InteractionNeck`, `OmniFDImageClsHead`, and `OmniFDSpatialHead` without requiring `mmcv`/`mmengine`/`mmpretrain`.
  - Auto-downloads official pretrained checkpoints from Google Drive via `gdown` (`omnifd_swin-t_50k_forgerynet`, `omnifd_swin-s_50k_forgerynet`, `omnifd_swin-s_20k_ff_spatial`, `omnifd_swin-s_20k_fmld_spatial`, etc.) and supports local/HF Hub paths.
- **Detailed 8-Column PDF Inference Reporting (`sid_unet.utils.plotting`, `sid_unet.illustration`, `scripts/infer_msccnet_omnifd_pdf.py`)**:
  - Implemented `plot_detailed_inference_pdf()` producing a multi-page PDF with an executive summary page (models/weights table, aggregate metrics table, bar chart) followed by 8-column visual & quantitative breakdowns (Input Image, Ground Truth, Prob Heatmap, Binary Pred, Aux/Spectral/Post Map, Overlay, Error Map, Detection Score & Pixel Probability Histogram).
  - Updated `sid-illu` (`sid_unet.illustration`) to handle `dict` and `tuple` model outputs and emit detailed 8-column PDF reports (`--pdf` enabled by default).
- **Strict Zero-Random-Init Policy & Hugging Face Domain Evaluation (`sid_unet.models.msccnet`, `sid_unet.models.omnifd`, `sid_unet.models.unet`, `scripts/build_face_domain_dataset.py`, `scripts/infer_msccnet_omnifd_pdf.py`)**:
  - Enforced `allow_random_init=False` by default on both `MSCCNet` and `OmniFD` so uninitialized heads raise `ValueError`/`RuntimeError` unless explicitly opted in for training (`configs/experiments/msccnet/*.yaml`). Added `hf_repo` checkpoint resolution to `MSCCNet`.
  - Built and published [KhangTruong/face-forgery-domain-eval](https://huggingface.co/datasets/KhangTruong/face-forgery-domain-eval) (`36` human-face images across `model1_in_domain`, `model2_in_domain`, and `out_of_domain` splits using FaceForensics++ C23, `nielsr/CelebA-faces`, and Celeb-DF-v2).
  - Updated `plot_detailed_inference_pdf()` in `sid_unet/utils/plotting.py` with a dedicated Page 2 Domain Breakdown table (`Mean IoU`, `Dice/F1`, `Tampered F1`, `Pixel Acc`, `Image Cls ACC`), aligned OmniFD evaluation resolutions (`224x224` / `299x299`), and regenerated `docs/msccnet_omnifd_domain_metrics.json` & `docs/msccnet_omnifd_inference_report.pdf` under strict zero-random-init weights.
- **Documentation & Tests**:
  - Added `docs/msccnet_and_omnifd_integration.md`, generated `docs/msccnet_omnifd_domain_metrics.json` and `docs/msccnet_omnifd_inference_report.pdf`, updated `README.md` and `configs/experiments/README.md`, and added `tests/test_msccnet.py` (strict zero-random-init guards), `tests/test_omnifd.py`, and PDF coverage in `tests/test_illustrations.py`.

## [Unreleased] - 2026-11-16

### Added & Fixed
- **FOCAL Strategy B Prior-Preserving PEFT Model Surgery (`sid_unet.models.focal`, `sid_unet.models.mask_clip`, `sid_unet.models.unet`, `sid_unet.losses.auxiliary`, `sid_unet.training.trainer`, `sid_unet.utils.precision`, `configs/experiments/focal/*.yaml`)**:
  - **ViT PEFT Surgery (LoRA / DoRA + Selective Neck)**: Reused `SurgicalLoRALinear` (`use_dora: true` default) on configurable `lora_block_scope` (`"late_and_global"` = `[5, 11, 17, 18..23]`, `"last_k"`, `"global_only"`, `"all"`, or explicit list) and `lora_target_modules` (`["qkv", "proj"]`, optional `lin1`/`lin2`), while permanently locking `patch_embed`, `pos_embed`, `rel_pos_h/w`, `SAMBlock` norms, and unadapted blocks (<1% backbone trainable params). Added `train_neck` selective projection tuning.
  - **HRNet Stage-Wise & BN-Locked Surgery**: Added `hrnet_trainable_stages` (e.g., `["stage4"]`, `["none"]`), `freeze_backbone_bn` keeping frozen `BatchNorm2d` layers in `.eval()` with `requires_grad=False` across `model.train()` and `Trainer.train_epoch()`, and zero-initialized residual `FeatureAdapter`.
  - **Safe `set_backbone_trainable()` & `train()` Invariant**: Maintained authoritative `_surgical_backbone_param_names` mask so `freeze_backbone_epochs` transitions (Epoch 1 -> Epoch 2) never leak frozen base weights or BN running stats.
  - **Prior-Anchoring & Optimizer Parameter Groups**: Added memory-efficient `prior_anchor_weight` (using adapter-bypass without duplicating 303M ViT blocks) and `neck_l2_anchor_weight` integrated into `SIDTotalLoss` (`prior_anchor_loss`), plus `FOCAL.get_param_groups()` separating `head`, `lora` (with `lora_lr_multiplier` & `lora_weight_decay`), and `neck`/`backbone_partial` (with `neck_lr_multiplier`).
  - **Checkpoint Round-Trip, Merging & TorchAO FP8 Safety**: Preserved strict load-before-surgery initialization order, auto-detected PEFT/adapter checkpoints in `UNet.from_checkpoint()` and `FOCAL._load_pretrained()`, implemented lossless `FOCAL.merge_peft_weights()` (`LoRA` and `DoRA`), excluded `.base_linear` children from TorchAO `Float8Linear` / FP8 quantization in `fp8_linear_module_filter()` and `prepare_model_for_fp8_inference()`, and logged startup surgery summaries + `val_cluster_separability`.
  - **L4 GPU-Optimized `512x512` Batch Sizes**: Tuned `configs/experiments/focal/*.yaml` (`focal_vit.yaml`, `focal_vit_peft.yaml`, `focal_vit_contrastive.yaml`, `focal_vit_contrastive_peft.yaml` -> `batch_size: 8`; `focal_hrnet.yaml`, `focal_hrnet_peft.yaml` -> `batch_size: 32`; `focal_hrnet_contrastive.yaml`, `focal_hrnet_contrastive_peft.yaml` -> `batch_size: 128`) to maximize NVIDIA L4 (22.5 GiB) utilization without OOM.
  - **Tests**: Added `tests/test_focal_strategy_b.py` covering all Strategy B acceptance criteria.
- **`sid-tail` TQDM Carriage-Return Stream Fix (`sid_unet.tail`, `sid_unet.process_manager`, `sid_unet.tui`, `tests/test_tail.py`)**:
  - Opened log files with `newline=""` in `sid_unet.tail` so Python universal newlines no longer convert TQDM `\r` updates into vertical `\n` line spam.
  - Shared `collapse_line_carriage_returns` in `sid_unet.process_manager` and added stateful `_StreamLineRenderer` + `_collapse_log_lines` in `sid_unet.tail` for clean initial `-n` lines, TTY `\r\x1b[K` in-place updates, and collapsed non-TTY progress rendering.
  - Added regression tests in `tests/test_tail.py`.

- **FOCAL Strategy 1 Finetuning Alignment (`sid_unet.models.focal`, `sid_unet.losses.auxiliary`, `sid_unet.training.trainer`, `configs/experiments/focal/*.yaml`)**:
  - **Preprocessing & Resolution Alignment**: Added explicit `data.normalize: false` and `[512, 512]` forensic resolution across all `configs/experiments/focal/*.yaml` configs; added `force_vit_1024` flag (default `False`) to eliminate wasted `256->1024` ViT upsampling and fixed 3D `F.interpolate(..., mode="linear")` in `SAMAttention._get_rel_pos` for native non-1024 ViT resolutions.
  - **Mode 1A (Supervised Finetuning)**: Implemented `FOCALSupervisedHead` (residual progressive upsampling decoder) with strict train/eval parity (`finetune_mode: "supervised"`, `use_clustering: false`), strict `self.net` pretrained loading (`decoder.*` exempted), differential backbone LR (`backbone_lr` / `backbone_lr_multiplier`), backbone freeze warmup (`freeze_backbone_epochs`), and edge-aware supervision (`edge_weight: 0.5`).
  - **Mode 1B (Image-Relative Contrastive Finetuning)**: Implemented per-image Soft Contrastive Learning (`MyInfoNCE` via `FOCAL.compute_contrastive_loss`) with stratified spatial token subsampling (`contrastive_sample_size`), zero-loss safe handling for pure-pristine / pure-tampered images, `self.fc` decoupling, and `SIDTotalLoss` `skip_mask_loss` support alongside `Trainer` `gt_masks` forwarding.
  - **Pristine-Image Safety & Reporting Consistency**: Added `cluster_separability_threshold` (`1 - cos(c0, c1)`) and optional `aux_pristine_gate` in `FOCAL._cluster_features_with_stats`, and surfaced `filter_zero_positive`, `macro_f1`, and `auroc` consistently across `Trainer.validate`, `evaluate`, `cross_eval`, and `sid_unet.utils.report`.
  - **Auto Precision & Configs**: Enabled `mixed_precision: "auto"` / `precision: "auto"` across `focal_hrnet.yaml`, `focal_vit.yaml`, `focal_hrnet_contrastive.yaml`, and `focal_vit_contrastive.yaml`.
  - **Tests**: Added `tests/test_focal_strategy1.py` and updated `tests/test_config.py` for dict-returning models (`FOCAL`, `PIM`, `NoiseRAGPrototypeV1`).

## [Unreleased] - 2026-11-15

### Added
- **Native FP8 / BF8 (`float8_e4m3fn` / `e4m3`) Precision Subsystem (`sid_unet.utils.precision`)**:
  - Added `resolve_precision_spec`, `check_fp8_compatibility`, `is_fp8_supported`, `prepare_model_for_fp8_training`, and `prepare_model_for_fp8_inference`.
  - Configured `training.mixed_precision: "auto"` and `training.fp8_all_parameters: true` by default in `DEFAULT_CONFIG` and `configs/experiments/noise_rag/noise_rag_prototype_v1.yaml` (resolving to native `float8_e4m3fn` when SM >= 8.9 GPU is available, cleanly falling back to `bf16` / `fp16` on older GPUs and `fp32` on CPU).
  - Exposed `--precision` / `--mixed-precision` across `sid-train`, `sid-eval`, `sid-cross-eval`, and `sid-predict`.
  - Added native `float8_e4m3fn` + `torch._scaled_mm` vector DB similarity search in `ForensicVectorDBRetrieval` (`sid_unet.models.noise_rag`) for `memory_dtype="auto" | "fp8" | "bf8" | "e4m3"`.
  - Disabled `GradScaler` whenever active compute dtype is not `float16` (`bfloat16` / `fp8`).
- **95% Confidence Interval (CI) Metrics (`sid_unet.metrics.confidence`)**:
  - Added `OnlineVarianceTracker` (Welford/Chan parallel merge), `compute_mean_confidence_interval`, `compute_wilson_confidence_interval`, `compute_bootstrap_confidence_interval`, and `attach_ci_fields`.
  - Extended `SegmentationMetricTracker` (global, `*_positive`, `per_label`, `per_dataset`) and `ClassificationMetricTracker` (`aux_accuracy`, `aux_macro_f1`, `aux_auroc`) to emit `<metric>_ci_low`, `<metric>_ci_high`, `<metric>_ci_margin`, `<metric>_ci95_*`, `<metric>_std`, and `confidence_intervals`.
  - Updated `sid_unet.utils.report`, `Trainer`, and `cross_eval` summaries to render `[low, high] (±margin)` CI columns cleanly in Markdown/JSON reports.
- **Tests & Documentation**:
  - Added `tests/test_fp8_precision.py`, `tests/test_confidence_intervals.py`, and `docs/fp8_and_ci_metrics.md`.

## [Unreleased] - 2026-11-14

### Fixed
- **Cross-Evaluation Split Resolution & Preserved Error Reporting (`sid_unet.dataset.loader`)**:
  - Fixed candidate split fallback in `load_parquet_dataset` and `load_hf_dataset_robust`: when candidate splits are evaluated, the primary error from the requested split (e.g. `cross_test`) is preserved and re-raised upon failure, preventing misleading reports of `Split 'train' not found` when the requested split fails.
  - Implemented fail-fast re-raising for `ImportError` / `ModuleNotFoundError` during `load_parquet_dataset` and `load_parquet_or_hf_dataset`, ensuring missing dependencies (such as `aiohttp` for HTTP range streaming) are reported directly rather than swallowed and masked by subsequent split candidate attempts.
- **Hugging Face Streaming `IterableDataset` Fallback Detection in `SIDMapDataset`**:
  - Replaced flawed `if not hasattr(ds, "__getitem__"):` check with `if isinstance(ds, (IterableDataset, HFIterableDataset)) or not hasattr(ds, "__len__"):`. In modern Hugging Face `datasets` versions, `IterableDataset` implements `__getitem__` for slicing/taking, which prevented map-style dataset initialization from reloading in non-streaming mode and resulted in `TypeError: object of type 'IterableDataset' has no len()`.
  - Added robust `__len__` fallback in `SIDMapDataset` to handle `num_rows` and `max_samples` gracefully.
- **Added `aiohttp>=3.9.0` Dependency**:
  - Added `aiohttp>=3.9.0` to `dependencies` in `pyproject.toml` to satisfy `fsspec` HTTPFileSystem requirements when streaming remote Parquet datasets via `parquet-dataset-loader`.

## [Unreleased] - 2026-11-13

### Added
- **Automated Task-Aware Log Tail Utility (`sid-tail`)**:
  - Implemented `sid-tail` (`sid_unet.tail`) CLI tool for streaming log output with automatic termination detection upon task completion, unhandled exceptions, or process termination (replacing open-ended `tail -f`).
  - Automatic target resolution: inspects `.sid_processes/registry.json` to automatically resolve active tasks, log file paths, start offsets, and monitored PIDs.
  - Supports `--pid`, `--file`, `--lines` (`-n`), `--timeout`, `--poll-interval`, and `--quiet` flags.
  - Automatically handles tqdm carriage return (`\r`) progress bars.
  - Exits with status code 0 on clean completion and 1 on error/kill.
  - Added unit test suite in `tests/test_tail.py`.

### Changed
- **Cross-Evaluation Batch Size Optimization (`configs/cross-eval/MVSS-v1-protocol.yaml`)**:
  - Doubled evaluation batch size from 8 to 16 for `MVSS-v1-protocol.yaml`, improving GPU utilization and tensor parallelism across Tesla T4 while staying within the 15GB VRAM limit (PIM Swin uses ~7.6GB peak VRAM; FOCAL HRNet uses ~0.8GB peak VRAM).
- Updated detached process launch messages across `sid-cross-eval`, `sid-train`, and `sid-cache` to recommend `sid-tail` instead of `tail -f`.

### Fixed
- **Cross-Evaluation Evaluation Loop Memory Leaks & Host OOM Prevention**:
  - Bound system memory footprint in `sid_unet.cross_eval.evaluate_checkpoint_on_config()` by explicitly deleting `batch` references and calling `clear_memory_cache(device)` every 50 batches. Prevents unbounded PyTorch CUDA cache and Python heap accumulation during 1,000+ batch runs on memory-constrained environments.
  - Adjusted `configs/cross-eval/MVSS-v1-protocol.yaml` to set `pin_memory: false` and `num_workers: 2`, matching Colab 2-vCPU hardware limits and eliminating 2.5 GB of shared memory (`shmem-rss`) consumption.
- **Cross-Evaluation GPU Utilization Stabilization & Pipeline Optimization**:
  - **Asynchronous Background Prefetching (`sid_unet.dataset.loader.CUDAPrefetcher`)**: Upgraded prefetcher to use an asynchronous feeder thread and bounded `queue.Queue(maxsize=3)`. Concurrently decodes batches and transfers tensors across dedicated CUDA streams, eliminating Parquet streaming I/O stalls and dropping DataLoader wait latency from 0.18s–9.0s to 0.00s.
  - **OpenCV SIMD-Accelerated Post-Processing (`sid_unet.postprocessing`)**: Replaced Python SciPy morphology routines with SIMD-accelerated OpenCV equivalents (`cv2.connectedComponentsWithStats`, `cv2.floodFill`, and `cv2.morphologyEx` with `cv2.BORDER_CONSTANT`). Accelerated 8-sample 512x512 post-processing by 11.3x (from 0.586s down to 0.052s per batch), eliminating CPU-bound GPU starvation.
  - **Vectorized Metric Synchronization & $O(1)$ AUROC (`sid_unet.metrics.segmentation`)**: Formulated exact analytical $O(1)$ calculation for binary AUROC (`(recall + specificity) / 2.0`), avoiding CPU sorting loops. Batched tensor reductions (`torch.stack(...).detach().cpu().tolist()`) in `SegmentationMetricTracker.update`, cutting metric synchronization latency from 21ms to <1ms.
  - **Real-Time NVML Telemetry & TUI Monitor (`sid_unet.tui` & `sid_unet.utils.network`)**: Integrated microsecond `pynvml` GPU query with `nvidia-smi` fallback; added live GPU utilization indicator (`⚡ GPU: X%`) in `SIDTerminalUI` top banner; tracked single-device and multi-device peak VRAM and allocated memory in cross-evaluation reports.
  - **Master Cross-Evaluation Sync**: Generated full evaluation reports and heatmaps for `KhangTruong/FOCAL` and `KhangTruong/PIM` on `eval_mvss_v1_protocol`, synchronized to Hugging Face Hub via `sid-push`.
  - Added comprehensive audit report in `docs/cross_eval_gpu_utilization_optimization.md`.

## [Unreleased] - 2026-11-12

### Added
- **TUI Process Manager (`sid-tui` & `sid-top`)**:
  - Implemented a complete Terminal User Interface (`SIDTerminalUI`) built on standard Python `curses`, replacing static `tail -f .logs.txt` monitoring.
  - Interactive split-screen dashboard displaying real-time process list (PID, Command, Status, Elapsed Duration, RSS RAM) alongside live streaming log tail.
  - Real-time auto-follow mode (`f` key) for continuous streaming output of active processes.
  - Fullscreen log view (`Enter` or `l` key) with scrollback navigation (`Up`, `Down`, `PageUp`, `PageDown`, `Home`, `End`).
  - Terminated process lifecycle tracking: tracks `RUNNING`, `COMPLETED`, `KILLED`, and `EXCEPTION` states.
  - Exception & Traceback Inspector (`e` key): automatically scans log files from initial spawn offset, extracts Python unhandled tracebacks and error messages, and presents an interactive traceback view.
  - Process termination controls: kill targeted process (`k` key) with confirmation and graceful SIGINT/SIGTERM escalation to SIGKILL; kill all active background processes (`K` key).
  - Status filter cycling (`Tab` key): toggle between `ALL`, `RUNNING`, `EXCEPTION`, and `TERMINATED` views.
  - Terminated history cleanup (`c` key) to clear finished records from the registry.
  - CLI and non-interactive headless support: `sid-tui --list`, `sid-tui --status`, `sid-tui --logs <pid>`, `sid-tui --tail <pid>`, `sid-tui --kill <pid>`, `sid-tui --clear-history`, and `--no-tui` fallback for non-TTY environments.
- **Process Registry & Tracking Subsystem (`sid_unet.process_manager`)**:
  - Designed `ProcessRecord` dataclass tracking process metadata, arguments, status, exit codes, start offsets, and failure summaries.
  - Designed `ProcessRegistry` with thread-safe and process-safe file locking via `filelock.FileLock` on `.sid_processes/registry.lock`.
  - Implemented `inspect_log_for_termination` scanning process log streams for clean completion banners, SIGINT/KeyboardInterrupt, unhandled Python exceptions, and abnormal terminations.
  - Integrated automatic process registration in `sid-train`, `sid-cross-eval`, and `sid-cache` upon background detachment (`--detach`), storing process startup markers and printing navigation tips for `sid-tui`.
  - Integrated `sid-kill` process termination state synchronization with `ProcessRegistry`.
- **Focal & PIM Cross-Evaluation Mismatch Audit (`docs/cross_evaluation_focal_pim_mismatch_investigation.md`)**:
  - Investigated root causes of score mismatches on `master_cross_evaluation_report.md` between reported cross-eval scores and cataloged scores for `sid_focal_hrnet` and `sid_pim`.
  - Proved FOCAL inference head saturation: untrained 2D convolution head in `sid_unet/models/focal.py` produces unconditionally positive differences (`diff > 0.12`), driving sigmoid to 1.0 across 100% of pixels and explaining 0.9969 recall with 0.0069 specificity.
  - Proved input resolution and normalization mismatches: FOCAL expects $[0, 1]$ unnormalized inputs at $1024 \times 1024$; PIM expects $512 \times 512$ inputs for Swin window partitioning ($7 \times 7$), while cross-eval downscaled to $256 \times 256$ with ImageNet normalization $[-2.1, 2.6]$.
  - Proved evaluation metric discrepancies: FOCAL upstream evaluates macro-averaged F1 (including background pristine F1), while `sid_unet` evaluates binary foreground Dice; PIM upstream rewards pristine images with 1.0 IoU/F1 when clean, while `sid_unet` excludes zero-positive images (`filter_zero_positive=True`).
  - Identified catalog score semantic confusion: PIM `best_score: 0.852` represents AutoSplice 90 AUC (not IoU, not CASIA/MVSS); FOCAL `best_score: 0.824` represents validation Macro F1 mislabeled under `"val_iou"`.
  - Documented dataset domain shift (>55% generative diffusion images in `eval_mvss_v1_protocol` vs traditional splicing pretraining) and ground truth polarity inversion in NIST16.
  - Implemented automated empirical evidence test suite (`tests/test_focal_pim_mismatch_audit.py`) validating mathematical proofs and empirical bounds for all 5 identified mismatch root causes.
- **FOCAL Model Integration (HRNet & SAM ViT Backbones)**:
  - Integrated the complete FOCAL framework (Forensic Contrastive Clustering for Image Forgery Detection and Localization, ICCV 2023) from official repository `HighwayWu/FOCAL`.
  - Implemented self-contained `HRNet-W32` and `SAM ViT-Large` backbones with pure PyTorch `SAMBlock`, `MLPBlock`, and decomposed relative position embeddings.
  - Strict zero-fallback policy: `pretrained=False` raises an immediate `ValueError`; missing or failed weight loading raises an immediate `RuntimeError`. No dummy or fallback weights are permitted.
  - Hardcoded official pretrained weights from Hugging Face Hub `KhangTruong/FOCAL` (`FOCAL_HRNet_weights.pth` and `FOCAL_ViT_weights.pth`).
  - Added on-the-fly unsupervised k-means clustering mask prediction (`predict_mask_clustering`) and binary prediction helper (`predict_mask`).
  - Added experiment configuration files `configs/experiments/focal/focal_hrnet.yaml` and `configs/experiments/focal/focal_vit.yaml`.
  - Added test suite `tests/test_focal.py` verifying anti-fallback enforcement, genuine weight loading, forward and backward passes, output shapes and bounds, and `build_model` integration.
- **PIM Model Integration (Dual-Branch Swin Transformer & UPerHead)**:
  - Integrated the PIM architecture (Plug-and-Play Image Inpainting Localization Network, ICCV 2023) from official repository `ChenqiKONG/PIM`.
  - Implemented self-contained PyTorch `SwinTransformer` (visual feature stream) and `SwinTransformerMask` (causal-masked reconstruction feature stream).
  - Implemented frequency-sensitive local convolution enhancement (`FeatureLocalConv`) with device-agnostic buffer allocation and dynamic `FeatureFusion`.
  - Implemented multi-task `UPerHead` dense decoders producing forgery mask segmentation, edge boundary localization, and image reconstruction.
  - Strict zero-fallback policy: `pretrained=False` raises an immediate `ValueError`; missing or failed weight loading raises an immediate `RuntimeError`.
  - Hardcoded official pretrained weights from Hugging Face Hub `KhangTruong/PIM` (`ckpt.pth`).
  - Added experiment configuration file `configs/experiments/pim/pim.yaml`.
  - Added test suite `tests/test_pim.py` verifying anti-fallback enforcement, genuine weight loading, multi-task output heads, forward/backward passes, and `build_model` integration.
- **Core Architecture Wiring for FOCAL and PIM**:
  - Exported `FOCAL`, `FOCALHRNet`, `FOCALViT`, `PIM` and their default Hugging Face repository constants in `sid_unet.models`.
  - Wired `focal` and `pim` branches into `build_model` in `sid_unet.models.unet`.
  - Added state_dict key signature pattern matching for `focal` and `pim` checkpoints in `UNet.from_checkpoint`.
- **Hugging Face Hub Checkpoint Formatting & Cross-Evaluation**:
  - Reformatted Hugging Face repositories `KhangTruong/PIM` and `KhangTruong/FOCAL` to standard SID-UNet multi-version layouts containing `checkpoints/checkpoint_best.pt`, `checkpoints/checkpoint_latest.pt`, `config.yaml`, `manifest.json`, and versioned trees under `versions/v1/`, while preserving original `.pth` weights for backwards compatibility.
  - Upgraded weight loading modules in `FOCAL` and `PIM` to automatically unpack embedded `model_state_dict` dictionaries, handle `net.` and `module.` prefix variations, and resolve candidate checkpoint paths on Hugging Face Hub.
  - Upgraded `UNet.from_checkpoint` to auto-detect and instantiate `focal` (HRNet or ViT) and `pim` models directly from Hugging Face Hub IDs (`KhangTruong/FOCAL`, `KhangTruong/PIM`) or local checkpoint paths.
  - Upgraded `sid-pull` with automated experiment directory resolution matching `configs/experiments/<model>/<model>.yaml` destinations.
  - Verified end-to-end `sid-pull` and `sid-cross-eval` matrix evaluation across CASIA v2.0 benchmarks and synchronized master cross-evaluation reports and illustrations to remote model cards.

### Fixed
- **TUI TQDM Multi-Line Carriage Return Spreading (`sid-tui` & CLI logs)**:
  - Resolved issue where `tqdm` progress bar updates occupied a new line for every tick in `sid-tui` and CLI `--logs`, generating thousands of duplicate progress lines.
  - Implemented `collapse_line_carriage_returns()` in `sid_unet/tui.py` to accurately simulate terminal cursor carriage return (`\r`) overwriting within a single physical row.
  - Updated `read_process_logs()` to read with `newline=""`, preserving native `\r` and `\n` line separations and collapsing progress bar states to their latest visible representation.
  - Updated `print_process_logs(tail=True)` with unbuffered `newline=""` streaming to prevent carriage return translation in live follow mode.
  - Added automated unit test `test_read_process_logs_tqdm_carriage_returns` in `tests/test_tui_and_process_manager.py`.
- **Cross-Evaluation Unstable GPU Utilization & Pipeline Stalls**:
  - Diagnosed root causes of erratic, spiky GPU utilization (0% to 100%, 10% average) during cross-evaluation benchmarks (e.g. `MVSS-v1-protocol.yaml`). Confirmed adjusting batch size alone does not resolve the issue due to pipeline synchronization barriers and data starvation:
    1. **FOCAL Clustering Head CPU-GPU Synchronization Elimination**: Replaced the sequential, unvectorized per-image loop in `FOCAL._cluster_features()` with a fully vectorized, batched tensor implementation (`torch.bmm`, `torch.gather`, `torch.where`). Eliminated 136 synchronous CPU-GPU barriers (`cudaStreamSynchronize`) per batch, delivering an 11.72x speedup (from 90.39ms to 7.72ms per batch) while retaining numerical equivalence (error $< 3\times 10^{-6}$).
    2. **DataLoader I/O Starvation & Row-Group Boundary Buffering**: Upgraded `create_eval_dataloader()` in `sid_unet/dataset/loader.py` to forward `prefetch_factor = max(4, ...)` to `PDLDataLoader` and PyTorch `DataLoader`, and increased `max_cached_row_groups = max(4, ...)` in `SIDMapDataset`. Expanded batch prefetch capacity from 8 to 16-32 batches, preventing queue drainage and severe I/O stalls during Parquet boundary decompression.
    3. **Mask Post-Processor Thread Pool Churn**: Replaced per-batch `concurrent.futures.ThreadPoolExecutor` allocation and teardown in `MaskPostProcessor.process_batch()` with a persistent, pooled executor, eliminating OS thread creation overhead across thousands of evaluation batches.
- **Noise-RAG Vector Database No-Grad & Detached Alignment Loss**:
  - Enforced `requires_grad = False` and explicit `.detach()` on vector database keys (`db_keys`) and continuous labels (`db_labels`) in `ForensicVectorDBRetrieval.load_database`.
  - Enforced `target = target.detach().requires_grad_(False)` in `compute_alignment_loss` before computing `F.mse_loss`, ensuring surrogate representations and visual tokens do not backpropagate gradients into the frozen retrieved priors.
  - Added unit test `test_noise_rag_database_buffers_and_labels_no_grad` in `tests/test_noise_rag.py`.
- **Noise-RAG VRAM Hoarding & CUDA Out-Of-Memory Crash Elimination**:
  - Diagnosed and resolved massive VRAM hoarding in `NoiseRAGPrototypeV1` when retrieving from 1,000,000-vector databases (`mask_clip_db_mae.pt`):
    1. **PyTorch Attention Matrix Materialization**: PyTorch `nn.MultiheadAttention` defaults to `need_weights=True`, materializing a `[2, 8, 4096, 4096]` float32 attention matrix per block (~1.27 GB each, totaling ~9 GB across 7 attention blocks on 512x512 inputs). Passing `need_weights=False` enables native FlashAttention/SDPA, reducing memory to <100 MB.
    2. **Autograd Graph Tracking in Retrieval**: Wrapped database retrieval inside `with torch.no_grad():` and detached queries (`q.detach()`), preventing autograd from maintaining a 4.1 GB intermediate similarity graph across millions of keys.
    3. **Query Chunk Size Optimization**: Reduced retrieval chunk size from 2048 to 256, capping maximum temporary similarity matrix allocation to under 256 MB per chunk and reducing peak end-to-end forward+backward VRAM from >16 GB (CUDA OOM) to ~3.5 GB on 1M-entry databases.
    4. **Key Normalization Buffer**: Pre-computed and registered `db_keys_norm` buffer during database loading to eliminate redundant matrix normalizations during forward passes.
  - Added unit test `test_noise_rag_bounded_vram_and_attention_efficiency` in `tests/test_noise_rag.py`.
  - Updated assertion in `test_build_model_from_configs` to accommodate 1,000,000 target entries in `configs/experiments/mask_clip/mask-clip-db-mae.yaml`.

## [Unreleased] - 2026-11-11

### Added
- **XS-to-XR MSE Alignment Loss in `NoiseRAGPrototypeV1`**:
  - Implemented explicit MSE alignment loss enforcing surrogate representations (XS) and visual encoder tokens (XT) to align with retrieved forensic memory priors (XR) via detached targets (`XR.detach()`).
  - Added `"align_loss"` and `"xs_xr_loss"` to `NoiseRAGPrototypeV1` output dictionary and wired loss extraction into `SIDTotalLoss.forward()` and `build_loss()`.
  - Added `test_xs_to_xr_mse_loss` in `tests/test_noise_rag.py` verifying gradient propagation to visual encoder tokens and surrogate representations.
- **Vector Database Auto-Routing in `sid-train` (`--cached-hf-repo`)**:
  - Automatically detect when `--cached-hf-repo` points to a vector database repository (e.g. `KhangTruong/mask-clip-db-mae-cache`) or when training retrieval models like `noise-rag-prototype-v1`.
  - Resolve and download the vector database directly into `config.model.memory_path` via Hugging Face Hub (`hf_hub_download`), preventing accidental assignment to `config.data.cached_hf_repo` which previously generated 84-channel mock latent shards and triggered input shape mismatch crashes (`RuntimeError: Given groups=1, expected input to have 3 channels, but got 84 channels instead`).
  - Added CLI options `--memory-path`, `--cached-vector-db`, and `--vector-db` to `sid-train` for explicit vector DB path specification.
- **Chunked Token Querying in `ForensicVectorDBRetrieval`**:
  - Implemented token query chunking (default chunk size 2048) in `ForensicVectorDBRetrieval.forward`, avoiding peak VRAM spikes and out-of-memory errors when computing similarity against 100k vector database keys on dense feature maps ($H \times W = 4096$ tokens).
- **Hugging Face Hub Resolution & Multi-Path Fallback in `ForensicVectorDBRetrieval`**:
  - Enhanced `ForensicVectorDBRetrieval.load_database` to directly download vector database `.pt` files from Hugging Face Hub dataset repos (`org/repo_name`) and search local candidate locations (`outputs/cache/`, `outputs/dataset_cache/`).
- **Configurable Cross-Attention Mode in `NoiseRAGPrototypeV1`**:
  - Added configurable `cross_mode` ("recurrent" / "chained" vs "xs" / "surrogate") in `NoiseRAGPrototypeV1` and exposed it via `sid_unet.models.unet.build_model`.
- **Dictionary Model Output Compatibility Across Training, Evaluation, and Prediction**:
  - Handled dictionary model outputs (`outputs.get("mask_logits")`, `outputs.get("class_logits")`) in `Trainer._step_batch_train`, `Trainer._eval_batch_step`, `Trainer._check_and_auto_scale_batch_size`, `evaluate_single_checkpoint`, and `predict_image`, preventing `AttributeError: 'dict' object has no attribute 'detach'` / `'dim'`.
- **Validation in `create_cached_dataloaders`**:
  - Added explicit validation to raise an informative `ValueError` if `create_cached_dataloaders` receives a vector DB dataset repo containing `.pt` files without parquet latent shards, and set `default_channels` to `in_channels` for `noise-rag`.
- **Mask Byte Decoding Utility (`decode_mask_bytes`)**:
  - Implemented `decode_mask_bytes` in `sid_unet.dataset.mask_utils` (and exported in `sid_unet.dataset`) to decode raw mask image bytes (PNG, JPEG), bytearrays, BytesIO streams, HF dictionary structures, PIL Images, and numpy/PyTorch tensors into normalized float32 arrays with optional resizing and binarization thresholding.
- **Hugging Face Hub Vector Database Sync in `sid-cache`**:
  - Added synchronous vector database upload to Hugging Face Hub upon cache completion in `sid_unet.cache.cli` when `--cached-hf-repo` / `--push-to-hub` is provided, along with clean manager termination.
- **Vector DB Auto-Restoration in `UNet.from_checkpoint`**:
  - Added automatic detection and restoration of sibling `mask_clip_db_mae.pt` / `vector_db.pt` into the model's `retrieval` module in `sid_unet.models.unet.from_checkpoint`.
- **Extended Test Suite for Noise-RAG and Vector DB Caching**:
  - Added unit tests for `decode_mask_bytes` in `tests/test_mask_utils.py` covering PNG decoding, resizing, continuous vs thresholded decoding, and edge cases.
  - Added comprehensive integration tests in `tests/test_noise_rag.py` (22 tests) verifying vector DB extraction with encoded PNG mask bytes, `ForensicVectorMemory` continuous patch label storage and consolidation, `ForensicVectorDBRetrieval` fallback and loaded modes, chunked token querying, HF Hub download resolution, `UNet.from_checkpoint` roundtrip restoration, combined `mse+entropy` alignment loss gradient flow, full `MaskCLIP.extract_pre_tvca_features` tap, configurable cross-attention modes, `sid-train` vector DB routing, rejection of vector DB in `create_cached_dataloaders`, `sid-eval` and `sid-cross-eval` with dict outputs, and `sid-cache` vector DB CLI execution.

### Fixed
- **Learning Rate Parsing Bug in `Trainer`**:
  - Fixed `Trainer.__init__` and `Trainer.resume_from_checkpoint` which only checked `config.training.get("learning_rate")`, silently ignoring `config.training.lr` and falling back to default `0.001` (10x higher than configured `lr: 0.0001`). Both `learning_rate` and `lr` keys are now checked with proper precedence.
- **Model Collapse & Class Imbalance in `noise_rag_prototype_v1.yaml`**:
  - Replaced unweighted `"combined"` loss with `"bce_dice"` (`pos_weight: 3.0`, `bce_weight: 0.2`, `dice_weight: 0.8`), resolving prediction collapse where the model predicted all-negative logits (IoU = 0.0000) on datasets like CASIA v2.0 with sparse tampered regions (< 5% of pixels).
  - Scaled base batch size to 2 with `gradient_accumulation_steps: 2` to eliminate initial CUDA OOM candidate probing on 22 GB GPUs.
- **`RuntimeError` Input Channel Mismatch When Passing `--cached-hf-repo` to `sid-train`**:
  - Fixed bug in `.logs.txt` where passing `--cached-hf-repo KhangTruong/mask-clip-db-mae-cache` caused `create_cached_dataloaders` to synthesize 84-channel mock latent shards for `NoisePrint++` (17-layer DnCNN expecting 3-channel RGB). The vector DB repo is now cleanly routed to download into `config.model.memory_path` while retaining standard RGB image loading.
- **`UnboundLocalError` on `logger` in `train_single_run`**:
  - Initialized module logger at entry of `train_single_run` in `sid_unet/train.py`.
- **`AttributeError: 'dict' object has no attribute 'detach'` in Trainer Evaluation**:
  - Extracted tensor logits from dict outputs during training and validation steps in `sid_unet/training/trainer.py`.
- **`sid-cache` Vector DB Mask Decoding Import Error**:
  - Resolved `ImportError: cannot import name 'decode_mask_bytes'` when executing `sid-cache` with `mask-clip-db-mae.yaml`.
- **MaskCLIP Experiment Config Validation**:
  - Added `loss` configuration section to `configs/experiments/mask_clip/mask-clip-db-mae.yaml`, resolving `AttributeError: Configuration has no attribute 'edge_weight'` in `test_all_mask_clip_yaml_configs`.

## [0.1.4] - 2026-11-06

### Added
- **Vectorized GPU Evaluation Metrics & AUROC Calculation**:
  - Implemented `compute_binary_metrics_batch` and `compute_binary_auroc_batch` in `sid_unet.metrics.segmentation` computing IoU, Dice/F1, AUROC (via vectorized sort and mid-ranks), Accuracy, Precision, Recall, and Specificity in parallel on GPU tensor memory, eliminating CPU detachment bottlenecks and GPU idle stalls.
  - Refactored `SegmentationMetricTracker.update` to use batch-parallel metric computation with vectorized per-label and per-dataset statistics aggregation.
- **Asynchronous CUDA Memory Prefetcher (`CUDAPrefetcher`)**:
  - Implemented `CUDAPrefetcher` in `sid_unet.dataset.loader` to stream pinned tensor batches from host memory to GPU on a dedicated asynchronous CUDA stream, overlapping data transfer with forward model execution across validation, evaluation, and cross-evaluation loops.
- **Multi-Threaded Mask Post-Processing**:
  - Accelerated `MaskPostProcessor.process_batch` with `ThreadPoolExecutor` parallelization for morphological operations across CPU threads, and implemented a tensor binarization fast path on GPU when post-processing is disabled.
- **Master Cross-Evaluation Upload Support in `sid-push`**:
  - Enhanced `find_local_checkpoint_artifacts` in `sid_unet.checkpoint_sync` to automatically discover master cross-evaluation reports, JSON matrices, logs, and illustrations (`outputs/cross_evaluation/*`, `cross_eval_reports/*`).
  - Updated `push_checkpoint` to upload master cross-evaluation artifacts to Hugging Face Hub under both active root `cross_evaluation/` and versioned `versions/{version}/cross_evaluation/`.
  - Updated `generate_model_card_content` to render master evaluation matrices and updated repository layout in the generated `README.md`.

### Fixed
- **Validation & Cross-Eval GPU Utilization Fluctuations**:
  - Resolved GPU utilization drops to 0% during validation and cross-evaluation by vectorizing metric calculation on device, wrapping evaluation loaders with `CUDAPrefetcher`, and running inference under `torch.inference_mode()` with mixed precision (`torch.amp.autocast`).
- **Bottleneck Warning Timing During Initial Training Warmup**:
  - Updated `Trainer.train_epoch` to only record steps in `BottleneckDetector` after step 2 of the first epoch (`step_in_epoch > 2` when `epoch == start_epoch`), preventing false acute data stall warnings during initial worker startup and PyArrow cache initialization.
- **Periodic Checkpoint Timer Epoch Reset**:
  - Added `reset_periodic_timer()` to `CheckpointManager` and invoked it at the start of each epoch in `Trainer.train()`, ensuring periodic save intervals reset cleanly at epoch boundaries and preventing timer leakage from previous epochs.
- **Probing Safe Batch Size Failure (Detective SAM)**:
  - Expanded `is_oom_error` to catch `torch.AcceleratorError` and CUDA driver/device constraint errors (`invalid argument`, `too many resources requested for launch`, `cuda error`).
  - Enabled graceful fallback in `find_optimal_batch_size` when large candidate batch sizes trigger accelerator/kernel exceptions.
  - Added batch chunking (`max_chunk = 16`) to `DetectiveSAM._extract_sam2_features` to protect SAM2 Hiera vision encoder against SDPA attention dimension overflow on large candidate batches.

## [0.1.3] - 2026-11-05

### Added
- **Per-Dataset Breakdown on Multi-Benchmark Datasets (`--dataset-filter`)**:
  - Implemented multi-benchmark slicing in `sid_unet.metrics.segmentation.SegmentationMetricTracker` via `compute_per_dataset()` and `per_dataset_metrics` property, accumulating IoU, Dice/F1, AUROC, Pixel Accuracy, Precision, Recall, Specificity, and sample count for each constituent sub-dataset.
  - Forwarded `dataset` and `method` metadata from `process_raw_sample` through batch collation and into metric trackers across `sid_unet.cross_eval` and `sid_unet.evaluate`.
  - Added dedicated **Per-Dataset Breakdown (Multi-Benchmark Slicing)** tables to Markdown and JSON evaluation reports (`generate_checkpoint_cross_eval_report`, `generate_master_cross_evaluation_report`, and `generate_evaluation_report`).
  - Added optional `--dataset-filter` / `--sub-dataset` CLI argument to isolate and evaluate specific sub-datasets (e.g. `--dataset-filter CASIA_V2` or `--dataset-filter CocoGlide`).
- **MVSS-v1 Cross-Testing Protocol Configuration (`MVSS-v1-protocol.yaml`)**:
  - Added `MVSS-v1-protocol.yaml` in `configs/cross-eval/` targeting the multi-generator tampering benchmark `KhangTruong/Tampered-Images-Combined-Dataset-Fake`.
  - Configures `eval_split: "cross_test"` with standard resolution `[256, 256]`, combined BCE + Dice loss, and morphological post-processing.
  - Added flexible alias path expansion in `sid_unet.cross_eval.expand_config_patterns` resolving bare filenames and mapping legacy `cross-test/` paths to `configs/cross-eval/`.
- **Binary Fake/Tampered Dataset Mask Extraction**:
  - Implemented `is_mask_provided()` helper in `sid_unet.dataset.mask_utils` and updated `process_sample_mask()` to preserve localized ground truth tampering masks when `label == 1` and a mask is present.
  - Preserves backwards compatibility for 3-class `saberzl/SID_Set` fully synthetic images where `mask_input` is `None` (synthesizing an all-ones mask).
  - Updated `process_raw_sample()` in `sid_unet.dataset.loader` to map binary fake samples with partial masks ($0 < \text{mask\_sum} < \text{total\_pixels}$) to label `2` (tampered) in the 3-class classification taxonomy.
  - Updated `sid_unet.cache.manager` fast-path to avoid replacing localized tampering masks with blank masks when `raw_mask` is provided on label 1.
  - Added comprehensive test coverage in `tests/test_metrics.py`, `tests/test_mask_utils.py`, and `tests/test_cross_eval.py`.

### Removed
- **Removed Deprecated `cross-test/` Folder**:
  - Cleaned up temporary `cross-test/` and `configs/cross-test/` folders in favor of standard repository path `configs/cross-eval/MVSS-v1-protocol.yaml`.
- **Configurable DataLoader Batch Timeout (`timeout` / `dataloader_timeout`)**:
  - Propagated `data.timeout` and `data.dataloader_timeout` (defaulting to 300.0s) to `PDLDataLoader` across `create_dataloaders()` (for both `train_loader` and `val_loader`) and `create_eval_dataloader()`.
  - Prevents premature 60.0s `TimeoutError` during initial cold-cache Parquet downloads and heavy remote streaming pipelines.
  - Added unit test coverage in `tests/test_parquet_loader_integration.py` (`test_pdl_dataloader_timeout_configuration`).

## [0.1.2] - 2026-11-02

### Added
- **Background Detachment for `sid-cache` and `sid-cross-eval`**:
  - Implemented terminal detachment (`--detach`, default `True`) for both `sid-cache` and `sid-cross-eval`, matching the detachment behavior of `sid-train`.
  - Spawns background worker process logging standard output and standard error continuously to `.logs.txt` (or custom `--log-file`).
  - Added foreground attached execution via `--no-detach`, `--foreground`, and `-f`.
  - Added comprehensive test coverage in `tests/test_detach.py` for detachment lifecycle, child arguments, and log headers across all CLIs.
- **Default `--delete-on-update` for `sid-cache`**:
  - Made `--delete-on-update` (and aliases `--delete-local-on-upload`, `--delete-on-upload`) enabled by default (`True`) in `sid-cache` and `DatasetCacheManager` / `AsyncHubUploader`.
  - Automatically deletes local Parquet shards once uploaded to Hugging Face Hub to conserve local disk space.
  - Added `--no-delete-on-update`, `--no-delete-local-on-upload`, and `--keep-local` flags to preserve local shard files.

### Changed
- **Experiment Configs Migration from `COCO-inpainted` to `DEAL300K-30K`**:
  - Switched all 37 experiment configuration files in `configs/experiments/` from `KhangTruong/COCO-inpainted` to `KhangTruong/DEAL300K-30K`.
  - Updated dataset references and descriptions in `configs/experiments/README.md` and related architecture documentation.
  - Updated `tests/test_config.py` to validate `KhangTruong/DEAL300K-30K` as an approved dataset.
- **Cross-Evaluation Config Renaming (`base.yaml` -> `coco-inpainted.yaml`)**:
  - Renamed `configs/cross-eval/base.yaml` to `configs/cross-eval/coco-inpainted.yaml` to explicitly reflect its target evaluation benchmark (`KhangTruong/COCO-inpainted`).
  - Updated project identifier from `eval_base` to `eval_coco_inpainted`.
  - Added transparent backwards compatibility in `sid_unet.utils.config.load_config` and `sid_unet.cross_eval.expand_config_patterns` to resolve `configs/cross-eval/base.yaml` seamlessly to `coco-inpainted.yaml`.

## [0.1.0] - 2026-11-01

### Fixed
- **Multi-GPU Distributed Training Hang & SAM 2 Download Race Condition (`.logs.txt`)**:
  - Fixed the root cause of the indefinite hang following the final line in `.logs.txt`: concurrent DDP ranks raced to clone the SAM 2 repository and download the ~900MB SAM 2 weights directly into identical file paths without locks, atomic renaming, or rank barriers. Rank 1 encountered incomplete/corrupted weights and stalled/crashed, causing Rank 0 to hang indefinitely waiting for collective NCCL broadcast in `DistributedDataParallel(...)`.
  - Implemented cross-process file locks via `filelock.FileLock` and unique per-process temporary cloning paths (`/tmp/sam2_clone_{pid}_{timestamp}`) in `_ensure_sam2_available()`.
  - Implemented atomic download with file locking, size validation (>10MB), and `dist.barrier()` synchronization across ranks in `_download_checkpoint()`.
  - Updated device resolution in `SAM2ImageEncoder.__init__` to properly resolve to `cuda:{get_local_rank()}` in distributed modes, ensuring each rank initializes on its dedicated GPU device.
- **Multi-GPU Cross-Evaluation (`sid-cross-eval`) Robustness**:
  - Added parameter and buffer device reconciliation in `sid_unet/cross_eval.py` prior to wrapping models in `torch.nn.DataParallel`.
  - Added small-batch handling in `eval_single_batch()`: automatically falls back to single-device evaluation (`model.module`) whenever `batch_size < num_gpus` to prevent empty micro-batch tensor dimension errors on secondary GPUs.
  - Filtered non-tensor kwargs (e.g. Python string lists such as `img_ids`) when invoking `DataParallel`, preventing scatter type errors across GPUs.
  - Added automatic model name detection for `iml` (`IMLMaskformer`) in `UNet.from_checkpoint()` based on `pixel_module.` and `transformer_decoder.` keys in `state_dict`.
  - Added test suite in `tests/test_kaggle_multigpu_and_buffer_fixes.py` verifying multi-GPU `DataParallel` cross-evaluation, small-batch fallback, non-tensor kwarg handling, and concurrent download safety.
- **DistributedDataParallel CPU Buffer Synchronization Failure (`.logs.txt`)**:
  - Fixed `RuntimeError: No backend type associated with device type cpu` in `sid_unet/models/iml_maskformer.py` occurring during DDP buffer synchronization over the NCCL backend.
  - Resolved root cause where `SinusoidPositionEmbeddings2D` lazily generated positional embeddings on CPU during the forward pass and called `register_buffer()` dynamically on Rank 0 during memory batch size probing, causing buffer registry asymmetry between ranks.
  - Eagerly pre-computes and registers `position_embeddings` in `__init__`, allowing proper recursive movement to CUDA (`cuda:0`, `cuda:1`) upon model initialization.
  - Prohibited dynamic buffer registration during `forward()`; dynamic spatial shapes are computed purely functional on `x.device` without modifying module `_buffers`.
  - Added pre-DDP buffer device reconciliation in `sid_unet/training/trainer.py` to ensure all registered buffers and parameters reside strictly on `self.device` prior to DDP wrapping and after batch size probing.

- **Kaggle Multi-GPU Acceleration for Cross-Evaluation (`sid-cross-eval`)**:
  - Upgraded `sid-cross-eval` (`sid_unet/cross_eval.py`) to automatically detect Kaggle multi-GPU runtime environments via `is_kaggle_environment()`.
  - Enables `torch.nn.DataParallel` across all available GPUs (e.g. 2x Tesla T4) by default on Kaggle, partitioning batches evenly across devices and doubling evaluation throughput.
  - Added CLI flags `--data-parallel` / `--no-data-parallel` and `--device-ids` to give users full control over device selection.
  - Added real-time multi-device hardware utilization tracking, reporting per-GPU peak VRAM and allocated memory in evaluation summaries and master reports.
  - Extended multi-device support to single checkpoint evaluation (`sid_unet/evaluate.py`).

### Fixed
- **IML MaskFormer Official SAM 2.1 Hiera Vision Backbone Integration**:
  - Resolved silent fallback to dummy weights (`Could not load official SAM2 trunk. Falling back to lightweight dummy trunk`) in `sid_unet/models/iml_maskformer.py`.
  - Implemented `_ensure_sam2_available(repo_dir)` to automatically detect Meta's SAM 2 repository/package or clone it into target directories without colliding with pre-existing checkpoint files.
  - Enforced strict loading when `use_dummy=False`: silent dummy fallback is completely forbidden, raising an explicit `RuntimeError` if official weights cannot be instantiated.
  - Forwarded `sam2_repo`, `config_path`, `checkpoint_path`, and `device` parameters from `IMLMaskformer` through `PixelModule` and `PixelEncoder` down to `SAM2ImageEncoder`.
  - Added input device alignment in `SAM2ImageEncoder.forward` to ensure incoming image tensors match vision trunk parameters across mixed-precision and distributed settings.
  - Added `hydra-core>=1.3.2`, `omegaconf>=2.3.0`, and `iopath>=0.1.10` to `pyproject.toml` base dependencies, `iml` optional dependency group, and `all`.
  - Added unit and regression tests in `tests/test_iml.py` covering real trunk instantiation, parameter forwarding, and strict dummy fallback prevention.
  - Added technical architecture and integration note in `docs/iml_maskformer_integration.md`.
- **Cross-Evaluation Continuous Master Report Accumulation**:
  - Fixed master cross-evaluation consolidation logic in `sid_unet/cross_eval.py` where evaluating a new checkpoint would overwrite `master_cross_evaluation_report.json` and discard previously evaluated checkpoints.
  - Implemented non-destructive accumulation merging prior entries with current evaluation results in both tabular matrices and publication-quality heatmaps.
- **Cross-Evaluation Collision Detection & Neighbor Report Path Resolution**:
  - Corrected report file naming in neighbor directories to prevent `eval_eval_...` filename prefix doubling when `config_name` already contained the `eval_` prefix.
  - Expanded collision lookup map in `sid_unet/cross_eval.py` to match across multiple canonical key representations (`(cp_abs, kp_abs)`, `(cn, kn)`, `(cn, cfg_stem)`, `(cp_abs, kn)`, and `(cp_abs, cfg_stem)`) as well as checking existing neighbor JSON reports (`eval_{kn}_report.json`, `eval_{cfg_stem}_report.json`, and `{kn}_report.json`).
- **Classification AUROC Calculation for Binary Auxiliary Logits**:
  - Fixed `ValueError: y should be a 1d array, got an array of shape (N, 2) instead` in `ClassificationMetricTracker` (`sid_unet/metrics/classification.py`) when computing AUROC with 2 classes under `multi_class="ovr"`.
  - Added support for 1D/2D positive class probability scoring and single-logit binary classification models (`(B, 1)` or `(B,)`), replacing dummy fallback heuristics with genuine AUROC curves.
- **Ablation & Per-Label Metric Synchronization in Evaluation Engines**:
  - Fixed bug in `sid_unet/cross_eval.py` and `sid_unet/evaluate.py` where `per_label_metrics` always reported baseline Raw UNet scores even when post-processing or SAM refinement was active, discarding stage-specific per-label performance.
  - Enhanced `SegmentationMetricTracker` (`sid_unet/metrics/segmentation.py`) to record per-label positive counts and metrics (`iou_pos_sum`, `dice_pos_sum`, `f1_pos_sum`, `precision_pos_sum`, and `recall_pos_sum`), aligning subset breakdowns with filtered evaluation settings.
- **Model Forward Kwargs and Dictionary Output Support**:
  - Enabled inspection and forwarding of `model_kwargs` (`f_r`, `img_ids`) to `model(images, **model_kwargs)` in `sid_unet/cross_eval.py` (matching `evaluate.py`), supporting models with external feature caches and forensic vector databases.
  - Handled model dictionary outputs (`mask_logits`, `class_logits`, `pred_masks`) safely without type errors.

### Added
- **Base Cross-Evaluation Configuration for KhangTruong/COCO-inpainted**:
  - Added `configs/cross-eval/base.yaml` and symlinked `configs/base.yaml` targeting `KhangTruong/COCO-inpainted` with standard UNet architectural parameters.
  - Explicitly configured sample limit to 1024 samples (`val_samples: 1024`, `test_samples: 1024`, `eval_split: "validation"`) to verify cross-evaluation logic with bounded runtime.
- **Comprehensive Unit & Integration Tests**:
  - Added tests in `tests/test_metrics.py` covering binary AUROC computation, single-logit binary classification, and per-label positive metric filtering.
  - Added tests in `tests/test_cross_eval.py` covering `base.yaml` configuration resolution, neighbor report naming without double prefixing, continuous multi-checkpoint master report retention, and dict-output forward handling.

### Added
- **Detective SAM Large Variant Support**:
  - Implemented full configuration and instantiation support for `DetectiveSAM` using Meta's `facebook/sam2-hiera-large` ViT backbone.
  - Verified architectural compatibility: SAM2 Large outputs identical hierarchical FPN channel dimensions `[32, 64, 256]` across scales, allowing seamless coupling with Detective SAM's multi-scale `FeatureAdapter` layers and `MaskAdapter`.
  - Added pre-configured experiment recipes:
    - `configs/experiments/sam2/detective_sam_large.yaml`: base Detective SAM with large ViT backbone, effective batch size 16 (1 sample/GPU with gradient accumulation steps 16), and target resolution 512x512.
    - `configs/experiments/sam2/detective_sam_large_memory.yaml`: Detective SAM Large integrated with Learnable Forensic Vector Memory.
  - Added unit and config regression tests in `tests/test_detective_sam.py` (`test_detective_sam_large_variant_init_and_forward` and `test_detective_sam_large_configs`).
- **Forensic Memory Database Persistence, Checkpointing, and Hub Synchronization**:
  - Checkpointed standalone database files alongside model checkpoints: `forensic_memory.pt`, `forensic_memory_best.pt`, and `forensic_memory_periodic.pt` in `sid_unet/training/callbacks.py`.
  - Added resilient multi-stage loading in `UNet.from_checkpoint`: restores from embedded `forensic_memory_state_dict`, searches sibling files in the checkpoint directory, or falls back to explicit `memory_path`.
  - Integrated database artifact discovery into `find_local_checkpoint_artifacts` in `sid_unet/checkpoint_sync.py` and opportunistic downloads in `sid_unet/utils/checkpoint.py`, ensuring `sid-push` automatically uploads the forensic memory database to Hugging Face Hub repositories.
  - Added 3 automated tests in `tests/test_forensic_memory.py` covering manager persistence, sibling loading, and synchronization artifact discovery.

## [0.1.2] - 2026-10-29

### Added
- **Learnable Forensic Vector Memory for Detective SAM**: Implemented a CPU-resident vector database containing forensic representations extracted exclusively from ground-truth tampered image regions:
  - **Surrogate Stop-Gradient Query Replacement**: Replaced forward values of Detective SAM's coarse transformer query representation with retrieved vectors ($R_x = R + (R_t - R).\text{detach}()$), preserving identity gradients along the original query path ($d R_x / d R = I$) while halting gradients to CPU memory ($d R_x / d R_t = 0$).
  - **Authentic Region Exclusion**: Area-downsampled ground-truth masks to feature map resolution ($s_{\text{hat}}$) with threshold $\ge 0.5$. Strictly excludes authentic/untampered images from positive memory collection.
  - **Epoch-End Bounded Memory Consolidation**: Chunked candidate deduplication against existing database, enforcing `memory_max_entries` with deterministic pruning (`memory_seed`), avoiding quadratic $N \times N$ memory allocations.
  - **Controlled Baseline Evaluation (`scripts/evaluate_memory_baselines.py`)**: Compared Condition A (No Memory, IoU 0.0830), Condition B (NN Retrieval, IoU **0.0852**), and Condition C (Randomized Retrieval, IoU 0.0765) on identical batches from `KhangTruong/COCO-inpainted`.
  - **Automated 17-Point Test Suite (`tests/test_forensic_memory.py`)**: Full coverage of forward semantics, gradient semantics, CPU residency, key/value pairing, similarity computation, undersized database handling, warm-up bypass, zero-norm safety, bounded capacity, deterministic consolidation, coordinate mapping, authentic region exclusion, inference isolation, checkpoint reload, dimension compatibility, and end-to-end pretrained GPU forward passes.
  - **Architecture Note**: Documented query tensor selection, tensor shapes, autograd paths, and alignment in `docs/architecture_note.md`.
  - **Configuration Schema**: Created `configs/experiments/sam2/detective_sam_memory.yaml` and integrated memory parameters into `DetectiveSAM`, `build_model`, `Trainer`, and `CheckpointManager`.

### Fixed
- **Forwarding of `max_cache_gb`, `cache_files`, and `max_cached_files` in DataLoaders**:
  - `create_cached_dataloaders` and `load_parquet_dataset` now extract and forward `max_cache_gb`, `cache_files`, and `max_cached_files` from `config.data` to `parquet-dataset-loader`.
  - Configured `cache_files: true` and `max_cache_gb: 4.0` in `configs/experiments/sam2/detective_sam_memory.yaml` to eliminate HTTP 429 rate limiting and socket flooding, keeping unconsumed cached files bounded while progressively saving the complete dataset to disk (`save_to_disk: true`).
- **Official SAM2 Trunk Weight Loading**: Fixed weight loading failure in `IMLMaskformer` (`sid_unet/models/iml_maskformer.py`):
  - Previously logged `Could not load official SAM2 trunk (No module named 'sam2'). Falling back to lightweight dummy trunk`, causing the model to use an uninitialized dummy trunk that produced zero features and numerical instability.
  - Installed Meta's `sam2` package and `hydra-core` dependencies.
  - Verified official SAM 2.1 Hiera checkpoint (`/content/sam2/checkpoints/sam2.1_hiera_small.pt`) loads cleanly via `build_sam2`, extracting non-zero multi-scale hierarchical feature maps (`use_dummy: False`).

### Added
- **300-Step Training Trajectory Benchmark with Verified Weights**: Ran `scripts/evaluate_300_steps.py` across 300 identical batches from `KhangTruong/COCO-inpainted` on NVIDIA Tesla T4 GPU with official weights loaded. Results recorded in `benchmark_300_steps_results.json`:
  - **Detective SAM (512x512)**: 0.26M trainable params (99.3% frozen). Fastest by far at **0.082s/step** (24.7s total for 300 steps). Surges from 0.0000 at step 50 to **0.1551** at step 100, **0.3091** at step 200, and **0.3200** at step 300 (peak IoU: **0.3346**, final 20-step mean IoU: **0.1338**).
  - **SAM2 Small (Unfrozen Decoder)**: 4.53M trainable params. 0.377s/step (113.0s total). Reaches 0.0394 at step 50, 0.0989 at step 100, 0.1190 at step 200, and 0.1257 at step 300 (peak IoU: **0.3844**).
  - **Senior's IML MaskFormer (Real Hiera Weights)**: 23.20M trainable params. 0.174s/step (52.3s total). Loss dropped smoothly from 0.6778 to 0.4520 with stable gradients and real trunk features; 100 Hungarian bipartite query slots require longer training (>1,000 steps) to match mask segments.
- **SAM2 Query Slot Parameter Analysis & Verification**: Conducted rigorous architectural analysis of SAM2's learnable query slot parameters inside `Sam2MaskDecoder`:
  - Mask queries: 4 tokens of dimension 256 = 1,024 parameters (`mask_tokens.weight`).
  - Total decoder query tokens: 6 tokens of dimension 256 = 1,536 parameters (including `iou_token` and `obj_score_token`).
  - Verified that 1,024 parameters is structurally optimal, strictly bound to SAM2's 2-way cross-attention dimension ($d_{\text{model}}=256$) and 4-way hypernetwork mask MLPs, and should not be modified.
- **Detective SAM 512x512 Image Scale Optimization**: Updated default `target_size` from (1024, 1024) to (512, 512) in `sid_unet/models/detective_sam.py`, `configs/experiments/sam2/detective_sam.yaml`, `sid_unet/models/unet.py`, and benchmark scripts:
  - Accelerates per-step execution by >9x (0.082s/step vs 0.740s/step).
  - Lowers peak VRAM footprint by >55%, allowing larger batch training on commodity 12-16GB GPUs without precision loss.
- **Unit and Architecture Tests**: Added test cases in `tests/test_detective_sam.py`:
  - `test_detective_sam_default_target_size`: verifies default resolution (512, 512) in constructor and config builder.
  - `test_sam2_query_slot_parameter_sizes`: explicitly validates 4 query slots (1,024 params) and 6 total query tokens (1,536 params).

## [0.1.1] - 2026-10-28

### Added
- **Detective SAM (ICLR 2026) Architecture Integration**: Implemented *Detective SAM: Adaptive AI-Image Forgery Localization* (`sid_unet/models/detective_sam.py`):
  - Differentiable dual-branch perturbation generator (`ImagePerturbation` with Gaussian blur $\sigma_{\text{blur}}=0.75$ and Gaussian noise $\sigma_{\text{noise}}=0.15$).
  - Residual cross-stream feature adapters (`FeatureAdapter`) computing $\Delta F_s$ at each Hiera scale ($s \in \{0, 1, 2\}$) to isolate tampering sensitivity.
  - Multi-scale Mask Adapter (`MaskAdapter`) with coarse downscaled transformer, conv refinement, and linear spatial gating ($g = \sigma(W_g * [L_{\text{coarse}}, U])$).
  - Multi-task training loss (`DetectiveSAMLoss`) combining Focal loss ($\lambda=20$), Dice loss ($\lambda=1$), and IoU prediction regression loss ($\lambda=1$).
  - Config added at `configs/experiments/sam2/detective_sam.yaml` with optimal hyperparameters from the paper ($d=64$, $\text{lr}=1\times 10^{-3}$, weight decay $1\times 10^{-4}$).
- **100-Step Training Trajectory Benchmark**: Created `scripts/evaluate_100_steps.py` and benchmarked all 3 models (SAM2 Small, Senior's IML MaskFormer, Detective SAM) under identical training conditions on NVIDIA Tesla T4 GPU, recording per-step losses, IoU metrics, step throughput, and memory consumption to `benchmark_100_steps_results.json`.
- **Unit & Integration Test Suite for Detective SAM**: Added 10 tests in `tests/test_detective_sam.py` covering perturbation, feature adapters, mask adapters, aux classifier, dynamic resolution handling, loss calculation, and GPU gradient flow.
- **SAM2 Unfrozen Mask Decoder Support**: Added `freeze_decoder` and `reinit_decoder` parameters in `SAM2Segmenter` and configuration schemas (`configs/experiments/sam2/*.yaml`), allowing all ~4.2M parameters of SAM2's mask decoder (attention layers, cross-attention, MLP blocks, and output tokens) to directly adapt to visual manipulation traces.
- **Quantization Protection for Decoder**: Added `llm_int8_skip_modules=['mask_decoder']` in `BitsAndBytesConfig` under 4-bit NF4 and 8-bit quantization modes to preserve decoder layers in native floating-point precision (`bfloat16`/`float16`/`float32`).
- **Post-PEFT Gradient Preservation**: Enforced decoder unfreezing strictly after PEFT's `get_peft_model()` initialization to prevent non-LoRA parameter re-freezing.
- **Weight Reinitialization Routine**: Implemented `_reinit_decoder_weights()` using Xavier uniform and zero bias to cleanly scrub SA-1B salient-object inductive bias when `reinit_decoder: true`.
- **Balanced Mask Adapter Initialization**: Configured Xavier uniform weights and zero bias (`zeros_`) on `mask_adapter` convolution layers and unit weight / zero bias on BatchNorm, ensuring initial predictions straddle the 0.0 logit decision boundary.
- **Comprehensive Unit & GPU Integration Tests**: Added test cases in `tests/test_sam2.py` covering:
  - Unfrozen decoder parameter gradient flow (`test_sam2_decoder_unfrozen_trainable`).
  - Frozen flag enforcement (`test_sam2_decoder_frozen_flag`).
  - Weight re-initialization divergence (`test_sam2_decoder_reinitialization`).
  - GPU 4-bit QLoRA backward pass without dtype crashes (`test_sam2_qlora_4bit_unfrozen_decoder_gpu`).
  - Balanced adapter initialization verification (`test_sam2_mask_adapter_balanced_init`).

### Fixed
- **Detective SAM Dynamic Input Resolution & Prompt Padding**: Resolved HF SAM2 hardcoded `view` size mismatch when handling non-1024 resolutions or perturbed image batches by dynamically calculating spatial grid dimensions via `isqrt`, dynamically interpolating positional and dense prompt embeddings, and providing a dummy negative prompt point (`label=-1`) to prevent `NoneType` crashes in `prompt_encoder`.
- **SAM2 0.0000 IoU Training Deadlock**: Fixed negative suppression bias (`bias = -2.0`, $\sigma=0.02$) in `mask_adapter` that clamped all initial predicted logits to $\approx -2.0$ ($\sigma(-2.0) \approx 0.12 < 0.5$). This had forced all predicted mask pixels to 0, producing zero positive predictions and locking training IoU at `0.0000` for 76+ steps in `.logs.txt`. With balanced Xavier initialization, training IoU immediately climbs to `0.0463` on step 1 and `0.1377` on step 4.
- **SAM2 0.03 IoU Bottleneck**: Resolved representation bottleneck where a frozen mask decoder could only output rigid SA-1B object proposals from prompt queries.
- **BitsAndBytes Autograd Dtype Crash**: Resolved `RuntimeError: only Tensors of floating point and complex dtype can require gradients` during backward pass by skipping quantization on `mask_decoder`.
- **VRAM Stability on 12-15GB GPUs**: Adjusted `sam2_small.yaml` default micro-batch size from 4 to 2 with gradient accumulation steps increased from 4 to 8, maintaining effective batch size 16 while capping peak VRAM at ~6.5 GB on Tesla T4 GPUs.

### Changed
- **Documentation**: Expanded `README.md` with:
  - Step-by-step decoder treatment ("apply one by one") covering unfreezing, quantization bypass, PEFT sequencing, and weight reuse vs. re-initialization.
  - Complete architectural breakdown of the Senior's IML MaskFormer (`RefactorMaskformer`) explaining multi-scale Hiera feature extraction ($F_4, F_8, F_{16}, F_{32}$), Deformable Attention Pixel Decoder, 100 dual queries ($\mathbf{q}_{\text{cls}}$ and $\mathbf{q}_{\text{loc}}$), and bipartite Hungarian point-matching loss.

---

## [0.1.0] - 2026-10-28

### Added
- Initial release of SID-UNet framework for synthetic image detection and pixel tampering localization.
- Support for UNet backbones (ResNet, EfficientNet, ConvNeXt, Swin).
- Diffusion VAE (SD1.5 AutoencoderKL) feature extraction for tampering boundary localization.
- Meta SAM3 with Quantized Low-Rank Adaptation (QLoRA) and learnable soft prompt tuning.
- Meta SAM2 Hiera Small and Large model integration with QLoRA and spatial join boundary refinement.
- Image Manipulation Localization (IML) MaskFormer (`RefactorMaskformer`) integration with Hungarian point-matching loss.
- High-throughput streaming parquet dataset loaders with block shuffling and row-group locality caching.
