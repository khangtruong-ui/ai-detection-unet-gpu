# Scaled & Production Experiment Configurations

This directory contains organized configurations designed for higher throughput, architectural variants, pretrained CNN backbones, alternative loss functions, and higher image resolutions.

Directory Layout:
- **`unet_scratch/`**: Standard UNet architectures trained from scratch with varying widths, depths, loss formulations, and resolution budgets.
- **`efficientnet/`**: Pretrained EfficientNet backbones with UNet multi-scale feature skip connections or the **Sacrifice of Pixel** linear-zoom architecture.
- **`sam3-qlora/`**: Meta SAM3 foundation model with 4-bit NormalFloat quantization (bitsandbytes) and Low-Rank Adaptation (LoRA) fine-tuned on streamed datasets like `KhangTruong/DEAL300K-30K`.
- **`sam3_distil/`**: Distilled EfficientSAM3 foundation model (TinyViT, EfficientViT backbones) with PEFT Low-Rank Adaptation (LoRA / QLoRA) trained in the diffusion-diff environment.
- **`gap_sam/`**: GAP-SAM (Global Artifact Prior + sam-distil models: TinyViT, EfficientViT, RepViT) with frozen VAE reconstruction, Paired Artifact Encoder, zero-gated FiLM FPN modulation, and artifact classification.
- **`sd_vae_finetune/`**: Finetuned Stable Diffusion 1.5 VAE (AutoencoderKL) adapted for binary synthetic image mask segmentation.
- **`diffusion_diff/`**: Diffusion multi-noise feature decoder combining multi-step perturbations, frozen diffuser noise predictions, and sinusoidal embeddings with a configurable trainable decoder.
- **`diffusion_diff_v2/`**: Diffusion multi-noise feature decoder V2 with frozen encoder by default, no encoder skips, parallel frozen decoder, and perpendicular skip injection into trainable decoder.
- **`diffusion_diff_minimized/`**: Minimized ultra-fast diffusion-diff architecture using Segmind Tiny-SD (`segmind/tiny-sd`) in FP16 on CUDA with only 2 lines of computation (1 real latent, 1 chosen noisy latent from the diffusion model).
- **`mask_clip/`**: OpenSDI MaskCLIP (Synergizing Pretrained Models: CLIP ViT-L/14 + MAE ViT-B/16) with VCA cross-attention, FPN + TVCA mask decoder, VSA CLS aggregator, PromptLearner, edge-weighted loss, and Model Surgery hooks.
- **`focal/`**: FOCAL (HRNet-W32 & SAM ViT-Large) Strategy 1 & Strategy B (Prior-Preserving PEFT Surgery) finetuning configs at `512x512` with `data.normalize: false`, `precision: "auto"`, and L4-tuned batch sizes (`focal_vit.yaml`, `focal_vit_peft.yaml`, `focal_vit_contrastive.yaml`, `focal_vit_contrastive_peft.yaml`, `focal_hrnet.yaml`, `focal_hrnet_peft.yaml`, `focal_hrnet_contrastive.yaml`, `focal_hrnet_contrastive_peft.yaml`), plus **Domain-Split 4-Class/4-Cluster** joint CASIA+IMD2020 configs (`focal_hrnet_domain_split.yaml`, `focal_hrnet_contrastive_domain_split.yaml`, `focal_vit_domain_split.yaml`, `focal_vit_contrastive_domain_split.yaml`) and **Dual-Backbone Fusion, Hybrid, Image-Relative, Multi-Tap Polarity-Aware & v4 Manifold Adaptation** configs (`focal_hrnet_vit_fusion.yaml`, `focal_vit_hrnet_fusion_contrastive.yaml`, `focal_vit_hrnet_hybrid_casia.yaml`, `focal_vit_hrnet_image_relative_casia.yaml`, `focal_v3_multitap_casia.yaml`, `focal_v4_manifold_casia.yaml`) and the **v5 diverse-mix** research variants (`focal_v5_mix_e1.yaml` shipped; `focal_v5_mix_hrnet.yaml` and `focal_v5_mix_lora.yaml` are documented negative results).
- **`msccnet/`**: MSCCNet (ACM TOMM 2025) dilated ResNet-50/101 (`outstride=8`) with Multi-Spectral Class Center (2D DCT + GCN) localization and image-level classification (`default.yaml`, `msccnet_resnet101.yaml`).
- **`omnifd/`**: OmniFD (arXiv:2512.01128) unified SwinTransformer3D + Perceiver Interaction neck with image classification and spatial localization heads (`default.yaml`, `omnifd_swin_s_forgerynet.yaml`, `omnifd_swin_s_ff_spatial.yaml`, `omnifd_swin_s_fmld_spatial.yaml`).
- **`moe/`**: `ForensicMoE` Prototype v1 (`forensic_moe_v1.yaml`, `415,725` trainable params) and **`ForensicMoE v2`** (`forensic_moe_v2.yaml`, `6,656,561` trainable params, `<3.5%` of the `194.4M` ensemble) combining 3 strictly frozen open-weight experts (`SparseViT`, `TruFor NP++`, `TruFor-DiffusionPrint`) with balanced domain sampling (`balance_domains: true`) on `KhangTruong/IMD2020-CASIAv2-Joint`. `v2` upgrades the gate to a Multi-Scale Cross-Expert Attention Router + Uncertainty-Gated Top-Down Residual FPN Decoder with random JPEG compression (`QF 65–100`) and `0.4*BCE + 0.4*Dice + 0.2*Focal`.


---

## 1. SAM3 + QLoRA Configurations (`configs/experiments/sam3-qlora/`)

| Configuration File | Model & Quantization | Dataset & Mode | LoRA Config | Loss | Target Use Case & Rationale |
| :--- | :--- | :--- | :--- | :--- | :--- |
| [`sam3_qlora_beyondthebrush_b1.yaml`](file:///workspace/ai-detection-unet-gpu/configs/experiments/sam3-qlora/sam3_qlora_beyondthebrush_b1.yaml) | SAM3 + 4-bit NF4 QLoRA | DEAL300K-30K (streaming) | $r=8, \alpha=16$ ($q, v$) | Combined (BCE + Dice + Focal) | Baseline parameter-efficient fine-tuning on 12GB GPUs with gradient accumulation steps 16. |
| [`sam3_qlora_beyondthebrush_r16.yaml`](file:///workspace/ai-detection-unet-gpu/configs/experiments/sam3-qlora/sam3_qlora_beyondthebrush_r16.yaml) | SAM3 + 4-bit NF4 QLoRA | DEAL300K-30K (streaming) | $r=16, \alpha=32$ ($q, k, v, out$) | Combined (BCE + Dice + Focal) | Expanded adaptation capacity across all attention projection layers. |
| [`sam3_qlora_beyondthebrush_focal.yaml`](file:///workspace/ai-detection-unet-gpu/configs/experiments/sam3-qlora/sam3_qlora_beyondthebrush_focal.yaml) | SAM3 + 4-bit NF4 QLoRA | DEAL300K-30K (streaming) | $r=8, \alpha=16$ ($q, v$) | Focal ($\gamma=2.0, \alpha=0.25$) | Hard-mining loss addressing extreme foreground-background mask imbalance in subtle inpainting boundaries. |
| [`sam3_qlora_beyondthebrush_dice.yaml`](file:///workspace/ai-detection-unet-gpu/configs/experiments/sam3-qlora/sam3_qlora_beyondthebrush_dice.yaml) | SAM3 + 4-bit NF4 QLoRA | DEAL300K-30K (streaming) | $r=8, \alpha=16$ ($q, v$) | Dice | Soft Sørensen-Dice direct optimization for sharp mask boundary overlap. |

---

## 2. EfficientNet Configurations (`configs/experiments/efficientnet/`)

| Configuration File | Backbone & Mode | Batch Size | Image Resolution | Target Use Case & Rationale |
| :--- | :--- | :--- | :--- | :--- |
| [`efficientnet_b0_unet.yaml`](file:///workspace/ai-detection-unet-gpu/configs/experiments/efficientnet/efficientnet_b0_unet.yaml) | EfficientNet-B0 (UNet Multi-Scale) | 64 | $256 \times 256$ | Pretrained ImageNet CNN encoder with multi-scale skip connections ($/2, /4, /8, /16, /32$) into progressive UNet decoder. |
| [`efficientnet_b0_sacrifice_of_pixel.yaml`](file:///workspace/ai-detection-unet-gpu/configs/experiments/efficientnet/efficientnet_b0_sacrifice_of_pixel.yaml) | EfficientNet-B0 (Sacrifice of Pixel) | 64 | $256 \times 256$ | **Sacrifice of Pixel**: Uses only the final bottleneck feature map ($8 \times 8$), feeds through a single Linear layer, then zooms out (bilinear) to pixel resolution. |
| [`efficientnet_b2_unet.yaml`](file:///workspace/ai-detection-unet-gpu/configs/experiments/efficientnet/efficientnet_b2_unet.yaml) | EfficientNet-B2 (UNet Multi-Scale) | 64 | $256 \times 256$ | Scaled EfficientNet-B2 backbone providing larger model capacity and deeper receptive fields. |
| [`efficientnet_b0_sacrifice_of_pixel_b32.yaml`](file:///workspace/ai-detection-unet-gpu/configs/experiments/efficientnet/efficientnet_b0_sacrifice_of_pixel_b32.yaml) | EfficientNet-B0 (Sacrifice of Pixel) | 128 | $256 \times 256$ | Accelerated training with batch size 128 leveraging low VRAM footprint of the sacrifice-of-pixel architecture. |

---

## 3. UNet Scratch Configurations (`configs/experiments/unet_scratch/`)

| Configuration File | Model Architecture | Features / Channels | Batch Size | Image Resolution | Target Use Case & Rationale |
| :--- | :--- | :--- | :--- | :--- | :--- |
| [`unet_wide_b32.yaml`](file:///workspace/ai-detection-unet-gpu/configs/experiments/unet_scratch/unet_wide_b32.yaml) | Wide UNet | `[128, 256, 512, 1024]` | 16 | $256 \times 256$ | Doubled channel width per level (~124M params) for capturing rich representation of subtle AI artifacts. |
| [`unet_deep_5stage_b32.yaml`](file:///workspace/ai-detection-unet-gpu/configs/experiments/unet_scratch/unet_deep_5stage_b32.yaml) | Deep 5-Stage UNet | `[64, 128, 256, 512, 1024]` | 16 | $256 \times 256$ | 5 hierarchical downsampling stages ($256 \to 8$) for expanding global receptive field. |
| [`unet_large_batch_b64.yaml`](file:///workspace/ai-detection-unet-gpu/configs/experiments/unet_scratch/unet_large_batch_b64.yaml) | Scaled LR UNet | `[64, 128, 256, 512]` | 16 | $256 \times 256$ | Scaled learning rate ($1.5 \times 10^{-3}$) and cosine warmup for accelerated optimization. |
| [`unet_highres_512_b16.yaml`](file:///workspace/ai-detection-unet-gpu/configs/experiments/unet_scratch/unet_highres_512_b16.yaml) | High-Resolution Deep UNet | `[64, 128, 256, 512, 1024]` | 16 | $512 \times 512$ | Higher resolution processing to resolve sub-pixel diffusion boundaries and sharp inpainting edges. |
| [`unet_heavy_wide_deep_b32.yaml`](file:///workspace/ai-detection-unet-gpu/configs/experiments/unet_scratch/unet_heavy_wide_deep_b32.yaml) | Heavy UNet | `[128, 256, 512, 1024]` | 16 | $256 \times 256$ | High capacity with 0.2 dropout and larger shuffle buffer. |
| [`unet_focal_hard_mining_b32.yaml`](file:///workspace/ai-detection-unet-gpu/configs/experiments/unet_scratch/unet_focal_hard_mining_b32.yaml) | Focal Loss UNet | `[64, 128, 256, 512, 1024]` | 16 | $256 \times 256$ | Binary Focal Loss ($\gamma=2.5, \alpha=0.35$) targeting extreme foreground-background mask imbalance. |
| [`unet_convtranspose_learned_up_b32.yaml`](file:///workspace/ai-detection-unet-gpu/configs/experiments/unet_scratch/unet_convtranspose_learned_up_b32.yaml) | Learned Upsampling UNet | `[64, 128, 256, 512]` | 16 | $256 \times 256$ | `bilinear: false` with learnable `ConvTranspose2d` decoder blocks instead of fixed bilinear interpolation. |
| [`unet_non_streaming_b32.yaml`](file:///workspace/ai-detection-unet-gpu/configs/experiments/unet_scratch/unet_non_streaming_b32.yaml) | Scaled Map Dataset UNet | `[64, 128, 256, 512, 1024]` | 16 | $256 \times 256$ | `streaming: false` indexable dataset loading with multi-worker shuffling and batch size 16. |

---

## 4. Finetuned Diffusion VAE Configurations (`configs/experiments/sd_vae_finetune/`)

| Configuration File | Model & Base VAE | Decoder Conv Out | Freeze Encoder | Loss | Target Use Case & Rationale |
| :--- | :--- | :--- | :--- | :--- | :--- |
| [`default.yaml`](file:///workspace/ai-detection-unet-gpu/configs/experiments/sd_vae_finetune/default.yaml) | `DiffusionVAEFinetune` (SD1.5 AutoencoderKL) | $128 \to 1$ Conv2d | `false` (End-to-End) | Combined (BCE + Dice) + Aux (0.2) | Fine-tuning Stable Diffusion 1.5 VAE directly to decode compressed latent distributions into binary tampering masks. |

---

## 5. Diffusion Multi-Noise Feature Decoder (`diffusion_diff`) (`configs/experiments/diffusion_diff/`)

| Configuration File | Model Architecture | Timesteps | Diffuser & VAE | Trainable Decoder | Loss | Target Use Case & Rationale |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| [`default.yaml`](file:///workspace/ai-detection-unet-gpu/configs/experiments/diffusion_diff/default.yaml) | `DiffusionDiffModel` | `[100, 250, 500]` | Diffuser Frozen, VAE Trainable | `[256, 128, 64, 32]` Bilinear | Combined (BCE + Dice) + Aux (0.2) | Real image $x \to z_0$, inject noise at multiple timesteps, compute diffuser predicted noise $\hat{\epsilon}$ and sinusoidal embeddings ($t, \sigma$), concatenating into high-dimensional $Z$ with a trainable VAE autoencoder and decoder. |

---

## 6. Diffusion Multi-Noise Feature Decoder V2 (`diffusion_diff_v2`) (`configs/experiments/diffusion_diff_v2/`)

| Configuration File | Model Architecture | Timesteps | Frozen & Trainable Components | Trainable Decoder | Loss | Target Use Case & Rationale |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| [`default.yaml`](file:///workspace/ai-detection-unet-gpu/configs/experiments/diffusion_diff_v2/default.yaml) | `DiffusionDiffV2Model` | `[100, 250, 500]` | Diffuser Frozen, Encoder Frozen, Parallel Decoder Frozen | `[256, 128, 64, 32]` Bilinear + Perpendicular Skips | Combined (BCE + Dice) + Aux (0.2) | Real image $x \to z_0$ with frozen encoder, no encoder skips, parallel frozen decoder decodes $z_0$ and injects multi-scale perpendicular skip features into trainable decoder fusing high-dimensional representation $Z$. |

---

## 7. SAM3-Distil (EfficientSAM3) + LoRA Configurations (`configs/experiments/sam3_distil/`)

| Configuration File | Backbone & Model | LoRA Adaptation | Dataset & Mode | Loss | Target Use Case & Rationale |
| :--- | :--- | :--- | :--- | :--- | :--- |
| [`default.yaml`](file:///workspace/ai-detection-unet-gpu/configs/experiments/sam3_distil/default.yaml) | EfficientSAM3 TinyViT-11m | LoRA ($r=16, \alpha=32$) | DEAL300K-30K (streaming, $B=8$) | Combined (BCE + Dice + Focal) + Aux (0.2) | Baseline distilled SAM3 adaptation using identical environment (batch size 8, grad accum 4, AdamW, cosine) to diffusion-diff. |
| [`sam3_distil_tinyvit_lora.yaml`](file:///workspace/ai-detection-unet-gpu/configs/experiments/sam3_distil/sam3_distil_tinyvit_lora.yaml) | EfficientSAM3 TinyViT-11m | LoRA ($r=16, \alpha=32$) | DEAL300K-30K (streaming, $B=8$) | Combined (BCE + Dice + Focal) + Aux (0.2) | Dedicated TinyViT LoRA targeting attention projections and DETR transformer layers with MobileCLIP-S0 text encoder. |
| [`sam3_distil_efficientvit_lora.yaml`](file:///workspace/ai-detection-unet-gpu/configs/experiments/sam3_distil/sam3_distil_efficientvit_lora.yaml) | EfficientSAM3 EfficientViT-b0 | LoRA ($r=16, \alpha=32$) | DEAL300K-30K (streaming, $B=8$) | Combined (BCE + Dice + Focal) + Aux (0.2) | High-speed mobile-efficient backbone adapted via LoRA for ultra-low inference latency. |
| [`sam3_distil_qlora.yaml`](file:///workspace/ai-detection-unet-gpu/configs/experiments/sam3_distil/sam3_distil_qlora.yaml) | EfficientSAM3 TinyViT-11m | 4-bit NF4 QLoRA ($r=16, \alpha=32$) | DEAL300K-30K (streaming, $B=8$) | Combined (BCE + Dice + Focal) + Aux (0.2) | 4-bit quantized base weights for minimal GPU VRAM consumption (~1.5GB - 2GB). |

---

## 8. Diffusion-Diff Minimized (`diffusion_diff_minimized`) (`configs/experiments/diffusion_diff_minimized/`)

| Configuration File | Model Architecture | Timesteps | Diffuser & Base Model | Trainable Decoder | Loss | Target Use Case & Rationale |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| [`default.yaml`](file:///workspace/ai-detection-unet-gpu/configs/experiments/diffusion_diff_minimized/default.yaml) | `DiffusionDiffMinimizedModel` | `[250]` (1 noisy latent) | `segmind/tiny-sd` FP16 CUDA, Diffuser Frozen, Encoder Frozen, Parallel Decoder Frozen | `[256, 128, 64, 32]` Bilinear + Perpendicular Skips | Combined (BCE + Dice) + Aux (0.2) | Ultra-fast diffusion forensic architecture cutting compute time via `segmind/tiny-sd` and strictly 2 lines of computation (1 real latent, 1 chosen noisy latent from the diffusion model) with perpendicular skip injection. |
| [`diffusion_diff_minimized_512.yaml`](file:///workspace/ai-detection-unet-gpu/configs/experiments/diffusion_diff_minimized/diffusion_diff_minimized_512.yaml) | `DiffusionDiffMinimizedModel` | `[250]` (1 noisy latent) | `segmind/tiny-sd` FP16 CUDA, Diffuser Frozen, Encoder Frozen, Parallel Decoder Frozen | `[256, 128, 64, 32]` Bilinear + Perpendicular Skips | Combined (BCE + Dice) + Aux (0.2) | High-resolution ($512 \times 512$) diffusion forensic configuration for enhanced fine-grained boundary sensitivity and high-resolution cache extraction (`data.image_size: [512, 512]`). |
| [`diffusion_diff_minimized_bootstrap.yaml`](file:///workspace/ai-detection-unet-gpu/configs/experiments/diffusion_diff_minimized/diffusion_diff_minimized_bootstrap.yaml) | `DiffusionDiffMinimizedModel` | `[250]` (1 noisy latent) | `segmind/tiny-sd` FP16 CUDA, Diffuser Frozen, Encoder Frozen, Parallel Decoder Frozen | `[256, 128, 64, 32]` Bilinear + Perpendicular Skips | Combined (BCE + Dice) + Aux (0.2) | Bootstrapping kickstart enabled (30 epochs on 512 samples with channel-stream freeze) prior to full training. |

---

## 9. GAP-SAM (Global Artifact Prior + Distilled SAM3) (`configs/experiments/gap_sam/`)

| Configuration File | Backbone & Model | VAE Architecture | LoRA Config | Loss | Target Use Case & Rationale |
| :--- | :--- | :--- | :--- | :--- | :--- |
| [`default.yaml`](file:///workspace/ai-detection-unet-gpu/configs/experiments/gap_sam/default.yaml) | EfficientSAM3 TinyViT-11m | `stabilityai/sd-vae-ft-mse` | $r=16, \alpha=32$ | Combined + Aux (0.2) + Artifact (1.0) | Standard GAP-SAM baseline on DEAL300K-30K with zero-gated FiLM multiscale FPN conditioning. |
| [`gap_sam_tinyvit_lora.yaml`](file:///workspace/ai-detection-unet-gpu/configs/experiments/gap_sam/gap_sam_tinyvit_lora.yaml) | EfficientSAM3 TinyViT-11m | `stabilityai/sd-vae-ft-mse` | $r=16, \alpha=32$ | Combined + Aux (0.2) + Artifact (1.0) | Dedicated TinyViT LoRA pairing observed and frozen VAE reconstruction features. |
| [`gap_sam_efficientvit_lora.yaml`](file:///workspace/ai-detection-unet-gpu/configs/experiments/gap_sam/gap_sam_efficientvit_lora.yaml) | EfficientSAM3 EfficientViT-b0 | `stabilityai/sd-vae-ft-mse` | $r=16, \alpha=32$ | Combined + Aux (0.2) + Artifact (1.0) | Ultra-fast mobile/edge inference latency profile. |
| [`gap_sam_repvit_lora.yaml`](file:///workspace/ai-detection-unet-gpu/configs/experiments/gap_sam/gap_sam_repvit_lora.yaml) | EfficientSAM3 RepViT-m1.1 | `stabilityai/sd-vae-ft-mse` | $r=16, \alpha=32$ | Combined + Aux (0.2) + Artifact (1.0) | Structural re-parameterization vision backbone. |
| [`gap_sam_sd21_vae.yaml`](file:///workspace/ai-detection-unet-gpu/configs/experiments/gap_sam/gap_sam_sd21_vae.yaml) | EfficientSAM3 TinyViT-11m | `stabilityai/stable-diffusion-2-1-base` (`vae`) | $r=8, \alpha=16$ | Combined + Aux (0.2) + Artifact (1.0) | Direct reproduction matching the research paper recipe. |

> **High-Throughput Optimization & Ampere Stability**: All `gap_sam` and `sam3_distil` configurations utilize a **vectorized batched grounding decoder** in EfficientSAM3 (replacing sequential sample-by-sample loops), cutting grounding pass latency from 2,751ms to 589ms (4.67x speedup) and elevating GPU utilization from **~50%** to **>90%** (peaking at 100%), alongside PyTorch persistent worker pools. For maximum numerical and driver stability on modern GPUs (e.g. Ampere RTX 3080 Ti / SM 8.6), PyTorch cuDNN Scaled Dot-Product Attention (`enable_cudnn_sdp(False)`) and cuDNN benchmark autotuning (`cudnn.benchmark = False`) are explicitly guarded to prevent multi-scale deformable attention launch failures (`cudaErrorLaunchFailure`).

---

## 10. OpenSDI MaskCLIP (Synergizing Pretrained Models) (`configs/experiments/mask_clip/`)

| Configuration File | Model & Pretraining | Resolution | Batch Size | Loss | Target Use Case & Rationale |
| :--- | :--- | :--- | :--- | :--- | :--- |
| [`default.yaml`](file:///workspace/ai-detection-unet-gpu/configs/experiments/mask_clip/default.yaml) | MaskCLIP (`nebula/MaskCLIP-weights`) | $512 \times 512$ | 2 (accum 8) | BCE + Edge ($\lambda=20$) + CE | Official 20-epoch CVPR 2025 OpenSDI checkpoint loaded online with zero random initialization. |
| [`mask_clip_clip_mae_backbones.yaml`](file:///workspace/ai-detection-unet-gpu/configs/experiments/mask_clip/mask_clip_clip_mae_backbones.yaml) | MaskCLIP (`ViT-L/14` + `MAE-B/16`) | $512 \times 512$ | 2 (accum 8) | BCE + Edge ($\lambda=20$) + CE | SPM training from foundation backbones without random initialization. |
| [`mask_clip_vitb_backbones.yaml`](file:///workspace/ai-detection-unet-gpu/configs/experiments/mask_clip/mask_clip_vitb_backbones.yaml) | MaskCLIP (`ViT-B/16` + `MAE-B/16`) | $512 \times 512$ | 4 (accum 4) | BCE + Edge ($\lambda=20$) + CE | Lightweight ViT-B configuration for training SPM from scratch. |
| [`mask_clip_dora_surgery.yaml`](file:///workspace/ai-detection-unet-gpu/configs/experiments/mask_clip/mask_clip_dora_surgery.yaml) | MaskCLIP + DoRA Surgery ($r=8, \alpha=16$) | $512 \times 512$ | 4 (accum 4) | BCE + Edge ($\lambda=20$) + CE | Parameter-efficient DoRA adaptation (6.3% trainable parameters) for high-speed single-GPU fine-tuning. |
| [`mask_clip_sideclip_1024.yaml`](file:///workspace/ai-detection-unet-gpu/configs/experiments/mask_clip/mask_clip_sideclip_1024.yaml) | SideCLIP 1024 Variant | $1024 \times 1024$ | 1 (accum 16) | BCE + Edge ($\lambda=20$) + CE | High-resolution $1024 \times 1024$ SideCLIP variant for large image inpainting boundary detection. |

---

## 11. DetectiveSAMv2 (`configs/experiments/sam2/`)

| Configuration File | Model & Pretraining | Resolution | Batch Size | Loss & Regularization | Target Use Case & Rationale |
| :--- | :--- | :--- | :--- | :--- | :--- |
| [`detective_sam_v2.yaml`](configs/experiments/sam2/detective_sam_v2.yaml) | `DetectiveSAMv2` (`Gertlek/DetectiveSAMv2`, SAM2.1-Large + Evidence Stream + Cross-Attention Adapters) | $512 \times 512$ | 4 | Combined (`0.2*BCE + 0.8*Dice + 0.5*Focal`) + Multiscale (`0.2`) | Baseline evaluation and fine-tuning template using upstream `Gertlek/DetectiveSAMv2` checkpoint (zero random init for pretrained modules). |
| [`detective_sam_v2_casia.yaml`](configs/experiments/sam2/detective_sam_v2_casia.yaml) | `DetectiveSAMv2` (`Gertlek/DetectiveSAMv2`) | $512 \times 512$ | 4 (accum 2) | Combined (`0.2*BCE + 0.8*Dice + 0.5*Focal`, $\alpha=0.65$) + Multiscale (`0.2`) + **L2-SP Anchor ($\lambda=0.06$)** | Anti-forgetting CASIA-v2.0 (`KhangTruong/Casia-v2.0-Fake`) adaptation over 4 full epochs (`bf16`, `lr=5e-5` cosine, frozen SAM2 backbone/decoder); pairable with WiSE-FT anchor interpolation. |

---

## How to Run

### 1. Training with SAM3 + QLoRA
```bash
sid-train --config configs/experiments/sam3-qlora/sam3_qlora_beyondthebrush_b1.yaml
```

### 2. Training with SAM3-Distil + LoRA (Diffusion-Diff Environment)
```bash
sid-train --config configs/experiments/sam3_distil/default.yaml
```

### 3. Training with GAP-SAM (Global Artifact Prior + sam-distil)
```bash
sid-train --config configs/experiments/gap_sam/default.yaml
```

### 4. Training with Pretrained EfficientNet (Default UNet Mode)
```bash
sid-train --config configs/experiments/efficientnet/efficientnet_b0_unet.yaml
```

### 5. Training with 'Sacrifice of Pixel' Mode
```bash
sid-train --config configs/experiments/efficientnet/efficientnet_b0_sacrifice_of_pixel.yaml
```

### 6. Training with Finetuned Diffusion VAE
```bash
sid-train --config configs/experiments/sd_vae_finetune/default.yaml
```

### 7. Training with Diffusion Multi-Noise Feature Decoder (Diffusion-Diff)
```bash
sid-train --config configs/experiments/diffusion_diff/default.yaml
```

### 8. Training with Diffusion Multi-Noise Feature Decoder V2 (Diffusion-Diff-V2)
```bash
sid-train --config configs/experiments/diffusion_diff_v2/default.yaml
```

### 9. Training with Diffusion-Diff Minimized (Ultra-Fast 2-Line Tiny-SD)
```bash
sid-train --config configs/experiments/diffusion_diff_minimized/default.yaml
```

### 10. Training with OpenSDI MaskCLIP
```bash
sid-train --config configs/experiments/mask_clip/default.yaml
```

### 11. Training with ForensicMoE (v1 & v2, Balanced Domain Sampling)
```bash
# Prototype v1 (0.42M logit-only gate)
sid-train --config configs/experiments/moe/forensic_moe_v1.yaml

# ForensicMoE v2 (6.66M Multi-Scale Cross-Expert Router + Uncertainty-Gated Residual FPN)
sid-train --config configs/experiments/moe/forensic_moe_v2.yaml
```

### 12. Direct Cross-Evaluation of the 3 Pretrained Experts (No `sid-pull` / `--checkpoint` Required)
```bash
# 1. Cross-evaluate all 3 frozen experts on MVSS-v1-protocol
sid-cross-eval \
  --cross-configs configs/cross-eval/MVSS-v1-protocol.yaml \
  --model-configs configs/experiments/sparsevit configs/experiments/trufor

# 2. Mix an explicit --checkpoint with inferred configs (inferred entries append to the list)
sid-cross-eval \
  --cross-configs configs/cross-eval/MVSS-v1-protocol.yaml \
  --checkpoint outputs/RUN/forensic_moe_v2/checkpoints/checkpoint_best.pt \
  --model-configs configs/experiments/sparsevit configs/experiments/trufor
```

### 13. Multi-Experiment Comparative Suite
```bash
sid-train --configs \
  configs/experiments/unet_scratch/unet_wide_b32.yaml \
  configs/experiments/efficientnet/efficientnet_b0_unet.yaml \
  configs/experiments/gap_sam/default.yaml \
  configs/experiments/sam3_distil/default.yaml \
  configs/experiments/mask_clip/default.yaml
```

### 14. DetectiveSAMv2 Baseline Evaluation & CASIA-v2.0 Anti-Forgetting Adaptation
```bash
# Baseline MVSS-v1-protocol cross-evaluation directly from Gertlek/DetectiveSAMv2
sid-cross-eval \
  --cross-configs configs/cross-eval/MVSS-v1-protocol.yaml \
  --model-configs configs/experiments/sam2/detective_sam_v2.yaml \
  --samples-per-dataset 150 --precision bf16

# Fine-tune DetectiveSAMv2 on KhangTruong/Casia-v2.0-Fake with L2-SP anchor regularization
sid-train --config configs/experiments/sam2/detective_sam_v2_casia.yaml --precision bf16
```

### 15. FOCAL ViT + HRNet Clustering-Anchored Hybrid Adaptation on CASIA-v2.0
```bash
# Train 0.11% trainable parameters (FeatureAdapter + learnable fusion scale + bounded ClusterResidualRefiner)
sid-train --config configs/experiments/focal/focal_vit_hrnet_hybrid_casia.yaml

# Cross-evaluate against MVSS-v1-protocol
sid-cross-eval \
  --cross-configs configs/cross-eval/MVSS-v1-protocol.yaml \
  --checkpoints outputs/RUN/focal_vit_hrnet_hybrid_casia/checkpoints/checkpoint_best.pt \
  --samples-per-dataset 120
```

### 16. FOCAL v2 Image-Relative Dual-Backbone Adaptation on CASIA-v2.0
```bash
# Train 0.07% trainable parameters (SpatialCrossScaleAdapter + rotation/domain-invariant ImageRelativeClusterRefiner + multi-branch logit fusion)
sid-train --config configs/experiments/focal/focal_vit_hrnet_image_relative_casia.yaml

# Cross-evaluate against MVSS-v1-protocol
sid-cross-eval \
  --cross-configs configs/cross-eval/MVSS-v1-protocol.yaml \
  --checkpoints outputs/RUN/focal_vit_hrnet_image_relative_casia/checkpoints/checkpoint_best.pt \
  --samples-per-dataset 120
```

### 17. FOCAL v3 Multi-Tap Pre-Neck, Polarity-Aware & Separability-Gated Adaptation on CASIA-v2.0
```bash
# Train 0.07% trainable parameters (pre-neck ViT taps [22, 23] dual_logit fusion + BranchBalancedSpatialAdapter + kmeans_robust + border-aware polarity + separability-gated/ortho/DC-zero ImageRelativeClusterRefiner)
sid-train --config configs/experiments/focal/focal_v3_multitap_casia.yaml

# Cross-evaluate against MVSS-v1-protocol
sid-cross-eval \
  --cross-configs configs/cross-eval/MVSS-v1-protocol.yaml \
  --checkpoints outputs/RUN/focal_v3_multitap_casia/checkpoints/checkpoint_best.pt \
  --samples-per-dataset 120
```

### 18. FOCAL v4 Manifold Adaptation + Native 1024×1024 ViT + Border-kNN Memory Bank on CASIA-v2.0
```bash
# Train 0.22% trainable parameters (native 1024x1024 window-exact ViT taps [22, 23] + PreNeckForensicProjector + ShiftGatedAdaBN + Markov affinity diffusion + Otsu calibration + affinity-propagating Border-kNN ImageRelativeClusterRefiner)
sid-train --config configs/experiments/focal/focal_v4_manifold_casia.yaml

# Cross-evaluate against MVSS-v1-protocol
sid-cross-eval \
  --cross-configs configs/cross-eval/MVSS-v1-protocol.yaml \
  --checkpoints outputs/RUN/focal_v4_manifold_casia/checkpoints/checkpoint_best.pt \
  --samples-per-dataset 120
```

### FOCAL v5 diverse-mix adaptation (warm start from v4)

```bash
python scripts/build_focal_mix.py --out /content/mix_C   # CASIA + DEAL300K + DEFACTO (NOT leak-free: CASIA-v2.0 overlaps the CASIA_V2 test images)
sid-train --no-auto-resume --config configs/experiments/focal/focal_v5_mix_e1.yaml --override \
  training.init_from=hf://KhangTruong/focal-v4-manifold-casia:checkpoints/checkpoint_best.pt \
  training.learning_rate=0.0001 data.train_samples_per_epoch=3000 training.epochs=1
sid-cross-eval --cross-configs configs/cross-eval/MVSS-v1-protocol.yaml \
  --checkpoints KhangTruong/focal-v5-diverse-mix --samples-per-dataset 120
```
See `docs/focal_v5_diverse_mix_adaptation.md`.

### FOCAL v6: DINOv3 + LoRA generative-edit specialist, routed with FOCAL v5

```bash
pip install -e ".[dino]"
python scripts/train_specialist.py --config configs/experiments/dino_lora/dinov3l_mix.yaml \
  --benchmark-dir crosstest --data-root train_src --out outputs/s512
sid-cross-eval --cross-configs configs/cross-eval/MVSS-v1-protocol.yaml \
  --checkpoints outputs/s512/checkpoint_best.pt --precision bf16 --samples-per-dataset 120
```
The routed detector (FOCAL v5 or the specialist, chosen per image; `routed/focal_dinov3.yaml`) runs end to end:
```bash
sid-cross-eval --cross-configs configs/cross-eval/MVSS-v1-protocol.yaml \
  --model-configs configs/experiments/routed/focal_dinov3.yaml --samples-per-dataset 120 --no-detach
```
The DINOv3 weights and anything derived from them carry the DINOv3 licence. Results, the 768 px stage and the full
commands are in `docs/focal_v6_specialist_routing.md`.

### DINO-Hook: DINOv3 ViT-L + LoRA (r64) + ViT-Hook + FPN (`configs/experiments/dino_hook/`)

A stronger successor of the `dino_lora` specialist: a ViT-Hook pyramid over the LoRA-adapted DINOv3 and an FPN
decoder at 1/4 resolution (`sid_unet/models/dino_hook.py`, `model.name: dino_hook`).

| Config | Data | Loss |
|---|---|---|
| `dinov3l_hook_casia.yaml` | CASIA-v2.0 only (the model's original recipe) | BCE + 20 × boundary BCE |
| `dinov3l_hook_mix.yaml` | broad tamper mix | BCE (pos. weight 1.5) + Dice |

```bash
pip install -e ".[dino]"
python scripts/train_specialist.py --config configs/experiments/dino_hook/dinov3l_hook_mix.yaml \
  --benchmark-dir crosstest --data-root train_src --out outputs/hook --steps 12000 --hf-repo <user>/<repo>
# continue an interrupted run
python scripts/train_specialist.py ... --resume outputs/hook/train_state.pt
sid-cross-eval --cross-configs configs/cross-eval/MVSS-v1-protocol.yaml \
  --checkpoints outputs/hook/checkpoint_best.pt --precision bf16 --samples-per-dataset 120
```

Checkpoints of the original training script (`{"model": ...}`, PEFT key names) load with
`DinoHookLocalizer.load_original_checkpoint(path)`. The DINOv3 weights and anything derived from them carry the
DINOv3 licence.

Routed variants: `routed/focal_dinov3_tta.yaml` adds flip TTA to the specialist (small gain);
`routed/focal_dino_hook.yaml` uses the `dino_hook` checkpoint as the expert (below the specialist, see
`docs/dino_hook_integration.md`). Routing helps on MVSS-v1 and hurts on AutoSplice
(same document, section 6).
