# DINO-Hook: integrating the DINOv3 + LoRA + ViT-Hook localizer, and a benchmark ground-truth fix

## 1. The model

`dino_hook` (`sid_unet/models/dino_hook.py`): a frozen DINOv3 ViT-L/16 with rank-64 LoRA on every attention `qkv`,
four ViT-Hook modules that read its last block from a CNN pyramid at 1/8 to 1/32, an FPN over the 1/4 and 1/8
levels and a small convolutional decoder. ViT-Hook and the deformable attention are vendored under
`sid_unet/models/third_party/` with their Apache 2.0 licences. DINOv3 weights carry the DINOv3 licence.

Fidelity to the source code that was handed over:

* Outputs are identical to the original implementation (max absolute difference 0.0 at two input sizes, checked
  with a tiny DINOv3 and random trained weights).
* Checkpoints of the original training script load with `DinoHookLocalizer.load_original_checkpoint`.
* LoRA is a weight parametrization instead of PEFT's wrapper (same arithmetic; a test compares the two).
* The original boundary loss (BCE + 20 x BCE in a 7 x 7 square band) is available as `edge_weight: 20`,
  `edge_kernel_shape: square`.

Added for training here: LoRA warm start from a `dino_lora` checkpoint (`--lora-from`; the backbone then computes
exactly what the specialist's did), fp16 with loss scaling on GPUs without native bf16, resume, and checkpoints
that hold only the trained tensors.

## 2. Benchmark audit (MVSS-v1 protocol split, all 16,927 rows)

`scripts/audit_benchmark.py`.

| Finding | Effect | Action |
|---|---|---|
| `COCO_Inpaint`: 1,250 of 2,000 images are **mirror-padded** (to a multiple of 8) while the mask keeps the original size; the loader stretched the mask over the padding | ground truth misaligned: 75 of the 120 evaluated images, IoU between old and corrected mask 0.90 on average, 0.60 worst | **fixed** (`pad_mask_like_image`): the mask is mirror-padded like the image |
| Every row is a tampered image (`label = 1`) | false positives on authentic images are never measured | documented |
| `HiFi_IFDL`: 1,123 grey masks (face-swap blend weights) | binarizing at 128 gives the swapped face region | no change |
| Duplicates: 2 NIST16 pairs, 1 IMD2020_RealLife picture | negligible | no change |
| Empty / full / `{0,1}`-encoded ground truth | none found | - |

Effect of the fix on existing results (cached probability maps, `scripts/probe_fuse.py`):

| System | old ground truth | corrected |
|---|---:|---:|
| FOCAL v5 | 0.4454 | 0.4454 |
| DINOv3+LoRA specialist (768 px) | 0.6514 | 0.6516 |
| routed, confidence | 0.7026 | 0.7028 |
| routed, linear router | 0.7109 | 0.7111 |

The averages barely move because current models score about 0.45 on `COCO_Inpaint`; the old masks capped what
a perfect model could reach on the affected images at about 0.90.
