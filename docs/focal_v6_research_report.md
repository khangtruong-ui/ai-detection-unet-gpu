> Literature/plan report written **before** the experiments in [focal_v6_specialist_routing.md](focal_v6_specialist_routing.md); its expected gains were estimates, and it predates the CASIA_V2 train/test overlap found later (so its CASIA_V2 numbers are contaminated). Its working notes are not committed.

# Route around FOCAL's inpainting blind spot

Keep FOCAL v5 for the images it handles, add a separate inpainting expert, and choose between their masks image by image. Spend the first hour on checkpoints that need no training: **MaskCLIP and TruFor-DiffusionPrint are already wired into this repository**, and if a router picked perfectly, an expert matching MaskCLIP's published OpenSDID scores would add **about +0.056 IoU**, nine times the +0.006 that v5 gained over v4. Then train one LoRA-adapted DINOv3 or DINOv2 expert on diverse inpainting data, aimed at the sets no checkpoint has been shown to cover. Do not fuse by max or noisy-OR, because FOCAL draws a region even when it misses, and a union keeps that wrong region. My planning expectation, a judgement and not a measurement, is 0.48–0.50 from downloaded experts and 0.50–0.55 with a trained specialist. No expert here has been run on your benchmark, so the first job is to find out which of these numbers survive contact with it.

## Eight generative sets average 0.23 while six classical sets average 0.73

FOCAL v5 scores [0.4458 on 1,660 images](../docs/focal_v5_diverse_mix_adaptation.md) from 14 sub-datasets. Coverage has 100 images and every other set has 120, so **raising one set by 0.10 raises the benchmark by about 0.007**. Reaching 0.50 takes 0.75 IoU summed across sets.

| Sub-dataset | v5 IoU | Sub-dataset | v5 IoU |
|---|---:|---|---:|
| COCO_Inpaint | 0.020 | Columbia_Gray | 0.946 |
| IMD2020 | 0.056 | CASIA_V2 | 0.891 |
| OpenSDID SDXL | 0.086 | CASIA_V1 | 0.841 |
| OpenSDID SD1.5 | 0.120 | Coverage | 0.608 |
| OpenSDID Flux.1 | 0.217 | IMD2020_RealLife | 0.605 |
| HiFi_IFDL | 0.418 | NIST16 | 0.513 |
| SAGI-D | 0.440 | | |
| CocoGlide | 0.507 | | |

The failures are misses. In a [diagnostic of the v4 predecessor](../docs/focal_v5_diverse_mix_adaptation.md), **34% of images were plain misses** and only 3.9% were polarity flips. COCO_Inpaint and IMD2020 missed on every sampled image. IMD2020 here is [synthetic inpainting](../docs/forensic_moe_v2_requirements.md), distinct from IMD2020_RealLife, with edits covering [about 1.3% of pixels](../docs/focal_pr34_pr35_cross_dataset_failure_forensic_report.md).

More work on FOCAL's head is a poor use of the budget. Eight v5 variants, covering learning rates, HRNet and ViT adaptation, refiner caps, a feature decoder and weight soups, [all landed between 0.405 and 0.451](../docs/focal_v5_diverse_mix_adaptation.md). The signal is not absent from SAM's features: [per-image probes fitted with ground truth](../docs/focal_pr34_pr35_cross_dataset_failure_forensic_report.md) separate edited pixels well in intermediate blocks (AUROC 0.94–0.99 on several generative sets). Extracting it has failed so far, and a model trained directly on inpainting is the better-evidenced route.

## Two experts are ready to run before any training

Training data decides who can see generative edits. On nine inpainting test sets, [DinoLizer](https://arxiv.org/pdf/2511.20722), a DINOv2 ViT-B trained on inpainting, averages 0.55 IoU. A DINOv3 ViT-L localizer trained on classical forgeries gets 0.27, and TruFor gets 0.34. [GIFTBench](https://arxiv.org/html/2610.01778) sees the same pattern: splicing-trained models miss 3.4% of in-domain edits and 60.4% of AI edits.

| Expert | Evidence | Cost to use |
|---|---|---|
| MaskCLIP (SD1.5) | OpenSDID IoU: [SD1.5 0.671, SDXL 0.310, Flux 0.162](https://arxiv.org/html/2503.19653) | [In the repo](../configs/experiments/mask_clip/README.md); [ungated, no license tag](https://huggingface.co/nebula/MaskCLIP-weights/tree/main) |
| TruFor-DiffusionPrint | F1, not IoU: [Flux-dev regenerated inpaints 0.80 vs 0.65](https://arxiv.org/html/2604.12443) with TruFor's original noise extractor; SD2.1 only 0.53 | [In the repo](../configs/experiments/trufor/diffusionprint.yaml); [0.28 GB, CC-BY-4.0](https://huggingface.co/giakoupg/diffusionprint) |
| FUSED (SD1.5) | OpenSDID IoU: [SD1.5 0.596, SDXL 0.375, Flux 0.229](https://arxiv.org/html/2608.28302v1); CocoGlide 0.515 | [0.32 GB, tagged MIT](https://huggingface.co/aonuzhdin/FUSED); needs integration |
| DinoLizer | [0.55 nine-set average](https://arxiv.org/pdf/2511.20722); CocoGlide 0.74, SAGI-D regenerated 0.29, spliced 0.56 | [Code](https://github.com/anonyme610/dinolizer), Nextcloud weights, no stated license; needs integration |

Run the first two, and add FUSED only if it loads quickly. TruFor-DiffusionPrint's provenance needs care. The paper describes [fine-tuning on TGIF2 fully regenerated images](https://arxiv.org/html/2604.12443), while the repository's notes record a checkpoint run name that [also mentions SAGI-D](../docs/forensic_moe_prototype_v1_requirements.md). Two tempting downloads are not worth the slot: the [DINOv3-IML weights](https://github.com/Irennnne/DINOv3-IML) come from classical training, and the [official TruFor weights](https://github.com/grip-unina/TruFor/blob/main/TruFor_train_test/README.md) were trained on CASIA2 and IMD data, which muddies those scores.

The table below shows what paper-level expert performance would be worth with perfect routing. These are optimistic bounds: the papers use their own splits, resolutions and thresholds.

| Cumulative scenario | Added gain | Benchmark |
|---|---:|---:|
| SD1.5 and SDXL reach MaskCLIP's published IoU | +0.056 | 0.50 |
| Also CocoGlide reaches 0.74 and SAGI-D reaches [0.66](https://arxiv.org/html/2610.21780) | +0.033 | 0.53 |
| Also COCO_Inpaint and IMD2020 reach 0.30 (my assumption) | +0.038 | 0.57 |

The bounds are soft in both directions: [DINO-FIL's comparison](https://arxiv.org/html/2610.21780) puts DinoLizer's CocoGlide score at 0.57, not 0.74. SD1.5-trained models should not be expected to fill the last row. On another inpainting set, INP, [MaskCLIP and FUSED score only 0.13](https://arxiv.org/html/2608.28302v1).

## Replace FOCAL's mask rather than adding to it

No study I found compares fusion rules for a classical localizer and a generative one, but your own diagnostic rules out the obvious choice. At a 0.5 threshold, max and noisy-OR keep every pixel FOCAL marks. On IMD2020, FOCAL v4 [marked 13.4% of the image on average against a 1.3% edit](../docs/focal_v5_diverse_mix_adaptation.md), and missed it. Taking those averages, even a perfect expert would score about 0.09 after a union, and about 0.37 on COCO_Inpaint. Plain averaging has the opposite problem: where FOCAL assigns near-zero probability, an equal-weight mean stays below 0.5 however confident the expert is.

Per-image routing avoids both. The new [probe cache](../scripts/probe_cache.py) and [fusion scorer](../scripts/probe_fuse.py) already support it: they store each model's probability maps, then compare mean, max, noisy-OR, confidence rules, a cross-fitted logistic router and an oracle router with paired confidence intervals, all on CPU. Read `oracle_route` first. It is the ceiling for choosing between two masks, and **an expert whose oracle gain is below about 0.02 should be dropped**. The scorer takes one expert at a time, so routing among three models needs a small extension.

Caching all three models should look like this (I have not run it):

```bash
python scripts/probe_cache.py --sets dev eval --out /content/probes \
  --model v5=KhangTruong/focal-v5-diverse-mix \
  --model mc=configs/experiments/mask_clip/default.yaml \
  --model dp=configs/experiments/trufor/diffusionprint.yaml
```

The script feeds every model the protocol's ImageNet-normalized 512 px input. TruFor converts that back to raw RGB itself, but [MaskCLIP applies its own CLIP normalization only to 0–1 input](../sid_unet/models/mask_clip.py), so compare a few images with normalization off.

Choose rules on the disjoint dev images (up to 40 per set) and report once on the 1,660 evaluation images. A global threshold is not worth tuning: [in-distribution validation preferred 0.70 while the cross-test preferred 0.30](../docs/focal_v5_diverse_mix_adaptation.md). Be clear about what a router proves. Because its dev images come from the same 14 sources as the test images, it measures performance on known domains, not transfer to new ones. An outside set such as [AutoSplice](https://huggingface.co/datasets/KhangTruong/AutoSplice) gives an honest second number.

The score also ignores authentic images, since it [averages only over images with a non-empty mask](../scripts/probe_fuse.py). An empty prediction earns nothing, so image-level "this is clean" gating cannot raise this number. A deployed detector would still need it.

## Train one inpainting specialist on several generator families

The best-supported recipe is an adapted DINO backbone with a light decoder. Adaptation matters: in [DinoLizer's ablation](https://arxiv.org/pdf/2511.20722) a partly frozen model scores 0.40–0.49 and LoRA versions 0.51–0.55. [DINO-FIL](https://arxiv.org/html/2610.21780) reaches 0.71 with a much larger DINOv3 ViT-H+ and 206,065 images, but releases no weights and is too big to replicate here.

Start with **DINOv3 ViT-L/16 with LoRA (rank 32), features from four late layers, a small convolutional decoder, and BCE plus Dice loss**. Fall back to ViT-B if a five-minute probe on the L4 shows ViT-L below about 8 images per second, which would give under 175,000 images in six hours. I found no published L4 throughput for this setup. The [timm DINOv3 copies download without gating](https://huggingface.co/timm/vit_large_patch16_dinov3.lvd1689m) under the DINOv3 license; [DINOv2 with registers](https://huggingface.co/facebook/dinov2-with-registers-large) is the Apache-2.0 alternative. No like-for-like localization comparison separates the two.

| Training source | What it adds | Watch for |
|---|---|---|
| [OpenSDI_train](https://huggingface.co/datasets/nebula/OpenSDI_train) (200,824 rows, 35 GB) | SD1.5 local edits with masks | One generator only |
| [DiffSeg30k](https://huggingface.co/datasets/Chaos2629/Diffseg30k) (26 GB) | Eight editors, including FLUX, SDXL, SD3.5 | Small: 29,000 training images |
| [SAGI-D](https://www.kaggle.com/datasets/giakop/sagi-d/data), train folder | Spliced and regenerated inpaints | Full download is 195 GB |
| [OpenSDID+](https://huggingface.co/datasets/nebula/OpenSDIDplus), SDXL and FLUX parts | Volume on two weak sets | Disjointness from the test split is not stated |
| [COCO-inpainted](https://huggingface.co/datasets/KhangTruong/COCO-inpainted) (122,184 train rows) and [synthetic IMD2020](../docs/forensic_moe_v2_requirements.md) (28,000) | Likely match for the two worst sets | Provenance and overlap unchecked |

Together these run well past 100 GB, so check the VM's free disk and take subsets. The last row is the largest open lever and the largest risk. Those two benchmark sets are worth +0.038 if they reach 0.30, and your training collections carry matching names. **Hash-check them against all 1,660 evaluation images and the dev images before using them**, and report the result as in-domain if the generator matches. Also check COCO_Inpaint's ground truth: an [earlier audit](../docs/focal_pr34_pr35_cross_dataset_failure_forensic_report.md) found 65% of sampled rows had padded images whose size did not match the mask. I did not verify whether the benchmark repair fixed this.

Construction of the data matters as much as volume. Inpainting through a diffusion VAE subtly re-renders the whole image, and [detectors learn that shortcut](https://arxiv.org/html/2602.00192): restoring the original background drops some detectors from about 0.9 accuracy to 0.55. Mix regenerated and pasted-back versions of edits, include real images with empty masks, and add VAE round-trips of real images as negatives. DinoLizer gained [0.04 IoU from labelling VAE reconstruction as its own class](https://arxiv.org/pdf/2511.20722). Include [random-shaped masks alongside object masks](https://arxiv.org/html/2603.28613v1), and augment with JPEG, blur and resizing. Splicing data can stay minimal because the router leaves those images to FOCAL.

For small edits, train on crops taken from native-resolution images. Testing at 1024 px rather than 512 px lifted [DINO-FIL from 0.60 to 0.68](https://arxiv.org/html/2610.21780) at 12 unfrozen layers. Your protocol resizes to 512 before the model sees the image, so high-resolution inference needs its own data path, with probabilities downsampled to 512 for scoring.

## A ten-hour schedule with two exits

| Hours | Work | Decision |
|---|---|---|
| Before the GPU | Prepare download scripts, hash check, training config | Do not spend L4 time writing code |
| 0–1.5 | Cache v5, MaskCLIP and TruFor-DiffusionPrint; score routers; download data meanwhile | Keep experts that clear the oracle test |
| 1.5–2 | Throughput probe; check preprocessing and masks on a few samples | Choose ViT-L or ViT-B |
| 2–8 | Train specialist, checkpointing to Hugging Face | At hour 4, stop if it trails the downloaded experts on generative dev images |
| 8–9 | Cache specialist, refit router, score evaluation set once | Keep the router only if the paired interval excludes zero |
| 9–10 | Push weights and write up | |

Caching FOCAL costs roughly 30–45 minutes, based on the [logged evaluation speed](../docs/focal_v5_diverse_mix_adaptation.md) of about 1 image per second, so cache it once. Before trusting any expert's score, confirm it comes near its published number on a comparable set: a wrong input normalization or checkpoint load looks exactly like a weak model. If training fails, the router over downloaded experts is still a shippable result.

## Conclusion

The v5 experiments read as a ceiling on one architecture more than on the task. FOCAL is a strong splicing detector being averaged against questions it cannot answer, and the potential gain from letting something else answer them is far larger than anything further tuning has produced. That also changes what to measure: track oracle-routing gain per expert and IoU per generator family, because a single 14-set mean hides which model earned which point.

Two unknowns decide where you land, and both are cheap to resolve. Published expert scores have not been reproduced on your samples, and nobody has shown a model that reads COCO_Inpaint or your synthetic IMD2020. The first is answered in the opening 90 minutes. The second turns on whether your training collections match those test sets without overlapping them.
