import pytest
import numpy as np
import torch
from sid_unet.metrics.segmentation import compute_binary_metrics, compute_binary_auroc, SegmentationMetricTracker
from sid_unet.metrics.classification import ClassificationMetricTracker


def test_perfect_mask_metrics():
    target = np.ones((100, 100), dtype=np.float32)
    pred = np.ones((100, 100), dtype=np.float32)

    m = compute_binary_metrics(pred, target)
    assert m["iou"] == 1.0
    assert m["dice"] == 1.0
    assert m["f1"] == 1.0
    assert m["pixel_f1"] == 1.0
    assert m["pixel_acc"] == 1.0
    assert m["precision"] == 1.0
    assert m["recall"] == 1.0
    assert m["auroc"] == 1.0
    assert m["pixel_auroc"] == 1.0


def test_empty_mask_metrics():
    target = np.zeros((100, 100), dtype=np.float32)
    pred = np.zeros((100, 100), dtype=np.float32)

    m = compute_binary_metrics(pred, target)
    assert m["iou"] == 1.0
    assert m["f1"] == 1.0
    assert m["pixel_f1"] == 1.0
    assert m["pixel_acc"] == 1.0
    assert m["auroc"] == 1.0
    assert m["pixel_auroc"] == 1.0


def test_auroc_metric_calculation():
    # 50% positive, 50% negative with perfect ranked probabilities
    target = np.zeros((10, 10), dtype=np.float32)
    target[:5, :] = 1.0
    pred_probs = np.zeros((10, 10), dtype=np.float32)
    pred_probs[:5, :] = 0.9
    pred_probs[5:, :] = 0.1

    auroc = compute_binary_auroc(pred_probs, target)
    assert auroc == 1.0

    # Inverted predictions
    pred_probs_inv = 1.0 - pred_probs
    auroc_inv = compute_binary_auroc(pred_probs_inv, target)
    assert auroc_inv == 0.0


def test_segmentation_tracker_per_label():
    tracker = SegmentationMetricTracker(threshold=0.5)

    # Batch of 3 samples: labels 0, 1, 2
    # Start with strongly negative logits (-10.0 => prob ~ 0.0)
    preds = torch.full((3, 1, 32, 32), -10.0)
    targets = torch.zeros(3, 1, 32, 32)
    labels = torch.tensor([0, 1, 2])

    # Sample 0 (Real): target 0, pred -10.0 (0) -> perfect
    # Sample 1 (Synthetic): target 1, pred -10.0 (0) -> total mismatch
    targets[1, 0, :, :] = 1.0
    # Sample 2 (Tampered): half target 1, half pred 1
    targets[2, 0, :16, :] = 1.0
    preds[2, 0, :16, :] = 10.0  # High positive logit -> prob ~ 1.0

    tracker.update(preds, targets, labels)
    overall, per_label = tracker.compute()

    assert 0 in per_label
    assert 1 in per_label
    assert 2 in per_label
    assert per_label[0]["iou"] == 1.0
    assert per_label[0]["f1"] == 1.0
    assert per_label[0]["auroc"] == 1.0
    assert per_label[1]["iou"] == 0.0
    assert per_label[2]["iou"] == 1.0
    assert "pixel_f1" in overall
    assert "pixel_auroc" in overall


def test_segmentation_tracker_per_dataset():
    tracker = SegmentationMetricTracker(threshold=0.5)

    preds = torch.full((3, 1, 32, 32), -10.0)
    targets = torch.zeros(3, 1, 32, 32)
    labels = torch.tensor([0, 1, 2])
    datasets = ["CASIA_v2", "CocoGlide", "CASIA_v2"]

    targets[1, 0, :, :] = 1.0  # Sample 1: target all 1s, pred -10 => IoU 0.0
    targets[2, 0, :16, :] = 1.0
    preds[2, 0, :16, :] = 10.0  # Sample 2: target top half 1s, pred top half 1s => IoU 1.0

    tracker.update(preds, targets, labels, datasets=datasets)

    per_dataset = tracker.compute_per_dataset()
    assert "CASIA_v2" in per_dataset
    assert "CocoGlide" in per_dataset
    assert per_dataset["CASIA_v2"]["samples"] == 2
    assert per_dataset["CocoGlide"]["samples"] == 1
    assert per_dataset["CocoGlide"]["iou"] == 0.0

    # Also test compute(return_per_dataset=True)
    overall, per_label, per_ds = tracker.compute(return_per_dataset=True)
    assert per_ds == per_dataset
    assert tracker.per_dataset_metrics == per_dataset


def test_classification_tracker():
    tracker = ClassificationMetricTracker(num_classes=3)
    logits = torch.tensor([
        [10.0, 0.0, 0.0],  # Pred 0, Target 0
        [0.0, 10.0, 0.0],  # Pred 1, Target 1
        [0.0, 0.0, 10.0],  # Pred 2, Target 2
        [10.0, 0.0, 0.0],  # Pred 0, Target 1 (wrong)
    ])
    targets = torch.tensor([0, 1, 2, 1])

    tracker.update(logits, targets)
    metrics, cm = tracker.compute()

    assert metrics["aux_accuracy"] == 0.75
    assert "aux_auroc" in metrics
    assert len(cm) == 3
    assert cm[0][0] == 1 # Target 0, Pred 0
    assert cm[1][1] == 1 # Target 1, Pred 1
    assert cm[1][0] == 1 # Target 1, Pred 0
    assert cm[2][2] == 1 # Target 2, Pred 2


def test_segmentation_tracker_with_binary_and_prob_masks():
    tracker = SegmentationMetricTracker(threshold=0.5)

    # Clean authentic image with perfect zero binary mask
    post_masks = torch.zeros(2, 1, 32, 32, dtype=torch.float32)
    targets = torch.zeros(2, 1, 32, 32, dtype=torch.float32)
    labels = torch.tensor([0, 0])

    tracker.update(post_masks, targets, labels)
    overall, per_label = tracker.compute()

    assert overall["iou"] == 1.0
    assert overall["dice"] == 1.0
    assert overall["pixel_acc"] == 1.0
    assert overall["precision"] == 1.0
    assert overall["recall"] == 1.0
    assert overall["specificity"] == 1.0
    assert per_label[0]["iou"] == 1.0


def test_soft_target_auroc():
    # Soft target with fractional float values >= 0.5 (e.g. 0.8)
    target = np.array([0.0, 0.8], dtype=np.float32)
    pred = np.array([0.1, 0.9], dtype=np.float32)

    auroc = compute_binary_auroc(pred, target)
    assert auroc == 1.0


def test_tied_predictions_auroc():
    # Constant/tied predictions on mixed target
    target = np.array([0.0, 1.0], dtype=np.float32)
    pred = np.array([0.5, 0.5], dtype=np.float32)

    auroc = compute_binary_auroc(pred, target)
    assert auroc == 0.5


def test_classification_tracker_2d_target_labels():
    # 2D target tensor (B, 1) should not trigger broadcasting comparison bug
    tracker = ClassificationMetricTracker(num_classes=3)
    logits = torch.tensor([
        [10.0, 0.0, 0.0],  # Pred 0, Target 0
        [0.0, 10.0, 0.0],  # Pred 1, Target 1
        [0.0, 0.0, 10.0],  # Pred 2, Target 2
        [10.0, 0.0, 0.0],  # Pred 0, Target 1 (wrong)
    ])
    targets_2d = torch.tensor([[0], [1], [2], [1]])

    tracker.update(logits, targets_2d)
    metrics, cm = tracker.compute()

    assert metrics["aux_accuracy"] == 0.75
    assert len(cm) == 3


def test_classification_tracker_absent_class_macro_f1():
    # Dataset with only classes 0 and 2; perfectly predicted
    tracker = ClassificationMetricTracker(num_classes=3)
    logits = torch.tensor([
        [10.0, 0.0, 0.0],
        [10.0, 0.0, 0.0],
        [0.0, 0.0, 10.0],
        [0.0, 0.0, 10.0],
    ])
    targets = torch.tensor([0, 0, 2, 2])

    tracker.update(logits, targets)
    metrics, _ = tracker.compute()

    assert metrics["aux_accuracy"] == 1.0
    assert metrics["aux_macro_f1"] == 1.0


def test_segmentation_tracker_dynamic_labels():
    tracker = SegmentationMetricTracker(threshold=0.5)
    preds = torch.full((1, 1, 16, 16), -10.0)
    targets = torch.zeros(1, 1, 16, 16)
    labels = torch.tensor([5])  # Unseen label index

    tracker.update(preds, targets, labels)
    _, per_label = tracker.compute()

    assert 5 in per_label
    assert per_label[5]["iou"] == 1.0
    assert "precision" in per_label[5]
    assert "recall" in per_label[5]
    assert "specificity" in per_label[5]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_classification_tracker_low_precision_dtypes(dtype):
    tracker = ClassificationMetricTracker(num_classes=3)
    logits = torch.tensor([
        [10.0, 0.0, 0.0],
        [0.0, 10.0, 0.0],
        [0.0, 0.0, 10.0],
    ], dtype=dtype)
    targets = torch.tensor([0, 1, 2])

    tracker.update(logits, targets)
    metrics, cm = tracker.compute()
    assert metrics["aux_accuracy"] == 1.0
    assert len(cm) == 3


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_segmentation_tracker_low_precision_dtypes(dtype):
    tracker = SegmentationMetricTracker(threshold=0.5)
    preds = torch.full((2, 1, 16, 16), -5.0, dtype=dtype)
    targets = torch.zeros((2, 1, 16, 16), dtype=dtype)
    labels = torch.tensor([0, 0])

    tracker.update(preds, targets, labels)
    overall, per_label = tracker.compute()
    assert overall["iou"] == 1.0
    assert per_label[0]["iou"] == 1.0


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_compute_binary_metrics_low_precision_dtypes(dtype):
    pred = torch.tensor([[0.1, 0.9], [0.2, 0.8]], dtype=dtype)
    target = torch.tensor([[0.0, 1.0], [0.0, 1.0]], dtype=dtype)
    metrics = compute_binary_metrics(pred, target)
    assert metrics["iou"] == 1.0
    assert metrics["pixel_acc"] == 1.0


def test_filter_zero_positive_masks():
    # Sample 0: Authentic image (all zero ground-truth). Model has 1 spurious false positive pixel.
    # IoU for Sample 0 is 0.0 because tp=0, fp=1, fn=0 -> 0/1 = 0.
    # Sample 1: Tampered image with genuine positive region. Model predicts it perfectly (IoU = 1.0).
    targets = torch.zeros((2, 1, 16, 16), dtype=torch.float32)
    targets[1, 0, :8, :] = 1.0  # 128 positive pixels

    preds = torch.zeros((2, 1, 16, 16), dtype=torch.float32)
    preds[0, 0, 0, 0] = 1.0     # 1 false positive pixel
    preds[1, 0, :8, :] = 1.0    # Perfect prediction on positive sample

    # 1. Unfiltered tracker (legacy behavior): Sample 0 pulls the metric down to 0.5
    tracker_unfiltered = SegmentationMetricTracker(threshold=0.5, filter_zero_positive=False)
    tracker_unfiltered.update(preds, targets)
    overall_unfiltered, _ = tracker_unfiltered.compute()
    assert overall_unfiltered["iou"] == pytest.approx(0.5, abs=1e-4)
    assert overall_unfiltered["positive_samples"] == 1
    assert overall_unfiltered["zero_positive_samples"] == 1

    # 2. Filtered tracker (justified behavior): filters out zero-positive mask (Sample 0)
    tracker_filtered = SegmentationMetricTracker(threshold=0.5, filter_zero_positive=True)
    tracker_filtered.update(preds, targets)
    overall_filtered, _ = tracker_filtered.compute()
    assert overall_filtered["iou"] == pytest.approx(1.0, abs=1e-4)
    assert overall_filtered["iou_all"] == pytest.approx(0.5, abs=1e-4)
    assert overall_filtered["iou_positive"] == pytest.approx(1.0, abs=1e-4)
    assert overall_filtered["positive_samples"] == 1
    assert overall_filtered["zero_positive_samples"] == 1


def test_filter_zero_positive_all_zero_fallback():
    # When all samples in evaluation have 0 positive pixels
    targets = torch.zeros((2, 1, 16, 16), dtype=torch.float32)
    preds = torch.zeros((2, 1, 16, 16), dtype=torch.float32)

    tracker = SegmentationMetricTracker(threshold=0.5, filter_zero_positive=True)
    tracker.update(preds, targets)
    overall, per_label = tracker.compute()
    assert overall["positive_samples"] == 0
    assert overall["zero_positive_samples"] == 2
    assert overall["iou"] == 1.0  # clean fallback


def test_classification_tracker_binary_auroc_two_classes():
    # Verify that binary AUROC calculation doesn't throw ValueError or fall back to dummy accuracy
    tracker = ClassificationMetricTracker(num_classes=2)
    # 4 samples: 2 negatives, 2 positives with distinct calibrated probabilities
    logits = torch.tensor([
        [2.0, -2.0],  # sample 0: true 0, pred prob class 1 is small (~0.018)
        [1.0, -1.0],  # sample 1: true 0, pred prob class 1 is small (~0.119)
        [-1.0, 1.0],  # sample 2: true 1, pred prob class 1 is high (~0.881)
        [-2.0, 2.0],  # sample 3: true 1, pred prob class 1 is high (~0.982)
    ])
    targets = torch.tensor([0, 0, 1, 1])

    tracker.update(logits, targets)
    metrics, cm = tracker.compute()

    assert metrics["aux_accuracy"] == 1.0
    assert metrics["aux_auroc"] == 1.0
    assert len(cm) == 2


def test_classification_tracker_single_logit_binary():
    # Models outputting single logit (B, 1) or (B,) for binary classification
    tracker = ClassificationMetricTracker(num_classes=2)
    logits = torch.tensor([[-3.0], [-1.0], [1.0], [3.0]])
    targets = torch.tensor([0, 0, 1, 1])

    tracker.update(logits, targets)
    metrics, cm = tracker.compute()

    assert metrics["aux_accuracy"] == 1.0
    assert metrics["aux_auroc"] == 1.0
    assert cm[0][0] == 2
    assert cm[1][1] == 2


def test_segmentation_tracker_per_label_with_filter_zero_positive():
    tracker = SegmentationMetricTracker(threshold=0.5, filter_zero_positive=True)

    # 3 samples:
    # Sample 0: Label 0 (Real) -> all-zero target, 1 false positive pixel -> iou_sample = 0.0
    # Sample 1: Label 2 (Tampered) -> positive target, perfect prediction -> iou_sample = 1.0
    # Sample 2: Label 2 (Tampered) -> positive target, perfect prediction -> iou_sample = 1.0
    targets = torch.zeros((3, 1, 16, 16), dtype=torch.float32)
    targets[1, 0, :8, :] = 1.0
    targets[2, 0, :8, :] = 1.0

    preds = torch.zeros((3, 1, 16, 16), dtype=torch.float32)
    preds[0, 0, 0, 0] = 1.0  # 1 FP pixel
    preds[1, 0, :8, :] = 1.0
    preds[2, 0, :8, :] = 1.0

    labels = torch.tensor([0, 2, 2])

    tracker.update(preds, targets, labels)
    overall, per_label = tracker.compute()

    # Filtered overall IoU should only include positive samples (samples 1 & 2 -> 1.0)
    assert overall["iou"] == pytest.approx(1.0, abs=1e-4)
    assert overall["positive_samples"] == 2
    assert overall["zero_positive_samples"] == 1

    # Per-label 2 (tampered, positive)
    assert per_label[2]["iou"] == pytest.approx(1.0, abs=1e-4)
    assert per_label[2]["dice"] == pytest.approx(1.0, abs=1e-4)
    assert per_label[2]["positive_samples"] == 2

    # Per-label 0 (real, zero positive pixels) should maintain valid stats
    assert per_label[0]["samples"] == 1
    assert per_label[0]["positive_samples"] == 0


def test_compute_binary_metrics_batch():
    from sid_unet.metrics.segmentation import compute_binary_metrics_batch, compute_binary_auroc_batch

    targets = torch.zeros((3, 1, 16, 16), dtype=torch.float32)
    targets[1, 0, :8, :] = 1.0
    targets[2, 0, :8, :] = 1.0

    preds = torch.zeros((3, 1, 16, 16), dtype=torch.float32)
    preds[1, 0, :8, :] = 1.0
    preds[2, 0, 8:, :] = 1.0

    res = compute_binary_metrics_batch(preds, targets, threshold=0.5, is_logit=False)
    assert res["iou"].shape == (3,)
    assert res["iou"][0].item() == 1.0
    assert res["iou"][1].item() == 1.0
    assert res["iou"][2].item() == 0.0

    assert res["dice"][0].item() == 1.0
    assert res["dice"][1].item() == 1.0
    assert res["dice"][2].item() == 0.0

    assert res["pixel_acc"][0].item() == 1.0
    assert res["pixel_acc"][1].item() == 1.0
    assert res["pixel_acc"][2].item() == 0.0

    assert res["auroc"][1].item() == 1.0
    assert bool(res["has_positive"][0].item()) is False
    assert bool(res["has_positive"][1].item()) is True
    assert bool(res["has_positive"][2].item()) is True


def test_compute_binary_auroc_batch_ties_and_extremes():
    from sid_unet.metrics.segmentation import compute_binary_auroc_batch

    p = torch.tensor([
        [0.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 1.0],
        [0.2, 0.2, 0.8, 0.8],
    ])
    t = torch.tensor([
        [0.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 1.0],
        [0.0, 0.0, 1.0, 1.0],
    ])

    aurocs = compute_binary_auroc_batch(p, t, is_logit=False)
    assert aurocs[0].item() == 1.0
    assert aurocs[1].item() == 1.0
    assert aurocs[2].item() == 1.0


def test_precomputed_auroc_matches_score_masks_and_skips_recomputation(monkeypatch):
    from sid_unet.metrics import segmentation as seg_mod

    targets = torch.zeros((2, 1, 16, 16), dtype=torch.float32)
    targets[0, 0, :8, :] = 1.0
    targets[1, 0, 8:, :] = 1.0

    raw_logits = torch.full((2, 1, 16, 16), -2.0, dtype=torch.float32)
    raw_logits[0, 0, :6, :] = 2.0
    raw_logits[0, 0, 6:8, :] = 0.3
    raw_logits[1, 0, 8:12, :] = 1.5

    bin_preds = (torch.sigmoid(raw_logits) >= 0.7).float()
    labels = torch.tensor([2, 2])
    datasets = ["DS1", "DS2"]

    ref_raw = seg_mod.SegmentationMetricTracker(threshold=0.5)
    ref_post = seg_mod.SegmentationMetricTracker(threshold=0.5)
    fast_raw = seg_mod.SegmentationMetricTracker(threshold=0.5)
    fast_post = seg_mod.SegmentationMetricTracker(threshold=0.5)

    ref_raw.update(raw_logits, targets, labels, is_logit=True, datasets=datasets)
    ref_post.update(bin_preds, targets, labels, is_logit=False, datasets=datasets, score_masks=raw_logits, score_is_logit=True)

    call_count = 0
    orig_auroc_fn = seg_mod.compute_binary_auroc_batch

    def counted_auroc(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        return orig_auroc_fn(*args, **kwargs)

    monkeypatch.setattr(seg_mod, "compute_binary_auroc_batch", counted_auroc)

    precomputed = fast_raw.update(raw_logits, targets, labels, is_logit=True, datasets=datasets)
    assert precomputed is not None and precomputed.shape == (2,)
    assert call_count == 1

    # Passing precomputed_auroc for binary masks must NOT call compute_binary_auroc_batch again
    fast_post.update(bin_preds, targets, labels, is_logit=False, datasets=datasets, precomputed_auroc=precomputed)
    assert call_count == 1
    assert fast_post._used_continuous_score_masks is True

    ref_m, _ = ref_post.compute()
    fast_m, _ = fast_post.compute()
    for key in ("iou", "dice", "f1", "auroc", "pixel_auroc", "binary_auroc", "pixel_acc"):
        assert fast_m[key] == pytest.approx(ref_m[key], abs=1e-6)





def test_tracker_reports_false_alarms_on_authentic_images():
    target = torch.zeros(4, 1, 20, 20)
    target[0, 0, :10] = 1  # the one edited image
    pred = torch.zeros(4, 1, 20, 20)
    pred[0, 0, :10] = 1
    pred[2, 0, 0, 0] = 1  # authentic, 0.25 % marked: a region, but under the flag area
    pred[3, 0, :2] = 1  # authentic, 10 % marked: flagged

    tracker = SegmentationMetricTracker(filter_zero_positive=True)
    tracker.update(pred[:2], target[:2], is_logit=False, datasets=["a", "a"])
    tracker.update(pred[2:], target[2:], is_logit=False, datasets=["a", "b"])
    overall, _ = tracker.compute()

    assert overall["iou"] == pytest.approx(1.0)  # the headline still averages edited images only
    assert overall["authentic_images"] == 3
    assert overall["authentic_flagged_rate"] == pytest.approx(1 / 3)
    assert overall["authentic_any_region_rate"] == pytest.approx(2 / 3)
    assert overall["authentic_marked_area"] == pytest.approx((0 + 0.0025 + 0.1) / 3)
    per_dataset = tracker.compute_per_dataset()
    assert per_dataset["a"]["authentic_flagged_rate"] == 0.0
    assert per_dataset["b"]["authentic_flagged_rate"] == 1.0


def test_tracker_omits_authentic_rates_without_authentic_images():
    tracker = SegmentationMetricTracker()
    mask = torch.ones(1, 1, 4, 4)
    tracker.update(mask, mask, is_logit=False)
    overall, _ = tracker.compute()
    assert "authentic_flagged_rate" not in overall
