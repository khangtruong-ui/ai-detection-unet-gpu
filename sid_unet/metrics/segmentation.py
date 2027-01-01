"""
Segmentation metrics: IoU, Dice / Pixel F1, AUROC, Pixel Accuracy, Precision, Recall, and Specificity.
Includes robust per-sample edge case handling and running accumulators.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
import torch
from sklearn.metrics import roc_auc_score


from scipy.stats import rankdata

#: an authentic image counts as flagged when more than this share of its area is marked
AUTHENTIC_FLAG_AREA = 0.01

__all__ = [
    "AUTHENTIC_FLAG_AREA",
    "compute_binary_auroc",
    "compute_binary_auroc_batch",
    "compute_binary_metrics",
    "compute_binary_metrics_batch",
    "SegmentationMetricTracker",
]


def compute_binary_auroc(
    pred_probs: Union[torch.Tensor, np.ndarray],
    target_mask: Union[torch.Tensor, np.ndarray],
    is_logit: Optional[bool] = None,
) -> float:
    """
    Compute Area Under the Receiver Operating Characteristic (AUROC) curve on continuous pixel probabilities.
    Robustly handles single-class masks (all-authentic or all-tampered), soft labels, ties, and raw logits.
    """
    if isinstance(pred_probs, torch.Tensor):
        p = pred_probs.detach().cpu().float().numpy().astype(np.float64)
    else:
        p = np.asarray(pred_probs, dtype=np.float64)

    if isinstance(target_mask, torch.Tensor):
        t = target_mask.detach().cpu().float().numpy().astype(np.float64)
    else:
        t = np.asarray(target_mask, dtype=np.float64)

    # Sanitize NaNs and Infs if any
    p = np.nan_to_num(p, nan=0.0, posinf=1.0, neginf=0.0)
    t = np.nan_to_num(t, nan=0.0, posinf=1.0, neginf=0.0)

    # Convert to probabilities via sigmoid if logits
    if is_logit is True:
        p = 1.0 / (1.0 + np.exp(-np.clip(p, -500.0, 500.0)))
    elif is_logit is False:
        pass
    elif np.any(p < 0.0) or np.any(p > 1.0):
        p = 1.0 / (1.0 + np.exp(-np.clip(p, -500.0, 500.0)))

    p_flat = p.flatten()
    t_flat = (t >= 0.5).flatten().astype(np.int32)

    n_pos = int(np.sum(t_flat))
    n_neg = len(t_flat) - n_pos

    # If all pixels are negative (authentic image)
    if n_pos == 0:
        mean_p = float(np.mean(p_flat))
        return 1.0 if mean_p < 0.5 else max(0.0, 1.0 - mean_p)

    # If all pixels are positive (fully synthetic image)
    if n_neg == 0:
        mean_p = float(np.mean(p_flat))
        return 1.0 if mean_p >= 0.5 else max(0.0, mean_p)

    try:
        return float(roc_auc_score(t_flat, p_flat))
    except Exception:
        # Fallback to Mann-Whitney U calculation using midranks for tied values
        ranks = rankdata(p_flat)
        pos_rank_sum = float(np.sum(ranks[t_flat == 1]))
        u_stat = pos_rank_sum - (n_pos * (n_pos + 1)) / 2.0
        return float(u_stat / (n_pos * n_neg))


def compute_binary_metrics(
    pred_mask: Union[torch.Tensor, np.ndarray],
    target_mask: Union[torch.Tensor, np.ndarray],
    threshold: float = 0.5,
    eps: float = 1e-7,
    is_logit: Optional[bool] = None,
) -> Dict[str, float]:
    """
    Compute binary segmentation metrics for a single sample or batch,
    including Pixel F1 score and AUROC.
    pred_mask: Float tensor/array with probabilities, logits, or binary values.
    target_mask: Float/Int tensor/array in {0, 1} or continuous [0, 1].
    """
    if isinstance(pred_mask, torch.Tensor):
        p_raw = pred_mask.detach().cpu().float().numpy().astype(np.float64)
    else:
        p_raw = np.asarray(pred_mask, dtype=np.float64)

    if isinstance(target_mask, torch.Tensor):
        t_raw = target_mask.detach().cpu().float().numpy().astype(np.float64)
    else:
        t_raw = np.asarray(target_mask, dtype=np.float64)

    p_raw = np.nan_to_num(p_raw, nan=0.0, posinf=1.0, neginf=0.0)
    t_raw = np.nan_to_num(t_raw, nan=0.0, posinf=1.0, neginf=0.0)

    # Convert to probabilities via sigmoid if logits
    if is_logit is True:
        p_probs = 1.0 / (1.0 + np.exp(-np.clip(p_raw, -500.0, 500.0)))
    elif is_logit is False:
        p_probs = p_raw
    elif np.any(p_raw < 0.0) or np.any(p_raw > 1.0):
        p_probs = 1.0 / (1.0 + np.exp(-np.clip(p_raw, -500.0, 500.0)))
    else:
        p_probs = p_raw

    p = (p_probs >= threshold).astype(np.bool_)
    t = (t_raw >= threshold).astype(np.bool_)

    p_flat = p.flatten()
    t_flat = t.flatten()

    tp = int(np.sum(p_flat & t_flat))
    fp = int(np.sum(p_flat & (~t_flat)))
    fn = int(np.sum((~p_flat) & t_flat))
    tn = int(np.sum((~p_flat) & (~t_flat)))
    total_pixels = float(len(t_flat))

    # Pixel Accuracy
    pixel_acc = (tp + tn) / max(total_pixels, 1.0)

    # Intersection over Union (IoU) & Dice / Pixel F1
    union = tp + fp + fn
    if union == 0:
        # Both prediction and target are entirely background (e.g. authentic image with perfect prediction)
        iou = 1.0
        dice = 1.0
    else:
        iou = float(tp) / float(union)
        dice = (2.0 * float(tp)) / float(2 * tp + fp + fn)

    pixel_f1 = dice

    # Pristine background F1 and Macro F1 (macro-averaged over foreground and pristine background)
    denom_pristine = 2 * tn + fn + fp
    f1_pristine = (2.0 * float(tn)) / float(denom_pristine) if denom_pristine > 0 else 1.0
    macro_f1 = (dice + f1_pristine) / 2.0

    # Precision, Recall, Specificity
    precision = float(tp) / float(tp + fp) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    recall = float(tp) / float(tp + fn) if (tp + fn) > 0 else (1.0 if fp == 0 else 0.0)
    specificity = float(tn) / float(tn + fp) if (tn + fp) > 0 else 1.0

    # AUROC
    auroc = compute_binary_auroc(p_probs, t_raw, is_logit=False)

    return {
        "iou": float(iou),
        "dice": float(dice),
        "f1": float(pixel_f1),
        "pixel_f1": float(pixel_f1),
        "macro_f1": float(macro_f1),
        "f1_pristine": float(f1_pristine),
        "auroc": float(auroc),
        "pixel_auroc": float(auroc),
        "pixel_acc": float(pixel_acc),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "num_positive_pixels": int(tp + fn),
        "has_positive": bool((tp + fn) > 0),
    }


def compute_binary_auroc_batch(
    pred_probs: torch.Tensor,
    target_masks: torch.Tensor,
    is_logit: Optional[bool] = None,
) -> torch.Tensor:
    """
    Compute AUROC curve on continuous pixel probabilities across a batch of masks on device.
    Robustly handles single-class masks (all-authentic or all-tampered), soft labels, ties, and raw logits.

    Args:
        pred_probs: Tensor of shape (B, 1, H, W), (B, H, W), or (B, N).
        target_masks: Tensor of same shape with ground truth values.
        is_logit: Optional bool indicating if pred_probs are logits.

    Returns:
        torch.Tensor of shape (B,) containing AUROC scores in [0.0, 1.0].
    """
    if pred_probs.dim() > 2:
        p = pred_probs.reshape(pred_probs.size(0), -1).float()
    else:
        p = pred_probs.float()

    if target_masks.dim() > 2:
        t = target_masks.reshape(target_masks.size(0), -1).float()
    else:
        t = target_masks.float()

    p = torch.nan_to_num(p, nan=0.0, posinf=1.0, neginf=0.0)
    t = torch.nan_to_num(t, nan=0.0, posinf=1.0, neginf=0.0)

    if is_logit is True:
        p = torch.sigmoid(p.clamp(-500.0, 500.0))
    elif is_logit is False:
        pass
    elif (p < 0.0).any() or (p > 1.0).any():
        p = torch.sigmoid(p.clamp(-500.0, 500.0))

    t_bin = (t >= 0.5).long()
    b, n = p.shape
    device = p.device

    n_pos = t_bin.sum(dim=-1).double()
    n_neg = (n - n_pos).double()

    # Fast path: sort along last dim
    sorted_p, sort_idx = torch.sort(p, dim=-1)
    sorted_t = torch.gather(t_bin, dim=-1, index=sort_idx)

    diff = sorted_p[:, 1:] != sorted_p[:, :-1]
    diff_count = diff.sum(dim=-1)
    is_binary = diff_count <= 1
    has_ties = diff_count < (n - 1)

    ranks = torch.arange(1, n + 1, device=device, dtype=torch.float64).unsqueeze(0).expand(b, n)
    pos_rank_sum = (ranks * sorted_t.double()).sum(dim=-1)
    u_stat = pos_rank_sum - (n_pos * (n_pos + 1.0)) / 2.0
    auroc_no_ties = (u_stat / (n_pos * n_neg).clamp(min=1e-7)).float()

    aurocs = torch.empty(b, dtype=torch.float32, device=device)
    for i in range(b):
        np_i = int(n_pos[i].item())
        nn_i = int(n_neg[i].item())
        if np_i == 0:
            mp = float(p[i].mean().item())
            aurocs[i] = 1.0 if mp < 0.5 else max(0.0, 1.0 - mp)
        elif nn_i == 0:
            mp = float(p[i].mean().item())
            aurocs[i] = 1.0 if mp >= 0.5 else max(0.0, mp)
        elif is_binary[i]:
            if diff_count[i] == 0:
                aurocs[i] = 0.5
            else:
                p_bin = p[i] >= 0.5
                tp = float((p_bin & (t_bin[i] == 1)).sum().item())
                tn = float(((~p_bin) & (t_bin[i] == 0)).sum().item())
                rec = tp / np_i
                spec = tn / nn_i
                aurocs[i] = (rec + spec) / 2.0
        elif not has_ties[i].item():
            aurocs[i] = auroc_no_ties[i]
        else:
            diff_i = diff[i]
            if not diff_i.any():
                aurocs[i] = 0.5
            else:
                split_idx = torch.nonzero(diff_i, as_tuple=False).flatten() + 1
                starts = torch.cat([torch.tensor([0], device=device), split_idx])
                ends = torch.cat([split_idx, torch.tensor([n], device=device)])
                midranks = (starts + ends + 1).to(torch.float64) / 2.0
                repeats = ends - starts
                sorted_ranks = torch.repeat_interleave(midranks, repeats)
                pos_r_sum = (sorted_ranks * sorted_t[i].to(torch.float64)).sum().item()
                u_i = pos_r_sum - (np_i * (np_i + 1)) / 2.0
                aurocs[i] = float(u_i / (np_i * nn_i))

    return aurocs


def compute_binary_metrics_batch(
    pred_masks: torch.Tensor,
    target_masks: torch.Tensor,
    threshold: float = 0.5,
    is_logit: Optional[bool] = None,
    score_masks: Optional[torch.Tensor] = None,
    score_is_logit: Optional[bool] = None,
    precomputed_auroc: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """
    Compute binary segmentation metrics (IoU, Dice/F1, AUROC, Accuracy, Precision, Recall, Specificity)
    in parallel across a batch on the tensor's native device.

    Args:
        pred_masks: Tensor of shape (B, 1, H, W) or (B, H, W) with logits or probabilities.
        target_masks: Tensor of shape (B, 1, H, W) or (B, H, W) with ground truth masks.
        threshold: Binarization probability threshold.
        is_logit: Optional bool indicating if pred_masks are raw logits.
        score_masks: Optional continuous score tensor (e.g. raw model logits) for threshold-free AUROC
            even when ``pred_masks`` are binarized (e.g. after mask post-processing).
        score_is_logit: Optional bool indicating if ``score_masks`` are raw logits.
        precomputed_auroc: Optional per-sample AUROC tensor of shape ``(B,)`` already computed on the same
            underlying continuous score masks (avoids redundant threshold-free AUROC sorting).

    Returns:
        Dict mapping metric name to 1D Tensor of shape (B,) on same device.
    """
    if pred_masks.dim() > 2:
        p_raw = pred_masks.reshape(pred_masks.size(0), -1).float()
    else:
        p_raw = pred_masks.float()

    if target_masks.dim() > 2:
        t_raw = target_masks.reshape(target_masks.size(0), -1).float()
    else:
        t_raw = target_masks.float()

    p_raw = torch.nan_to_num(p_raw, nan=0.0, posinf=1.0, neginf=0.0)
    t_raw = torch.nan_to_num(t_raw, nan=0.0, posinf=1.0, neginf=0.0)

    if is_logit is True:
        p_probs = torch.sigmoid(p_raw.clamp(-500.0, 500.0))
    elif is_logit is False:
        p_probs = p_raw
    elif (p_raw < 0.0).any() or (p_raw > 1.0).any():
        p_probs = torch.sigmoid(p_raw.clamp(-500.0, 500.0))
    else:
        p_probs = p_raw

    p_bin = p_probs >= threshold
    t_bin = t_raw >= threshold

    tp = (p_bin & t_bin).sum(dim=-1).float()
    fp = (p_bin & (~t_bin)).sum(dim=-1).float()
    fn = ((~p_bin) & t_bin).sum(dim=-1).float()
    tn = ((~p_bin) & (~t_bin)).sum(dim=-1).float()
    total_pixels = float(p_raw.size(-1))

    pixel_acc = (tp + tn) / max(total_pixels, 1.0)
    union = tp + fp + fn
    iou = torch.where(union == 0, torch.ones_like(union), tp / union.clamp(min=1e-7))
    dice = torch.where(union == 0, torch.ones_like(union), (2.0 * tp) / (2.0 * tp + fp + fn).clamp(min=1e-7))
    pixel_f1 = dice

    # Pristine background F1 and Macro F1 (macro-averaged over foreground and pristine background)
    denom_pristine = 2.0 * tn + fn + fp
    f1_pristine = torch.where(denom_pristine > 0, (2.0 * tn) / denom_pristine.clamp(min=1e-7), torch.ones_like(tn))
    macro_f1 = (dice + f1_pristine) / 2.0

    prec_denom = tp + fp
    precision = torch.where(prec_denom > 0, tp / prec_denom.clamp(min=1e-7), torch.where(fn == 0, torch.ones_like(tp), torch.zeros_like(tp)))

    rec_denom = tp + fn
    recall = torch.where(rec_denom > 0, tp / rec_denom.clamp(min=1e-7), torch.where(fp == 0, torch.ones_like(tp), torch.zeros_like(tp)))

    spec_denom = tn + fp
    specificity = torch.where(spec_denom > 0, tn / spec_denom.clamp(min=1e-7), torch.ones_like(tn))

    if is_logit is False and ((p_raw == 0.0) | (p_raw == 1.0)).all():
        # Fast exact analytical AUROC for binary masks with single-class parity to compute_binary_auroc_batch
        mean_p = p_probs.mean(dim=-1)
        zero_pos_auroc = torch.where(
            mean_p < 0.5,
            torch.ones_like(mean_p),
            (1.0 - mean_p).clamp(min=0.0),
        )
        zero_neg_auroc = torch.where(
            mean_p >= 0.5,
            torch.ones_like(mean_p),
            mean_p.clamp(min=0.0),
        )
        binary_auroc = torch.where(
            rec_denom == 0,
            zero_pos_auroc,
            torch.where(spec_denom == 0, zero_neg_auroc, (recall + specificity) / 2.0),
        )
    else:
        binary_auroc = compute_binary_auroc_batch(p_probs, t_raw, is_logit=False)

    if precomputed_auroc is not None:
        auroc = precomputed_auroc.to(device=p_raw.device, dtype=torch.float32).reshape(-1)
    elif score_masks is not None:
        s_raw = score_masks.reshape(score_masks.size(0), -1).float() if score_masks.dim() > 2 else score_masks.float()
        auroc = compute_binary_auroc_batch(s_raw, t_raw, is_logit=score_is_logit)
    else:
        auroc = binary_auroc

    num_pos = (tp + fn).long()
    has_pos = (tp + fn) > 0

    return {
        "iou": iou,
        "dice": dice,
        "f1": pixel_f1,
        "pixel_f1": pixel_f1,
        "macro_f1": macro_f1,
        "f1_pristine": f1_pristine,
        "auroc": auroc,
        "pixel_auroc": auroc,
        "binary_auroc": binary_auroc,
        "pixel_acc": pixel_acc,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "num_positive_pixels": num_pos,
        "has_positive": has_pos,
        "pred_area": (tp + fp) / max(total_pixels, 1.0),
    }


class SegmentationMetricTracker:
    """Accumulates and computes dataset-wide aggregated and per-label segmentation metrics including F1 and AUROC.
    
    Images without any ground-truth positive pixel (authentic pictures) are also summarised on their own,
    whatever ``filter_zero_positive`` says: ``authentic_flagged_rate`` (share with more than
    ``AUTHENTIC_FLAG_AREA`` of the area marked), ``authentic_any_region_rate`` and ``authentic_marked_area``.

    Args:
        threshold (float): Probability threshold for binarizing predictions (default: 0.5).
        filter_zero_positive (bool): When True, filters out images with zero ground-truth positive pixels
            when calculating average IoU and Dice, preventing unmanipulated images from falsely pulling
            down the segmentation metric (default: False).
    """

    def __init__(self, threshold: float = 0.5, filter_zero_positive: bool = False, confidence_level: float = 0.95):
        self.threshold = threshold
        self.filter_zero_positive = filter_zero_positive
        self.confidence_level = float(confidence_level)
        self.reset()

    @staticmethod
    def _new_subgroup_stat() -> Dict[str, Any]:
        from sid_unet.metrics.confidence import OnlineVarianceTracker

        all_keys = ["iou", "dice", "f1", "pixel_f1", "macro_f1", "auroc", "pixel_auroc", "pixel_acc", "precision", "recall", "specificity"]
        pos_keys = ["iou", "dice", "f1", "pixel_f1", "macro_f1", "precision", "recall"]
        return {
            "iou_sum": 0.0, "dice_sum": 0.0, "f1_sum": 0.0, "macro_f1_sum": 0.0, "auroc_sum": 0.0,
            "pixel_acc_sum": 0.0, "precision_sum": 0.0, "recall_sum": 0.0, "specificity_sum": 0.0,
            "count": 0, "pos_count": 0,
            "iou_pos_sum": 0.0, "dice_pos_sum": 0.0, "f1_pos_sum": 0.0, "macro_f1_pos_sum": 0.0,
            "precision_pos_sum": 0.0, "recall_pos_sum": 0.0,
            "_var_all": OnlineVarianceTracker(all_keys),
            "_var_pos": OnlineVarianceTracker(pos_keys),
        }

    @staticmethod
    def _authentic_rates(areas: Sequence[float]) -> Dict[str, float]:
        """False-alarm summary of the predicted area shares of authentic images; empty if there are none."""
        if not areas:
            return {}
        a = np.asarray(areas, dtype=np.float64)
        return {
            "authentic_images": float(a.size),
            "authentic_flagged_rate": float((a > AUTHENTIC_FLAG_AREA).mean()),
            "authentic_any_region_rate": float((a > 0).mean()),
            "authentic_marked_area": float(a.mean()),
        }

    @staticmethod
    def _compute_batch_sums_and_m2(
        batch_metrics: Dict[str, torch.Tensor],
        keys: Sequence[str],
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[int, Dict[str, float], Dict[str, float]]:
        vals = torch.stack([batch_metrics[k][mask] if mask is not None else batch_metrics[k] for k in keys]).float()
        n = int(vals.size(1))
        if n == 0:
            return 0, {k: 0.0 for k in keys}, {k: 0.0 for k in keys}
        b_sums = vals.sum(dim=1)
        b_means = b_sums / float(n)
        b_m2s = ((vals - b_means.unsqueeze(1)) ** 2).sum(dim=1)
        packed = torch.cat([b_sums, b_m2s]).detach().cpu().tolist()
        k_len = len(keys)
        return (
            n,
            {k: packed[idx] for idx, k in enumerate(keys)},
            {k: packed[k_len + idx] for idx, k in enumerate(keys)},
        )

    def _build_ci_map(
        self,
        var_all: Any,
        var_pos: Any,
        pos_count: int,
        use_positive_primary: bool,
    ) -> Dict[str, Dict[str, float]]:
        cl = self.confidence_level
        all_keys = ["iou", "dice", "f1", "pixel_f1", "macro_f1", "auroc", "pixel_auroc", "pixel_acc", "precision", "recall", "specificity"]
        pos_metric_keys = ["iou", "dice", "f1", "precision", "recall"]
        ci_map: Dict[str, Dict[str, float]] = {}

        for k in all_keys:
            if use_positive_primary and k in pos_metric_keys and pos_count > 0:
                ci_map[k] = var_pos.ci_for(k, confidence_level=cl)
            elif use_positive_primary and k == "pixel_f1" and pos_count > 0:
                ci_map[k] = var_pos.ci_for("f1", confidence_level=cl)
            else:
                ci_map[k] = var_all.ci_for(k, confidence_level=cl)

        for k in ("iou", "dice", "f1", "macro_f1", "precision", "recall"):
            ci_map[f"{k}_all"] = var_all.ci_for(k, confidence_level=cl)
        for k in pos_metric_keys:
            ci_map[f"{k}_positive"] = (
                var_pos.ci_for(k, confidence_level=cl)
                if pos_count > 0
                else var_all.ci_for(k, confidence_level=cl)
            )
        return ci_map

    def reset(self):
        from sid_unet.metrics.confidence import OnlineVarianceTracker

        self.total_samples = 0
        self.positive_samples = 0
        self.zero_positive_samples = 0
        self.binary_auroc_sum: float = 0.0
        self._used_continuous_score_masks: bool = False
        self.metrics_sum: Dict[str, float] = {
            "iou": 0.0,
            "dice": 0.0,
            "f1": 0.0,
            "pixel_f1": 0.0,
            "macro_f1": 0.0,
            "auroc": 0.0,
            "pixel_auroc": 0.0,
            "pixel_acc": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "specificity": 0.0,
        }
        self.positive_metrics_sum: Dict[str, float] = {
            "iou": 0.0,
            "dice": 0.0,
            "f1": 0.0,
            "pixel_f1": 0.0,
            "macro_f1": 0.0,
            "precision": 0.0,
            "recall": 0.0,
        }
        self._var_all = OnlineVarianceTracker(list(self.metrics_sum.keys()))
        self._var_pos = OnlineVarianceTracker(list(self.positive_metrics_sum.keys()))
        # Per-label accumulator (0: Real, 1: Fully AI, 2: Partially AI, plus dynamic labels)
        self.per_label_stats: Dict[int, Dict[str, Any]] = {
            0: self._new_subgroup_stat(),
            1: self._new_subgroup_stat(),
            2: self._new_subgroup_stat(),
        }
        self.per_dataset_stats: Dict[str, Dict[str, Any]] = {}
        self._authentic_areas: List[float] = []
        self._authentic_areas_by_dataset: Dict[str, List[float]] = {}

    def update(
        self,
        pred_masks: torch.Tensor,
        target_masks: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        is_logit: Optional[bool] = None,
        datasets: Optional[Union[List[str], Sequence[str]]] = None,
        score_masks: Optional[torch.Tensor] = None,
        score_is_logit: Optional[bool] = None,
        precomputed_auroc: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        """
        Update tracker with batch predictions and ground truth.
        pred_masks: (B, 1, H, W) or (B, H, W)
        target_masks: (B, 1, H, W) or (B, H, W)
        labels: (B,) or (B, 1)
        is_logit: Optional bool. If True, applies sigmoid. If False, treats as probabilities/binary.
                  If None, automatically detects based on value range (values outside [0, 1] indicate logits).
        score_masks: Optional continuous logits/probabilities for threshold-free AUROC when ``pred_masks``
            are post-processed/binarized.
        score_is_logit: Optional bool indicating if ``score_masks`` are raw logits.
        precomputed_auroc: Optional ``(B,)`` tensor of precomputed continuous AUROC values to reuse
            instead of recomputing ``compute_binary_auroc_batch``.

        Returns:
            Per-sample AUROC tensor of shape ``(B,)`` (or ``None`` if batch is empty).
        """
        if pred_masks.dim() == 4 and pred_masks.size(1) == 1:
            pred_masks = pred_masks.squeeze(1)
        if target_masks.dim() == 4 and target_masks.size(1) == 1:
            target_masks = target_masks.squeeze(1)
        if score_masks is not None and score_masks.dim() == 4 and score_masks.size(1) == 1:
            score_masks = score_masks.squeeze(1)
        target_masks = target_masks.float()

        b = pred_masks.size(0)
        if b == 0:
            return None

        batch_metrics = compute_binary_metrics_batch(
            pred_masks,
            target_masks,
            threshold=self.threshold,
            is_logit=is_logit,
            score_masks=score_masks,
            score_is_logit=score_is_logit,
            precomputed_auroc=precomputed_auroc,
        )

        has_pos = batch_metrics["has_positive"]
        num_pos = int(has_pos.sum().item())

        if num_pos < b:
            authentic = ~has_pos
            areas = batch_metrics["pred_area"][authentic].detach().cpu().tolist()
            self._authentic_areas.extend(areas)
            if datasets is not None:
                rows = authentic.nonzero(as_tuple=False).flatten().detach().cpu().tolist()
                for i, area in zip(rows, areas):
                    if i < len(datasets) and datasets[i] is not None and str(datasets[i]).strip():
                        self._authentic_areas_by_dataset.setdefault(str(datasets[i]).strip(), []).append(area)

        self.total_samples += b
        self.positive_samples += num_pos
        self.zero_positive_samples += (b - num_pos)
        if score_masks is not None or precomputed_auroc is not None:
            self._used_continuous_score_masks = True
        self.binary_auroc_sum += float(batch_metrics["binary_auroc"].sum().item())

        # Global sums & online variance (single batched GPU-to-CPU reduction)
        keys_list = list(self.metrics_sum.keys())
        n_all, sums_dict, m2s_dict = self._compute_batch_sums_and_m2(batch_metrics, keys_list)
        for k in keys_list:
            self.metrics_sum[k] += sums_dict[k]
        self._var_all.merge_batch(n_all, sums_dict, m2s_dict)

        if num_pos > 0:
            pos_keys_list = list(self.positive_metrics_sum.keys())
            n_pos, pos_sums_dict, pos_m2s_dict = self._compute_batch_sums_and_m2(batch_metrics, pos_keys_list, mask=has_pos)
            for k in pos_keys_list:
                self.positive_metrics_sum[k] += pos_sums_dict[k]
            self._var_pos.merge_batch(n_pos, pos_sums_dict, pos_m2s_dict)

        # Per-label stats
        if labels is not None:
            labels_flat = labels.view(-1)
            unique_labels = torch.unique(labels_flat)
            lbl_list = unique_labels.detach().cpu().tolist()
            lbl_keys = ["iou", "dice", "f1", "pixel_f1", "macro_f1", "auroc", "pixel_auroc", "pixel_acc", "precision", "recall", "specificity"]
            pos_lbl_keys = ["iou", "dice", "f1", "pixel_f1", "macro_f1", "precision", "recall"]
            for lbl_val, lbl_t in zip(lbl_list, unique_labels):
                lbl = int(lbl_val)
                if lbl not in self.per_label_stats:
                    self.per_label_stats[lbl] = self._new_subgroup_stat()
                mask_lbl = (labels_flat == lbl_t)
                cnt_lbl = int(mask_lbl.sum().item())
                pos_mask_lbl = mask_lbl & has_pos
                pos_cnt_lbl = int(pos_mask_lbl.sum().item())

                l_stat = self.per_label_stats[lbl]
                l_stat["count"] += cnt_lbl
                l_stat["pos_count"] += pos_cnt_lbl

                n_l, l_sums, l_m2s = self._compute_batch_sums_and_m2(batch_metrics, lbl_keys, mask=mask_lbl)
                for k in ("iou", "dice", "f1", "macro_f1", "auroc", "pixel_acc", "precision", "recall", "specificity"):
                    l_stat[f"{k}_sum"] += l_sums[k]
                l_stat["_var_all"].merge_batch(n_l, l_sums, l_m2s)

                if pos_cnt_lbl > 0:
                    n_lp, lp_sums, lp_m2s = self._compute_batch_sums_and_m2(batch_metrics, pos_lbl_keys, mask=pos_mask_lbl)
                    for k in ("iou", "dice", "f1", "macro_f1", "precision", "recall"):
                        l_stat[f"{k}_pos_sum"] += lp_sums[k]
                    l_stat["_var_pos"].merge_batch(n_lp, lp_sums, lp_m2s)

        # Per-dataset stats
        if datasets is not None:
            ds_sample_keys = ["iou", "dice", "f1", "pixel_f1", "macro_f1", "auroc", "pixel_auroc", "pixel_acc", "precision", "recall", "specificity"]
            ds_cpu_rows = torch.stack([batch_metrics[k] for k in ds_sample_keys], dim=1).detach().cpu().tolist()
            has_pos_cpu = has_pos.detach().cpu().tolist()
            for i, raw_ds in enumerate(datasets):
                if i >= b:
                    break
                if raw_ds is None or not str(raw_ds).strip():
                    continue
                ds_name = str(raw_ds).strip()
                if ds_name not in self.per_dataset_stats:
                    self.per_dataset_stats[ds_name] = self._new_subgroup_stat()
                ds_stat = self.per_dataset_stats[ds_name]
                row_map = {k: float(ds_cpu_rows[i][j]) for j, k in enumerate(ds_sample_keys)}
                ds_stat["count"] += 1
                for k in ("iou", "dice", "f1", "macro_f1", "auroc", "pixel_acc", "precision", "recall", "specificity"):
                    ds_stat[f"{k}_sum"] += row_map[k]
                ds_stat["_var_all"].update_single(row_map)

                if bool(has_pos_cpu[i]):
                    ds_stat["pos_count"] += 1
                    for k in ("iou", "dice", "f1", "macro_f1", "precision", "recall"):
                        ds_stat[f"{k}_pos_sum"] += row_map[k]
                    ds_stat["_var_pos"].update_single(row_map)

        return batch_metrics["auroc"]

    def compute_per_dataset(self) -> Dict[str, Dict[str, float]]:
        """
        Compute averaged metrics broken down by sub-dataset.
        Returns:
            Dict[dataset_name, Dict[metric_name, float]]
        """
        per_dataset: Dict[str, Dict[str, float]] = {}
        for ds_name, stats in self.per_dataset_stats.items():
            cnt = int(stats["count"])
            pos_cnt = int(stats.get("pos_count", cnt))
            if cnt == 0:
                continue

            ds_m: Dict[str, float] = {
                "count": float(cnt),
                "samples": float(cnt),
                "pos_count": float(pos_cnt),
                "iou_all": stats["iou_sum"] / cnt,
                "dice_all": stats["dice_sum"] / cnt,
                "f1_all": stats["f1_sum"] / cnt,
                "macro_f1": stats.get("macro_f1_sum", 0.0) / cnt,
                "macro_f1_all": stats.get("macro_f1_sum", 0.0) / cnt,
                "pixel_acc": stats["pixel_acc_sum"] / cnt,
                "auroc": stats["auroc_sum"] / cnt,
                "pixel_auroc": stats["auroc_sum"] / cnt,
                "precision_all": stats["precision_sum"] / cnt,
                "recall_all": stats["recall_sum"] / cnt,
                "specificity": stats["specificity_sum"] / cnt,
            }

            if pos_cnt > 0:
                ds_m["iou_positive"] = stats["iou_pos_sum"] / pos_cnt
                ds_m["dice_positive"] = stats["dice_pos_sum"] / pos_cnt
                ds_m["f1_positive"] = stats["f1_pos_sum"] / pos_cnt
                ds_m["precision_positive"] = stats["precision_pos_sum"] / pos_cnt
                ds_m["recall_positive"] = stats["recall_pos_sum"] / pos_cnt
            else:
                ds_m["iou_positive"] = ds_m["iou_all"]
                ds_m["dice_positive"] = ds_m["dice_all"]
                ds_m["f1_positive"] = ds_m["f1_all"]
                ds_m["precision_positive"] = ds_m["precision_all"]
                ds_m["recall_positive"] = ds_m["recall_all"]

            use_pos_ds = self.filter_zero_positive and pos_cnt > 0
            if use_pos_ds:
                ds_m["iou"] = ds_m["iou_positive"]
                ds_m["dice"] = ds_m["dice_positive"]
                ds_m["f1"] = ds_m["f1_positive"]
                ds_m["pixel_f1"] = ds_m["f1_positive"]
                ds_m["precision"] = ds_m["precision_positive"]
                ds_m["recall"] = ds_m["recall_positive"]
            else:
                ds_m["iou"] = ds_m["iou_all"]
                ds_m["dice"] = ds_m["dice_all"]
                ds_m["f1"] = ds_m["f1_all"]
                ds_m["pixel_f1"] = ds_m["f1_all"]
                ds_m["precision"] = ds_m["precision_all"]
                ds_m["recall"] = ds_m["recall_all"]

            from sid_unet.metrics.confidence import attach_ci_fields
            ds_ci = self._build_ci_map(
                stats["_var_all"],
                stats["_var_pos"],
                pos_count=pos_cnt,
                use_positive_primary=use_pos_ds,
            )
            attach_ci_fields(ds_m, ds_ci, confidence_level=self.confidence_level)
            ds_m.update(self._authentic_rates(self._authentic_areas_by_dataset.get(ds_name, [])))

            per_dataset[ds_name] = ds_m

        return per_dataset

    @property
    def per_dataset_metrics(self) -> Dict[str, Dict[str, float]]:
        return self.compute_per_dataset()

    def compute(self, return_per_dataset: bool = False) -> Union[
        Tuple[Dict[str, float], Dict[int, Dict[str, float]]],
        Tuple[Dict[str, float], Dict[int, Dict[str, float]], Dict[str, Dict[str, float]]]
    ]:
        """
        Returns:
            overall_metrics: Dict[str, float]
            per_label_metrics: Dict[int, Dict[str, float]]
        """
        if self.total_samples == 0:
            if return_per_dataset:
                return {k: 0.0 for k in self.metrics_sum}, {}, {}
            return {k: 0.0 for k in self.metrics_sum}, {}

        overall = {k: self.metrics_sum[k] / self.total_samples for k in self.metrics_sum}

        overall["iou_all"] = self.metrics_sum["iou"] / self.total_samples
        overall["dice_all"] = self.metrics_sum["dice"] / self.total_samples
        overall["f1_all"] = self.metrics_sum["f1"] / self.total_samples
        overall["macro_f1"] = self.metrics_sum.get("macro_f1", 0.0) / self.total_samples
        overall["macro_f1_all"] = self.metrics_sum.get("macro_f1", 0.0) / self.total_samples
        overall["positive_samples"] = self.positive_samples
        overall["zero_positive_samples"] = self.zero_positive_samples
        if self._used_continuous_score_masks:
            overall["binary_auroc"] = self.binary_auroc_sum / self.total_samples

        if self.positive_samples > 0:
            overall["iou_positive"] = self.positive_metrics_sum["iou"] / self.positive_samples
            overall["dice_positive"] = self.positive_metrics_sum["dice"] / self.positive_samples
            overall["f1_positive"] = self.positive_metrics_sum["f1"] / self.positive_samples
            overall["precision_positive"] = self.positive_metrics_sum["precision"] / self.positive_samples
            overall["recall_positive"] = self.positive_metrics_sum["recall"] / self.positive_samples
        else:
            overall["iou_positive"] = overall["iou_all"]
            overall["dice_positive"] = overall["dice_all"]
            overall["f1_positive"] = overall["f1_all"]
            overall["precision_positive"] = overall.get("precision", 0.0)
            overall["recall_positive"] = overall.get("recall", 0.0)

        use_pos_overall = self.filter_zero_positive and self.positive_samples > 0
        if use_pos_overall:
            overall["iou"] = overall["iou_positive"]
            overall["dice"] = overall["dice_positive"]
            overall["f1"] = overall["f1_positive"]
            overall["pixel_f1"] = overall["f1_positive"]
            overall["precision"] = overall["precision_positive"]
            overall["recall"] = overall["recall_positive"]

        from sid_unet.metrics.confidence import attach_ci_fields
        overall_ci = self._build_ci_map(
            self._var_all,
            self._var_pos,
            pos_count=self.positive_samples,
            use_positive_primary=use_pos_overall,
        )
        attach_ci_fields(overall, overall_ci, confidence_level=self.confidence_level)
        overall.update(self._authentic_rates(self._authentic_areas))

        per_label = {}
        for lbl, stats in self.per_label_stats.items():
            cnt = int(stats["count"])
            pos_cnt = int(stats.get("pos_count", cnt))
            if cnt > 0:
                use_pos_lbl = self.filter_zero_positive and pos_cnt > 0
                if use_pos_lbl:
                    lbl_iou = stats["iou_pos_sum"] / pos_cnt
                    lbl_dice = stats.get("dice_pos_sum", stats["dice_sum"]) / pos_cnt
                    lbl_f1 = stats.get("f1_pos_sum", stats["f1_sum"]) / pos_cnt
                    lbl_prec = stats.get("precision_pos_sum", stats.get("precision_sum", 0.0)) / pos_cnt
                    lbl_rec = stats.get("recall_pos_sum", stats.get("recall_sum", 0.0)) / pos_cnt
                else:
                    lbl_iou = stats["iou_sum"] / cnt
                    lbl_dice = stats["dice_sum"] / cnt
                    lbl_f1 = stats["f1_sum"] / cnt
                    lbl_prec = stats.get("precision_sum", 0.0) / cnt
                    lbl_rec = stats.get("recall_sum", 0.0) / cnt

                per_label[lbl] = {
                    "iou": lbl_iou,
                    "iou_all": stats["iou_sum"] / cnt,
                    "iou_positive": stats["iou_pos_sum"] / pos_cnt if pos_cnt > 0 else (stats["iou_sum"] / cnt),
                    "dice": lbl_dice,
                    "dice_all": stats["dice_sum"] / cnt,
                    "dice_positive": stats.get("dice_pos_sum", stats["dice_sum"]) / pos_cnt if pos_cnt > 0 else (stats["dice_sum"] / cnt),
                    "f1": lbl_f1,
                    "f1_all": stats["f1_sum"] / cnt,
                    "f1_positive": stats.get("f1_pos_sum", stats["f1_sum"]) / pos_cnt if pos_cnt > 0 else (stats["f1_sum"] / cnt),
                    "pixel_f1": lbl_f1,
                    "macro_f1": stats.get("macro_f1_sum", 0.0) / cnt,
                    "macro_f1_all": stats.get("macro_f1_sum", 0.0) / cnt,
                    "auroc": stats["auroc_sum"] / cnt,
                    "pixel_auroc": stats["auroc_sum"] / cnt,
                    "pixel_acc": stats["pixel_acc_sum"] / cnt,
                    "precision": lbl_prec,
                    "precision_all": stats.get("precision_sum", 0.0) / cnt,
                    "precision_positive": stats.get("precision_pos_sum", stats.get("precision_sum", 0.0)) / pos_cnt if pos_cnt > 0 else (stats.get("precision_sum", 0.0) / cnt),
                    "recall": lbl_rec,
                    "recall_all": stats.get("recall_sum", 0.0) / cnt,
                    "recall_positive": stats.get("recall_pos_sum", stats.get("recall_sum", 0.0)) / pos_cnt if pos_cnt > 0 else (stats.get("recall_sum", 0.0) / cnt),
                    "specificity": stats.get("specificity_sum", 0.0) / cnt,
                    "samples": cnt,
                    "positive_samples": pos_cnt,
                }
                lbl_ci = self._build_ci_map(
                    stats["_var_all"],
                    stats["_var_pos"],
                    pos_count=pos_cnt,
                    use_positive_primary=use_pos_lbl,
                )
                attach_ci_fields(per_label[lbl], lbl_ci, confidence_level=self.confidence_level)
            else:
                per_label[lbl] = {
                    "iou": 0.0,
                    "iou_all": 0.0,
                    "iou_positive": 0.0,
                    "dice": 0.0,
                    "dice_all": 0.0,
                    "dice_positive": 0.0,
                    "f1": 0.0,
                    "f1_all": 0.0,
                    "f1_positive": 0.0,
                    "pixel_f1": 0.0,
                    "macro_f1": 0.0,
                    "macro_f1_all": 0.0,
                    "auroc": 0.0,
                    "pixel_auroc": 0.0,
                    "pixel_acc": 0.0,
                    "precision": 0.0,
                    "precision_all": 0.0,
                    "precision_positive": 0.0,
                    "recall": 0.0,
                    "recall_all": 0.0,
                    "recall_positive": 0.0,
                    "specificity": 0.0,
                    "samples": 0,
                    "positive_samples": 0,
                }

        if return_per_dataset:
            return overall, per_label, self.compute_per_dataset()
        return overall, per_label
