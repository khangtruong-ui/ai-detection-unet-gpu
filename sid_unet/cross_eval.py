"""
CLI and execution engine for cross-evaluation of SID-UNet models.
Evaluates multiple checkpoints against multiple dataset/experiment configuration files (cross-evaluation matrix),
tracks ablation metrics (with/without SAM, with/without post-processing), generates neighbor reports adjacent
to checkpoint folders, generates visual illustrations (prediction grids & heatmaps), and compiles a master report.

Usage:
    sid-cross-eval --cross-configs conf1.yaml conf2.yaml --checkpoints ckpt1.pt ckpt2.pt
    sid-cross-eval --cross-configs configs/cross-eval/MVSS-v1-protocol.yaml --model-configs configs/experiments/sparsevit configs/experiments/trufor
    sid-cross-eval --cross-configs configs/cross-eval/MVSS-v1-protocol.yaml --checkpoint outputs/RUN/forensic_moe_v2/checkpoints/checkpoint_best.pt --model-configs configs/experiments/sparsevit configs/experiments/trufor
    python -m sid_unet.cross_eval --cross-configs configs/cross-eval/*.yaml --checkpoints "outputs/*/checkpoints/checkpoint_best.pt"
    sid-cross-eval --cross-configs configs/cross-eval/*.yaml --checkpoints ckpt.pt --segment facebook/sam3
"""

from __future__ import annotations

import argparse
import glob
import inspect
import json
import logging
import os
import shutil
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import torch
from tqdm import tqdm

from sid_unet.dataset.loader import create_eval_dataloader, safe_dataloader_len, CUDAPrefetcher
from sid_unet.losses.auxiliary import build_loss
from sid_unet.metrics.classification import ClassificationMetricTracker
from sid_unet.metrics.segmentation import SegmentationMetricTracker
from sid_unet.models.sam3_refiner import get_sam_refiner
from sid_unet.models.unet import UNet, build_model
from sid_unet.postprocessing import MaskPostProcessor, AsyncPostProcessPipeline, get_postprocessor_from_config
from sid_unet.utils.config import load_config, apply_overrides, ConfigDict
from sid_unet.utils.precision import PrecisionSpec, resolve_precision_spec, prepare_model_for_fp8_inference
from sid_unet.utils.logger import setup_logger
from sid_unet.utils.distributed import is_kaggle_environment
from sid_unet.utils.memory import (
    clear_memory_cache,
    is_oom_error,
    split_batch,
    format_memory_summary,
    infer_optimal_batch_size,
    is_auto_batch_size_config,
)
from sid_unet.utils.plotting import plot_eval_sample_predictions, plot_cross_eval_heatmaps
from sid_unet.utils.checkpoint import is_hf_repo_id, download_hf_checkpoint
from sid_unet.utils.report import (
    extract_key_hyperparameters,
    generate_evaluation_report,
    generate_checkpoint_cross_eval_report,
    generate_master_cross_evaluation_report,
)


def parse_args(args: Optional[List[str]] = None):
    parser = argparse.ArgumentParser(
        description="Cross-evaluate SID-UNet checkpoints across multiple dataset/experiment configurations"
    )
    parser.add_argument(
        "--cross-configs",
        "--cross_configs",
        "--configs",
        "--config",
        nargs="+",
        dest="cross_configs",
        required=True,
        help="Path(s) to YAML configuration file(s) or glob pattern(s) representing target evaluation datasets/settings.",
    )
    parser.add_argument(
        "--checkpoints",
        "--checkpoint",
        nargs="*",
        dest="checkpoints",
        required=False,
        default=[],
        help=(
            "Path(s) to checkpoint .pt file(s), run directories, Hugging Face repo IDs, or glob pattern(s). "
            "If omitted, starts empty and checkpoints/pretrained models are inferred from --model-configs."
        ),
    )
    parser.add_argument(
        "--model-configs",
        "--model_configs",
        nargs="*",
        dest="model_configs",
        default=[],
        help=(
            "Optional model YAML config path(s), directories, or glob patterns whose checkpoints or "
            "upstream pretrained weights are inferred and appended to the checkpoint list."
        ),
    )
    parser.add_argument(
        "--detach",
        dest="detach",
        action="store_true",
        default=True,
        help="Detach from terminal and run evaluation in background logging to .logs.txt (default: True)",
    )
    parser.add_argument(
        "--no-detach",
        "--no_detach",
        "--foreground",
        "-f",
        dest="detach",
        action="store_false",
        help="Run evaluation in foreground attached to terminal (do not detach)",
    )
    parser.add_argument(
        "--log-file",
        "--logfile",
        "--logs-file",
        dest="log_file",
        type=str,
        default=".logs.txt",
        help="File path to redirect standard output and error when detached (default: .logs.txt)",
    )
    parser.add_argument(
        "--split",
        type=str,
        default=None,
        help="Dataset split override ('test', 'validation', 'val', 'train'). If omitted, uses split configured in each cross-config.",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=None,
        help="Number of samples to evaluate per configuration (overrides config limits, e.g. --samples 500, -1 for full).",
    )
    parser.add_argument(
        "--samples-per-dataset",
        "--samples_per_dataset",
        type=int,
        default=None,
        dest="samples_per_dataset",
        help="Stratified cap on samples per sub-dataset column (e.g. 150 for >=100 per sub-dataset on MVSS-v1-protocol).",
    )
    parser.add_argument(
        "--batch_size",
        "--batch-size",
        type=int,
        default=None,
        help="Batch size for evaluation (overrides config data.batch_size; use -1 for automatic GPU-saturating inference).",
    )
    parser.add_argument(
        "--num_workers",
        "--num-workers",
        "--workers",
        type=int,
        default=None,
        dest="num_workers",
        help="Number of DataLoader workers for evaluation (overrides config data.num_workers).",
    )
    parser.add_argument(
        "--override",
        nargs="*",
        default=[],
        help="Config overrides applied to all evaluations (e.g. data.num_workers=0 project.device=cpu).",
    )
    parser.add_argument(
        "--output_dir",
        "--output-dir",
        type=str,
        default=None,
        help="Master directory to store consolidated cross-evaluation report and matrices. Defaults to 'outputs/cross_evaluation'.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Binarization threshold for predicted mask probabilities (default: 0.5).",
    )
    parser.add_argument(
        "--segment",
        type=str,
        default=None,
        help="Optional segment model for mask refinement (e.g. 'facebook/sam3'). Contrasts UNet mask areas with SAM segments via joins.",
    )
    # Post-processing flags
    parser.add_argument(
        "--post-process",
        "--postprocess",
        dest="post_process",
        action="store_true",
        default=None,
        help="Enable mask post-processing (small area filtering, hole filling, morphological smoothing). Default is True.",
    )
    parser.add_argument(
        "--no-post-process",
        "--no-postprocess",
        dest="post_process",
        action="store_false",
        help="Disable mask post-processing.",
    )
    parser.add_argument(
        "--min-area",
        "--min_area",
        type=int,
        default=None,
        help="Minimum area (pixels) for connected components in post-processing.",
    )
    parser.add_argument(
        "--fill-holes",
        "--fill_holes",
        dest="fill_holes",
        action="store_true",
        default=None,
        help="Enable hole filling in post-processing.",
    )
    parser.add_argument(
        "--no-fill-holes",
        "--no_fill_holes",
        dest="fill_holes",
        action="store_false",
        help="Disable hole filling in post-processing.",
    )
    parser.add_argument(
        "--morphology",
        type=str,
        default=None,
        help="Morphological operation for post-processing ('open_close', 'open', 'close', 'none').",
    )
    # Illustration flags
    parser.add_argument(
        "--illustrations",
        "--save-illustrations",
        dest="save_illustrations",
        action="store_true",
        default=True,
        help="Generate and save visual prediction illustrations and heatmaps in outputs folder (default: True).",
    )
    parser.add_argument(
        "--no-illustrations",
        dest="save_illustrations",
        action="store_false",
        help="Disable generating visual illustrations.",
    )
    parser.add_argument(
        "--max-illustrations",
        type=int,
        default=6,
        help="Maximum number of sample images per dataset in visual illustration grid (default: 6).",
    )
    # Collision checking flags
    parser.add_argument(
        "--skip-collision",
        "--skip_collision",
        dest="skip_collision",
        action="store_true",
        default=True,
        help="Check for collision against previously evaluated combinations in master report and skip with notification (default: True).",
    )
    parser.add_argument(
        "--no-skip-collision",
        "--force",
        dest="skip_collision",
        action="store_false",
        help="Disable collision checking and force re-evaluation of all combinations.",
    )
    # Zero positive mask filtering for justified IoU
    parser.add_argument(
        "--filter-zero-positive",
        "--filter_zero_positive",
        dest="filter_zero_positive",
        action="store_true",
        default=True,
        help="Filter out zero-positive ground-truth masks when computing average IoU and Dice (default: True).",
    )
    parser.add_argument(
        "--no-filter-zero-positive",
        dest="filter_zero_positive",
        action="store_false",
        help="Include zero-positive ground-truth masks in average IoU.",
    )
    # Multi-GPU / Device options
    parser.add_argument(
        "--data-parallel",
        "--dp",
        dest="data_parallel",
        action="store_true",
        default=None,
        help="Enable multi-GPU DataParallel evaluation across all available GPUs (default: True on Kaggle / multi-GPU).",
    )
    parser.add_argument(
        "--no-data-parallel",
        "--no-dp",
        dest="data_parallel",
        action="store_false",
        help="Disable multi-GPU DataParallel and force single-device evaluation.",
    )
    parser.add_argument(
        "--device-ids",
        "--devices",
        nargs="+",
        type=int,
        default=None,
        help="Specific CUDA device IDs to use for evaluation (e.g. --device-ids 0 1).",
    )
    parser.add_argument(
        "--dataset-filter",
        "--sub-dataset",
        "--filter-dataset",
        dest="dataset_filter",
        type=str,
        default=None,
        help="Filter evaluation to only process samples matching a specific sub-dataset column value (e.g. 'CASIA_v2', 'CocoGlide').",
    )
    parser.add_argument(
        "--precision",
        "--mixed-precision",
        dest="precision",
        type=str,
        default=None,
        help="Execution precision: 'auto' (default: fp8 e4m3 on supported GPU), 'fp8'/'bf8'/'e4m3', 'bf16', 'fp16', or 'fp32'.",
    )
    return parser.parse_args(args)


def expand_config_patterns(patterns: List[str]) -> List[str]:
    """Expand list of config file paths, directory paths, or glob patterns into sorted unique file paths."""
    resolved: List[str] = []
    for pat in patterns:
        if any(c in pat for c in ["*", "?", "["]):
            matches = sorted(glob.glob(pat, recursive=True))
            resolved.extend([m for m in matches if os.path.isfile(m) and m.endswith((".yaml", ".yml"))])
        elif os.path.isdir(pat):
            matches = sorted(
                glob.glob(os.path.join(pat, "**", "*.yaml"), recursive=True)
                + glob.glob(os.path.join(pat, "**", "*.yml"), recursive=True)
            )
            resolved.extend([m for m in matches if os.path.isfile(m)])
        elif os.path.isfile(pat):
            resolved.append(pat)
        elif pat.replace("\\", "/") == "configs/cross-eval/base.yaml":
            for alt in ["configs/cross-eval/coco-inpainted.yaml", "configs/cross-eval/coco_inpainted.yaml"]:
                if os.path.isfile(alt):
                    resolved.append(alt)
                    break
            else:
                raise FileNotFoundError(f"Configuration path not found: {pat}")
        else:
            alt_candidates = [
                os.path.join("configs", "cross-eval", os.path.basename(pat)),
                os.path.join("configs", pat),
                pat.replace("cross-test", "configs/cross-eval"),
                pat.replace("cross_test", "configs/cross-eval"),
            ]
            found = False
            for alt in alt_candidates:
                if os.path.isfile(alt):
                    resolved.append(alt)
                    found = True
                    break
                elif os.path.isdir(alt):
                    matches = sorted(
                        glob.glob(os.path.join(alt, "**", "*.yaml"), recursive=True)
                        + glob.glob(os.path.join(alt, "**", "*.yml"), recursive=True)
                    )
                    if matches:
                        resolved.extend([m for m in matches if os.path.isfile(m)])
                        found = True
                        break
            if not found:
                raise FileNotFoundError(f"Configuration path not found: {pat}")

    seen = set()
    unique = []
    for p in resolved:
        abs_p = os.path.abspath(p)
        if abs_p not in seen:
            seen.add(abs_p)
            unique.append(p)
    return unique


CONFIG_CKPT_PREFIX = "config://"

PRETRAINED_SELF_RESOLVING_MODELS = {
    "routed",
    "sparsevit",
    "sparse_vit",
    "trufor",
    "diffusionprint",
    "trufor_diffusionprint",
    "focal",
    "focal_hrnet",
    "focal_vit",
    "pim",
    "seg_swin",
    "segswin",
    "mask_clip",
    "mask-clip",
    "maskclip",
    "opensdi",
    "open_sdi",
    "sideclip",
    "omnifd",
    "omni_fd",
    "omnivore",
    "sam2",
    "sam3_distil",
    "gap_sam",
    "detective_sam_v2",
    "detective-sam-v2",
    "detectivesamv2",
    "detective_samv2",
}

_GENERIC_PROJECT_NAMES = {
    "",
    "default",
    "unet_training",
    "unet_experiment",
    "checkpoint_best",
    "checkpoint_latest",
}


def is_config_checkpoint(checkpoint_path: str) -> bool:
    """Return True when checkpoint_path is a config-backed pretrained spec (`config://...`)."""
    return isinstance(checkpoint_path, str) and checkpoint_path.startswith(CONFIG_CKPT_PREFIX)


def parse_config_checkpoint(checkpoint_path: str) -> str:
    """Parse `config://<yaml_path>` into `yaml_path`."""
    return checkpoint_path[len(CONFIG_CKPT_PREFIX):]


def _normalize_checkpoint_key(checkpoint_path: str) -> str:
    """Collision-safe unique key for both file paths and `config://...` specifiers."""
    if is_config_checkpoint(checkpoint_path):
        cfg_p = parse_config_checkpoint(checkpoint_path)
        return f"{CONFIG_CKPT_PREFIX}{os.path.abspath(cfg_p)}"
    return os.path.abspath(checkpoint_path)


def _find_run_checkpoint_in_dir(run_dir: Optional[str]) -> Optional[str]:
    """Locate the highest-priority `.pt` checkpoint inside a training run directory."""
    if not run_dir or not os.path.isdir(run_dir):
        return None
    candidates = [
        os.path.join(run_dir, "checkpoints", "checkpoint_best.pt"),
        os.path.join(run_dir, "checkpoints", "checkpoint_latest.pt"),
        os.path.join(run_dir, "checkpoint_best.pt"),
    ]
    for c in candidates:
        if os.path.isfile(c):
            return os.path.abspath(c)
    return None


def _filter_model_overrides(overrides: Optional[Sequence[str]]) -> List[str]:
    """Extract only `model.*` and `project.*` overrides when loading a model config spec."""
    if not overrides:
        return []
    return [
        str(ov)
        for ov in overrides
        if str(ov).strip().startswith(("model.", "project."))
    ]


def _resolve_model_config_for_spec(
    checkpoint_path: str,
    overrides: Optional[Sequence[str]] = None,
) -> ConfigDict:
    """Build a ConfigDict from a `config://<yaml>` checkpoint specifier."""
    cfg_path = parse_config_checkpoint(checkpoint_path)
    model_overrides = _filter_model_overrides(overrides)
    return load_config(cfg_path, overrides=model_overrides)


def _merge_checkpoint_lists(explicit_ckpts: Sequence[str], inferred_ckpts: Sequence[str]) -> List[str]:
    """Append inferred checkpoints to explicit list while preserving order and uniqueness."""
    merged: List[str] = []
    seen = set()
    for p in list(explicit_ckpts) + list(inferred_ckpts):
        key = _normalize_checkpoint_key(p)
        if key not in seen:
            seen.add(key)
            merged.append(p)
    return merged


def infer_checkpoints_from_configs(
    config_paths: Sequence[str],
    overrides: Optional[Sequence[str]] = None,
) -> List[str]:
    """
    Infer checkpoint paths or `config://...` pretrained specs from model YAML configurations
    without requiring `sid-pull`.

    Resolution priority per config:
      1. Existing trained checkpoint under `project.output_dir` or `outputs/RUN/<project.name>`
      2. Explicit `model.checkpoint_path` / `model.pretrained_model_name_or_path` / `training.resume_from`
      3. Self-resolving pretrained open-weight models (`model.pretrained: true` + supported `model.name`)
      4. Explicit `project.hub_repo` / `training.hub_repo` (HF fallback)
    """
    inferred: List[str] = []
    model_overrides = _filter_model_overrides(overrides)

    for cfg_path in config_paths:
        cfg = load_config(cfg_path, overrides=model_overrides)
        project_cfg = getattr(cfg, "project", {})
        model_cfg = getattr(cfg, "model", {})
        training_cfg = getattr(cfg, "training", {})

        model_name = str(model_cfg.get("name", "") or "").strip().lower()
        backbone = str(model_cfg.get("backbone", "") or "").strip().lower()
        proj_name = str(project_cfg.get("name", "") or "").strip()

        # 1. Check local run directories derived from config
        found_local = _find_run_checkpoint_in_dir(project_cfg.get("output_dir"))
        if not found_local and proj_name and proj_name.lower() not in _GENERIC_PROJECT_NAMES:
            found_local = _find_run_checkpoint_in_dir(os.path.join("outputs", "RUN", proj_name))

        # 2. Check explicit checkpoint_path / resume_from
        explicit_ref = (
            model_cfg.get("checkpoint_path")
            or model_cfg.get("pretrained_model_name_or_path")
            or training_cfg.get("resume_from")
            or project_cfg.get("checkpoint_path")
        )

        if found_local:
            inferred.append(found_local)
        elif bool(model_cfg.get("pretrained", False)) and (
            model_name in PRETRAINED_SELF_RESOLVING_MODELS
            or backbone in PRETRAINED_SELF_RESOLVING_MODELS
        ) and not (model_cfg.get("checkpoint_path") or training_cfg.get("resume_from") or project_cfg.get("checkpoint_path")):
            inferred.append(f"{CONFIG_CKPT_PREFIX}{os.path.abspath(cfg_path)}")
        elif explicit_ref:
            ref_str = str(explicit_ref).strip()
            if os.path.isfile(ref_str) or os.path.isdir(ref_str) or is_hf_repo_id(ref_str):
                inferred.extend(expand_checkpoint_patterns([ref_str]))
            elif bool(model_cfg.get("pretrained", False)) and (
                model_name in PRETRAINED_SELF_RESOLVING_MODELS or backbone in PRETRAINED_SELF_RESOLVING_MODELS
            ):
                inferred.append(f"{CONFIG_CKPT_PREFIX}{os.path.abspath(cfg_path)}")
            else:
                raise FileNotFoundError(
                    f"Inferred checkpoint path '{ref_str}' from config '{cfg_path}' does not exist."
                )
        elif bool(model_cfg.get("pretrained", False)) and (
            model_name in PRETRAINED_SELF_RESOLVING_MODELS
            or backbone in PRETRAINED_SELF_RESOLVING_MODELS
            or bool(model_cfg.get("hf_repo"))
        ):
            inferred.append(f"{CONFIG_CKPT_PREFIX}{os.path.abspath(cfg_path)}")
        else:
            hub_ref = project_cfg.get("hub_repo") or training_cfg.get("hub_repo")
            if hub_ref and is_hf_repo_id(str(hub_ref)):
                inferred.extend(expand_checkpoint_patterns([str(hub_ref)]))

    return _merge_checkpoint_lists([], inferred)


def expand_checkpoint_patterns(patterns: List[str]) -> List[str]:
    """Expand list of checkpoint file paths, directories, or glob patterns into unique paths."""
    resolved: List[str] = []
    for pat in patterns:
        if any(c in pat for c in ["*", "?", "["]):
            matches = sorted(glob.glob(pat, recursive=True))
            resolved.extend([m for m in matches if os.path.isfile(m) and m.endswith((".pt", ".pth", ".tar"))])
        elif os.path.isdir(pat):
            found = _find_run_checkpoint_in_dir(pat)
            if found:
                resolved.append(found)
            else:
                resolved.extend(sorted(glob.glob(os.path.join(pat, "**", "*.pt"), recursive=True)))
        elif os.path.isfile(pat):
            resolved.append(pat)
        elif is_hf_repo_id(pat):
            hf_res = download_hf_checkpoint(pat)
            resolved.append(hf_res["checkpoint_path"])
        else:
            raise FileNotFoundError(f"Checkpoint path not found: {pat}")

    return _merge_checkpoint_lists([], resolved)


def resolve_checkpoint_name(checkpoint_path: str, ckpt_config: Optional[Any] = None) -> str:
    """
    Resolve a descriptive, collision-resistant checkpoint identifier.
    Falls back to parent directory qualification if stem is generic (e.g. 'checkpoint_best').
    """
    if is_config_checkpoint(checkpoint_path):
        cfg_p = parse_config_checkpoint(checkpoint_path)
        if ckpt_config is None:
            try:
                ckpt_config = _resolve_model_config_for_spec(checkpoint_path)
            except Exception:
                ckpt_config = None
        if ckpt_config is not None:
            raw_name = getattr(ckpt_config, "project", {}).get("name") if hasattr(getattr(ckpt_config, "project", {}), "get") else None
            if raw_name and str(raw_name).lower() not in _GENERIC_PROJECT_NAMES:
                return str(raw_name)
        cfg_stem = os.path.splitext(os.path.basename(cfg_p))[0]
        return f"{cfg_stem}_pretrained"

    ckpt_stem = os.path.splitext(os.path.basename(checkpoint_path))[0]
    ckpt_dir = os.path.dirname(os.path.abspath(checkpoint_path))
    parent_folder = os.path.basename(os.path.dirname(ckpt_dir)) if os.path.basename(ckpt_dir) == "checkpoints" else os.path.basename(ckpt_dir)

    if ckpt_config is not None:
        raw_name = getattr(ckpt_config, "project", {}).get("name") if hasattr(getattr(ckpt_config, "project", {}), "get") else None
        if raw_name and raw_name not in ("UNet_Training", "UNet_Experiment", "checkpoint_best", "checkpoint_latest", "default"):
            return str(raw_name)

    if ckpt_stem in ("checkpoint_best", "checkpoint_latest", "checkpoint", "model", "best", "latest"):
        if parent_folder and parent_folder not in ("outputs", "RUN", "models", ".", "checkpoints", ""):
            return f"{parent_folder}_{ckpt_stem}"
    return ckpt_stem


def resolve_checkpoint_neighbor_dir(checkpoint_path: str) -> str:
    """
    Resolve directory adjacent / neighbor to the checkpoint folder.
    e.g. outputs/RUN/exp_01/checkpoints/checkpoint_best.pt -> outputs/RUN/exp_01/cross_eval_reports
    """
    if is_config_checkpoint(checkpoint_path):
        ckpt_name = resolve_checkpoint_name(checkpoint_path)
        try:
            cfg = _resolve_model_config_for_spec(checkpoint_path)
            out_dir = getattr(cfg, "project", {}).get("output_dir")
            if out_dir:
                return os.path.join(os.path.abspath(str(out_dir)), "cross_eval_reports")
        except Exception:
            pass
        return os.path.join(os.path.abspath(os.path.join("outputs", "RUN", ckpt_name)), "cross_eval_reports")

    ckpt_dir = os.path.dirname(os.path.abspath(checkpoint_path))
    if os.path.basename(ckpt_dir) == "checkpoints":
        run_dir = os.path.dirname(ckpt_dir)
        return os.path.join(run_dir, "cross_eval_reports")
    return os.path.join(ckpt_dir, "cross_eval_reports")


def eval_single_batch(
    batch: Dict[str, Any],
    model: torch.nn.Module,
    loss_fn: torch.nn.Module,
    device: torch.device,
    raw_seg_tracker: SegmentationMetricTracker,
    cls_tracker: ClassificationMetricTracker,
    threshold: float = 0.5,
    post_seg_tracker: Optional[SegmentationMetricTracker] = None,
    sam_seg_tracker: Optional[SegmentationMetricTracker] = None,
    both_seg_tracker: Optional[SegmentationMetricTracker] = None,
    postprocessor: Optional[MaskPostProcessor] = None,
    refiner: Optional[Any] = None,
    collect_samples: Optional[List[Dict[str, Any]]] = None,
    max_collect: int = 6,
    dataset_filter: Optional[str] = None,
    precision_spec: Optional[PrecisionSpec] = None,
    async_post_pipeline: Optional[AsyncPostProcessPipeline] = None,
) -> Tuple[float, int, List[Dict[str, Any]]]:
    """Execute forward evaluation for a single batch across active pipeline variants."""
    batch_datasets = batch.get("dataset")
    if dataset_filter is not None and batch_datasets:
        filter_lower = str(dataset_filter).strip().lower()
        keep_indices = [
            i for i, d in enumerate(batch_datasets)
            if str(d).strip().lower() == filter_lower
        ]
        if not keep_indices:
            return 0.0, 0, []
        if len(keep_indices) < len(batch_datasets):
            idx_tensor = torch.tensor(keep_indices, dtype=torch.long)
            new_batch = {
                "image": batch["image"][idx_tensor],
                "mask": batch["mask"][idx_tensor],
                "label": batch["label"][idx_tensor] if batch.get("label") is not None else None,
                "dataset": [batch_datasets[i] for i in keep_indices],
                "img_id": [batch["img_id"][i] for i in keep_indices] if isinstance(batch.get("img_id"), list) else batch.get("img_id"),
            }
            if "f_r" in batch and isinstance(batch["f_r"], torch.Tensor):
                new_batch["f_r"] = batch["f_r"][idx_tensor]
            if "gap_r" in batch and isinstance(batch["gap_r"], torch.Tensor):
                new_batch["gap_r"] = batch["gap_r"][idx_tensor]
            if "image_native" in batch:
                new_batch["image_native"] = [batch["image_native"][i] for i in keep_indices]
            batch = new_batch

    images = batch["image"].to(device, non_blocking=True)
    masks = batch["mask"].to(device, non_blocking=True)
    labels = batch.get("label")
    if labels is not None:
        labels = labels.to(device, non_blocking=True)
    datasets = batch.get("dataset")

    model_kwargs: Dict[str, Any] = {}
    if "f_r" in batch and isinstance(batch["f_r"], torch.Tensor):
        model_kwargs["f_r"] = batch["f_r"].to(device, non_blocking=True)
    elif "gap_r" in batch and isinstance(batch["gap_r"], torch.Tensor):
        model_kwargs["f_r"] = batch["gap_r"].to(device, non_blocking=True)
    if "img_id" in batch:
        model_kwargs["img_ids"] = batch["img_id"]
    if "image_native" in batch:
        model_kwargs["images_native"] = batch["image_native"]

    if model_kwargs:
        try:
            raw_target = getattr(model, "module", model)
            sig = inspect.signature(raw_target.forward)
            accepts_var_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            if not accepts_var_kwargs:
                model_kwargs = {k: v for k, v in model_kwargs.items() if k in sig.parameters}
        except Exception:
            pass

    b_size = images.size(0)

    # Multi-GPU DataParallel safety:
    # 1. If batch size is smaller than the number of GPUs (e.g. 1 sample remaining),
    #    fallback to single-device model.module to prevent empty micro-batches (0 samples) on secondary GPUs.
    # 2. When forward_model is DataParallel, strip non-tensor kwargs (e.g. string img_ids)
    #    because PyTorch DataParallel scatter cannot slice non-tensor collections.
    is_dp = isinstance(model, torch.nn.DataParallel)
    if is_dp and (b_size < len(model.device_ids) or b_size <= 1):
        forward_model = getattr(model, "module", model)
    else:
        forward_model = model

    if isinstance(forward_model, torch.nn.DataParallel):
        filtered_kwargs = {k: v for k, v in model_kwargs.items() if isinstance(v, torch.Tensor)}
    else:
        filtered_kwargs = model_kwargs

    spec = precision_spec or resolve_precision_spec(device=device)
    use_amp = spec.amp_enabled and (device.type == "cuda") and torch.cuda.is_available()
    amp_dtype = spec.amp_dtype
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        outputs = forward_model(images, **filtered_kwargs) if filtered_kwargs else forward_model(images)
        loss, _ = loss_fn(outputs, masks, labels)
    if isinstance(outputs, (tuple, list)):
        mask_logits = outputs[0]
        class_logits = outputs[1] if len(outputs) > 1 else None
    elif isinstance(outputs, dict):
        mask_logits = outputs.get("mask_logits", outputs.get("pred_masks", outputs.get("masks", outputs.get("logits"))))
        class_logits = outputs.get("class_logits", outputs.get("pred_logits"))
    else:
        mask_logits, class_logits = outputs, None

    # 1. Baseline Raw UNet
    raw_auroc = raw_seg_tracker.update(mask_logits, masks, labels, is_logit=True, datasets=datasets)

    # 2. Post-processed UNet (overlapped asynchronously on CPU when pipeline is active)
    post_masks = None
    handled_collect_async = False
    if async_post_pipeline is not None and post_seg_tracker is not None and postprocessor is not None:
        async_post_pipeline.submit(
            mask_logits=mask_logits,
            masks=masks,
            labels=labels,
            datasets=datasets,
            raw_auroc=raw_auroc,
            is_logit=True,
            images=images,
            img_ids=batch.get("img_id"),
        )
        handled_collect_async = True
    elif post_seg_tracker is not None and postprocessor is not None:
        post_masks, _ = postprocessor.process_batch(mask_logits, is_logit=True)
        post_seg_tracker.update(
            post_masks,
            masks,
            labels,
            is_logit=False,
            datasets=datasets,
            precomputed_auroc=raw_auroc,
        )

    # 3. SAM-Refined UNet
    sam_masks = None
    sam_is_binary = False
    sam_auroc = None
    sam_change_metrics = []
    if sam_seg_tracker is not None and refiner is not None:
        try:
            sam_masks, sam_change_metrics = refiner.refine_batch(images, mask_logits, is_logit=True)
        except TypeError:
            sam_masks, sam_change_metrics = refiner.refine_batch(images, mask_logits)
        sam_is_binary = bool(((sam_masks == 0.0) | (sam_masks == 1.0)).all().item())
        sam_auroc = sam_seg_tracker.update(
            sam_masks,
            masks,
            labels,
            is_logit=False,
            datasets=datasets,
            precomputed_auroc=raw_auroc if sam_is_binary else None,
        )

    # 4. SAM + Post-Processing
    both_masks = None
    if both_seg_tracker is not None and postprocessor is not None:
        if sam_masks is not None:
            base_for_both = sam_masks
            base_is_logit = False
        elif refiner is not None:
            try:
                base_for_both = refiner.refine_batch(images, mask_logits, is_logit=True)[0]
            except TypeError:
                base_for_both = refiner.refine_batch(images, mask_logits)[0]
            base_is_logit = False
        else:
            base_for_both = mask_logits
            base_is_logit = True
        both_masks, _ = postprocessor.process_batch(base_for_both, is_logit=base_is_logit)
        both_use_raw_scores = (sam_masks is None) or sam_is_binary
        both_precomputed = raw_auroc if both_use_raw_scores else sam_auroc
        both_seg_tracker.update(
            both_masks,
            masks,
            labels,
            is_logit=False,
            datasets=datasets,
            score_masks=(None if both_precomputed is not None else sam_masks),
            score_is_logit=(None if both_precomputed is not None else False),
            precomputed_auroc=both_precomputed,
        )

    # 5. Classification tracker
    if class_logits is not None and labels is not None:
        cls_tracker.update(class_logits, labels)

    # 6. Collect sample illustrations (skipped when async post-process pipeline handles it)
    if (not handled_collect_async) and collect_samples is not None and len(collect_samples) < max_collect:
        raw_probs = torch.sigmoid(mask_logits.float())
        for i in range(b_size):
            if len(collect_samples) >= max_collect:
                break
            img_item = images[i].detach().cpu()
            gt_item = masks[i, 0].detach().cpu().float().numpy() if masks[i].ndim == 3 else masks[i].detach().cpu().float().numpy()
            u_item = raw_probs[i, 0].detach().cpu().float().numpy() if raw_probs[i].ndim == 3 else raw_probs[i].detach().cpu().float().numpy()

            p_item = post_masks[i, 0].detach().cpu().float().numpy() if (post_masks is not None and post_masks[i].ndim == 3) else (post_masks[i].detach().cpu().float().numpy() if post_masks is not None else None)
            s_item = sam_masks[i, 0].detach().cpu().float().numpy() if (sam_masks is not None and sam_masks[i].ndim == 3) else (sam_masks[i].detach().cpu().float().numpy() if sam_masks is not None else None)
            if both_masks is not None:
                f_item = both_masks[i, 0].detach().cpu().float().numpy() if both_masks[i].ndim == 3 else both_masks[i].detach().cpu().float().numpy()
            elif s_item is not None:
                f_item = s_item
            elif p_item is not None:
                f_item = p_item
            else:
                f_item = (u_item >= threshold).astype(np.float32)

            lbl_val = int(labels[i].item()) if labels is not None else None
            img_ids = batch.get("img_id")
            sample_id = img_ids[i] if (isinstance(img_ids, list) and i < len(img_ids)) else f"Sample {len(collect_samples)+1}"

            collect_samples.append({
                "image": img_item,
                "gt_mask": gt_item,
                "unet_mask": u_item,
                "post_mask": p_item,
                "sam_mask": s_item,
                "final_mask": f_item,
                "label": lbl_val,
                "img_id": sample_id,
            })

    return loss.item() * b_size, b_size, sam_change_metrics


def evaluate_checkpoint_on_config(
    checkpoint_path: str,
    config_path: str,
    split: Optional[str] = None,
    samples: Optional[int] = None,
    batch_size: Optional[int] = None,
    overrides: Optional[List[str]] = None,
    threshold: float = 0.5,
    segment: Optional[str] = None,
    post_process: Optional[bool] = None,
    min_area: Optional[int] = None,
    fill_holes: Optional[bool] = None,
    morphology: Optional[str] = None,
    save_illustrations: bool = True,
    max_illustrations: int = 6,
    master_output_dir: Optional[str] = None,
    filter_zero_positive: bool = True,
    data_parallel: Optional[bool] = None,
    device_ids: Optional[List[int]] = None,
    dataset_filter: Optional[str] = None,
    precision: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Evaluate a specific checkpoint against a specific dataset / experiment cross-configuration.
    Preserves model weights/architecture from the checkpoint while applying dataset, loss,
    and evaluation settings from the cross-config.
    """
    overrides = list(overrides or [])
    if batch_size is not None:
        overrides.append(f"data.batch_size={batch_size}")

    eval_config = load_config(config_path, overrides=overrides)
    if "filter_zero_positive" in eval_config.project:
        filter_zero_positive = bool(eval_config.project.filter_zero_positive)
    elif "filter_zero_positive" in eval_config.get("evaluation", {}):
        filter_zero_positive = bool(eval_config.evaluation.filter_zero_positive)
    if dataset_filter is None:
        dataset_filter = eval_config.data.get("dataset_filter", eval_config.data.get("sub_dataset", None))

    # Load model from checkpoint file or config-inferred pretrained spec (`config://...`)
    if is_config_checkpoint(checkpoint_path):
        ckpt_config = _resolve_model_config_for_spec(checkpoint_path, overrides=overrides)
        model = build_model(ckpt_config)
    else:
        model, ckpt_config = UNet.from_checkpoint(
            checkpoint_path,
            return_config=True,
        )

    ckpt_run_name = resolve_checkpoint_name(checkpoint_path, ckpt_config)
    cfg_stem = os.path.splitext(os.path.basename(config_path))[0]
    cfg_proj_name = eval_config.project.get("name", cfg_stem)

    device_str = eval_config.project.get("device", ckpt_config.project.get("device", "auto"))
    device = torch.device("cuda" if (device_str == "auto" and torch.cuda.is_available()) or device_str == "cuda" else "cpu")

    is_kaggle = is_kaggle_environment()
    available_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0

    if data_parallel is False:
        use_data_parallel = False
    elif data_parallel is True:
        use_data_parallel = available_gpus > 1 and device.type == "cuda"
    else:
        config_dp = eval_config.project.get("data_parallel", None)
        if config_dp is not None:
            use_data_parallel = bool(config_dp) and available_gpus > 1 and device.type == "cuda"
        else:
            # On Kaggle: Always use all available GPU devices by default.
            use_data_parallel = (is_kaggle or str(device_str) in ("auto", "cuda")) and available_gpus > 1 and device.type == "cuda"

    target_device_ids = None
    if use_data_parallel:
        if device_ids:
            target_device_ids = [int(d) for d in device_ids if int(d) < available_gpus]
        else:
            target_device_ids = list(range(available_gpus))
        if len(target_device_ids) <= 1:
            use_data_parallel = False
            target_device_ids = None

    if use_data_parallel and target_device_ids:
        device = torch.device(f"cuda:{target_device_ids[0]}")

    # Models that read pictures at their own resolution get them from the loader. The list cannot be
    # scattered by DataParallel, and the batch-size probe cannot make one up.
    needs_native = bool(getattr(model, "needs_native_images", False))
    if needs_native:
        eval_config.data.native_images = True
        use_data_parallel, target_device_ids = False, None
        if is_auto_batch_size_config(eval_config):
            eval_config.data.batch_size = 4
            eval_config.data.base_batch_size = 4
            eval_config.data._auto_infer_batch_size = False
        logging.getLogger("SID_CrossEval").info(
            f"Model reads native-resolution pictures: one device, batch_size={eval_config.data.batch_size}.")

    refiner = None
    if segment:
        refiner = get_sam_refiner(segment, device=device, threshold=threshold)

    postprocessor = get_postprocessor_from_config(eval_config, threshold=threshold, override_enabled=post_process)
    if min_area is not None:
        postprocessor.min_area = min_area
    if fill_holes is not None:
        postprocessor.fill_holes_enabled = fill_holes
    if morphology is not None:
        postprocessor.morphology = morphology

    eval_logger = logging.getLogger("SID_CrossEval")
    precision_spec = resolve_precision_spec(eval_config, mode=precision, device=device, logger_instance=eval_logger)
    eval_logger.info(f"Cross-eval precision: {precision_spec.mode} (AMP/compute dtype={precision_spec.amp_dtype_str})")

    model.to(device)
    model.eval()

    model, _fp8_info = prepare_model_for_fp8_inference(model, precision_spec, logger_instance=eval_logger)
    if use_data_parallel and target_device_ids:
        # Reconcile all buffers and parameters to primary device before DataParallel wrapping
        for buf in model.buffers():
            if buf is not None and buf.device != device:
                buf.data = buf.data.to(device)
        for p in model.parameters():
            if p is not None and p.device != device:
                p.data = p.data.to(device)
        model = torch.nn.DataParallel(model, device_ids=target_device_ids)
        eval_logger.info(
            f"🚀 [MULTI-GPU EVALUATION] Enabled nn.DataParallel across {len(target_device_ids)} GPUs: "
            f"{target_device_ids} (Kaggle: {is_kaggle})"
        )
        for d_id in target_device_ids:
            dev_obj = torch.device(f"cuda:{d_id}")
            eval_logger.info(f"   GPU {d_id} ({torch.cuda.get_device_name(d_id)}): {format_memory_summary(dev_obj)}")

    loss_fn = build_loss(eval_config).to(device)

    auto_bs_inferred = False
    if is_auto_batch_size_config(eval_config) and not needs_native:
        img_size = tuple(eval_config.data.get("image_size", [256, 256]))
        raw_m = getattr(model, "module", model)
        in_ch = int(getattr(raw_m, "in_channels", ckpt_config.model.get("in_channels", 3)))
        max_auto_bs = int(eval_config.data.get("max_auto_batch_size", 256))
        if samples is not None and int(samples) > 0:
            max_auto_bs = min(max_auto_bs, max(1, int(samples)))
        inferred_bs = infer_optimal_batch_size(
            model=model,
            loss_fn=loss_fn,
            sample_shape=(in_ch, int(img_size[0]), int(img_size[1])),
            mask_shape=(int(img_size[0]), int(img_size[1])),
            device=device,
            mode="eval",
            min_batch_size=1,
            max_batch_size=max_auto_bs,
            use_amp=precision_spec.amp_enabled,
            amp_dtype=precision_spec.amp_dtype,
            aux_classifier=bool(getattr(raw_m, "aux_classifier", False)),
            num_classes=int(ckpt_config.model.get("num_classes", 3)),
            cpu_fallback_batch_size=int(eval_config.data.get("cpu_fallback_batch_size", 16)),
            logger=eval_logger,
            refiner=refiner,
        )
        eval_config.data.batch_size = inferred_bs
        eval_config.data.base_batch_size = inferred_bs
        eval_config.data._batch_size_scaled = True
        eval_config.data._auto_infer_batch_size = False
        auto_bs_inferred = True
        eval_logger.info(
            f"⚡ Auto Batch Size Inference [{ckpt_run_name} x {cfg_proj_name}]: "
            f"Resolved batch_size={inferred_bs}."
        )

    eval_loader = create_eval_dataloader(eval_config, split=split, max_samples=samples)
    resolved_split = getattr(eval_loader.dataset, "resolved_split", split or eval_config.data.get("eval_split", "test"))
    dataset_name = eval_config.data.get("dataset_name", "KhangTruong/IMD2020")

    raw_seg_tracker = SegmentationMetricTracker(threshold=threshold, filter_zero_positive=filter_zero_positive)
    post_seg_tracker = SegmentationMetricTracker(threshold=threshold, filter_zero_positive=filter_zero_positive) if postprocessor.enabled else None
    sam_seg_tracker = SegmentationMetricTracker(threshold=threshold, filter_zero_positive=filter_zero_positive) if refiner is not None else None
    both_seg_tracker = SegmentationMetricTracker(threshold=threshold, filter_zero_positive=filter_zero_positive) if (refiner is not None and postprocessor.enabled) else None
    cls_tracker = ClassificationMetricTracker(num_classes=ckpt_config.model.get("num_classes", 3))

    total_loss_sum = 0.0
    total_samples = 0
    all_change_metrics: List[Dict[str, Any]] = []
    collected_samples: List[Dict[str, Any]] = [] if save_illustrations else None

    clear_memory_cache(device)
    eval_total = safe_dataloader_len(eval_loader)
    prefetcher = CUDAPrefetcher(eval_loader, device=device)
    pbar = tqdm(
        prefetcher,
        desc=f"Cross-Eval [{ckpt_run_name} x {cfg_proj_name}] ({resolved_split})",
        total=eval_total,
        leave=True,
        file=sys.stdout,
        dynamic_ncols=True,
    )

    async_post_pipeline = (
        AsyncPostProcessPipeline(
            postprocessor=postprocessor,
            post_seg_tracker=post_seg_tracker,
            collect_samples=collected_samples,
            max_collect=max_illustrations,
        )
        if (post_seg_tracker is not None and postprocessor is not None and refiner is None and device.type == "cuda")
        else None
    )

    try:
        with torch.inference_mode():
            for batch_idx, batch in enumerate(pbar):
                b_sz = len(batch["image"])
                try:
                    loss_contrib, count, change_met = eval_single_batch(
                        batch,
                        model,
                        loss_fn,
                        device,
                        raw_seg_tracker,
                        cls_tracker,
                        threshold=threshold,
                        post_seg_tracker=post_seg_tracker,
                        sam_seg_tracker=sam_seg_tracker,
                        both_seg_tracker=both_seg_tracker,
                        postprocessor=postprocessor,
                        refiner=refiner,
                        collect_samples=collected_samples,
                        max_collect=max_illustrations,
                        dataset_filter=dataset_filter,
                        precision_spec=precision_spec,
                        async_post_pipeline=async_post_pipeline,
                    )
                    total_loss_sum += loss_contrib
                    total_samples += count
                    if change_met:
                        all_change_metrics.extend(change_met)
                except Exception as exc:
                    if is_oom_error(exc):
                        clear_memory_cache(device)
                        sub_batches = split_batch(batch, micro_batch_size=max(1, b_sz // 2))
                        for sub_b in sub_batches:
                            try:
                                loss_contrib, count, change_met = eval_single_batch(
                                    sub_b,
                                    model,
                                    loss_fn,
                                    device,
                                    raw_seg_tracker,
                                    cls_tracker,
                                    threshold=threshold,
                                    post_seg_tracker=post_seg_tracker,
                                    sam_seg_tracker=sam_seg_tracker,
                                    both_seg_tracker=both_seg_tracker,
                                    postprocessor=postprocessor,
                                    refiner=refiner,
                                    collect_samples=collected_samples,
                                    max_collect=max_illustrations,
                                    dataset_filter=dataset_filter,
                                    precision_spec=precision_spec,
                                    async_post_pipeline=async_post_pipeline,
                                )
                                total_loss_sum += loss_contrib
                                total_samples += count
                                if change_met:
                                    all_change_metrics.extend(change_met)
                            except Exception as sub_exc:
                                if is_oom_error(sub_exc):
                                    clear_memory_cache(device)
                                    nano_batches = split_batch(sub_b, micro_batch_size=1)
                                    for nano_b in nano_batches:
                                        loss_contrib, count, change_met = eval_single_batch(
                                            nano_b,
                                            model,
                                            loss_fn,
                                            device,
                                            raw_seg_tracker,
                                            cls_tracker,
                                            threshold=threshold,
                                            post_seg_tracker=post_seg_tracker,
                                            sam_seg_tracker=sam_seg_tracker,
                                            both_seg_tracker=both_seg_tracker,
                                            postprocessor=postprocessor,
                                            refiner=refiner,
                                            collect_samples=collected_samples,
                                            max_collect=max_illustrations,
                                            dataset_filter=dataset_filter,
                                            precision_spec=precision_spec,
                                            async_post_pipeline=async_post_pipeline,
                                        )
                                        total_loss_sum += loss_contrib
                                        total_samples += count
                                        if change_met:
                                            all_change_metrics.extend(change_met)
                                else:
                                    raise sub_exc
                    else:
                        raise exc
                finally:
                    del batch
                    if (batch_idx + 1) % 20 == 0:
                        clear_memory_cache(device)
        if async_post_pipeline is not None:
            async_post_pipeline.finish()
    except Exception:
        if async_post_pipeline is not None:
            try:
                async_post_pipeline.finish()
            except Exception:
                pass
        raise

    try:
        prefetcher.close()
    except Exception:
        pass
    try:
        if hasattr(eval_loader, "close"):
            eval_loader.close()
    except Exception:
        pass
    try:
        ds = getattr(eval_loader, "dataset", None)
        if ds is not None:
            if hasattr(ds, "close"):
                ds.close()
            if getattr(ds, "data", None) is not None and hasattr(ds.data, "close"):
                ds.data.close()
    except Exception:
        pass
    try:
        del eval_loader, prefetcher
    except Exception:
        pass
    clear_memory_cache(device)

    # Compute metrics across variants
    raw_seg, raw_per_label = raw_seg_tracker.compute()
    cls_metrics, confusion_mat = cls_tracker.compute()

    ablation_dict: Dict[str, Dict[str, Any]] = {"Baseline (Raw UNet)": raw_seg}
    chosen_seg = raw_seg
    chosen_per_label = raw_per_label

    if post_seg_tracker is not None:
        post_seg, post_per_label = post_seg_tracker.compute()
        ablation_dict["+ Post-Processing"] = post_seg
        chosen_seg = post_seg
        chosen_per_label = post_per_label

    if sam_seg_tracker is not None:
        sam_seg, sam_per_label = sam_seg_tracker.compute()
        ablation_dict["+ SAM Refinement"] = sam_seg
        chosen_seg = sam_seg
        chosen_per_label = sam_per_label

    if both_seg_tracker is not None:
        both_seg, both_per_label = both_seg_tracker.compute()
        ablation_dict["+ SAM & Post-Processing"] = both_seg
        chosen_seg = both_seg
        chosen_per_label = both_per_label

    chosen_per_dataset = (
        both_seg_tracker.compute_per_dataset()
        if both_seg_tracker is not None
        else (
            sam_seg_tracker.compute_per_dataset()
            if sam_seg_tracker is not None
            else (
                post_seg_tracker.compute_per_dataset()
                if post_seg_tracker is not None
                else raw_seg_tracker.compute_per_dataset()
            )
        )
    )

    if chosen_per_dataset:
        eval_logger.info(f"📊 [PER-DATASET BREAKDOWN] Evaluated {len(chosen_per_dataset)} sub-datasets:")
        for ds_k, ds_v in sorted(chosen_per_dataset.items(), key=lambda x: str(x[0])):
            eval_logger.info(
                f"   - {ds_k:15s} | IoU: {ds_v.get('iou', 0.0):.4f} | "
                f"Dice/F1: {ds_v.get('dice', ds_v.get('f1', 0.0)):.4f} | "
                f"AUROC: {ds_v.get('auroc', 0.0):.4f} | "
                f"PixelAcc: {ds_v.get('pixel_acc', 0.0):.4f} | "
                f"Samples: {int(ds_v.get('samples', ds_v.get('count', 0)))}"
                + (f" | authentic flagged: {ds_v['authentic_flagged_rate']:.1%}"
                   if "authentic_flagged_rate" in ds_v else "")
            )

    overall_metrics = {
        "eval_split": resolved_split,
        "filter_zero_positive": bool(filter_zero_positive),
        "filter_zero_positive_mode": (
            "tampered-only foreground metrics"
            if filter_zero_positive
            else "full-dataset including pristine images"
        ),
        "precision_mode": precision_spec.mode,
        "amp_dtype": precision_spec.amp_dtype_str,
        "fp8_enabled": precision_spec.fp8_enabled,
        "batch_size": int(eval_config.data.get("batch_size", 16)),
        "auto_batch_size_inferred": auto_bs_inferred,
        "eval_total_loss": total_loss_sum / max(1, total_samples),
        **chosen_seg,
        **cls_metrics,
        "total_evaluated_samples": total_samples,
        "ablation_summary": ablation_dict,
        "per_dataset_metrics": chosen_per_dataset,
    }

    if refiner is not None and all_change_metrics:
        change_ratios = [m.get("pixel_change_ratio", 0.0) for m in all_change_metrics]
        pixels_changed = [m.get("pixels_changed", 0) for m in all_change_metrics]
        masks_refined = sum(1 for p in pixels_changed if p > 0)
        overall_metrics["segment_model"] = segment
        overall_metrics["segment_refinement"] = True
        overall_metrics["mean_pixel_change_ratio"] = float(np.mean(change_ratios))
        overall_metrics["total_masks_refined"] = masks_refined
        overall_metrics["refined_sample_count"] = len(all_change_metrics)
        overall_metrics["sam_refinement_stats"] = {
            "segment_model": segment,
            "mean_pixel_change_ratio": float(np.mean(change_ratios)),
            "total_pixels_changed": int(sum(pixels_changed)),
            "total_masks_refined": masks_refined,
            "total_samples": len(all_change_metrics),
        }

    gpu_utilization: Dict[str, Any] = {}
    if use_data_parallel and target_device_ids:
        for d_id in target_device_ids:
            d_obj = torch.device(f"cuda:{d_id}")
            peak_mb = torch.cuda.max_memory_allocated(d_obj) / (1024 * 1024)
            alloc_mb = torch.cuda.memory_allocated(d_obj) / (1024 * 1024)
            gpu_utilization[f"cuda:{d_id}"] = {
                "device_name": torch.cuda.get_device_name(d_id),
                "peak_memory_mb": round(peak_mb, 2),
                "allocated_memory_mb": round(alloc_mb, 2),
            }
            eval_logger.info(
                f"   [GPU Utilization] GPU {d_id} ({torch.cuda.get_device_name(d_id)}): "
                f"Peak: {peak_mb:.1f} MB | Allocated: {alloc_mb:.1f} MB"
            )
        overall_metrics["num_devices"] = len(target_device_ids)
        overall_metrics["devices"] = [f"cuda:{d}" for d in target_device_ids]
        overall_metrics["gpu_utilization"] = gpu_utilization
    elif device.type == "cuda":
        d_id = device.index if device.index is not None else 0
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
        alloc_mb = torch.cuda.memory_allocated(device) / (1024 * 1024)
        gpu_utilization[f"cuda:{d_id}"] = {
            "device_name": torch.cuda.get_device_name(device),
            "peak_memory_mb": round(peak_mb, 2),
            "allocated_memory_mb": round(alloc_mb, 2),
        }
        eval_logger.info(
            f"   [GPU Utilization] GPU {d_id} ({torch.cuda.get_device_name(device)}): "
            f"Peak: {peak_mb:.1f} MB | Allocated: {alloc_mb:.1f} MB"
        )
        overall_metrics["num_devices"] = 1
        overall_metrics["devices"] = [f"cuda:{d_id}"]
        overall_metrics["gpu_utilization"] = gpu_utilization

    # Generate dataset-specific visual illustration grid
    dataset_illustration_path = None
    if save_illustrations and collected_samples and master_output_dir:
        ill_dir = os.path.join(master_output_dir, "illustrations")
        os.makedirs(ill_dir, exist_ok=True)
        dataset_illustration_path = os.path.join(ill_dir, f"sample_predictions_{cfg_stem}.png")
        try:
            plot_eval_sample_predictions(
                collected_samples,
                dataset_illustration_path,
                title=f"Sample Mask Predictions: {ckpt_run_name} on {dataset_name} ({cfg_stem})",
                max_samples=max_illustrations,
            )
        except Exception as e:
            dataset_illustration_path = None

    res = {
        "checkpoint_path": checkpoint_path,
        "checkpoint_name": ckpt_run_name,
        "config_path": config_path,
        "config_stem": cfg_stem,
        "config_name": cfg_proj_name,
        "dataset_name": dataset_name,
        "eval_split": resolved_split,
        "total_evaluated_samples": total_samples,
        "metrics": overall_metrics,
        "overall_metrics": overall_metrics,
        "ablation_metrics": ablation_dict,
        "per_label_metrics": chosen_per_label,
        "raw_per_label_metrics": raw_per_label,
        "per_dataset_metrics": chosen_per_dataset,
        "raw_per_dataset_metrics": raw_seg_tracker.compute_per_dataset(),
        "confusion_matrix": confusion_mat,
        "dataset_illustration_path": dataset_illustration_path,
        "checkpoint_config": ckpt_config.to_dict() if hasattr(ckpt_config, "to_dict") else dict(ckpt_config),
        "eval_config": eval_config.to_dict() if hasattr(eval_config, "to_dict") else dict(eval_config),
        "checkpoint_hyperparameters": extract_key_hyperparameters(ckpt_config),
        "eval_hyperparameters": extract_key_hyperparameters(eval_config),
        "devices": [f"cuda:{d}" for d in target_device_ids] if (use_data_parallel and target_device_ids) else [str(device)],
        "gpu_utilization": gpu_utilization,
    }

    try:
        del model, loss_fn
    except Exception:
        pass
    clear_memory_cache(device)

    return res


def run_cross_evaluation(
    checkpoint_paths: List[str],
    config_paths: List[str],
    split: Optional[str] = None,
    samples: Optional[int] = None,
    batch_size: Optional[int] = None,
    overrides: Optional[List[str]] = None,
    output_dir: Optional[str] = None,
    threshold: float = 0.5,
    segment: Optional[str] = None,
    post_process: Optional[bool] = None,
    min_area: Optional[int] = None,
    fill_holes: Optional[bool] = None,
    morphology: Optional[str] = None,
    save_illustrations: bool = True,
    max_illustrations: int = 6,
    skip_collision: bool = True,
    filter_zero_positive: bool = True,
    data_parallel: Optional[bool] = None,
    device_ids: Optional[List[int]] = None,
    dataset_filter: Optional[str] = None,
    precision: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Run full cross-evaluation for all (checkpoint, config) pairs.
    Handles continuous master report accumulation and skips previously evaluated (checkpoint, config)
    combinations when skip_collision=True with a notification.
    """
    overrides = list(overrides or [])
    master_output_dir = output_dir or "outputs/cross_evaluation"
    os.makedirs(master_output_dir, exist_ok=True)

    illustrations_dir = os.path.join(master_output_dir, "illustrations")
    if save_illustrations:
        os.makedirs(illustrations_dir, exist_ok=True)

    logger = setup_logger(
        name="SID_CrossEval",
        log_file=os.path.join(master_output_dir, "cross_evaluation.log"),
    )

    is_kaggle = is_kaggle_environment()
    avail_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0

    logger.info("=" * 75)
    logger.info(f"🚀 Starting Cross-Evaluation Matrix")
    logger.info(f"   Checkpoints ({len(checkpoint_paths)}): {checkpoint_paths}")
    logger.info(f"   Configurations ({len(config_paths)}): {config_paths}")
    logger.info(f"   Total Target Pairs: {len(checkpoint_paths) * len(config_paths)}")
    logger.info(f"   Collision Detection / Skip: {skip_collision}")
    if segment:
        logger.info(f"   Segment Mask Refinement Model: {segment}")
    logger.info(f"   Kaggle Environment: {is_kaggle} | Available GPUs: {avail_gpus}")
    if data_parallel is not False and (is_kaggle or data_parallel is True) and avail_gpus > 1:
        devs_str = str(device_ids) if device_ids else f"All {avail_gpus} GPUs ({list(range(avail_gpus))})"
        logger.info(f"   Multi-Device DataParallel: ENABLED across {devs_str}")
    elif data_parallel is False:
        logger.info("   Multi-Device DataParallel: explicitly disabled (single device)")
    else:
        logger.info("   Multi-Device DataParallel: default (auto-detected per configuration)")
    logger.info(f"   Master Output Directory: {master_output_dir}")
    logger.info("=" * 75)

    # 0. Load existing master report for continuous reporting & collision detection
    existing_cross_results: List[Dict[str, Any]] = []
    master_json_path = os.path.join(master_output_dir, "master_cross_evaluation_report.json")
    if os.path.exists(master_json_path):
        try:
            with open(master_json_path, "r", encoding="utf-8") as f:
                saved_master = json.load(f)
                if isinstance(saved_master, dict) and "cross_results" in saved_master:
                    existing_cross_results = saved_master["cross_results"]
                elif isinstance(saved_master, list):
                    existing_cross_results = saved_master
                logger.info(f"Loaded {len(existing_cross_results)} existing evaluation entries from master report.")
        except Exception as e:
            logger.warning(f"Failed to load existing master cross-evaluation report from '{master_json_path}': {e}")

    # Build collision lookup map (keyed by normalized checkpoint/config keys and unique non-generic (cn, kn) pairs)
    existing_map: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for r in existing_cross_results:
        raw_cp = r.get("checkpoint_path", "")
        cp_abs = _normalize_checkpoint_key(raw_cp) if raw_cp else ""
        kp_abs = os.path.abspath(r.get("config_path", "")) if r.get("config_path") else ""
        cn = r.get("checkpoint_name") or (resolve_checkpoint_name(cp_abs) if cp_abs else "")
        kn = r.get("config_name", os.path.splitext(os.path.basename(kp_abs))[0])
        ks = r.get("config_stem", os.path.splitext(os.path.basename(kp_abs))[0])
        if cp_abs and kp_abs:
            existing_map[(cp_abs, kp_abs)] = r
        if cn and cn not in ("checkpoint_best", "checkpoint_latest", "checkpoint", "model", "best", "latest"):
            if kn:
                existing_map[(cn, kn)] = r
            if ks:
                existing_map[(cn, ks)] = r
        if cp_abs:
            if kn:
                existing_map[(cp_abs, kn)] = r
            if ks:
                existing_map[(cp_abs, ks)] = r

    all_cross_results: List[Dict[str, Any]] = []
    checkpoint_to_results: Dict[str, List[Dict[str, Any]]] = {}

    run_idx = 0
    total_runs = len(checkpoint_paths) * len(config_paths)

    for ckpt_path in checkpoint_paths:
        checkpoint_to_results[ckpt_path] = []
        cp_abs = _normalize_checkpoint_key(ckpt_path)
        cn = resolve_checkpoint_name(ckpt_path)
        for cfg_path in config_paths:
            run_idx += 1
            kp_abs = os.path.abspath(cfg_path)
            cfg_stem = os.path.splitext(os.path.basename(cfg_path))[0]
            kn = cfg_stem

            # Check for collision
            existing_res = None
            if skip_collision:
                if (cp_abs, kp_abs) in existing_map:
                    existing_res = existing_map[(cp_abs, kp_abs)]
                elif (cn, kn) in existing_map and cn not in ("checkpoint_best", "checkpoint_latest", "checkpoint", "model", "best", "latest"):
                    existing_res = existing_map[(cn, kn)]
                elif (cn, cfg_stem) in existing_map and cn not in ("checkpoint_best", "checkpoint_latest", "checkpoint", "model", "best", "latest"):
                    existing_res = existing_map[(cn, cfg_stem)]
                elif (cp_abs, kn) in existing_map:
                    existing_res = existing_map[(cp_abs, kn)]
                elif (cp_abs, cfg_stem) in existing_map:
                    existing_res = existing_map[(cp_abs, cfg_stem)]
                else:
                    # Check neighbor dir for saved per-config report
                    neighbor_dir = resolve_checkpoint_neighbor_dir(ckpt_path)
                    candidate_filenames = [
                        f"eval_{kn}_report.json",
                        f"eval_{cfg_stem}_report.json",
                        f"{kn}_report.json",
                        f"{cfg_stem}_report.json",
                    ]
                    for cf in candidate_filenames:
                        cand_path = os.path.join(neighbor_dir, cf)
                        if os.path.exists(cand_path):
                            try:
                                with open(cand_path, "r", encoding="utf-8") as f:
                                    rep = json.load(f)
                                    existing_res = {
                                        "checkpoint_path": ckpt_path,
                                        "checkpoint_name": cn,
                                        "config_path": cfg_path,
                                        "config_stem": cfg_stem,
                                        "config_name": kn,
                                        "dataset_name": rep.get("config", {}).get("data", {}).get("dataset_name", kn),
                                        "eval_split": rep.get("config", {}).get("data", {}).get("val_split", rep.get("config", {}).get("data", {}).get("test_split", "test")),
                                        "metrics": rep.get("overall_metrics", {}),
                                        "ablation_metrics": rep.get("ablation_results", {}),
                                        "per_label_metrics": rep.get("per_label_metrics", {}),
                                        "confusion_matrix": rep.get("confusion_matrix", []),
                                        "eval_config": rep.get("config", {}),
                                    }
                                    break
                            except Exception:
                                pass

            if existing_res is not None:
                ds_name = existing_res.get("dataset_name", kn)
                logger.info(
                    f"\n⚡ [COLLISION DETECTED - SKIPPED] [{run_idx}/{total_runs}] "
                    f"Combination of Checkpoint '{os.path.basename(ckpt_path)}' and Config '{os.path.basename(cfg_path)}' "
                    f"(Dataset: '{ds_name}') has already been evaluated. Skipping..."
                )
                all_cross_results.append(existing_res)
                checkpoint_to_results[ckpt_path].append(existing_res)
                continue

            logger.info(f"\n[{run_idx}/{total_runs}] Evaluating Checkpoint '{os.path.basename(ckpt_path)}' with Config '{os.path.basename(cfg_path)}'...")

            res = evaluate_checkpoint_on_config(
                checkpoint_path=ckpt_path,
                config_path=cfg_path,
                split=split,
                samples=samples,
                batch_size=batch_size,
                overrides=overrides,
                threshold=threshold,
                segment=segment,
                post_process=post_process,
                min_area=min_area,
                fill_holes=fill_holes,
                morphology=morphology,
                save_illustrations=save_illustrations,
                max_illustrations=max_illustrations,
                master_output_dir=master_output_dir,
                filter_zero_positive=filter_zero_positive,
                data_parallel=data_parallel,
                device_ids=device_ids,
                dataset_filter=dataset_filter,
                precision=precision,
            )

            all_cross_results.append(res)
            checkpoint_to_results[ckpt_path].append(res)

            m = res["metrics"]
            iou_lo = m.get("iou_ci_low")
            iou_hi = m.get("iou_ci_high")
            iou_ci_str = (
                f" [95% CI: {iou_lo:.4f}..{iou_hi:.4f}]"
                if isinstance(iou_lo, (int, float)) and isinstance(iou_hi, (int, float))
                else ""
            )
            logger.info(
                f"   -> Dataset: '{res['dataset_name']}' ({res['eval_split']}) | "
                f"Loss: {m.get('eval_total_loss', 0.0):.4f} | "
                f"IoU: {m.get('iou', 0.0):.4f}{iou_ci_str} | "
                f"F1: {m.get('f1', 0.0):.4f} | "
                f"AUROC: {m.get('auroc', 0.0):.4f} | "
                f"PixelAcc: {m.get('pixel_acc', 0.0):.4f}"
                + (f" | authentic flagged: {m['authentic_flagged_rate']:.1%} of {m['authentic_images']:.0f}"
                   if "authentic_flagged_rate" in m else "")
            )

    # 1. Generate neighbor reports for each checkpoint folder
    for ckpt_path, results in checkpoint_to_results.items():
        neighbor_dir = resolve_checkpoint_neighbor_dir(ckpt_path)
        os.makedirs(neighbor_dir, exist_ok=True)
        neighbor_ill_dir = os.path.join(neighbor_dir, "illustrations")
        os.makedirs(neighbor_ill_dir, exist_ok=True)

        ckpt_illustration_paths: List[str] = []
        for r in results:
            if r.get("dataset_illustration_path") and os.path.exists(r["dataset_illustration_path"]):
                src = r["dataset_illustration_path"]
                dst = os.path.join(neighbor_ill_dir, os.path.basename(src))
                try:
                    shutil.copyfile(src, dst)
                    ckpt_illustration_paths.append(dst)
                except Exception:
                    ckpt_illustration_paths.append(src)

        generate_checkpoint_cross_eval_report(
            checkpoint_path=ckpt_path,
            results=results,
            output_dir=neighbor_dir,
            report_name="cross_evaluation_report",
            illustration_paths=ckpt_illustration_paths if ckpt_illustration_paths else None,
        )

        # Also write per-config reports in neighbor dir
        for r in results:
            raw_cfg = r.get("config_stem") or r.get("config_name", "config")
            clean_stem = str(raw_cfg).replace(" ", "_")
            report_stem = clean_stem if clean_stem.startswith("eval_") else f"eval_{clean_stem}"
            r_ill = [r["dataset_illustration_path"]] if r.get("dataset_illustration_path") else None
            generate_evaluation_report(
                overall_metrics=r["metrics"],
                per_label_metrics=r["per_label_metrics"],
                confusion_matrix=r["confusion_matrix"],
                config=r["eval_config"],
                output_dir=neighbor_dir,
                report_name=f"{report_stem}_report",
                ablation_results=r.get("ablation_metrics"),
                illustration_paths=r_ill,
                per_dataset_metrics=r.get("per_dataset_metrics"),
            )
        logger.info(f"✅ Checkpoint neighbor report saved at: {os.path.join(neighbor_dir, 'cross_evaluation_report.md')}")

    # Merge newly evaluated results with existing master results to ensure continuous accumulation
    evaluated_keys = set()
    for r in all_cross_results:
        raw_cp = r.get("checkpoint_path", "")
        cp_a = _normalize_checkpoint_key(raw_cp) if raw_cp else ""
        kp_a = os.path.abspath(r.get("config_path", "")) if r.get("config_path") else ""
        cn_k = r.get("checkpoint_name", "")
        kn_k = r.get("config_name", "")
        if cp_a and kp_a:
            evaluated_keys.add((cp_a, kp_a))
        if cn_k and kn_k:
            evaluated_keys.add((cn_k, kn_k))

    consolidated_master_results: List[Dict[str, Any]] = list(all_cross_results)
    for prev_r in existing_cross_results:
        raw_cp = prev_r.get("checkpoint_path", "")
        cp_a = _normalize_checkpoint_key(raw_cp) if raw_cp else ""
        kp_a = os.path.abspath(prev_r.get("config_path", "")) if prev_r.get("config_path") else ""
        cn_k = prev_r.get("checkpoint_name", "")
        kn_k = prev_r.get("config_name", "")
        if (cp_a, kp_a) not in evaluated_keys and (cn_k, kn_k) not in evaluated_keys:
            consolidated_master_results.append(prev_r)

    # 2. Generate Master Heatmaps and Illustrations
    master_illustration_paths: List[str] = []
    if save_illustrations:
        # Extract unique checkpoint & config names
        seen_ckpts = []
        seen_cfgs = []
        for r in consolidated_master_results:
            cn = r["checkpoint_name"]
            kn = r["config_name"]
            if cn not in seen_ckpts:
                seen_ckpts.append(cn)
            if kn not in seen_cfgs:
                seen_cfgs.append(kn)

        iou_matrix = {}
        f1_matrix = {}
        pixel_acc_matrix = {}
        auroc_matrix = {}

        for r in consolidated_master_results:
            cn = r["checkpoint_name"]
            kn = r["config_name"]
            m = r["metrics"]
            iou_matrix[(cn, kn)] = m.get("iou", 0.0)
            f1_matrix[(cn, kn)] = m.get("f1", m.get("dice", 0.0))
            pixel_acc_matrix[(cn, kn)] = m.get("pixel_acc", 0.0)
            auroc_matrix[(cn, kn)] = m.get("auroc", 0.0)

        matrix_dict = {
            "iou": iou_matrix,
            "dice_f1": f1_matrix,
            "pixel_acc": pixel_acc_matrix,
            "auroc": auroc_matrix,
        }

        try:
            heatmaps = plot_cross_eval_heatmaps(
                matrices=matrix_dict,
                checkpoints=seen_ckpts,
                configs=seen_cfgs,
                output_dir=illustrations_dir,
            )
            master_illustration_paths.extend(heatmaps)
            logger.info(f"Generated {len(heatmaps)} cross-evaluation heatmaps in {illustrations_dir}")
        except Exception as e:
            logger.warning(f"Failed to generate cross-eval heatmaps: {e}")

        # Also add sample prediction grids to master illustrations
        for r in consolidated_master_results:
            p = r.get("dataset_illustration_path")
            if p and p not in master_illustration_paths:
                master_illustration_paths.append(p)

    # 3. Generate Master Cross-Evaluation Report
    master_report = generate_master_cross_evaluation_report(
        cross_results=consolidated_master_results,
        output_dir=master_output_dir,
        report_name="master_cross_evaluation_report",
        illustration_paths=master_illustration_paths if master_illustration_paths else None,
    )

    print("\n" + "=" * 75)
    print("⭐ MASTER CROSS-EVALUATION REPORT")
    print("=" * 75)
    print(master_report["iou_matrix_table"])
    print("\n" + master_report["summary_table"])
    print(f"\n📄 Master Markdown Report: {os.path.join(master_output_dir, 'master_cross_evaluation_report.md')}")
    print(f"📊 Master JSON Report: {os.path.join(master_output_dir, 'master_cross_evaluation_report.json')}")
    print(f"📈 Cross Matrices: {os.path.join(master_output_dir, 'cross_eval_matrix.json')}\n")

    return {
        "master_report": master_report,
        "cross_results": consolidated_master_results,
        "current_cross_results": all_cross_results,
        "checkpoint_results": checkpoint_to_results,
        "output_dir": master_output_dir,
        "illustration_paths": master_illustration_paths,
    }


def main(args: Optional[List[str]] = None):
    from sid_unet.utils.signals import shield_process_signals
    shield_process_signals()

    parsed_args = parse_args(args)

    # Check if we should detach from controlling terminal and run in background logging to .logs.txt
    in_dist = ("RANK" in os.environ and "WORLD_SIZE" in os.environ)
    in_pytest = ("PYTEST_CURRENT_TEST" in os.environ) or ("pytest" in sys.modules)
    already_detached = bool(os.environ.get("SID_UNET_DETACHED", False))
    no_detach_env = bool(os.environ.get("SID_UNET_NO_DETACH", False)) or bool(os.environ.get("SID_UNET_FOREGROUND", False))

    if bool(getattr(parsed_args, "detach", True)) and not in_dist and not in_pytest and not already_detached and not no_detach_env:
        import subprocess
        from datetime import datetime

        log_path = os.path.abspath(getattr(parsed_args, "log_file", None) or ".logs.txt")
        log_dir = os.path.dirname(log_path)
        if log_dir and not os.path.exists(log_dir):
            os.makedirs(log_dir, exist_ok=True)

        start_offset = os.path.getsize(log_path) if os.path.isfile(log_path) else 0

        log_fp = open(log_path, "a", encoding="utf-8")
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_fp.write(
            f"\n{'='*70}\n"
            f"🚀 [sid-cross-eval detached session started at {now_str}]\n"
            f"Command: {' '.join(sys.argv if args is None else [sys.executable, '-m', 'sid_unet.cross_eval'] + list(args))}\n"
            f"{'='*70}\n\n"
        )
        log_fp.flush()

        child_env = os.environ.copy()
        child_env["SID_UNET_DETACHED"] = "1"
        child_env["PYTHONUNBUFFERED"] = "1"

        sys_args = list(args) if args is not None else sys.argv[1:]
        child_argv = [a for a in sys_args if a != "--detach"]
        if not any(a in ("--no-detach", "--no_detach", "--foreground", "-f") for a in child_argv):
            child_argv.insert(0, "--no-detach")

        cmd = [sys.executable, "-m", "sid_unet.cross_eval"] + child_argv

        sub_kwargs = {"start_new_session": True} if os.name != "nt" else {}
        proc = subprocess.Popen(
            cmd,
            stdout=log_fp,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            env=child_env,
            **sub_kwargs,
        )
        log_fp.close()

        # Register in process ledger
        try:
            from sid_unet.process_manager import get_process_registry
            get_process_registry().register_process(
                pid=proc.pid,
                name="sid-cross-eval",
                cmdline=" ".join(cmd),
                log_file=log_path,
                ppid=os.getpid(),
                log_offset_start=start_offset,
            )
        except Exception:
            pass

        print("\n" + "=" * 70)
        print(f"🚀 [DETACHED] sid-cross-eval running in background (PID: {proc.pid})")
        print(f"📄 Logging output to: {log_path}")
        print(f"🖥️ To manage processes & view live output: sid-tui")
        print(f"🔍 Or tail logs directly (auto-halts on completion): sid-tail {getattr(parsed_args, 'log_file', '.logs.txt')}")
        print("🛑 To stop evaluation: sid-kill (or 'k' in sid-tui)")
        print("=" * 70 + "\n")
        sys.stdout.flush()
        return {"status": "detached", "pid": proc.pid, "log_file": log_path}

    raw_configs = parsed_args.cross_configs if isinstance(parsed_args.cross_configs, list) else [parsed_args.cross_configs]
    config_paths = expand_config_patterns(raw_configs)
    if not config_paths:
        raise FileNotFoundError(f"No valid configuration files found matching: {raw_configs}")

    overrides = list(parsed_args.override or [])
    if getattr(parsed_args, "num_workers", None) is not None:
        overrides.append(f"data.num_workers={parsed_args.num_workers}")
    if getattr(parsed_args, "samples_per_dataset", None) is not None:
        overrides.append(f"data.samples_per_dataset={parsed_args.samples_per_dataset}")

    # Checkpoint list starts empty when --checkpoint is omitted, then --model-configs inferred checkpoints are appended.
    raw_ckpts = list(parsed_args.checkpoints or [])
    checkpoint_paths: List[str] = expand_checkpoint_patterns(raw_ckpts) if raw_ckpts else []

    raw_model_configs = list(getattr(parsed_args, "model_configs", None) or [])
    model_config_paths = expand_config_patterns(raw_model_configs) if raw_model_configs else []

    if model_config_paths:
        inferred_ckpts = infer_checkpoints_from_configs(
            model_config_paths,
            overrides=overrides,
        )
        checkpoint_paths = _merge_checkpoint_lists(checkpoint_paths, inferred_ckpts)

    if not checkpoint_paths:
        raise FileNotFoundError(
            "No checkpoints provided via --checkpoints / --checkpoint and none could be inferred from "
            f"--model-configs ({raw_model_configs}). "
            "Pass --checkpoints <path/repo> and/or --model-configs <experiment_yaml...>."
        )

    results = run_cross_evaluation(
        checkpoint_paths=checkpoint_paths,
        config_paths=config_paths,
        split=parsed_args.split,
        samples=parsed_args.samples,
        batch_size=parsed_args.batch_size,
        overrides=overrides,
        output_dir=parsed_args.output_dir,
        threshold=parsed_args.threshold,
        segment=parsed_args.segment,
        post_process=parsed_args.post_process,
        min_area=parsed_args.min_area,
        fill_holes=parsed_args.fill_holes,
        morphology=parsed_args.morphology,
        save_illustrations=parsed_args.save_illustrations,
        max_illustrations=parsed_args.max_illustrations,
        skip_collision=parsed_args.skip_collision,
        filter_zero_positive=parsed_args.filter_zero_positive,
        data_parallel=parsed_args.data_parallel,
        device_ids=parsed_args.device_ids,
        dataset_filter=getattr(parsed_args, "dataset_filter", None),
        precision=getattr(parsed_args, "precision", None),
    )
    return results


def cli_main():
    import sys
    try:
        main()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
    except BaseException as exc:
        try:
            logger = logging.getLogger("sid_unet")
            if logger.handlers:
                logger.critical(f"🛑 Fatal unhandled error in cross_eval execution: {exc}", exc_info=True)
            else:
                import traceback
                sys.stderr.write(f"🛑 Fatal unhandled error in cross_eval execution: {exc}\n")
                sys.stderr.write(traceback.format_exc() + "\n")
            from sid_unet.utils.logger import flush_loggers
            flush_loggers(logger)
        except Exception:
            pass
        finally:
            try:
                sys.stdout.flush()
                sys.stderr.flush()
            except Exception:
                pass
            os._exit(1)


if __name__ == "__main__":
    cli_main()
