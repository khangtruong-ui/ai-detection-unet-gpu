"""
Trainer for SID-UNet segmentation and classification.
Supports mixed precision (AMP), step-based streaming epochs, learning rate scheduling,
and evaluation report generation.
"""

from __future__ import annotations

import gc
import inspect
import math
import os
import time
import sys
from contextlib import nullcontext
from typing import Any, Dict, Optional, Tuple
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from sid_unet.utils.distributed import (
    is_dist_avail_and_initialized,
    get_rank,
    get_local_rank,
    get_world_size,
    is_main_process,
    reduce_dict,
    broadcast_scalar,
)

from sid_unet.dataset.loader import safe_dataloader_len, CUDAPrefetcher
from sid_unet.losses.auxiliary import SIDTotalLoss, build_loss
from sid_unet.metrics.classification import ClassificationMetricTracker
from sid_unet.metrics.segmentation import SegmentationMetricTracker
from sid_unet.models.unet import UNet, build_model
from sid_unet.training.callbacks import CheckpointManager, EarlyStopping
from sid_unet.training.hard_mining import HardMiner, HardMiningBatchFilter
from sid_unet.utils.logger import MetricLogger, setup_logger
from sid_unet.utils.memory import (
    auto_scale_batch_size_and_grad_accum,
    clear_memory_cache,
    find_optimal_batch_size,
    format_memory_summary,
    get_memory_summary,
    infer_optimal_batch_size,
    is_auto_batch_size,
    is_auto_batch_size_config,
    is_oom_error,
    split_batch,
)
from sid_unet.utils.plotting import plot_training_curves, save_history_data
from sid_unet.utils.report import format_metrics_table, generate_evaluation_report
from sid_unet.utils.network import NetworkSpeedMonitor, BottleneckDetector
from sid_unet.utils.compatibility import check_8bit_compatibility
from sid_unet.utils.precision import is_bf16_supported, resolve_precision_spec, prepare_model_for_fp8_training
from sid_unet.utils.config import save_config

def parse_checkpoint_period(training_cfg: Any) -> float:
    """Parse checkpoint period from config, defaulting to 3600 seconds (1 hour)."""
    if not hasattr(training_cfg, "get"):
        return 3600.0

    raw = training_cfg.get(
        "checkpoint_period",
        training_cfg.get(
            "checkpoint_period_hours",
            training_cfg.get(
                "checkpoint_period_seconds",
                training_cfg.get("checkpoint_interval", 3600.0),
            ),
        ),
    )
    if raw is None:
        return 3600.0

    if isinstance(raw, (int, float)):
        if raw <= 0:
            return 0.0
        if "checkpoint_period_hours" in training_cfg or raw <= 24:
            return float(raw) * 3600.0
        return float(raw)

    if isinstance(raw, str):
        s = raw.strip().lower()
        if s.endswith("h"):
            return float(s[:-1]) * 3600.0
        elif s.endswith("m"):
            return float(s[:-1]) * 60.0
        elif s.endswith("s"):
            return float(s[:-1])
        try:
            val = float(s)
            return (val * 3600.0) if val <= 24 else val
        except ValueError:
            return 3600.0

    return 3600.0


class _SIDDataParallel(nn.DataParallel):
    """DataParallel wrapper that preserves non-tensor scalar/bool dict metadata during gather."""

    def gather(self, outputs, output_device):
        if outputs and isinstance(outputs[0], dict):
            non_tensor_keys = [
                k for k, v in outputs[0].items()
                if not isinstance(v, (torch.Tensor, list, tuple, dict))
            ]
            if non_tensor_keys:
                meta = {k: outputs[0][k] for k in non_tensor_keys}
                tensor_outputs = [
                    {k: v for k, v in out.items() if k not in non_tensor_keys}
                    for out in outputs
                ]
                gathered = super().gather(tensor_outputs, output_device)
                gathered.update(meta)
                return gathered
        return super().gather(outputs, output_device)


class Trainer:
    """End-to-end training and validation loop manager with OOM safety and gradient accumulation."""

    def __init__(
        self,
        config: Any,
        model: Optional[UNet] = None,
        loss_fn: Optional[SIDTotalLoss] = None,
        train_loader: Optional[DataLoader] = None,
        val_loader: Optional[DataLoader] = None,
        test_loader: Optional[DataLoader] = None,
        custom_logger: Optional[Any] = None,
    ):
        self.config = config

        # 1. Device and Data Parallelism configuration
        if is_dist_avail_and_initialized():
            self.is_distributed = True
            self.rank = get_rank()
            self.local_rank = get_local_rank()
            self.world_size = get_world_size()
            self.is_main_process = is_main_process()
            self.device = torch.device(f"cuda:{self.local_rank}")
            torch.cuda.set_device(self.device)
            self.num_gpus = self.world_size
            self.is_data_parallel = True
        else:
            self.is_distributed = False
            self.rank = 0
            self.local_rank = 0
            self.world_size = 1
            self.is_main_process = True

            dev_cfg = config.project.get("device", "auto")
            if dev_cfg == "auto":
                self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            else:
                self.device = torch.device(dev_cfg)

            data_parallel_cfg = bool(config.training.get("data_parallel", True))
            if torch.cuda.is_available() and self.device.type == "cuda" and data_parallel_cfg and str(dev_cfg) in ("auto", "cuda"):
                self.num_gpus = max(1, torch.cuda.device_count())
            else:
                self.num_gpus = 1
            self.is_data_parallel = (self.num_gpus > 1)

        model_name = str(getattr(config.model, "name", "")).lower()
        is_attention_or_sam = any(k in model_name for k in ("sam", "vit", "transformer", "gap", "diffusion", "diff"))
        default_benchmark = not is_attention_or_sam

        cudnn_benchmark = bool(
            config.training.get("cudnn_benchmark", config.training.get("benchmark", default_benchmark))
        )
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.backends.cudnn.benchmark = cudnn_benchmark
            if is_attention_or_sam and hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
                try:
                    torch.backends.cuda.enable_cudnn_sdp(False)
                except Exception:
                    pass

        # 2. Output and logging setup
        self.output_dir = config.project.get("output_dir", "outputs")
        self.checkpoint_dir = os.path.join(self.output_dir, "checkpoints")
        self.log_dir = os.path.join(self.output_dir, "logs")
        self.report_dir = os.path.join(self.output_dir, "reports")
        if self.is_main_process:
            os.makedirs(self.output_dir, exist_ok=True)
            os.makedirs(self.checkpoint_dir, exist_ok=True)
            os.makedirs(self.log_dir, exist_ok=True)
            os.makedirs(self.report_dir, exist_ok=True)

        log_name = f"SID_Trainer_rank{self.rank}" if self.is_distributed else "SID_Trainer"
        self.logger = custom_logger or setup_logger(
            name=log_name,
            log_file=os.path.join(self.log_dir, "training.log") if self.is_main_process else None,
            enable_file=self.is_main_process,
        )
        if self.is_distributed and not self.is_main_process and hasattr(self.logger, "setLevel"):
            import logging
            self.logger.setLevel(logging.WARNING)

        # 3. Model, Precision Preparation, Loss, DataLoaders
        self.precision_spec = resolve_precision_spec(config, device=self.device, logger_instance=self.logger)
        self.fp8_info: Dict[str, Any] = {"enabled": False}
        loaded_model = model or build_model(config)
        is_quantized = getattr(loaded_model, "load_in_4bit", False) or getattr(loaded_model, "load_in_8bit", False)
        if not is_quantized:
            clear_memory_cache(self.device)
            loaded_model = loaded_model.to(self.device)
            self.fp8_info = prepare_model_for_fp8_training(
                loaded_model,
                self.precision_spec,
                logger_instance=self.logger,
            )
            self.model = loaded_model
            if self.is_distributed:
                for buf in self.model.buffers():
                    if buf is not None and buf.device != self.device:
                        buf.data = buf.data.to(self.device)
                for p in self.model.parameters():
                    if p is not None and p.device != self.device:
                        p.data = p.data.to(self.device)
                find_unused = bool(config.training.get("find_unused_parameters", False))
                self.model = nn.parallel.DistributedDataParallel(
                    self.model,
                    device_ids=[self.local_rank],
                    output_device=self.local_rank,
                    find_unused_parameters=find_unused,
                )
                if self.is_main_process:
                    self.logger.info(
                        f"🚀 Distributed Data Parallelism Active: DDP enabled across {self.world_size} ranks "
                        f"(Rank {self.rank}, Local Rank {self.local_rank}, Device {self.device})"
                    )
            elif self.is_data_parallel:
                self.model = _SIDDataParallel(self.model)
                self.logger.info(
                    f"🚀 Data Parallelism Active: nn.DataParallel enabled across {self.num_gpus} GPUs "
                    f"(Device IDs: {list(range(self.num_gpus))})"
                )
        else:
            self.model = loaded_model

        # Check forward signature of underlying model for kwargs compatibility
        try:
            raw_target = getattr(loaded_model, "module", loaded_model)
            sig = inspect.signature(raw_target.forward)
            self._model_accepts_var_kwargs = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            self._model_forward_params = set(sig.parameters.keys())
        except Exception:
            self._model_accepts_var_kwargs = True
            self._model_forward_params = set()

        # 3.0 Hard Example Mining Setup
        self.hard_miner = HardMiner(config)
        if self.hard_miner.enabled:
            self.logger.info(
                f"⛏️ Hard Example Mining Configured: metric={self.hard_miner.metric}, "
                f"reset_epochs={self.hard_miner.reset_epochs} (Epoch 1 will run full training, "
                f"epochs 2..{self.hard_miner.reset_epochs+1} will train on hard examples)"
            )

        self.loss_fn = (loss_fn or build_loss(config)).to(self.device)
        if hasattr(self.loss_fn, "aux_classifier") and getattr(loaded_model, "aux_classifier", False):
            self.loss_fn.aux_classifier = True
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader

        # 3.1 Automatic 8-Bit Compatibility Verification at Training Time
        auto_check_8bit = bool(config.training.get("check_8bit_compatibility", True))
        if auto_check_8bit:
            self.is_8bit_compatible, self.compatibility_8bit_details = check_8bit_compatibility(
                device=self.device,
                verbose=False,
                custom_logger=self.logger,
            )
            if self.device.type == "cuda":
                if self.is_8bit_compatible:
                    self.logger.info(
                        f"💻 8-Bit Hardware & Library Capability: Supported "
                        f"({self.compatibility_8bit_details.get('device_name')}, "
                        f"{self.compatibility_8bit_details.get('compute_capability_str')}, "
                        f"bitsandbytes v{self.compatibility_8bit_details.get('bitsandbytes_version')})"
                    )
                else:
                    self.logger.debug(
                        f"💻 8-bit capability check result: {self.compatibility_8bit_details.get('message')}"
                    )
        else:
            self.is_8bit_compatible = False
            self.compatibility_8bit_details = {}

        # 3.2 Precision mode and GPU 16-bit configuration
        self.lr = float(config.training.get("learning_rate", config.training.get("lr", 1e-3)))
        self.backbone_lr = config.training.get("backbone_lr", None)
        self.backbone_lr_multiplier = config.training.get("backbone_lr_multiplier", None)
        self.freeze_backbone_epochs = int(
            config.training.get("freeze_backbone_epochs", config.model.get("freeze_backbone_epochs", 0))
        )
        self.weight_decay = float(config.training.get("weight_decay", 1e-4))
        self.opt_name = str(config.training.get("optimizer", "adamw")).lower()
        use_8bit_opt = bool(config.training.get("use_8bit_optimizer", False))

        # Determine execution AMP dtype (respects FP8 E4M3 default on SM >= 8.9 GPUs or explicit precision)
        self.amp_dtype = self.precision_spec.amp_dtype
        self.amp_dtype_str = self.precision_spec.amp_dtype_str
        self.fp8_enabled = self.precision_spec.fp8_enabled

        # Default precision mode
        if use_8bit_opt or "8bit" in self.opt_name:
            self.precision_mode = "8bit"
        elif self.fp8_enabled:
            self.precision_mode = "fp8"
        elif self.precision_spec.amp_enabled:
            self.precision_mode = "16bit"
        else:
            self.precision_mode = "fp32"

        # Validate 8-bit model quantization if requested
        if getattr(loaded_model, "load_in_8bit", False):
            if self.is_8bit_compatible:
                self.logger.info("⚡ 8-bit Model Quantization Active (bitsandbytes load_in_8bit).")
            else:
                fallback = bool(config.training.get("fallback_on_unsupported_8bit", True)) or bool(
                    config.training.get("fallback_to_16bit", True)
                )
                if fallback:
                    self.precision_mode = "gpu_16bit" if self.device.type == "cuda" else "cpu_fp32"
                    self._ensure_gpu_16bit_dtype()
                    self.logger.warning(
                        f"⚠️ 8-Bit Model Quantization Fallback: load_in_8bit is not supported "
                        f"({self.compatibility_8bit_details.get('message')}). "
                        f"Falling back to GPU 16-bit mode ({self.amp_dtype_str} on {self.device})."
                    )
                    if self.device.type == "cuda":
                        self.model = loaded_model.to(device=self.device, dtype=self.amp_dtype)
                else:
                    raise RuntimeError(
                        f"Model configured with load_in_8bit=True, but 8-bit mode is not supported: "
                        f"{self.compatibility_8bit_details.get('message')}"
                    )

        self.use_8bit_opt = use_8bit_opt
        self.optimizer = self._build_optimizer()

        self.epochs = int(config.training.get("epochs", 10))
        self.scheduler_name = config.training.get("scheduler", "cosine").lower()
        self.scheduler = self._build_scheduler()

        # 5. Mixed Precision, Gradient Accumulation & Clipping
        # When falling back to GPU 16-bit mode or amp/fp8 is enabled, ensure AMP is active on CUDA
        configured_amp = bool(self.precision_spec.amp_enabled)
        is_fallback_16bit = (self.precision_mode in ["gpu_16bit", "16bit"])
        self.use_amp = (configured_amp or is_fallback_16bit) and self.device.type == "cuda"
        # GradScaler is needed only for float16 (bfloat16 / fp8 E4M3 do not use float16 loss scaling)
        scaler_enabled = self.use_amp and (self.amp_dtype == torch.float16)
        if hasattr(torch.amp, "GradScaler"):
            self.scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)
        else:
            self.scaler = torch.cuda.amp.GradScaler(enabled=scaler_enabled)
        self.grad_clip = float(config.training.get("grad_clip_norm", 1.0))
        self.gradient_accumulation_steps = max(1, int(config.training.get("gradient_accumulation_steps", 1)))
        self.auto_batch_size = bool(config.training.get("auto_batch_size", True))
        self.auto_infer_batch_size = is_auto_batch_size_config(config)
        self._batch_size_checked = False
        self.empty_cache_per_epoch = bool(config.training.get("empty_cache_per_epoch", True))
        self.log_memory = bool(config.logging.get("log_memory", True))

        # 5.1 Debug Mode Configuration (nn-toolbox)
        raw_debug = config.training.get("debug_mode", config.training.get("debug", False))
        if isinstance(raw_debug, bool):
            self.debug_mode = "light" if raw_debug else False
        elif isinstance(raw_debug, str) and raw_debug.lower() in ("true", "1", "yes", "light"):
            self.debug_mode = "light"
        elif isinstance(raw_debug, str) and raw_debug.lower() == "deep":
            self.debug_mode = "deep"
        else:
            self.debug_mode = False

        # 5.2 Bootstrapping v1.0 Configuration
        raw_boot = getattr(config, "bootstrapping", None)
        if raw_boot is None and hasattr(config, "get"):
            raw_boot = config.get("bootstrapping", None)
        if raw_boot is None and hasattr(config, "training"):
            raw_boot = getattr(config.training, "bootstrapping", config.training.get("bootstrapping", None) if hasattr(config.training, "get") else None)
        if raw_boot is None:
            raw_boot = {}
        if isinstance(raw_boot, dict):
            self.bootstrap_cfg = dict(raw_boot)
        else:
            self.bootstrap_cfg = raw_boot.to_dict() if hasattr(raw_boot, "to_dict") else {}

        # Also support training.run_bootstrap / config.run_bootstrap shortcuts
        if hasattr(config, "training") and (getattr(config.training, "run_bootstrap", False) or (hasattr(config.training, "get") and config.training.get("run_bootstrap", False))):
            self.bootstrap_cfg["enabled"] = True
        if hasattr(config, "get") and config.get("run_bootstrap", False):
            self.bootstrap_cfg["enabled"] = True

        self.bootstrap_results: Optional[Dict[str, Any]] = None

        # 6. Callbacks
        checkpoint_period = parse_checkpoint_period(config.training)
        checkpoint_steps = config.training.get("checkpoint_steps", config.training.get("checkpoint_interval_steps", None))
        if checkpoint_steps is not None:
            checkpoint_steps = int(checkpoint_steps)

        training_cfg = getattr(config, "training", {}) if not hasattr(config, "get") else config.get("training", {})
        project_cfg = getattr(config, "project", {}) if not hasattr(config, "get") else config.get("project", {})

        hf_repo = (
            training_cfg.get("hub_repo")
            or training_cfg.get("hf_repo")
            or project_cfg.get("hub_repo")
            or project_cfg.get("hf_repo")
        )
        push_to_hub = bool(
            training_cfg.get("push_to_hub", False)
            or (hf_repo is not None and training_cfg.get("push_to_hub") is not False)
        )
        hf_version = str(training_cfg.get("hub_version", "v1"))
        hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

        self.ckpt_manager = CheckpointManager(
            checkpoint_dir=self.checkpoint_dir,
            metric_name=config.training.get("early_stopping_metric", "val_iou"),
            mode=config.training.get("early_stopping_mode", "max"),
            save_best=bool(config.training.get("save_best", True)),
            save_latest=bool(config.training.get("save_latest", True)),
            checkpoint_period=checkpoint_period,
            checkpoint_steps=checkpoint_steps,
            hf_repo=hf_repo,
            push_to_hub=push_to_hub,
            hf_version=hf_version,
            hf_token=hf_token,
            verify_repo=True,
        )
        self.early_stopping = EarlyStopping(
            patience=int(config.training.get("early_stopping_patience", 5)),
            mode=config.training.get("early_stopping_mode", "max"),
        )

        self.global_step = 0
        self.start_epoch = 1
        self.history: list = []
        self.log_interval = int(config.logging.get("log_interval", 20))

        # Periodic memory cache clearing during training epoch
        training_cfg = config.get("training", {}) if hasattr(config, "get") else getattr(config, "training", {})
        self.empty_cache_steps = training_cfg.get("empty_cache_steps", None)
        if self.empty_cache_steps is not None:
            self.empty_cache_steps = int(self.empty_cache_steps)

        # Intra-epoch validation schedule (e.g. val_check_interval=0.1 or val_check_steps)
        self.val_check_interval = training_cfg.get("val_check_interval", None)
        if self.val_check_interval is not None:
            self.val_check_interval = float(self.val_check_interval)
        self.val_check_steps = training_cfg.get("val_check_steps", None)
        if self.val_check_steps is not None:
            self.val_check_steps = int(self.val_check_steps)
        self._early_stopped = False

        # 5. Network Speed & Pipeline Bottleneck Monitoring
        logging_cfg = config.get("logging", {}) if hasattr(config, "get") else getattr(config, "logging", {})
        measure_net = logging_cfg.get("measure_network", True) if hasattr(logging_cfg, "get") else getattr(logging_cfg, "measure_network", True)
        if measure_net:
            method = str(logging_cfg.get("network_measure_method", "io_counters") if hasattr(logging_cfg, "get") else "io_counters")
            active_url = str(logging_cfg.get("network_probe_url", "https://huggingface.co") if hasattr(logging_cfg, "get") else "https://huggingface.co")
            check_interval = float(logging_cfg.get("bottleneck_check_interval", 30.0) if hasattr(logging_cfg, "get") else 30.0)
            step_interval_cfg = logging_cfg.get("bottleneck_step_interval", None) if hasattr(logging_cfg, "get") else getattr(logging_cfg, "bottleneck_step_interval", None)
            step_interval = int(step_interval_cfg) if step_interval_cfg is not None else getattr(self, "log_interval", 10)
            stall_threshold = float(logging_cfg.get("bottleneck_stall_threshold", 5.0) if hasattr(logging_cfg, "get") else 5.0)
            self.network_monitor = NetworkSpeedMonitor(
                interval=1.0,
                method=method,
                active_url=active_url,
            )
            self.bottleneck_detector = BottleneckDetector(
                network_monitor=self.network_monitor,
                logger=self.logger,
                check_interval=check_interval,
                step_interval=step_interval,
                acute_stall_threshold=stall_threshold,
            )
            self.network_monitor.start()
        else:
            self.network_monitor = None
            self.bottleneck_detector = None

    @property
    def raw_model(self) -> nn.Module:
        """Return unwrapped underlying nn.Module without DataParallel or DistributedDataParallel wrapper."""
        return getattr(self.model, "module", self.model)

    def init_weights_from_checkpoint(self, checkpoint_path: str, strict: Optional[bool] = None) -> None:
        """Warm-start: load *model weights only* from a checkpoint.

        Unlike :meth:`resume_from_checkpoint` this leaves the optimizer, scheduler, GradScaler, epoch
        counter and best-score tracking untouched (fresh), so a new schedule/dataset runs a clean
        ``epochs``-epoch pass starting at epoch 1 from pretrained or previously adapted weights.
        """
        self.logger.info(f"Warm-starting model weights from '{checkpoint_path}' (optimizer/scheduler/epoch stay fresh)...")
        fresh_best = self.ckpt_manager.best_score
        self.ckpt_manager.load_checkpoint(
            checkpoint_path=checkpoint_path,
            model=self.model,
            optimizer=None,
            scheduler=None,
            scaler=None,
            strict=strict,
            map_location=self.device,
        )
        # load_checkpoint restores best_score/best_epoch of the *previous* run; a new run tracks its own.
        self.ckpt_manager.best_score = fresh_best
        if hasattr(self.ckpt_manager, "best_epoch"):
            self.ckpt_manager.best_epoch = -1
        self.start_epoch = 1

    def resume_from_checkpoint(
        self,
        checkpoint_path: str,
        strict: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Load checkpoint state into model, optimizer, scheduler, scaler, and restore epoch/step/history."""
        self.logger.info(f"Loading checkpoint state from '{checkpoint_path}'...")
        resumed_epoch = self.ckpt_manager.load_checkpoint(
            checkpoint_path=checkpoint_path,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            scaler=getattr(self, "scaler", None),
            strict=strict,
            map_location=self.device,
        )
        offset = int(self.config.training.get("resume_epoch_offset", 0))
        custom_resume_epoch = self.config.training.get("resume_epoch", self.config.training.get("start_epoch", None))
        if custom_resume_epoch is not None:
            self.start_epoch = int(custom_resume_epoch)
        else:
            self.start_epoch = max(1, resumed_epoch + offset)

        if self.epochs <= self.start_epoch:
            orig_epochs = self.epochs
            self.epochs = self.start_epoch + orig_epochs
            self.logger.info(
                f"Resumed checkpoint from epoch {self.start_epoch}, while configured epochs is {orig_epochs}. "
                f"Extending total epochs to {self.epochs} (will execute epochs {self.start_epoch} to {self.epochs})."
            )

        # Smart Learning Rate & Scheduler Resumption Strategy
        current_opt_lr = float(self.optimizer.param_groups[0].get("lr", 0.0))
        min_lr = float(self.config.training.get("min_lr", 1e-6))
        configured_base_lr = float(self.config.training.get("learning_rate", self.config.training.get("lr", 1e-3)))
        custom_resume_lr = self.config.training.get("resume_lr", None)
        resume_lr_mode = str(self.config.training.get("resume_lr_mode", "auto")).lower()

        old_T_max = getattr(self.scheduler, "T_max", None)
        is_decayed_to_min = (current_opt_lr <= (min_lr * 2.0))
        has_completed_orig = (old_T_max is not None and self.start_epoch >= old_T_max)
        is_extended_epochs = (self.epochs > (old_T_max or self.start_epoch))

        should_adjust_lr = (
            resume_lr_mode in ("reschedule", "restart", "cycle", "warm_restart", "reset")
            or (resume_lr_mode == "auto" and (is_decayed_to_min or has_completed_orig or is_extended_epochs))
        )

        if should_adjust_lr and resume_lr_mode != "keep":
            base_lr = float(custom_resume_lr) if custom_resume_lr is not None else configured_base_lr
            if resume_lr_mode in ("restart", "cycle", "warm_restart"):
                effective_mode = "restart"
            elif resume_lr_mode == "reset":
                effective_mode = "reset"
            else:
                effective_mode = "reschedule"

            self.scheduler = self._build_scheduler(
                start_epoch=self.start_epoch,
                total_epochs=self.epochs,
                base_lr=base_lr,
                mode=effective_mode,
            )

            new_lr = float(self.optimizer.param_groups[0]["lr"])
            self.logger.info(
                f"🔄 [RESUME LR] Resumed learning rate was {current_opt_lr:.2e}. "
                f"Adjusted to {new_lr:.4e} (mode='{effective_mode}', base_lr={base_lr:.4e}, "
                f"min_lr={min_lr:.4e}, epoch {self.start_epoch}/{self.epochs}). "
                f"Scheduler rebuilt over {self.epochs} epochs."
            )
            if self.is_main_process:
                print(
                    f"🔄 [RESUME LR] Resumed LR adjusted: {current_opt_lr:.2e} -> {new_lr:.4e} "
                    f"(mode='{effective_mode}', epoch {self.start_epoch}/{self.epochs}, base_lr={base_lr:.4e})",
                    flush=True,
                )
        elif self.scheduler is not None and hasattr(self.scheduler, "T_max"):
            self.scheduler.T_max = self.epochs

        ckpt_meta = getattr(self.ckpt_manager, "last_loaded_checkpoint_info", {})
        if ckpt_meta.get("step") is not None:
            self.global_step = int(ckpt_meta["step"])

        # Restore hard mining state if present
        if "hard_mining" in ckpt_meta and ckpt_meta["hard_mining"] and hasattr(self, "hard_miner"):
            cur_iters = safe_dataloader_len(self.train_loader)
            self.hard_miner.load_state_dict(ckpt_meta["hard_mining"], current_iterations=cur_iters)
            if self.hard_miner.is_active_epoch:
                self.logger.info(
                    f"⛏️ [HARD MINING] State restored from checkpoint: Epoch {self.hard_miner.current_epoch}, "
                    f"Active: {self.hard_miner.is_active_epoch}, Hard Batches: {len(self.hard_miner.hard_batch_indices)}"
                )
            else:
                self.logger.info(
                    f"⛏️ [HARD MINING] Hard mining state initialized for Epoch {self.hard_miner.current_epoch}: "
                    f"Full training epoch scheduled (Active={self.hard_miner.is_active_epoch})."
                )

        # Restore best score in early stopping
        if self.ckpt_manager.best_score not in [float("-inf"), float("inf")]:
            self.early_stopping.best_score = self.ckpt_manager.best_score
            self.early_stopping.counter = 0

        # Restore history if present in checkpoint
        ckpt_history = ckpt_meta.get("history", [])
        if ckpt_history:
            self.history = list(ckpt_history)
        elif not self.history:
            history_json = os.path.join(self.report_dir, "training_history.json")
            if os.path.exists(history_json):
                try:
                    import json
                    with open(history_json, "r", encoding="utf-8") as f:
                        loaded_h = json.load(f)
                        if isinstance(loaded_h, list):
                            self.history = loaded_h
                except Exception:
                    pass

        _score_val = self.ckpt_manager.best_score
        if isinstance(_score_val, float) and (math.isinf(_score_val) or math.isnan(_score_val)):
            self.logger.error(
                f"❌ [CHECKPOINT ERROR] Checkpoint had invalid non-finite best_score ({_score_val}) "
                f"(error provided by previous code). Safeguarded on load."
            )
            score_display = f"None [invalid sentinel {_score_val} from previous code; safeguarded]"
        else:
            score_display = f"{_score_val:.4f}"

        self.logger.info(
            f"✅ Checkpoint state loaded successfully: Resumed Epoch {self.start_epoch}, "
            f"Step {self.global_step}, Best Score: {score_display}"
        )

        # Synchronize checkpoint_latest.pt with current model format so subsequent runs resume cleanly
        if self.ckpt_manager.save_latest:
            latest_path = os.path.join(self.checkpoint_dir, "checkpoint_latest.pt")
            if not os.path.exists(latest_path) or os.path.abspath(checkpoint_path) != os.path.abspath(latest_path):
                try:
                    cfg_dict = self.config.to_dict() if hasattr(self.config, "to_dict") else dict(self.config)
                    model_to_save = getattr(self.model, "module", self.model)
                    state = {
                        "epoch": self.start_epoch,
                        "step": self.global_step,
                        "model_state_dict": model_to_save.state_dict(),
                        "optimizer_state_dict": self.optimizer.state_dict() if self.optimizer is not None else None,
                        "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler is not None else None,
                        "scaler_state_dict": self.scaler.state_dict() if (self.scaler is not None and hasattr(self.scaler, "state_dict")) else None,
                        "metrics": {"resumed_from": str(checkpoint_path), "step": self.global_step},
                        "best_score": self.ckpt_manager.best_score,
                        "best_epoch": self.ckpt_manager.best_epoch,
                        "history": self.history,
                        "config": cfg_dict,
                    }
                    torch.save(state, latest_path)
                    save_config(cfg_dict, os.path.join(self.checkpoint_dir, "checkpoint_latest_config.yaml"))
                except Exception as sync_err:
                    self.logger.warning(f"Could not write initial synced latest checkpoint: {sync_err}")

        return {
            "epoch": self.start_epoch,
            "step": self.global_step,
            "best_score": self.ckpt_manager.best_score,
            "best_epoch": self.ckpt_manager.best_epoch,
            "history": self.history,
        }

    def close(self) -> None:
        """Close and clean up data loaders, background prefetcher threads, and network monitor."""
        if hasattr(self, "network_monitor") and self.network_monitor is not None:
            try:
                self.network_monitor.stop()
            except Exception:
                pass

        loaders = [self.train_loader, self.val_loader, self.test_loader]
        if getattr(self, "_active_train_loader", None) is not None:
            loaders.append(self._active_train_loader)
            self._active_train_loader = None

        active_iters = []
        if getattr(self, "_active_loader_iter", None) is not None:
            active_iters.append(self._active_loader_iter)
            self._active_loader_iter = None

        for loader in loaders:
            if loader is not None:
                if hasattr(loader, "close") and callable(loader.close):
                    try:
                        loader.close()
                    except Exception:
                        pass
                ds = getattr(loader, "dataset", None)
                if ds is not None and hasattr(ds, "close") and callable(ds.close):
                    try:
                        ds.close()
                    except Exception:
                        pass
                iter_obj = getattr(loader, "_iterator", None)
                if iter_obj is not None:
                    active_iters.append(iter_obj)

        for it in active_iters:
            try:
                if hasattr(it, "_shutdown_workers") and callable(it._shutdown_workers):
                    it._shutdown_workers()
            except Exception:
                pass
            workers = getattr(it, "_workers", None)
            if workers:
                for w in workers:
                    try:
                        if w.is_alive():
                            w.terminate()
                    except Exception:
                        pass
                for w in workers:
                    try:
                        w.join(timeout=1.0)
                        if w.is_alive():
                            w.kill()
                            w.join(timeout=0.5)
                    except Exception:
                        pass
            for q_name in ("_index_queues", "_data_queue", "_worker_result_queue"):
                q_container = getattr(it, q_name, None)
                if q_container is not None:
                    queues = q_container if isinstance(q_container, (list, tuple)) else [q_container]
                    for q in queues:
                        try:
                            if hasattr(q, "cancel_join_thread"):
                                q.cancel_join_thread()
                        except Exception:
                            pass

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _ensure_gpu_16bit_dtype(self) -> None:
        if self.device.type == "cuda" and self.amp_dtype == torch.float32:
            if is_bf16_supported(device=self.device):
                self.amp_dtype = torch.bfloat16
                self.amp_dtype_str = "bfloat16"
            else:
                self.amp_dtype = torch.float16
                self.amp_dtype_str = "float16"

    def _resolve_optimizer_param_groups(self) -> Any:
        """Build optimizer parameter groups supporting optional differential backbone LR."""
        raw_target = getattr(self.model, "module", self.model)
        bb_lr_val = getattr(self, "backbone_lr", None)
        bb_mult_val = getattr(self, "backbone_lr_multiplier", None)
        is_surgery_active = bool(getattr(raw_target, "_surgery_active", False))
        if bb_lr_val is not None or bb_mult_val is not None or is_surgery_active:
            resolved_bb_lr = (
                float(bb_lr_val)
                if bb_lr_val is not None
                else (float(self.lr) * float(bb_mult_val) if bb_mult_val is not None else None)
            )
            if hasattr(raw_target, "get_param_groups"):
                groups = raw_target.get_param_groups(self.lr, resolved_bb_lr)
            else:
                backbone_prefixes = ("net.", "backbone.", "encoder.", "image_encoder.")
                head_params = []
                backbone_params = []
                for name, p in raw_target.named_parameters():
                    if not p.requires_grad:
                        continue
                    if name.startswith(backbone_prefixes):
                        backbone_params.append(p)
                    else:
                        head_params.append(p)
                groups = []
                if head_params:
                    groups.append({"params": head_params, "lr": float(self.lr), "name": "head"})
                if backbone_params and resolved_bb_lr is not None:
                    groups.append({"params": backbone_params, "lr": resolved_bb_lr, "name": "backbone"})
            if groups:
                for g in groups:
                    g["lr_scale"] = float(g.get("lr", self.lr)) / max(1e-12, float(self.lr))
                group_desc = ", ".join(f"{g.get('name', 'group')}={g.get('lr', self.lr):.2e}" for g in groups)
                self.logger.info(f"🎯 Differential LR Active: {group_desc}")
                return groups

        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        if not trainable_params:
            trainable_params = list(self.model.parameters())
        return trainable_params

    def _build_optimizer(self) -> torch.optim.Optimizer:
        opt_params = self._resolve_optimizer_param_groups()

        use_8bit_opt = getattr(self, "use_8bit_opt", False) or bool(self.config.training.get("use_8bit_optimizer", False))
        is_8bit_opt_requested = use_8bit_opt or self.opt_name in [
            "adamw8bit", "adamw_8bit", "8bit_adamw", "8bit_adam",
            "adam8bit", "adam_8bit", "paged_adamw8bit", "paged_adamw_8bit",
            "paged_adam8bit", "paged_adam_8bit", "8bit",
        ]

        if is_8bit_opt_requested:
            if getattr(self, "is_8bit_compatible", False):
                try:
                    import bitsandbytes as bnb
                    if "paged" in self.opt_name:
                        opt = bnb.optim.PagedAdamW8bit(
                            opt_params, lr=self.lr, weight_decay=self.weight_decay
                        )
                        opt_label = "PagedAdamW8bit (with CPU paging)"
                    else:
                        opt = bnb.optim.AdamW8bit(
                            opt_params, lr=self.lr, weight_decay=self.weight_decay
                        )
                        opt_label = "AdamW8bit"
                    self.precision_mode = "8bit"
                    self.logger.info(
                        f"⚡ 8-Bit Optimizer Active: Initialized {opt_label} "
                        f"(75% optimizer VRAM savings on {self.compatibility_8bit_details.get('device_name', self.device)})."
                    )
                    return opt
                except Exception as opt_err:
                    fallback = bool(self.config.training.get("fallback_on_unsupported_8bit", True)) or bool(
                        self.config.training.get("fallback_to_16bit", True)
                    )
                    if fallback:
                        self.precision_mode = "gpu_16bit" if self.device.type == "cuda" else "cpu_fp32"
                        self._ensure_gpu_16bit_dtype()
                        self.logger.warning(
                            f"⚠️ 8-Bit Optimizer initialization failed ({opt_err}). "
                            f"Falling back to GPU 16-bit mode (AMP {self.amp_dtype_str} + torch.optim.AdamW on {self.device})."
                        )
                        return torch.optim.AdamW(opt_params, lr=self.lr, weight_decay=self.weight_decay)
                    else:
                        raise opt_err
            else:
                fallback = bool(self.config.training.get("fallback_on_unsupported_8bit", True)) or bool(
                    self.config.training.get("fallback_to_16bit", True)
                )
                if fallback:
                    self.precision_mode = "gpu_16bit" if self.device.type == "cuda" else "cpu_fp32"
                    self._ensure_gpu_16bit_dtype()
                    self.logger.warning(
                        f"⚠️ 8-Bit Training Mode Fallback: 8-bit optimizer requested ('{self.opt_name}'), but "
                        f"{self.compatibility_8bit_details.get('message', 'environment is incompatible')}. "
                        f"Falling back to GPU 16-bit mode (AMP {self.amp_dtype_str} + torch.optim.AdamW on {self.device})."
                    )
                    return torch.optim.AdamW(opt_params, lr=self.lr, weight_decay=self.weight_decay)
                else:
                    raise RuntimeError(
                        f"8-bit optimizer '{self.opt_name}' requested but environment is incompatible: "
                        f"{self.compatibility_8bit_details.get('message')}"
                    )
        elif self.opt_name == "adam":
            return torch.optim.Adam(opt_params, lr=self.lr, weight_decay=self.weight_decay)
        elif self.opt_name == "sgd":
            return torch.optim.SGD(opt_params, lr=self.lr, momentum=0.9, weight_decay=self.weight_decay)
        else:
            return torch.optim.AdamW(opt_params, lr=self.lr, weight_decay=self.weight_decay)

    def _build_scheduler(
        self,
        start_epoch: int = 1,
        total_epochs: Optional[int] = None,
        base_lr: Optional[float] = None,
        mode: str = "reschedule",
    ):
        epochs = total_epochs if total_epochs is not None else self.epochs
        b_lr = base_lr if base_lr is not None else self.lr
        min_lr = float(self.config.training.get("min_lr", 1e-6))

        if self.scheduler_name == "cosine":
            group_base_lrs = []
            for g in self.optimizer.param_groups:
                lr_scale = float(g.get("lr_scale", 1.0))
                g_init_lr = float(b_lr) * lr_scale
                g["initial_lr"] = g_init_lr
                group_base_lrs.append(g_init_lr)

            if mode in ("restart", "cycle", "warm_restart"):
                remaining_epochs = max(1, epochs - start_epoch + 1)

                def lr_lambda(step: int) -> float:
                    rel_step = max(0, step - start_epoch)
                    progress = min(1.0, max(0.0, float(rel_step) / float(remaining_epochs)))
                    target = min_lr + 0.5 * (b_lr - min_lr) * (1.0 + math.cos(math.pi * progress))
                    return max(0.0, target / max(1e-12, b_lr))
            else:
                def lr_lambda(step: int) -> float:
                    progress = min(1.0, max(0.0, float(step) / max(1, epochs)))
                    target = min_lr + 0.5 * (b_lr - min_lr) * (1.0 + math.cos(math.pi * progress))
                    return max(0.0, target / max(1e-12, b_lr))

            last_epoch = (start_epoch - 1) if start_epoch > 1 else -1
            scheduler = torch.optim.lr_scheduler.LambdaLR(
                self.optimizer,
                lr_lambda=lr_lambda,
                last_epoch=last_epoch,
            )
            scheduler.T_max = epochs
            scheduler.eta_min = min_lr
            scheduler.base_lrs = group_base_lrs
            return scheduler
        elif self.scheduler_name == "step":
            return torch.optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=max(1, epochs // 3),
                gamma=0.5,
                last_epoch=(start_epoch - 1) if start_epoch > 1 else -1,
            )
        elif self.scheduler_name == "plateau":
            mode_p = "max" if self.config.training.get("early_stopping_mode", "max") == "max" else "min"
            return torch.optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, mode=mode_p, factor=0.5, patience=2)
        else:
            return None
    def _run_debug_diagnostics(self) -> Optional[Any]:
        """Run automated diagnostic session using nn-toolbox."""
        mode_str = self.debug_mode if isinstance(self.debug_mode, str) else "light"
        self.logger.info(f"🔬 [DEBUG MODE] Initializing nn-toolbox diagnostic laboratory (Mode: {mode_str.upper()})...")
        try:
            from nn_toolbox import diagnose

            def _adapted_loss_fn(model_out, targets=None):
                if targets is not None:
                    if isinstance(targets, dict):
                        m_tgt = targets.get("mask", targets.get("masks"))
                        l_tgt = targets.get("label", targets.get("labels"))
                        loss, _ = self.loss_fn(model_out, m_tgt, l_tgt)
                    elif isinstance(targets, (tuple, list)) and len(targets) >= 2:
                        loss, _ = self.loss_fn(model_out, targets[0], targets[1])
                    else:
                        # targets is a single tensor (mask)
                        if isinstance(model_out, (tuple, list)) and len(model_out) >= 2 and model_out[1] is not None:
                            b_sz = model_out[1].shape[0]
                            dummy_labels = torch.zeros(b_sz, dtype=torch.long, device=model_out[1].device)
                            loss, _ = self.loss_fn(model_out, targets, dummy_labels)
                        else:
                            loss, _ = self.loss_fn(model_out, targets)
                else:
                    if isinstance(model_out, (tuple, list)):
                        loss = sum(t.float().sum() for t in model_out if t is not None and torch.is_tensor(t))
                    else:
                        loss = model_out.float().sum()
                return loss

            diag_report = diagnose(
                model=self.model,
                dataloader=self.train_loader,
                loss_fn=_adapted_loss_fn,
                optimizer=self.optimizer,
                mode=mode_str,
                device=self.device,
                bootstrapping=self.bootstrap_results,
                verbose=True,
            )

            diag_dir = os.path.join(self.report_dir, "diagnostics")
            os.makedirs(diag_dir, exist_ok=True)
            json_path = os.path.join(diag_dir, "diagnostic_report.json")
            html_path = os.path.join(diag_dir, "diagnostic_report.html")

            diag_report.save_json(json_path)
            diag_report.save_html(html_path)

            self.logger.info(f"🔬 [DEBUG MODE] Diagnostic report saved to: {json_path} and {html_path}")

            # 1. Report what was analyzed and verified healthy (briefly)
            healthy = getattr(diag_report, "healthy_findings", [f for f in diag_report.findings if not f.is_actionable()])
            if healthy:
                self.logger.info(f"✅ [DEBUG MODE] Verified healthy learnability dimensions ({len(healthy)}):")
                for f in healthy:
                    mod_info = f" [{f.module}]" if f.module else ""
                    self.logger.info(f"   ✓ [HEALTHY] {f.category.upper()}{mod_info}: {f.observation}")

            # 2. Report actionable findings (warnings / critical anomalies)
            actionables = diag_report.actionable_findings
            if actionables:
                self.logger.warning(f"⚠️ [DEBUG MODE] {len(actionables)} actionable learnability issue(s) detected:")
                for f in actionables:
                    mod_info = f" [{f.module}]" if f.module else ""
                    self.logger.warning(f"   ! [{f.severity.upper()}] {f.category.upper()}{mod_info}: {f.observation}")
            else:
                self.logger.info("🎉 [DEBUG MODE] All learnability diagnostic checks passed cleanly with zero warnings.")

            # 3. Report prioritized investigation targets if any
            targets = diag_report.get_investigation_targets()
            if targets and actionables:
                self.logger.info("🎯 [DEBUG MODE] Prioritized investigation targets:")
                for idx, t in enumerate(targets[:3], 1):
                    hypos = f" (Hypotheses: {', '.join(t['hypotheses'][:2])})" if t['hypotheses'] else ""
                    self.logger.info(f"   {idx}. [{t['max_severity'].upper()}] {t['target']}{hypos}")

            self.diagnostic_report = diag_report
            return diag_report
        except ImportError:
            self.logger.warning("⚠️ [DEBUG MODE] nn-toolbox package is not installed; skipping diagnostics.")
            return None
        except Exception as e:
            self.logger.warning(f"⚠️ [DEBUG MODE] Diagnostic session encountered an error: {e}")
            return None

    def _check_and_auto_scale_batch_size(self) -> None:
        """Probe GPU memory to either infer GPU-saturating batch size (-1) or scale down oversized batch sizes."""
        self._batch_size_checked = True
        if self.train_loader is None:
            return
        if not self.auto_infer_batch_size and (not self.auto_batch_size or self.device.type != "cuda"):
            return

        current_bs = int(self.config.data.get("batch_size", 16))
        img_size = tuple(self.config.data.get("image_size", [256, 256]))

        is_gap_sam = (
            getattr(self.raw_model, "__class__", type(self.raw_model)).__name__.lower() in ("gapsam", "gap_sam")
            or str(self.config.model.get("name", "")).lower() in ("gap_sam", "gap-sam", "gapsam")
        )
        is_noise_rag = (
            getattr(self.raw_model, "__class__", type(self.raw_model)).__name__.lower() in ("noiseragprototypev1", "noise_rag", "noiserag")
            or str(self.config.model.get("name", "")).lower() in ("noise-rag-prototype-v1", "noise_rag_prototype_v1", "noise-rag", "noise_rag")
        )
        if bool(self.config.data.get("cached_hf_repo", False)) and not is_gap_sam and not is_noise_rag:
            z_ch = int(self.config.model.get("total_z_channels", getattr(self.raw_model, "total_z_channels", 84)))
            sample_shape = (z_ch, img_size[0] // 8, img_size[1] // 8)
        else:
            in_ch = int(getattr(self.raw_model, "in_channels", self.config.model.get("in_channels", 3)))
            sample_shape = (in_ch, img_size[0], img_size[1])

        def _reload_loaders(new_bs: int) -> None:
            eval_test = bool(self.config.data.get("evaluate_on_test", False))
            ds = getattr(self.train_loader, "dataset", None)
            ds_name = str(self.config.data.get("dataset_name", "")).lower()
            is_sid_ds = ds is not None and type(ds).__name__.startswith(("SID", "Cached", "IndexedParquet"))
            if ds is not None and not is_sid_ds and ds_name != "mock":
                val_ds = getattr(self.val_loader, "dataset", None) if self.val_loader is not None else None
                test_ds = getattr(self.test_loader, "dataset", None) if self.test_loader is not None else None
                self.train_loader = DataLoader(ds, batch_size=new_bs, shuffle=True)
                if val_ds is not None:
                    self.val_loader = DataLoader(val_ds, batch_size=new_bs, shuffle=False)
                if test_ds is not None:
                    self.test_loader = DataLoader(test_ds, batch_size=new_bs, shuffle=False)
                self.logger.info(f"⚡ Custom DataLoaders rebuilt with batch_size={new_bs}.")
                sys.stdout.flush()
                return

            try:
                del self.train_loader
                if eval_test and hasattr(self, "test_loader"):
                    del self.test_loader
                del self.val_loader
            except Exception:
                pass
            gc.collect()

            from sid_unet.dataset.loader import create_dataloaders
            loaders = create_dataloaders(self.config, include_test=eval_test)
            if eval_test:
                self.train_loader, self.val_loader, self.test_loader = loaders
            else:
                self.train_loader, self.val_loader = loaders
            self.logger.info(f"⚡ DataLoaders reloaded successfully with batch size {new_bs}.")
            sys.stdout.flush()

        try:
            if self.auto_infer_batch_size:
                max_auto_bs = int(self.config.data.get("max_auto_batch_size", self.config.training.get("max_auto_batch_size", 256)))
                cpu_fallback = int(self.config.data.get("cpu_fallback_batch_size", 16))
                probe_model = self.model if isinstance(self.model, nn.DataParallel) else self.raw_model
                if self.device.type != "cuda":
                    inferred_bs = max(1, min(cpu_fallback, max_auto_bs))
                elif self.is_distributed:
                    if self.is_main_process:
                        inferred_bs = infer_optimal_batch_size(
                            model=self.raw_model,
                            loss_fn=self.loss_fn,
                            sample_shape=sample_shape,
                            device=self.device,
                            mode="train",
                            min_batch_size=1,
                            max_batch_size=max_auto_bs,
                            use_amp=self.use_amp,
                            amp_dtype=self.amp_dtype,
                            aux_classifier=getattr(self.raw_model, "aux_classifier", False),
                            num_classes=int(self.config.model.get("num_classes", 3)),
                            mask_shape=img_size,
                            cpu_fallback_batch_size=cpu_fallback,
                            logger=self.logger,
                            optimizer=self.optimizer,
                        )
                    else:
                        inferred_bs = 1
                    inferred_bs = max(1, int(broadcast_scalar(float(inferred_bs), src=0)))
                else:
                    inferred_bs = infer_optimal_batch_size(
                        model=probe_model,
                        loss_fn=self.loss_fn,
                        sample_shape=sample_shape,
                        device=self.device,
                        mode="train",
                        min_batch_size=1,
                        max_batch_size=max_auto_bs,
                        use_amp=self.use_amp,
                        amp_dtype=self.amp_dtype,
                        aux_classifier=getattr(self.raw_model, "aux_classifier", False),
                        num_classes=int(self.config.model.get("num_classes", 3)),
                        mask_shape=img_size,
                        cpu_fallback_batch_size=cpu_fallback,
                        logger=self.logger,
                        optimizer=self.optimizer,
                    )

                self.config.data.batch_size = inferred_bs
                self.config.data.base_batch_size = inferred_bs
                self.config.data._batch_size_scaled = True
                self.config.data._auto_infer_batch_size = False
                if hasattr(self.config, "training") and is_auto_batch_size(self.config.training.get("batch_size", None)):
                    self.config.training.batch_size = inferred_bs

                loader_bs = getattr(self.train_loader, "batch_size", None)
                if loader_bs != inferred_bs:
                    _reload_loaders(inferred_bs)
                self.logger.info(f"⚡ Auto Batch Size Inference (batch_size=-1): Resolved training batch_size={inferred_bs}.")
                sys.stdout.flush()
                return

            if self.is_distributed:
                if self.is_main_process:
                    safe_bs = find_optimal_batch_size(
                        model=self.raw_model,
                        loss_fn=self.loss_fn,
                        sample_shape=sample_shape,
                        device=self.device,
                        max_batch_size=current_bs,
                        min_batch_size=1,
                        use_amp=self.use_amp,
                        aux_classifier=getattr(self.raw_model, "aux_classifier", True),
                        num_classes=int(self.config.model.get("num_classes", 3)),
                        logger=self.logger,
                        mask_shape=img_size,
                    )
                else:
                    safe_bs = current_bs
                safe_bs = int(broadcast_scalar(float(safe_bs), src=0))
            else:
                safe_bs = find_optimal_batch_size(
                    model=self.raw_model,
                    loss_fn=self.loss_fn,
                    sample_shape=sample_shape,
                    device=self.device,
                    max_batch_size=current_bs,
                    min_batch_size=1,
                    use_amp=self.use_amp,
                    aux_classifier=getattr(self.raw_model, "aux_classifier", True),
                    num_classes=int(self.config.model.get("num_classes", 3)),
                    logger=self.logger,
                    mask_shape=img_size,
                )

            if safe_bs < current_bs:
                adjusted_bs, adjusted_grad_accum = auto_scale_batch_size_and_grad_accum(
                    requested_batch_size=current_bs,
                    safe_batch_size=safe_bs,
                    current_grad_accum=self.gradient_accumulation_steps,
                )
                self.logger.warning(
                    f"⚡ Auto Batch Sizing: Scaling batch size {current_bs} -> {adjusted_bs} "
                    f"with gradient_accumulation_steps={adjusted_grad_accum} "
                    f"(Preserving effective batch size: {current_bs * self.gradient_accumulation_steps})."
                )
                sys.stdout.flush()
                self.config.data.batch_size = adjusted_bs
                self.config.data.base_batch_size = adjusted_bs
                self.config.data._batch_size_scaled = True
                self.config.training.gradient_accumulation_steps = adjusted_grad_accum
                self.gradient_accumulation_steps = adjusted_grad_accum

                _reload_loaders(adjusted_bs)
            else:
                self.logger.info(f"✅ Configured batch size {current_bs} verified safe for device memory.")
                sys.stdout.flush()
        except Exception as e:
            self.logger.warning(f"Auto batch sizing probe encountered warning: {e}")
            sys.stdout.flush()
        finally:
            if not getattr(self, "is_quantized", False):
                self.raw_model.to(self.device)
                for buf in self.raw_model.buffers():
                    if buf is not None and buf.device != self.device:
                        buf.data = buf.data.to(self.device)
            clear_memory_cache(self.device)
            gc.collect()

    def _filter_model_kwargs(self, kwargs: Dict[str, Any]) -> Dict[str, Any]:
        """Filter forward kwargs to only those accepted by the underlying model."""
        if not kwargs:
            return {}
        if getattr(self, "_model_accepts_var_kwargs", False):
            return kwargs
        forward_params = getattr(self, "_model_forward_params", None)
        if forward_params is None:
            return kwargs
        return {k: v for k, v in kwargs.items() if k in forward_params}

    def _step_batch_train(self, batch: Dict[str, Any], loss_divisor: float = 1.0) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Execute forward pass and scaled backward pass for a single training batch/sub-batch."""
        images = batch["image"].to(self.device, non_blocking=True)
        masks = batch["mask"].to(self.device, non_blocking=True)
        labels = batch.get("label")
        if labels is not None:
            labels = labels.to(self.device, non_blocking=True)

        model_kwargs: Dict[str, Any] = {}
        if "f_r" in batch and isinstance(batch["f_r"], torch.Tensor):
            model_kwargs["f_r"] = batch["f_r"].to(self.device, non_blocking=True)
        elif "gap_r" in batch and isinstance(batch["gap_r"], torch.Tensor):
            model_kwargs["f_r"] = batch["gap_r"].to(self.device, non_blocking=True)
        if "img_id" in batch and not (self.is_distributed or self.is_data_parallel):
            model_kwargs["img_ids"] = batch["img_id"]
        raw_target = getattr(self.model, "module", self.model)
        if getattr(raw_target, "memory_enabled", False) or getattr(raw_target, "requires_gt_masks", False):
            model_kwargs["gt_masks"] = masks
        if getattr(raw_target, "requires_domain_info", False):
            raw_ds = batch.get("dataset_source", batch.get("dataset"))
            if raw_ds is not None:
                if isinstance(raw_ds, torch.Tensor):
                    model_kwargs["domain_ids"] = raw_ds.to(self.device, non_blocking=True)
                else:
                    from sid_unet.models.focal import encode_domain_sources
                    model_kwargs["domain_ids"] = encode_domain_sources(raw_ds, device=self.device)
        model_kwargs = self._filter_model_kwargs(model_kwargs)

        with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
            try:
                outputs = self.model(images, **model_kwargs) if model_kwargs else self.model(images)
            except Exception as exc:
                is_cuda_fault = (
                    isinstance(exc, getattr(torch, "AcceleratorError", ()))
                    or "cudaErrorLaunchFailure" in str(exc)
                )
                if not is_cuda_fault and ("FIND was unable to find an engine" in str(exc) or "cuDNN" in str(exc)):
                    with torch.backends.cudnn.flags(enabled=False):
                        outputs = self.model(images, **model_kwargs) if model_kwargs else self.model(images)
                else:
                    raise exc
            loss, loss_dict = self.loss_fn(outputs, masks, labels)

        # Compute training IoU metric on batch BEFORE backward pass.
        # Computing IoU before backward pass ensures output tensors are unmutated by autograd,
        # decouples diagnostic metric evaluation from backpropagation kernels, and guarantees
        # that any metric sync error or numerical anomaly defaults to 0.0 without terminating training.
        try:
            with torch.no_grad():
                if isinstance(outputs, dict):
                    mask_logits = outputs.get("mask_logits", outputs.get("pred_masks", outputs.get("masks", outputs.get("logits"))))
                elif isinstance(outputs, (tuple, list)):
                    mask_logits = outputs[0]
                else:
                    mask_logits = outputs
                if mask_logits is not None:
                    preds = (torch.sigmoid(mask_logits.detach()) >= 0.5)
                    targets = (masks >= 0.5)
                    preds_flat = preds.view(preds.size(0), -1)
                    targets_flat = targets.view(targets.size(0), -1)
                    intersection = (preds_flat & targets_flat).sum(dim=1).float()
                    union = (preds_flat | targets_flat).sum(dim=1).float()
                    ious = torch.where(union == 0, torch.ones_like(intersection), intersection / torch.clamp(union, min=1.0))
                    loss_dict["iou"] = float(ious.mean().item())
        except Exception as exc:
            self.logger.warning(
                f"⚠️ Non-fatal warning during diagnostic IoU metric calculation at step {self.global_step}: {exc}. "
                "Defaulting IoU to 0.0 to preserve training continuity."
            )
            loss_dict["iou"] = 0.0

        if not torch.isfinite(loss):
            self.logger.warning(
                f"⚠️ Non-finite loss encountered ({loss.item() if hasattr(loss, 'item') else loss}) at global step {self.global_step}. "
                "Skipping backward pass to prevent gradient explosion."
            )
            return loss, loss_dict

        scaled_loss = loss / max(1.0, float(loss_divisor))
        try:
            self.scaler.scale(scaled_loss).backward()
        except Exception as exc:
            is_cuda_fault = (
                isinstance(exc, getattr(torch, "AcceleratorError", ()))
                or "CUDA error" in str(exc)
                or "AcceleratorError" in str(type(exc))
                or "cudaError" in str(exc)
            )
            if is_cuda_fault:
                self.logger.error(
                    f"🛑 Fatal CUDA accelerator error during backward pass at step {self.global_step}: {exc}. "
                    "Closing active DataLoader workers and pipelines to prevent indefinite hang."
                )
                self.close()
            raise exc

        return loss, loss_dict

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """Run one training epoch with gradient accumulation, Out-Of-Memory (OOM) recovery, and hard example mining."""
        if self.empty_cache_per_epoch:
            clear_memory_cache(self.device)

        self.model.train()
        if getattr(self, "freeze_backbone_epochs", 0) > 0:
            raw_target = getattr(self.model, "module", self.model)
            backbone_trainable = epoch > self.freeze_backbone_epochs
            if hasattr(raw_target, "set_backbone_trainable"):
                raw_target.set_backbone_trainable(backbone_trainable)
            else:
                for attr_name in ("net", "backbone", "encoder", "image_encoder"):
                    sub = getattr(raw_target, attr_name, None)
                    if isinstance(sub, nn.Module):
                        for p in sub.parameters():
                            p.requires_grad_(backbone_trainable)
                        sub.train(backbone_trainable)
            if self.is_main_process:
                state_str = "UNFROZEN (joint finetuning)" if backbone_trainable else f"FROZEN (head warmup {epoch}/{self.freeze_backbone_epochs})"
                self.logger.info(f"🧊 Backbone Warmup Policy [Epoch {epoch}]: backbone is {state_str}.")
        metric_logger = MetricLogger()

        # Hard Mining: configure epoch and wrap dataloader if active
        self.hard_miner.start_epoch(epoch)
        effective_loader = self.hard_miner.wrap_dataloader(self.train_loader)
        self._active_train_loader = effective_loader

        # Sync DistributedSampler epoch if present using cycle anchor epoch during hard mining
        sampler_epoch = self.hard_miner.get_sampler_epoch(epoch)
        if hasattr(self.train_loader, "sampler") and hasattr(self.train_loader.sampler, "set_epoch"):
            self.train_loader.sampler.set_epoch(sampler_epoch)
        elif hasattr(effective_loader, "sampler") and hasattr(effective_loader.sampler, "set_epoch"):
            effective_loader.sampler.set_epoch(sampler_epoch)

        # For single-GPU shuffle, ensure cycle anchor reproducibility
        if not self.is_distributed and self.hard_miner.enabled:
            proj_cfg = getattr(self.config, "project", {})
            p_seed = int(proj_cfg.get("seed", 42)) if hasattr(proj_cfg, "get") else 42
            anchor_seed = p_seed + self.hard_miner.get_anchor_epoch(epoch)
            torch.manual_seed(anchor_seed)

        total_batches = safe_dataloader_len(effective_loader)
        if total_batches is not None and self.is_distributed and is_dist_avail_and_initialized():
            from sid_unet.utils.distributed import sync_scalar_min
            total_batches = sync_scalar_min(total_batches)

        if self.is_main_process:
            batch_count_str = str(total_batches) if total_batches is not None else "streaming"
            self.logger.info(f"⏳ Epoch {epoch}/{self.epochs} [Train]: Loading initial batches from dataset ({batch_count_str} batches total)...")
            sys.stdout.flush()

        pbar = tqdm(
            effective_loader,
            desc=f"Epoch {epoch}/{self.epochs} [Train]",
            total=total_batches,
            leave=True,
            disable=not self.is_main_process,
            file=sys.stdout,
            dynamic_ncols=True,
        )
        if self.is_main_process:
            pbar.refresh()
            sys.stdout.flush()

        self.optimizer.zero_grad()
        accum_steps = self.gradient_accumulation_steps
        step_in_epoch = 0
        has_pending_grads = False

        prev_batch_end_time = time.perf_counter()
        join_context = (
            self.model.join()
            if (self.is_distributed and hasattr(self.model, "join"))
            else nullcontext()
        )
        try:
            with join_context:
                for batch_idx, batch in enumerate(pbar):
                    if batch_idx == 0 and self.is_main_process:
                        self.logger.info(f"🚀 First batch loaded successfully (batch size: {len(batch['image'])}). Training epoch {epoch} underway.")
                        sys.stdout.flush()
                    data_time = time.perf_counter() - prev_batch_end_time
                    compute_start_time = time.perf_counter()

                    step_in_epoch += 1
                    batch_size = len(batch["image"])
                    loss_dict_batch = {}
                    loss_val = 0.0

                    is_accum_boundary = (step_in_epoch % accum_steps == 0) or (
                        total_batches is not None and step_in_epoch == total_batches
                    )

                    # Avoid gradient synchronization across ranks on intermediate accumulation steps
                    no_sync = (
                        self.is_distributed
                        and hasattr(self.model, "no_sync")
                        and accum_steps > 1
                        and not is_accum_boundary
                    )
                    sync_context = self.model.no_sync() if no_sync else nullcontext()
                    with sync_context:
                        loss_t, loss_dict_batch = self._step_batch_train(batch, loss_divisor=accum_steps)
                    loss_val = float(loss_t.item()) if hasattr(loss_t, "item") else float(loss_t)
                    has_pending_grads = True

                    self.hard_miner.record_batch_loss(batch_idx, loss_val)

                    metric_logger.update_dict(loss_dict_batch, n=batch_size)
                    self.global_step += 1

                    # Step optimizer on gradient accumulation boundary
                    if is_accum_boundary and has_pending_grads:
                        grad_finite = True
                        if self.grad_clip > 0:
                            self.scaler.unscale_(self.optimizer)
                            total_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.grad_clip)
                            if not torch.isfinite(total_norm):
                                self.logger.warning(
                                    f"⚠️ Non-finite gradient norm ({total_norm.item() if hasattr(total_norm, 'item') else total_norm}) detected at step {self.global_step}. "
                                    "Skipping optimizer update to prevent weight corruption."
                                )
                                grad_finite = False

                        if grad_finite:
                            self.scaler.step(self.optimizer)
                        self.scaler.update()
                        self.optimizer.zero_grad()
                        has_pending_grads = False

                    # Periodic memory cache clearing during epoch
                    if self.empty_cache_steps and (step_in_epoch % self.empty_cache_steps == 0):
                        clear_memory_cache(self.device)

                    # Intra-epoch validation schedule (e.g. val_check_interval=0.1 or val_check_steps)
                    should_val_step = False
                    if self.val_check_steps is not None and self.val_check_steps > 0:
                        should_val_step = (step_in_epoch % self.val_check_steps == 0)
                    elif self.val_check_interval is not None and self.val_check_interval > 0:
                        if total_batches is not None and total_batches > 0:
                            interval_steps = max(1, int(total_batches * self.val_check_interval))
                            should_val_step = (step_in_epoch % interval_steps == 0) and (step_in_epoch < total_batches)

                    if should_val_step and not self._early_stopped:
                        self.logger.info(
                            f"🔍 Running intra-epoch validation at batch {step_in_epoch}/{total_batches or '?'} "
                            f"(Epoch {epoch}, interval {self.val_check_interval or self.val_check_steps})..."
                        )
                        intra_val_summary, _, _ = self.validate(epoch)
                        monitored_score = intra_val_summary.get(self.ckpt_manager.metric_name, 0.0)

                        if self.ckpt_manager.save_best:
                            saved_paths = self.ckpt_manager.save(
                                epoch=epoch,
                                model=self.model,
                                optimizer=self.optimizer,
                                scheduler=self.scheduler,
                                metrics=intra_val_summary,
                                config=self.config.to_dict() if hasattr(self.config, "to_dict") else dict(self.config),
                                step=self.global_step,
                                scaler=self.scaler,
                                history=self.history,
                                hard_mining=self.hard_miner.state_dict(),
                            ) if self.is_main_process else {}
                            if "best" in saved_paths:
                                self.logger.info(
                                    f"⭐ New best model saved during intra-epoch evaluation: {saved_paths['best']} "
                                    f"({self.ckpt_manager.metric_name}: {self.ckpt_manager.best_score:.4f})"
                                )

                        if self.early_stopping(monitored_score):
                            self.logger.info(
                                f"Early stopping triggered during intra-epoch evaluation at step {self.global_step} (Epoch {epoch})!"
                            )
                            self._early_stopped = True
                            self.model.train()
                            break

                        self.model.train()

                    if self.is_main_process and step_in_epoch > 1 and self.ckpt_manager.should_save_periodic(step=self.global_step):
                        p_paths = self.ckpt_manager.save_periodic(
                            epoch=epoch,
                            model=self.model,
                            optimizer=self.optimizer,
                            scheduler=self.scheduler,
                            metrics={"train_loss": float(loss_val), "step": self.global_step},
                            config=self.config.to_dict() if hasattr(self.config, "to_dict") else dict(self.config),
                            step=self.global_step,
                            scaler=self.scaler,
                            history=self.history,
                            hard_mining=self.hard_miner.state_dict(),
                        )
                        self.logger.info(f"⏱️ Periodic checkpoint saved to {p_paths['periodic']} (Step {self.global_step}, Epoch {epoch})")

                    compute_time = time.perf_counter() - compute_start_time
                    prev_batch_end_time = time.perf_counter()

                    if self.bottleneck_detector is not None:
                        is_first_epoch = (epoch == self.start_epoch)
                        if not (is_first_epoch and step_in_epoch <= 2):
                            self.bottleneck_detector.record_step(data_time=data_time, compute_time=compute_time)

                    net_str = self.network_monitor.get_speed_str() if self.network_monitor is not None else "0.0 MB/s"
                    postfix_dict = {
                        "loss": f"{loss_val:.4f}",
                        "net": net_str,
                        "iou": f"{loss_dict_batch.get('iou', 0.0):.4f}",
                        "lr": f"{self.optimizer.param_groups[0]['lr']:.2e}",
                    }
                    pbar.set_postfix(postfix_dict)
                    if self.is_main_process:
                        sys.stdout.flush()


            # Flush pending accumulated gradients if last step did not land on accumulation boundary
            if has_pending_grads:
                if self.is_distributed and is_dist_avail_and_initialized():
                    import torch.distributed as dist
                    for p in self.model.parameters():
                        if p.grad is not None:
                            dist.all_reduce(p.grad.data, op=dist.ReduceOp.SUM)
                            p.grad.data.div_(self.world_size)

                grad_finite = True
                if self.grad_clip > 0:
                    self.scaler.unscale_(self.optimizer)
                    total_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.grad_clip)
                    if not torch.isfinite(total_norm):
                        self.logger.warning(
                            f"⚠️ Non-finite gradient norm ({total_norm.item() if hasattr(total_norm, 'item') else total_norm}) detected at end of epoch {epoch}. "
                            "Skipping flush optimizer update."
                        )
                        grad_finite = False

                if grad_finite:
                    self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()
                has_pending_grads = False
        finally:
            pbar.close()
            del pbar
            # Only close per-epoch iterator wrappers (like BackgroundPrefetcher),
            # never permanently close persistent loaders (like pdl.DataLoader) across epochs
            if effective_loader is not self.train_loader and not isinstance(effective_loader, HardMiningBatchFilter):
                if hasattr(effective_loader, "close") and callable(effective_loader.close):
                    if not hasattr(effective_loader, "_is_closed"):
                        try:
                            effective_loader.close()
                        except Exception:
                            pass
            elif type(effective_loader).__name__ == "BackgroundPrefetcher":
                try:
                    effective_loader.close()
                except Exception:
                    pass
            if hasattr(self.train_loader, "_is_closed"):
                self.train_loader._is_closed = False
            self._active_train_loader = None
            self.hard_miner.end_epoch(epoch)

            # Consolidate forensic vector memory at epoch boundary
            raw_model = getattr(self.model, "module", self.model)
            if hasattr(raw_model, "consolidate_memory") and getattr(raw_model, "memory_enabled", False):
                mem_stats = raw_model.consolidate_memory()
                if self.is_main_process:
                    self.logger.info(
                        f"🧠 [FORENSIC MEMORY] Epoch {epoch} consolidation: "
                        f"Entries: {mem_stats.get('final_entry_count')}/{getattr(raw_model.forensic_memory, 'memory_max_entries', 0)}, "
                        f"+{mem_stats.get('new_observations')} new, -{mem_stats.get('duplicates_removed')} dedup, "
                        f"-{mem_stats.get('capacity_pruned')} pruned in {mem_stats.get('consolidation_duration_sec', 0.0):.3f}s"
                    )

            if self.empty_cache_per_epoch:
                try:
                    clear_memory_cache(self.device)
                except Exception:
                    pass

        averages = metric_logger.averages()
        if self.is_distributed:
            averages = reduce_dict(averages)
        return averages

    def _eval_batch_step(
        self,
        batch: Dict[str, Any],
        seg_tracker: SegmentationMetricTracker,
        cls_tracker: ClassificationMetricTracker,
        metric_logger: MetricLogger,
    ) -> None:
        """Execute single forward evaluation step with tracker updates."""
        images = batch["image"].to(self.device, non_blocking=True)
        masks = batch["mask"].to(self.device, non_blocking=True)
        labels = batch.get("label")
        if labels is not None:
            labels = labels.to(self.device, non_blocking=True)

        model_kwargs: Dict[str, Any] = {}
        if "f_r" in batch and isinstance(batch["f_r"], torch.Tensor):
            model_kwargs["f_r"] = batch["f_r"].to(self.device, non_blocking=True)
        elif "gap_r" in batch and isinstance(batch["gap_r"], torch.Tensor):
            model_kwargs["f_r"] = batch["gap_r"].to(self.device, non_blocking=True)
        if "img_id" in batch and not (self.is_distributed or self.is_data_parallel):
            model_kwargs["img_ids"] = batch["img_id"]
        model_kwargs = self._filter_model_kwargs(model_kwargs)

        with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
            outputs = self.model(images, **model_kwargs) if model_kwargs else self.model(images)
            loss, loss_dict = self.loss_fn(outputs, masks, labels)

        metric_logger.update_dict(loss_dict, n=images.size(0))

        if isinstance(outputs, dict):
            mask_logits = outputs.get("mask_logits", outputs.get("pred_masks", outputs.get("masks", outputs.get("logits"))))
            class_logits = outputs.get("class_logits", outputs.get("pred_logits"))
            sep = outputs.get("cluster_separability")
            if sep is not None and torch.is_tensor(sep):
                metric_logger.update("cluster_separability", float(sep.mean().item()), n=images.size(0))
        elif isinstance(outputs, (tuple, list)):
            mask_logits = outputs[0]
            class_logits = outputs[1] if len(outputs) > 1 else None
        else:
            mask_logits, class_logits = outputs, None

        seg_tracker.update(mask_logits, masks, labels, is_logit=True)
        if class_logits is not None and labels is not None:
            cls_tracker.update(class_logits, labels)

    @torch.no_grad()
    def validate(
        self,
        epoch: Optional[int] = None,
        loader: Optional[DataLoader] = None,
        split_name: str = "val",
    ) -> Tuple[Dict[str, float], Dict[int, Dict[str, float]], Optional[list]]:
        """Run validation or evaluation loop and compute comprehensive metrics with OOM safety."""
        self.model.eval()
        target_loader = loader if loader is not None else self.val_loader
        if target_loader is None:
            return {}, {}, None

        if self.empty_cache_per_epoch:
            clear_memory_cache(self.device)

        filter_zero_positive = bool(
            self.config.training.get(
                "filter_zero_positive",
                self.config.project.get("filter_zero_positive", False),
            )
        )
        seg_tracker = SegmentationMetricTracker(threshold=0.5, filter_zero_positive=filter_zero_positive)
        cls_tracker = ClassificationMetricTracker(num_classes=self.config.model.get("num_classes", 3))
        metric_logger = MetricLogger()

        desc_str = f"Epoch {epoch}/{self.epochs} [{split_name.title()}]" if epoch is not None else f"Evaluating [{split_name.title()}]"
        val_total = safe_dataloader_len(target_loader)
        if val_total is not None and self.is_distributed and is_dist_avail_and_initialized():
            from sid_unet.utils.distributed import sync_scalar_min
            val_total = sync_scalar_min(val_total)

        if self.is_main_process:
            val_count_str = str(val_total) if val_total is not None else "streaming"
            self.logger.info(f"⏳ [{split_name.title()}]: Evaluating model across {val_count_str} batches...")
            sys.stdout.flush()

        prefetcher = CUDAPrefetcher(target_loader, device=self.device)
        pbar = tqdm(prefetcher, desc=desc_str, total=val_total, leave=(epoch is None), disable=not self.is_main_process, file=sys.stdout, dynamic_ncols=True)
        if self.is_main_process:
            pbar.refresh()
            sys.stdout.flush()

        try:
            for batch in pbar:
                batch_size = len(batch["image"])
                try:
                    self._eval_batch_step(batch, seg_tracker, cls_tracker, metric_logger)
                except Exception as exc:
                    if is_oom_error(exc):
                        self.logger.warning(
                            f"⚠️ OOM during validation on batch size {batch_size}! Recovering with chunked evaluation..."
                        )
                        clear_memory_cache(self.device)
                        sub_batches = split_batch(batch, micro_batch_size=max(1, batch_size // 2))
                        for sub_b in sub_batches:
                            try:
                                self._eval_batch_step(sub_b, seg_tracker, cls_tracker, metric_logger)
                            except Exception as sub_exc:
                                if is_oom_error(sub_exc):
                                    clear_memory_cache(self.device)
                                    nano_batches = split_batch(sub_b, micro_batch_size=1)
                                    for nano_b in nano_batches:
                                        self._eval_batch_step(nano_b, seg_tracker, cls_tracker, metric_logger)
                                else:
                                    raise sub_exc
                    else:
                        raise exc
        finally:
            pbar.close()
            del pbar
            if self.empty_cache_per_epoch:
                clear_memory_cache(self.device)

        # Compute metrics
        overall_seg_metrics, per_label_seg_metrics = seg_tracker.compute()
        cls_metrics, confusion_mat = cls_tracker.compute()

        # Combine metrics
        prefix = f"{split_name}_" if split_name else ""
        summary = {}
        for k, v in metric_logger.averages().items():
            summary[f"{prefix}{k}"] = v
        for k, v in overall_seg_metrics.items():
            summary[f"{prefix}{k}"] = v
        for k, v in cls_metrics.items():
            summary[f"{prefix}{k}"] = v
        summary["filter_zero_positive"] = filter_zero_positive
        summary["filter_zero_positive_mode"] = (
            "tampered-only foreground metrics"
            if filter_zero_positive
            else "full-dataset including pristine images"
        )

        if self.is_distributed:
            summary = reduce_dict(summary)

        return summary, per_label_seg_metrics, confusion_mat

    def evaluate(
        self,
        loader: Optional[DataLoader] = None,
        split_name: str = "test",
    ) -> Tuple[Dict[str, float], Dict[int, Dict[str, float]], Optional[list]]:
        if loader is not None:
            target_loader = loader
        elif self.test_loader is not None:
            target_loader = self.test_loader
        else:
            target_loader = self.val_loader
        if target_loader is None:
            raise ValueError("No DataLoader provided for evaluation.")
        return self.validate(epoch=None, loader=target_loader, split_name=split_name)

    def train(self) -> Dict[str, Any]:
        """Execute full training loop across all epochs with OOM resilience."""
        self.logger.info(f"Starting training on device '{self.device}' for {self.epochs} epochs.")
        self.logger.info(f"Model parameters: {sum(p.numel() for p in self.model.parameters() if p.requires_grad):,}")
        if self.device.type == "cuda":
            self.logger.info(f"Initial GPU memory: {format_memory_summary(self.device)}")

        # Auto-infer GPU-saturating batch size early if batch_size=-1
        if self.auto_infer_batch_size and not self._batch_size_checked:
            self._check_and_auto_scale_batch_size()

        # Bootstrapping v1.0 Kickstarting Phase
        if getattr(self, "bootstrap_cfg", {}).get("enabled", False) or getattr(self, "bootstrap_cfg", {}).get("run_bootstrap", False):
            from sid_unet.training.bootstrapping import run_bootstrapping_phase
            self.bootstrap_results = run_bootstrapping_phase(
                model=self.model,
                train_loader=self.train_loader,
                val_loader=self.val_loader,
                loss_fn=self.loss_fn,
                config=self.config,
                logger=self.logger,
                device=self.device,
            )
            # Rebuild optimizer and scheduler for normal training with all released parameters
            self.optimizer = self._build_optimizer()
            self.scheduler = self._build_scheduler()

        # Run Debug Diagnostics via nn-toolbox if enabled
        if getattr(self, "debug_mode", False):
            self._run_debug_diagnostics()

        # Auto-tune batch size if enabled and on GPU
        if not self._batch_size_checked:
            self._check_and_auto_scale_batch_size()

        history = [h for h in self.history if int(h.get("epoch", 0)) < self.start_epoch]
        best_val_score = self.ckpt_manager.best_score
        start_time = time.time()
        self._current_epoch = self.start_epoch

        if self.start_epoch > self.epochs:
            self.logger.info(
                f"Training already completed up to epoch {self.start_epoch - 1} (configured epochs: {self.epochs}). "
                "Skipping training loop and generating final evaluation report."
            )
        else:
            try:
                for epoch in range(self.start_epoch, self.epochs + 1):
                    self._current_epoch = epoch
                    epoch_start = time.time()
                    if self.ckpt_manager is not None:
                        self.ckpt_manager.reset_periodic_timer()
                    train_metrics = self.train_epoch(epoch)

                    if self._early_stopped:
                        self.logger.info(f"Training finished early during epoch {epoch} (intra-epoch early stopping).")
                        break

                    # Run validation
                    val_summary, per_label_metrics, confusion_mat = self.validate(epoch)

                    # Record per-epoch history
                    current_lr = float(self.optimizer.param_groups[0]["lr"])
                    epoch_record = {
                        "epoch": epoch,
                        "lr": current_lr,
                        "train_loss": float(train_metrics.get("total_loss", 0.0)),
                        "train_mask_loss": float(train_metrics.get("mask_loss", 0.0)),
                        "train_aux_loss": float(train_metrics.get("aux_loss", 0.0)),
                        "train_iou": float(train_metrics.get("iou", 0.0)),
                        "val_loss": float(val_summary.get("val_total_loss", val_summary.get("val_loss", 0.0))),
                        "val_mask_loss": float(val_summary.get("val_mask_loss", 0.0)),
                        "val_aux_loss": float(val_summary.get("val_aux_loss", 0.0)),
                        "val_iou": float(val_summary.get("val_iou", 0.0)),
                        "val_dice": float(val_summary.get("val_dice", 0.0)),
                        "val_f1": float(val_summary.get("val_f1", val_summary.get("val_dice", 0.0))),
                        "val_pixel_f1": float(val_summary.get("val_pixel_f1", val_summary.get("val_dice", 0.0))),
                        "val_macro_f1": float(val_summary.get("val_macro_f1", 0.0)),
                        "val_auroc": float(val_summary.get("val_auroc", val_summary.get("val_pixel_auroc", 0.0))),
                        "val_pixel_auroc": float(val_summary.get("val_pixel_auroc", val_summary.get("val_auroc", 0.0))),
                        "val_pixel_acc": float(val_summary.get("val_pixel_acc", 0.0)),
                        "val_precision": float(val_summary.get("val_precision", 0.0)),
                        "val_recall": float(val_summary.get("val_recall", 0.0)),
                        "val_aux_accuracy": float(val_summary.get("val_aux_accuracy", val_summary.get("val_accuracy", 0.0))),
                        "train_metrics": train_metrics,
                        "val_metrics": val_summary,
                    }
                    history.append(epoch_record)
                    self.history = history

                    # Step scheduler
                    if self.scheduler is not None:
                        if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                            _mname = self.ckpt_manager.metric_name
                            monitored_val = val_summary.get(
                                _mname,
                                val_summary.get("val_total_loss" if _mname in ("val_loss", "loss") else _mname, 0.0),
                            )
                            self.scheduler.step(monitored_val)
                        else:
                            self.scheduler.step()

                    # Save checkpoint
                    saved_paths = (
                        self.ckpt_manager.save(
                            epoch=epoch,
                            model=self.model,
                            optimizer=self.optimizer,
                            scheduler=self.scheduler,
                            metrics=val_summary,
                            config=self.config.to_dict() if hasattr(self.config, "to_dict") else dict(self.config),
                            step=self.global_step,
                            scaler=self.scaler,
                            history=history,
                            hard_mining=self.hard_miner.state_dict(),
                        )
                        if self.is_main_process
                        else {}
                    )

                    epoch_time = time.time() - epoch_start
                    val_iou_ci_lo = val_summary.get("val_iou_ci_low")
                    val_iou_ci_hi = val_summary.get("val_iou_ci_high")
                    ci_str = (
                        f" [95% CI: {val_iou_ci_lo:.4f}..{val_iou_ci_hi:.4f}]"
                        if isinstance(val_iou_ci_lo, (int, float)) and isinstance(val_iou_ci_hi, (int, float))
                        else ""
                    )
                    extra_diag = ""
                    if "prior_anchor_loss" in train_metrics:
                        extra_diag += f" - Anchor Drift: {train_metrics['prior_anchor_loss']:.4f}"
                    if "val_cluster_separability" in val_summary:
                        extra_diag += f" - Cluster Sep: {val_summary['val_cluster_separability']:.4f}"
                    self.logger.info(
                        f"Epoch {epoch:02d}/{self.epochs:02d} [{epoch_time:.1f}s] - "
                        f"Train Loss: {train_metrics.get('total_loss', 0.0):.4f} - "
                        f"Train IoU: {train_metrics.get('iou', 0.0):.4f} - "
                        f"Val Loss: {val_summary.get('val_total_loss', 0.0):.4f} - "
                        f"Val IoU: {val_summary.get('val_iou', 0.0):.4f}{ci_str} - "
                        f"Val F1: {val_summary.get('val_f1', val_summary.get('val_dice', 0.0)):.4f} - "
                        f"Val AUROC: {val_summary.get('val_auroc', 0.0):.4f}{extra_diag}"
                    )

                    if "best" in saved_paths:
                        self.logger.info(f"⭐ New best model saved to {saved_paths['best']} (score: {self.ckpt_manager.best_score:.4f})")

                    # Check early stopping
                    _mname = self.ckpt_manager.metric_name
                    monitored_score = val_summary.get(
                        _mname,
                        val_summary.get("val_total_loss" if _mname in ("val_loss", "loss") else _mname, 0.0),
                    )
                    if self.early_stopping(monitored_score):
                        self.logger.info(f"Early stopping triggered at epoch {epoch}!")
                        break
            except KeyboardInterrupt:
                self.logger.warning(
                    "⚠️ Training interrupted by user (KeyboardInterrupt). Saving emergency checkpoint..."
                )
                try:
                    if self.is_main_process:
                        curr_ep = getattr(self, "_current_epoch", self.start_epoch)
                        self.ckpt_manager.save_periodic(
                            epoch=curr_ep,
                            model=self.model,
                            optimizer=self.optimizer,
                            scheduler=self.scheduler,
                            metrics={"interrupted": True},
                            config=self.config.to_dict() if hasattr(self.config, "to_dict") else dict(self.config),
                            step=self.global_step,
                            scaler=self.scaler,
                            history=history,
                            hard_mining=self.hard_miner.state_dict(),
                        )
                        self.logger.info("Emergency checkpoint successfully saved to checkpoint_latest.pt and checkpoint_periodic.pt.")
                except Exception as save_err:
                    self.logger.error(f"Failed to save emergency checkpoint: {save_err}")
                self.close()
                raise
            except BaseException as exc:
                self.logger.error(
                    f"🛑 Error encountered during training execution: {exc}. Closing DataLoader workers and resources...",
                    exc_info=True,
                )
                self.close()
                raise exc

        total_time = time.time() - start_time
        self.logger.info(f"Training completed in {total_time/60:.2f} minutes.")

        history_paths = {}
        saved_curves = []
        primary_curves_path = None
        report_data = {}

        if self.is_main_process:
            # Save raw history data (JSON and CSV)
            history_paths = save_history_data(history, output_dir=self.report_dir, prefix="training_history")
            self.logger.info(f"Training history saved to {history_paths.get('json')} and {history_paths.get('csv')}")

            # Generate publication-quality training curves graph (PNG, JPG, PDF)
            curves_png_path = os.path.join(self.report_dir, "training_curves.png")
            saved_curves = plot_training_curves(
                history=history,
                output_path=curves_png_path,
                title_suffix=f"({self.config.project.get('name', 'UNet')})",
                formats=["png", "pdf", "jpg"],
            )
            primary_curves_path = saved_curves[0] if saved_curves else curves_png_path
            self.logger.info(f"📈 Training curves plotted and saved to: {primary_curves_path}")

        # Generate final validation evaluation report
        final_val_summary, final_per_label, final_cm = self.validate(epoch=self.epochs)
        if self.is_main_process:
            report_data = generate_evaluation_report(
                overall_metrics=final_val_summary,
                per_label_metrics=final_per_label,
                confusion_matrix=final_cm,
                config=self.config.to_dict() if hasattr(self.config, "to_dict") else dict(self.config),
                output_dir=self.report_dir,
                report_name="training_final_report",
                history=history,
                curves_path=primary_curves_path,
            )
            self.logger.info(f"\n{report_data['markdown']}")

        # Optional test evaluation on best checkpoint
        test_results = None
        test_report_path = None
        if self.test_loader is not None:
            best_ckpt = os.path.join(self.checkpoint_dir, "checkpoint_best.pt")
            if os.path.exists(best_ckpt):
                self.logger.info(f"Loading best checkpoint from '{best_ckpt}' for test set evaluation...")
                self.ckpt_manager.load_checkpoint(best_ckpt, self.model)

            self.logger.info("Running evaluation on test split...")
            test_summary, test_per_label, test_cm = self.evaluate(loader=self.test_loader, split_name="test")
            test_report_data = generate_evaluation_report(
                overall_metrics=test_summary,
                per_label_metrics=test_per_label,
                confusion_matrix=test_cm,
                config=self.config.to_dict() if hasattr(self.config, "to_dict") else dict(self.config),
                output_dir=self.report_dir,
                report_name="test_evaluation_report",
            )
            test_report_path = os.path.join(self.report_dir, "test_evaluation_report.md")
            self.logger.info(f"🧪 Test Set Evaluation Report:\n{test_report_data['markdown']}")
            test_results = {
                "metrics": test_summary,
                "per_label_metrics": test_per_label,
                "confusion_matrix": test_cm,
                "report_path": test_report_path,
            }

        import gc
        gc.collect()
        if hasattr(self.ckpt_manager, "wait_pending_pushes"):
            self.ckpt_manager.wait_pending_pushes(timeout=120)
        if self.is_main_process and getattr(self.ckpt_manager, "push_to_hub", False) and getattr(self.ckpt_manager, "hf_repo", None):
            try:
                from sid_unet.checkpoint_sync import push_checkpoint
                s_dir = os.path.dirname(self.checkpoint_dir) if os.path.basename(self.checkpoint_dir) == "checkpoints" else self.checkpoint_dir
                self.logger.info(f"🚀 Performing final synchronization to Hugging Face Hub '{self.ckpt_manager.hf_repo}' with evaluation reports...")
                push_checkpoint(
                    repo=self.ckpt_manager.hf_repo,
                    version=self.ckpt_manager.hf_version,
                    source_dir=s_dir,
                    message=f"feat(release): final training report and checkpoints for {self.ckpt_manager.hf_repo} ({self.ckpt_manager.hf_version})",
                    token=self.ckpt_manager.hf_token,
                    set_latest=True,
                    include_reports=True,
                )
            except Exception as e:
                self.logger.warning(f"⚠️ Final Hugging Face sync warning: {e}")

        self.close()

        return {
            "run_name": self.config.project.get("name", "sid_unet"),
            "best_score": self.ckpt_manager.best_score,
            "best_epoch": self.ckpt_manager.best_epoch,
            "final_metrics": final_val_summary,
            "per_label_metrics": final_per_label,
            "confusion_matrix": final_cm,
            "test_results": test_results,
            "test_report_path": test_report_path,
            "history": history,
            "curves_plot_path": primary_curves_path,
            "all_curves_paths": saved_curves,
            "history_json_path": history_paths.get("json"),
            "history_csv_path": history_paths.get("csv"),
            "report_path": os.path.join(self.report_dir, "training_final_report.md"),
            "report_json_path": os.path.join(self.report_dir, "training_final_report.json"),
            "config": self.config.to_dict() if hasattr(self.config, "to_dict") else dict(self.config),
            "report_data": report_data,
            "diagnostic_report": getattr(self, "diagnostic_report", None),
            "bootstrapping": getattr(self, "bootstrap_results", None),
        }

