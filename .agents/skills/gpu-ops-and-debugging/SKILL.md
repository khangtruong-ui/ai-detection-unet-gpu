---
name: gpu-ops-and-debugging
description: >-
  GPU environment setup, utilization monitoring, and hardware/DDP/precision
  debugging for ai-detection-unet-gpu on Kaggle, Colab, and Vast.ai instances.
  Use when nvidia-smi is missing despite a GPU being present, when GPU
  utilization shows erratic 0%/100% spikes, or when debugging multi-GPU DDP,
  DataParallel, OOM, or fp16/bf16/fp8 errors.
---

# GPU Operations, Utilization Monitoring & Hardware Debugging

Use this runbook to verify GPU environments and diagnose throughput or CUDA/DDP issues during training, cross-evaluation, and testing.

## 1. Fixing Missing `nvidia-smi` on Kaggle Instances

Some Kaggle instances have an active NVIDIA GPU but lack `nvidia-smi` in the default `PATH` or NVIDIA libraries in `LD_LIBRARY_PATH`. Run this immediately when `nvidia-smi` is not found or CUDA libraries fail to resolve:

```bash
export PATH=/opt/bin:$PATH && export LD_LIBRARY_PATH=/usr/local/nvidia/lib64:$LD_LIBRARY_PATH
```

Verify both driver tools and PyTorch CUDA visibility:

```bash
nvidia-smi
python -c "import torch; print('cuda:', torch.cuda.is_available(), 'count:', torch.cuda.device_count(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])"
```

## 2. Monitoring GPU Utilization During Training & Evaluation

Do not launch a multi-hour run and ignore hardware telemetry. Sample GPU utilization early in the run (after warmup steps) and periodically during execution:

```bash
# Quick snapshot
nvidia-smi

# Continuous 2-second sampling for ~20 seconds
nvidia-smi dmon -s um -d 2 -c 10
```

You can also inspect active runs via `sid-tui` / `sid-top` or tail logs via `sid-tail`.

## 3. Diagnosing Erratic GPU Utilization (100% <-> 0% Spikes)

If GPU utilization oscillates sharply between **100% and 0%** (or stays low between bursts), the GPU is starved by host I/O, CPU work, or synchronization barriers. Check these causes in order (see `docs/cross_eval_gpu_utilization_optimization.md` for detailed benchmarks):

1. **DataLoader / Parquet Row-Group Starvation**:
   - Streaming Hugging Face Parquet datasets can stall on row-group boundaries.
   - Verify `CUDAPrefetcher` asynchronous prefetching is active, `num_workers` is tuned (avoid `0` unless debugging), and consider `data.save_to_disk=true`, local caching, or `parquet-dataset-loader` (`PDLDataLoader`).
2. **CPU-Bound Transforms or Post-Processing**:
   - Heavy PIL/SciPy morphology or single-threaded image resizing can take longer than the GPU forward pass.
   - Prefer OpenCV SIMD routines (already used in `sid_unet/postprocessing.py`) and ensure async CPU post-processing overlap is not disabled.
3. **Synchronous CUDA Barrier Flushes**:
   - Calling `.item()`, `.cpu()`, `.numpy()`, or `torch.cuda.synchronize()` repeatedly inside tight batch or metric loops forces host-device stalls.
   - Batch scalar reductions (`torch.stack(...).detach().cpu().tolist()`) and transfer once per step or logging interval.
4. **Multi-GPU Imbalance (Dual-T4 Kaggle)**:
   - If GPU 0 is at 100% while GPU 1 sits at 0% / 0 MiB VRAM:
     - For `sid-cross-eval`, DataParallel is on by default with more than one GPU and device `auto`/`cuda`, on Kaggle or not. If GPU 1 is idle, check the config for `project.data_parallel: false`, or pass `--data-parallel` / `--device-ids 0 1`.
     - For `sid-train`, confirm DDP launched across all ranks.
5. **Under-Sized Batch Size**:
   - Small batch sizes under-utilize tensor cores. Use larger batches or `batch_size: -1` (GPU-saturating auto batch size for inference/eval where supported; see `docs/auto_batch_size_inference.md`).

## 4. Known Multi-GPU, Precision & CUDA Pitfalls in This Repo

- **DDP CPU Buffer Sync Crash (`RuntimeError: No backend type associated with device type cpu`)**:
  - Never lazily call `self.register_buffer(...)` inside `forward()` on tensors created on CPU. Pre-register buffers in `__init__` (see `docs/kaggle_distributed_and_cross_eval_multigpu.md`).
- **Precision Compatibility**:
  - **Tesla T4 (SM 7.5)** does NOT support native `bf16`; use `fp16` or `precision: "auto"` (emulated-only `bf16` is rejected by `sid_unet/utils/precision.py`).
  - **Ampere GPUs (e.g., RTX 3080 Ti / SM 8.6)** running multi-scale deformable attention (`gap_sam`, `sam3_distil`, `iml_maskformer`) may require guarding `enable_cudnn_sdp(False)` and `cudnn.benchmark = False` to avoid `cudaErrorLaunchFailure`.
  - **FP8 (`torchao`)**: Check `docs/fp8_and_ci_metrics.md` and `tests/test_fp8_precision.py` for shape/alignment constraints.
- **Cleaning Up Stuck Processes**:
  - Use `sid-kill` or inspect GPU processes with `nvidia-smi` before restarting training after an interrupted or OOM run so orphaned ranks do not hold VRAM.
