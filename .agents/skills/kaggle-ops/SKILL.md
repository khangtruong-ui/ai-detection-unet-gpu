---
name: kaggle-ops
description: >-
  Manage Kaggle GPU/TPU quota, kernels (notebooks), datasets and models with
  the `kaggle` CLI. Use to check remaining weekly GPU hours, push and run a
  kernel on a GPU, fetch kernel output/logs, or create/version Kaggle
  datasets and models.
---

# Kaggle Operations (`kaggle` CLI ≥ 2.x)

## Setup / login
`UV_NO_CACHE=1 uv tool install kaggle --with six`. Auth is already in `~/.kaggle` (legacy key) on this machine; otherwise
`kaggle auth login --no-launch-browser` (human step) or put a token in `~/.kaggle/kaggle.json` (chmod 600) / env `KAGGLE_API_TOKEN`.
Never print or commit credentials.

## Quota (check before every launch)
```bash
kaggle quota                 # GPU/TPU used, remaining, total, refreshAt (weekly)
kaggle quota --format json   # machine-readable
```
Weekly GPU is ~45 h (TPU 20 h). Budget runs against `remaining`; leave ≥10% margin. A session's wall-clock counts, so cancel or finish early.

## Run a kernel on GPU
```bash
kaggle kernels init -p kjob            # writes kernel-metadata.json: set id, code_file, enable_gpu, enable_internet, dataset_sources, model_sources
kaggle kernels push -p kjob --accelerator NvidiaTeslaT4 -t 32400   # starts the run (T4 x2); -t timeout seconds
kaggle kernels status khangtruong1108/<slug>
kaggle kernels logs   khangtruong1108/<slug>
kaggle kernels output khangtruong1108/<slug> -p /tmp/kout     # small outputs only; large ones -> upload to HF inside the kernel
kaggle kernels pull   khangtruong1108/<slug> -p kjob -m        # fetch code (+metadata)
```
Inside the kernel: `pip install -e git+https://github.com/khangtruong-ui/ai-detection-unet-gpu`, then `sid-train ... --hf-repo KhangTruong/<exp> --push-to-hub`.
HF token: add as a Kaggle *Secret* (`HF_TOKEN`), read via `kaggle_secrets.UserSecretsClient`. Kaggle also needs the `nvidia-smi` PATH fix from `gpu-ops-and-debugging`.

## Datasets and models
```bash
kaggle datasets list -s <term> --max-size ...      kaggle datasets files owner/name
kaggle datasets download owner/name -p /tmp/ds --unzip   # CHECK SIZE FIRST (controller disk is tiny); prefer attaching as kernel input
kaggle datasets init -p d && kaggle datasets create -p d [--dir-mode zip]   # new
kaggle datasets version -p d -m "msg"                                         # new version
kaggle models list -s <term>   kaggle models instances versions download <owner/model/framework/variation/version> -p /tmp/m
kaggle models create -p m      kaggle models variations versions create ...
```
Prefer **HF Hub** for checkpoints (repo policy) and Kaggle datasets only as read-only kernel inputs.

## Rules
- Check `kaggle quota` and controller disk (`controller-machine-guard`) first. Never download multi-GB data locally.
- Kaggle kernels cannot be stopped from the CLI reliably; use short `-t` timeouts and in-script exit, then `kaggle kernels status`.
- Cloud-session shutdown at end of research: AGENTS.md §5 (`kaggle-ssh-blocker --stop` after `sleep 60`).

## Field notes (2 Jan 2027)
- A T4 x2 kernel ended after about 80 minutes with status `ERROR`, `failureMessage` null, no traceback, and
  `kernels files` listed **nothing**: every finished result was lost. Cause unknown. Split long work into parts
  of about 2 h, one kernel each, and print a heartbeat (free memory, GPU use, last log line) every few minutes.
- A running kernel's log streams with `kaggle kernels logs <ref> -f`; without `-f` it is empty until the end.
- GPU kernels waited 0 to 60+ minutes in the queue. Never put anything that expires (signed links) in a queued
  GPU kernel: fetch it in a CPU kernel (starts at once) and attach that output through `kernel_sources`.
