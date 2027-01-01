---
name: controller-machine-guard
description: >-
  The host GCP VM (about 2 GB RAM, 15 GB disk) is for coding only: what may run
  on it, plus disk and remote quotas (Colab, Kaggle, Modal, HF). Use before running any
  test or analysis, installing anything, downloading datasets/checkpoints,
  starting or leaving a Colab/Kaggle/Modal job, or when disk/quota is mentioned.
---

# Controller Machine & Quota Guard

The machine the agent runs on is a small GCP VM used as a **controller**: coding only, not execution (about
2 GB RAM, 2 vCPUs, 15 GB disk, no swap). Tests, training, evaluation, CPU analysis, big datasets and checkpoints
belong on Colab/Kaggle/Modal/HF. The full allowed / not-allowed list is AGENTS.md §0.

## Check (read-only, run often)
```bash
.agents/skills/controller-machine-guard/scripts/status.sh          # disk, RAM, caches, Kaggle quota, HF login, Colab usage, Modal spend
.agents/skills/controller-machine-guard/scripts/status.sh --clean  # also purge uv/pip/HF caches
```

## Rules
1. **Disk**: keep >3 GB free on `/`. Below that: run `--clean`, then `du -sh ~/.cache/* /tmp/*`, then ask before deleting anything else.
2. **Installs**: use `UV_NO_CACHE=1 uv tool install <pkg>` (isolated env, no cache). Never `pip install torch` here.
3. **Data**: stream or run remotely (`colab exec`, Kaggle kernel, `hf jobs`). If a local copy is unavoidable, download to `/tmp/...`, use it, delete it. Prefer `hf download --include <glob>` over whole repos.
4. **Quota before launch**: Kaggle `kaggle quota` (weekly GPU 45 h / TPU 20 h, reset shown in `refreshAt`); Colab `colab usage` (compute units + burn rate); Modal `modal billing summary` ($30/month free, charged past it). Which source to use: `gpu-sourcing`. If a run would exceed what remains, say so and pick a smaller GPU/shorter run instead of starting it.
5. **Never leave GPUs idle** (this includes runtimes left up when the user says "don't shut down the instance", which means the VM): `colab sessions` at session start and end; `colab stop -s NAME` for anything not in use. Kaggle sessions end on their own; check `kaggle kernels status`. Modal: `modal container list` must be empty (`modal app stop <id> --yes`).
6. **Order at session end** (matches AGENTS.md): git push → `sid-push` to HF → `sleep 60` detached → release the remote runtime. Powering off the host VM is separate (AGENTS.md §0).
7. Quota/billing pages that need a human (`colab pay`, `hf billing credits purchase-link`) — report the URL, never click through purchases.

See `colab-gpu-ops`, `kaggle-ops`, `modal-gpu-ops`, `hf-hub-ops` for the per-service commands.
