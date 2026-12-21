---
name: controller-machine-guard
description: >-
  Watch the controlling machine (small disk ~10 GB, <1 GB RAM) and the remote
  GPU quotas (Colab compute units, Kaggle weekly GPU/TPU hours, HF storage).
  Use before installing anything, downloading datasets/checkpoints, starting
  or leaving a Colab/Kaggle GPU session, or when disk/quota is mentioned.
---

# Controller Machine & Quota Guard

The machine the agent runs on is only a **controller** (tiny disk, <1 GB RAM). Training, big datasets and
checkpoints belong on Colab/Kaggle/HF — never download them here.

## Check (read-only, run often)
```bash
.agents/skills/controller-machine-guard/scripts/status.sh          # disk, RAM, caches, Kaggle quota, HF login, Colab usage
.agents/skills/controller-machine-guard/scripts/status.sh --clean  # also purge uv/pip/HF caches
```

## Rules
1. **Disk**: keep >3 GB free on `/`. Below that: run `--clean`, then `du -sh ~/.cache/* /tmp/*`, then ask before deleting anything else.
2. **Installs**: use `UV_NO_CACHE=1 uv tool install <pkg>` (isolated env, no cache). Never `pip install torch` here.
3. **Data**: stream or run remotely (`colab exec`, Kaggle kernel, `hf jobs`). If a local copy is unavoidable, download to `/tmp/...`, use it, delete it. Prefer `hf download --include <glob>` over whole repos.
4. **Quota before launch**: Kaggle `kaggle quota` (weekly GPU 45 h / TPU 20 h, reset shown in `refreshAt`); Colab `colab usage` (compute units + burn rate). If a run would exceed what remains, say so and pick a smaller GPU/shorter run instead of starting it.
5. **Never leave GPUs idle**: `colab sessions` at session start and end; `colab stop -s NAME` for anything not in use. Kaggle sessions end on their own; check `kaggle kernels status`.
6. **Order at session end** (matches AGENTS.md): git push → `sid-push` to HF → `sleep 60` detached → release the instance.
7. Quota/billing pages that need a human (`colab pay`, `hf billing credits purchase-link`) — report the URL, never click through purchases.

See `colab-gpu-ops`, `kaggle-ops`, `hf-hub-ops` for the per-service commands.
