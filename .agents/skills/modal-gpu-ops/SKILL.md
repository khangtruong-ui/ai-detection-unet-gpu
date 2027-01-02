---
name: modal-gpu-ops
description: >-
  Run this repo's GPU jobs on Modal with the `modal` CLI inside the free monthly
  credit: launch with the cost-checked script, follow logs, fetch results from
  the volume, stop apps and check spend. Use when asked to train/evaluate on
  Modal, to start or stop a Modal app, or to check Modal credit.
---

# Modal GPU Operations

Read `gpu-sourcing` first: it says when Modal is the right source. `modal skills show` prints Modal's own
reference (authoritative for the SDK); `modal <cmd> --help` for flags. Docs: https://modal.com/llms.txt

## Money first
- Starter plan: **$30 of credit per month**, unused credit does not roll over. A payment method is required and
  usage past the credit is **charged automatically** (modal.com/docs/guide/billing).
- The hard cap is the workspace **spend limit** (money paid after credits): https://modal.com/settings/usage .
  It is a human step (no CLI setting). Ask the owner to set it to the lowest value allowed (ideally $0); whether
  it is set cannot be checked from here. Never raise it.
- Before a launch: `modal billing summary` (`Metered Cost` = credit used this month), `modal billing rates`.
- Rates on 1 Jan 2027, GPU only, per hour: T4 $0.54, L4 $0.74, A10 $0.99, L40S $1.99, A100-40 $2.19,
  A100-80 $2.69, H100 $4.29. CPU ($0.047/core) and memory ($0.008/GiB) are billed on top, so the launcher's
  T4 default (2 cores, 8 GiB) is about $0.70/h: **roughly 40 T4-hours a month**.

## Spend as little as the job allows
Work through this before every launch; say in the PR what the run cost.
1. **Not on Modal at all** if free quota can do it: tests, data preparation, downloads and CPU analysis go to a
   CPU Kaggle kernel; long or restartable GPU jobs go to Kaggle T4 (`gpu-sourcing`).
2. **Never pay a GPU to wait for data.** Prepare the data first (free kernel, or `SID_GPU=none`), then start
   the GPU with it ready. A GPU idle on downloads costs the same as one training.
3. **Smoke first** (`SID_HOURS=0.2`, a few samples), then set `SID_HOURS` just above the measured need: it is
   what bounds a hang.
4. **Smallest request that fits.** CPU and memory are billed at `max(request, use)`: a large `SID_CPU` /
   `SID_MEM_GIB` is paid even when unused (the old default of 4 cores and 16 GiB added $0.32/h, 37 % of a T4
   job). Raise them only when the log shows the loader is CPU-bound or memory runs out.
5. **Cheapest GPU per result**, not per hour: a faster card pays off only if measured img/s rises more than
   its price (L4 is 1.37x a T4, L40S 3.7x). Probe both briefly when a job is long.
6. **Disk.** Volumes: $0.09/GiB-month after 1 TiB free (modal.com/pricing), measured daily; deleted files can
   be billed for up to 4 more days. Ephemeral disk requests are billed as memory at 20:1, so keep scratch data
   on the default disk and do not raise it. Keep on the volume only what the next run reads again (HF cache of
   weights still in use); checkpoints go to Hugging Face, then `modal volume rm -r sid-unet-data outputs/<run>`.
7. **Leave nothing up.** `modal container list` empty; no `modal deploy`, `modal shell` or `keep_warm`.
8. **Check what it cost**: `modal billing report --for today --show-resources`.

## Setup / login
`UV_NO_CACHE=1 uv tool install modal` (or the existing venv). Login is `~/.modal.toml`; if missing, ask the
user to run `! modal setup`. Check with `modal profile list`. Never print the token.

On the account already: Secret `huggingface` (provides `HF_TOKEN`), Volume `sid-unet-data`
(`cache/huggingface`, `outputs/`). Other volumes belong to other projects: leave them alone.

## Launch
Push the branch first: the container checks out `--ref` from GitHub, not your working tree.
```bash
S=.agents/skills/modal-gpu-ops/scripts/modal_job.py
# smoke test, a few cents
SID_HOURS=0.2 modal run --detach $S --ref <branch> --cmd "python -c 'import torch; print(torch.cuda.is_available())'"
# training; log to a file and keep the client in the background
SID_GPU=L4 SID_HOURS=3 nohup modal run --detach $S --ref <branch> \
  --cmd "sid-train --config <yaml> --hf-repo KhangTruong/<exp> --push-to-hub" > /tmp/modal_job.log 2>&1 &
```
- `SID_GPU=none` is a CPU container (about $0.16/h with the defaults) **without** the Hugging Face secret, for the
  test suite and CPU analysis of public data: see `testing-and-pr-workflow`. The test suite with `-n 4` needs
  `SID_CPU=4 SID_MEM_GIB=16`.
- The script prints the worst-case cost and refuses a run that would leave under $1 of credit. It is a
  pre-flight check only: it does not see other running apps, and billing can lag.
- `SID_HOURS` is the function timeout (max 24 h; Modal's own default is only 5 min).
- `SID_GPU` takes `T4`, `L4`, `A10`, `L40S`, `A100`, `A100-80GB`, `H100`, ..., with `:n` for several.
- `--detach` is required: without it the job dies with the local client or the agent session.
- The image installs `.[all]` once and is cached; each run fetches `--ref` and reinstalls over it.
- `/repo/outputs` is a link to the volume's `outputs/`, so checkpoints outlive the container.

## Watch, fetch, stop
```bash
modal app list                          # running and recently stopped apps
modal app logs <app-id> --tail 50       # or -f to follow (end it with `timeout`)
modal container list                    # must be empty when you are done
modal app stop <app-id> --yes           # kill a job: billing stops with it
modal volume ls sid-unet-data /outputs/RUN
modal volume get sid-unet-data outputs/RUN/<exp>/<small file> /tmp/   # reports only; checkpoints go via sid-push
```

## Pitfalls
- `sid-train` and `sid-cross-eval` **detach by default**; in a container that ends the function and kills the
  job. The image sets `SID_UNET_NO_DETACH=1`: keep it in any other Modal script.
- GPU functions can be **preempted** and restart with the same input (no non-preemptible option for GPUs). Use
  `--hf-repo ... --push-to-hub` and make `--cmd` safe to run twice. A restart also restarts the timeout, so
  cost can pass the printed worst case: the spend limit is what stops it.
- The first image build happens before the budget check and is billed (small).
- A function that finishes releases its GPU by itself: no `sleep 60` shutdown trick. Do not use `modal deploy`
  or `modal shell` for jobs (a deployed app stays; an idle shell bills for up to an hour).
- Volume storage is billed by the day, apart from any running job; keep checkpoints on Hugging Face and clear
  old `outputs/`.

## Field notes (setup, 1 Jan 2027)
- Smoke run on T4 (15360 MiB): torch 2.11.0+cu128, CUDA available; image build about 2 min; all setup tests
  cost about $0.1. A `--detach` job finished after its local client was killed with SIGKILL.
- Not yet run on Modal: a real `sid-train` / `sid-cross-eval` job, multi-GPU, preemption recovery.
