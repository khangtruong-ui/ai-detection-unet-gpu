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
  T4 default is about $0.86/h: **roughly 35 T4-hours a month**.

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
- `SID_GPU=none` is a CPU container (about $0.32/h with the defaults) **without** the Hugging Face secret, for the
  test suite and CPU analysis of public data: see `testing-and-pr-workflow`.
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
- Volume storage is billed past the free allowance and keeps accruing after the spend limit is hit; keep
  checkpoints on Hugging Face and clear old `outputs/`.

## Field notes (setup, 1 Jan 2027)
- Smoke run on T4 (15360 MiB): torch 2.11.0+cu128, CUDA available; image build about 2 min; all setup tests
  cost about $0.1. A `--detach` job finished after its local client was killed with SIGKILL.
- Not yet run on Modal: a real `sid-train` / `sid-cross-eval` job, multi-GPU, preemption recovery.
