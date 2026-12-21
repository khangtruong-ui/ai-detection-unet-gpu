---
name: colab-gpu-ops
description: >-
  Provision and drive Google Colab GPU/TPU runtimes from the terminal with the
  `colab` CLI (google-colab-cli): create sessions, run training scripts, move
  files, check compute-unit usage, and always release the VM. Use when asked
  to train/evaluate on Colab, start or stop a Colab GPU, or check Colab quota.
---

# Colab GPU Operations (`colab` CLI)

Upstream skill: `colab skill` prints Google's own `colab-operator` runbook (authoritative for flags). Linux/macOS only.

## Setup (once)
`UV_NO_CACHE=1 uv tool install google-colab-cli --with keyrings.alt` (keyrings.alt = file keyring so the login survives on a headless box).

## Login (human step)
Default `oauth2`: run `colab sessions`, open the printed URL in any browser, sign in, **paste the code** back into the terminal.
Agents cannot do this; ask the user to run `! colab sessions` in the prompt. Alternative for fully headless use:
`gcloud auth application-default login --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory` then `colab --auth=adc ...`.
Verify: `colab sessions` or `colab whoami`. Switch account: `colab logout`.

## Workflow for this repo
```bash
colab usage                                  # compute units + burn rate: CHECK FIRST
colab new -s sid --gpu T4                    # T4|L4|G4|A100|H100 ; unknown value silently becomes A100 !
colab exec -s sid -f setup.py                # or: echo '!pip install -e .' | colab exec -s sid
colab install -s sid -r requirements.txt     # uv-based install on the VM
colab ssh -s sid -- 'nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv'  # GPU health
colab exec -s sid -f train_wrapper.py        # launches sid-train --hf-repo KhangTruong/<exp> --push-to-hub
colab log -s sid -n 30                       # what happened
colab download -s sid /content/out/checkpoint_best.pt /tmp/ckpt.pt   # small files only; prefer sid-push to HF
colab stop -s sid                            # ALWAYS
```
- One-shot job: `colab run --gpu T4 job.py` (new+exec+stop; script stdout on stdout, `[colab]` chatter on stderr).
- Long training: run it detached on the VM (`subprocess.Popen(..., start_new_session=True)` + log file), poll with `colab ssh -s sid -- tail -n 20 /content/train.log`. Kernel state persists between `exec` calls.
- Isolate parallel agents with `colab --config /tmp/agent.json ...`.

## Don'ts
- Never run `colab repl`, bare `colab ssh`, `colab auth`, `colab drivemount` from an agent (need TTY/human).
- `400` on `colab new --gpu X` = no entitlement for X: fall back to T4 or tell the user.
- Colab sessions die on idle/24h limits: rely on HF checkpoint sync (`--push-to-hub`, `--resume-repo`), not VM disk.
- Shutdown order and the 60 s delay are in AGENTS.md §5; with the CLI, `colab stop -s NAME` replaces the in-VM `runtime.unassign()` trick.
- Pass untrusted strings via `--env NAME=VALUE`, never interpolated into `!` lines.
