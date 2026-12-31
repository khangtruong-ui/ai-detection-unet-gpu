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
colab exec -s sid -f vm_setup.py             # your script: clone the repo, then uv pip install --system -e '.[all]'
colab ssh -s sid -- 'nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv'  # GPU health
colab exec -s sid -f train_wrapper.py        # launches sid-train --hf-repo KhangTruong/<exp> --push-to-hub
colab log -s sid -n 30                       # what happened
colab download -s sid /content/out/checkpoint_best.pt /tmp/ckpt.pt   # small files only; prefer sid-push to HF
colab stop -s sid                            # ALWAYS
```
- One-shot job: `colab run --gpu T4 job.py` (new+exec+stop; script stdout on stdout, `[colab]` chatter on stderr).
- Long training: run it as a **blocking** cell (`subprocess.run(...)` in a locally backgrounded `colab exec --timeout <job length>`), because a detached job leaves the kernel IDLE and the runtime can be reclaimed. Write a log file and poll it with `colab ssh -s sid -- tail -n 20 /content/train.log` or `colab download`. Kernel state persists between `exec` calls.
- Isolate parallel agents with `colab --config /tmp/agent.json ...`.

## Don'ts
- Never run `colab repl`, bare `colab ssh`, `colab auth`, `colab drivemount` from an agent (need TTY/human).
- `400` on `colab new --gpu X` = no entitlement for X: fall back to T4 or tell the user.
- Colab sessions die on idle/24h limits: rely on HF checkpoint sync (`--push-to-hub`, `--resume-repo`), not VM disk.
- Shutdown order and the 60 s delay are in AGENTS.md §5; with the CLI, `colab stop -s NAME` replaces the in-VM `runtime.unassign()` trick.
- Pass untrusted strings via `--env NAME=VALUE`, never interpolated into `!` lines.

## Field notes (L4 session, Dec 2026)
- `colab new --gpu L4` can answer **HTTP 503** (no capacity) for 10-20 min: loop it (`sleep 60` between tries) in a detached script instead of giving up or downgrading the GPU. Full waiting procedure: `gpu-capacity-wait`.
- `colab ssh` needs `~/.ssh/id_*`; without a key use `colab exec -f script.py` (pass `--env HF_TOKEN=...` on that call; the job inherits it) and read the log with `colab download`. `--timeout` is a *silence* timeout.
- A fresh L4 VM (Python 3.13, torch 2.14+cu130, 12 vCPU, 52 GB RAM, 23 GB VRAM) installs the repo with `uv pip install --system -e '.[all]'` in ~1 min; `sid-*` entrypoints land in `/usr/local/bin`.
- `sid-train --override` is **not repeatable** (last flag wins): pass several values after one flag.
- `sid-train` ignores SIGTERM for minutes; use `kill -9 <pid>`. Never `pkill -f sid-train` from an `exec` (it matches and kills the exec shell). A forgotten probe silently halves eval speed: check `nvidia-smi --query-compute-apps=pid,used_memory --format=csv` before every launch.
- `sid-cross-eval` skips a (checkpoint, config) pair already in any master report **or in the checkpoint's HF-cache `cross_eval_reports/`**: for sub-sampled probes pass `--force --output-dir <new dir>`.
- Resuming `--resume-repo hf://repo:checkpoints/checkpoint_best.pt` continues at the stored epoch and *extends* `training.epochs` (epochs=1 from a 3-epoch checkpoint runs two epochs).
- Local training datasets: `parquet-dataset-loader` resolves splits for a local dir only for **flat, split-prefixed files** (`train-0000x-of-N.parquet`, `validation-...`) at the top level; `data/train/` sub-folders collapse into one split (silent train/val leakage).

## Field notes (L4 specialist + routing session, Dec 2026)
- `colab exec` sometimes **hangs before the code reaches the kernel** (kernel stays IDLE, local process never returns). Wrap every short call: print a marker first, run under `timeout 90`, retry if the marker is missing. The long training call is the exception: no `timeout 90`, and confirm the job never started before retrying it.
- A second `colab new` while one GPU session is active answered "Allocation refused (precondition failed)" for both L4 and T4: plan for one VM and queue work on it.
- Random-access reads of a Hub parquet dataset from many threads **thrash the row-group cache** (17 GB pulled for a 6.6 GB set, GPU at 0 %). `snapshot_download` once, move the shards to a flat directory (`cross_test-*.parquet`) and point `data.dataset_name` at it (`scripts/probe_cache.py --data-dir`).
- A killed job can leave a truncated `.npz`/`.pt` that "skip if exists" logic treats as done: write to a temp name and `os.replace`.
- L4 throughput (512 px, bf16): DINOv3 ViT-L + LoRA on all blocks ≈ 11 img/s (batch 12, 11 GB); frozen ViT-L ≈ 26; DINOv2 ViT-B + LoRA ≈ 29. FOCAL v5 inference ≈ 1 img/s (FP8, batch 4, 12 GB).
- On a headless box the file keyring asks for its password on **every** `colab` command, which looks like a hang or an OAuth login prompt. Ask the user for it and pipe it on stdin (`echo "$KEYRING_PW" | colab sessions`), pass code with `exec -f file.py` (stdin is taken), and never write the password into the repo. If the user wants it gone, switch to `keyrings.alt.file.PlaintextKeyring` in `~/.config/python_keyring/keyringrc.cfg` (copy the token across first; say that it is then stored unencrypted).
- `sid-cross-eval` detaches into the background by default: scripted jobs need `--no-detach`, or the log captured by the caller holds only the "running in background" banner.
- A job started detached (`Popen(..., start_new_session=True)`) leaves the kernel IDLE, and an idle runtime can be reclaimed while the job is still running (lost at ~50 min, `colab download` polling did not count). For long jobs run a **blocking** cell (`subprocess.run(...)` in a locally backgrounded `colab exec --timeout <job length>`), so the kernel stays BUSY, and upload each result to HF as soon as it exists.
- `colab download` keeps working when `colab exec` answers `Connection was lost`: poll logs that way.

## Field notes (T4 ViT-L training session, Dec 2026)
- A standard T4 VM has **12 GB RAM, 2 vCPUs, 15 GB VRAM** and no swap (`swapon` is not permitted). DataLoader workers
  that each hold one parquet row group per source get killed: open with `pq.ParquetFile(path, buffer_size=1 << 20,
  pre_buffer=False)`, use small `iter_batches`, 1-2 workers, and keep cached validation tensors in half precision.
- No native bf16 on T4: use fp16 with a `GradScaler`.
- A small job runner (run `/content/job_*.sh` in name order inside one blocking `exec` cell, write `<job>.done`)
  lets you queue, replace and resume work on a running VM with `colab upload`.
- `pkill -f <pattern>` over `colab ssh` also matches the ssh shell itself: find PIDs with `ps | awk` in an uploaded
  script, and kill a restart wrapper before the process it restarts.
- Never put a token on a `colab ssh` command line (a killed shell echoes the whole line): upload it to
  `/root/.cache/huggingface/token`.

## Field notes (T4 AutoSplice evaluation session, Dec 2026)
- L4 answered 503 for ~40 min over 8 tries; a T4 was free at once. Queue jobs that also fit a T4 (12 GB RAM, 2 vCPUs).
- T4, fp16, img/s: `dino_hook` at 768 px 2.0, DINOv3 specialist at 768 px 5.3 (flip TTA 2.7), FOCAL v5 0.9.
- `sid-cross-eval --samples-per-dataset N` on a dataset **without a `dataset` column** (AutoSplice) keeps N images in
  total, not the whole set. Leave the flag out there (`probe_cache.py`: `--per-dataset 100000 --dev-per-dataset 0`).
- To score a new set with routers fitted on MVSS-v1, copy the MVSS-v1 `gt_dev.npz` / `prob_*_dev.npz` next to the new
  set's `*_eval.npz` and run `probe_fuse.py` there.
- `sid-cross-eval` rebuilds a model from the checkpoint's embedded config: `--override` cannot set `input_size`. Save a
  checkpoint copy with it recorded.

## Field notes (L4 zoom / clean-image session, Dec 2026)
- While a blocking job-runner cell holds the kernel, any other `colab exec` just waits behind it. Manage the VM with
  `colab upload` (scripts, new job files) and `colab download` (logs, results), which bypass the kernel. Start a
  background `nvidia-smi --query-gpu=... -l 30 > gpu.csv &` from a job to see utilization.
- A queued job that needs files from an earlier step should check them first: one missing cached map failed two jobs,
  and only a later queued job (not the running one) could be fixed without restarting.
- Cached probe maps are not the same set for every split: `up768tta` exists for dev only (PR 46 repo); the eval copy
  is in `KhangTruong/zoom-specialist` under `evaluation/probes/`.

## Field notes (local-statistics session, 26 Dec 2026)
- L4 and A100 answered 503 for about 100 minutes, G4 too, H100 was rejected (no entitlement); `--gpu T4 --high-mem`
  (8 vCPUs) worked at the first try. Fall back to it early.
- A long blocking `colab exec` can end locally with `Connection was lost` while the kernel keeps running the cell.
  Check the VM (`colab download` of the log, `colab usage`) before restarting anything; watch jobs through files on the
  VM, not through the local runner's output.
- The first `exec` after `new` can also fail that way before the code starts: confirm nothing ran, then retry.
- `colab ssh` without `~/.ssh/id_*`: make a throwaway key (`ssh-keygen -t ed25519 -N '' -f <scratch>/vmkey`) and pass
  `-i`. It works while the kernel is busy, so it can stop a job inside a blocking runner.
- `hf download` needs one `--include` per pattern; further bare values are read as file names and the include is dropped.

## Field notes (face-protocol session, 28-29 Dec 2026)
- A second T4 session was refused while one was active (`Allocation refused (precondition failed)`): plan one runtime.
  It stayed up for 13 hours with a job queue running.
- Queue pattern that worked: one blocking `colab exec --timeout 0` running a small runner that does `git pull`, picks
  the lowest-named `*.sh` in `/content/jobs` without a `.done`/`.fail` marker and repeats. Add, rename or re-arm jobs
  from outside; a `STOP` file ends it.
- A job that waits for a prep step by reading its log must not see the **previous** run's `Traceback`: truncate the log
  before restarting the prep, or the waiting jobs fail within seconds.
- Parallel setup scripts collide on the apt lock: pass `-o DPkg::Lock::Timeout=900`.
- Zenodo gave about 3 MB/s per connection (fetch parts in parallel) and an interrupted `aria2c` left a truncated zip:
  check each size against the record's API before unzipping.
- A large `.tar.gz` can be sampled without storing it: stream it with `tarfile` mode `r|gz` and keep every n-th member.
- T4 throughput, ViT-L + LoRA fine-tune: 9.5 img/s at 384 px (batch 16), 4.9 img/s at 512 px (batch 12).

## Field notes (Dolos adapter session, 29 Dec 2026)
- A100 and L4 answered 503 for 20 minutes; `--gpu T4 --high-mem` worked (2.17 units/h). ViT-L + LoRA at 384 px,
  batch 16: 11 img/s, 25 min per 900-step run; one runtime ran a 14-hour job queue.
- Save only the trainable tensors after each run (a few MB): later rescoring (other blends, other splits) then needs no
  retraining.

## Field notes (lost calibration run, 31 Dec 2026)
- `colab exec --timeout N` gives up after N seconds of **silence**; the runtime was released about 25 min later with
  the job unfinished. Print a heartbeat from the blocking cell (or use `--timeout 0`), and upload results in small
  parts as they are produced, never only at the end.
- A watcher must also end when the runtime is gone: `colab download` then fails on every try, so a loop waiting for
  `DONE` or `Traceback` spins silently (13 hours here). Check `colab sessions` in the loop and put a deadline on it.

