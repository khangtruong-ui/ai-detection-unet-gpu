---
name: gpu-capacity-wait
description: >-
  Cope with overcrowded Colab and Kaggle GPU runtimes: prepare before asking
  for a GPU, wait and retry safely, and load each acquired session with enough
  useful work to justify the wait. Use before requesting a Colab or Kaggle GPU,
  when allocation fails with 503/capacity errors, or when a kernel stays queued.
---

# Waiting for Crowded GPU Runtimes

Free and shared GPUs are often full. Assume you may wait (L4 on Colab has taken 10-20 min), so
**get ready first, wait cheaply, then make the session count**. Commands: `colab-gpu-ops`,
`kaggle-ops`; quota checks: `controller-machine-guard`.

## 1. Prepare before requesting a GPU
- Code committed and pushed, so the VM installs exactly what you intend to run.
- One launch script that runs unattended: install, GPU check, job queue, HF sync, release.
- HF repo chosen and resume flags set (`--push-to-hub`, `--resume-repo`), token available.
- Configs and dataset IDs checked. A typo found after a 20 min wait wastes the wait.
- Quota checked (`colab usage`, `kaggle quota`) against the size of the whole queue.

## 2. Wait and retry
**Colab**: `colab new` exits 1 on failure. Run a bounded loop, detached, that launches the job as
soon as the VM exists (an allocated idle VM burns compute units):
```bash
# acquire.sh -- start with: nohup bash acquire.sh > acquire.log 2>&1 &
deadline=$(( $(date +%s) + 3600 ))
while [ "$(date +%s)" -lt "$deadline" ]; do
  if out=$(colab new -s sid --gpu L4 2>&1); then
    colab exec -s sid --env HF_TOKEN="$HF_TOKEN" --timeout "${JOB_TIMEOUT:?set to the job length in seconds}" -f launch.py && exit 0
    colab stop -s sid; exit 1                      # launch failed: release the VM
  fi
  echo "$(date) $out"
  case "$out" in
    *"rejected accelerator"*) exit 2 ;;            # HTTP 400, no entitlement: retrying is useless
    *"timed out"*) exit 3 ;;                       # may have been allocated: check `colab sessions`
  esac
  sleep 60
done
exit 4                                             # still full: report, or try another GPU type
```
`launch.py` must run the job in a blocking cell and return only when it ends (see "Long training" in `colab-gpu-ops`).

**Kaggle**: a pushed kernel may sit in `queued`. Poll `kaggle kernels status <user>/<slug>` every
few minutes. **Do not push again while it is queued** (each push is another run). Read the output
of `kernels push`: errors such as a session limit are printed there.

While waiting, do work that needs no GPU: tests, docs, the PR draft, analysis scripts.

## 3. Make the session heavy enough to be worth the wait
Once you hold a GPU, do not spend it on one tiny run. Queue **useful** work, most important first (useful means a
decision still depends on it: drop queued stages that earlier results no longer support, `experimental-design`):
1. The main training run (after a short smoke step so it fails fast).
2. Cross-eval of baseline and candidate (`sid-cross-eval`).
3. Ablations, extra seeds, threshold or post-processing sweeps.
4. A larger sample count, resolution or step budget where the research question benefits.

Rules for the queue:
- Each stage saves and pushes its own results to HF, so a killed session loses only one stage.
- A failed optional stage must not stop the later ones.
- The queue must fit the session limit and remaining quota; drop from the bottom if not.
- Keep the GPU busy (`gpu-ops-and-debugging`), then **release it when the queue is empty**.

**Never add dummy load** (busy loops, repeated no-op training, padding to look active). It burns
quota and can get the account restricted. "Heavy" means more results per session.
