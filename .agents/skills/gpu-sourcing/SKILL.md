---
name: gpu-sourcing
description: >-
  Choose where to get a GPU (Kaggle, Modal, Colab, Hugging Face) without
  spending money: free quota first, how to check what is left, how to split a
  long job, and what needs the owner's approval. Use before starting any GPU
  job, when a source is full or out of quota, and when planning a compute budget.
---

# GPU Sourcing

**Rule: stay inside free or already-paid credit.** Anything that can create a new charge needs the owner's
explicit approval, given for that job, with an estimated cost. "Finish the research" is not approval.

## Sources
| Source | Allowance | Can it charge money? | Check |
|---|---|---|---|
| Kaggle (T4 x2) | free, weekly GPU hours (45 h seen), resets weekly | no | `kaggle quota` |
| Modal | $30 credit per month, no roll-over | **yes**, automatically past the credit | `modal billing summary` |
| Colab | prepaid compute-unit balance | no, until more units are bought | `colab usage` |
| HF ZeroGPU | a few minutes a day, Spaces only | not for training jobs | - |
| HF Jobs, Vast.ai, other rentals | none: paid per use | **yes** | owner approval only |

All three quotas at once: `.agents/skills/controller-machine-guard/scripts/status.sh`.

## Pick
1. **No GPU needed** (tests, analysis of cached maps): a CPU-only Kaggle kernel or Colab runtime. Keep Modal
   credit for GPU work.
2. **Long or unattended, fits T4 / T4 x2**: Kaggle. Free and expiring, so use it first.
3. **Short and bursty, needs a particular GPU, or Kaggle is used up / queued**: Modal. Per-second billing, no
   idle runtime to forget, up to 24 h per run.
4. **Interactive probing, many small steps on one warm runtime**, or 1-3 are unavailable: Colab.
5. None fits the remaining free quota: shrink the job (fewer steps or samples, smaller GPU), split it across
   sources with checkpoints on HF (`--push-to-hub`, `--resume-repo`), or wait for the reset. Otherwise ask.

Faster GPUs cost more per hour: take the smallest one with enough memory, and measure img/s in a short probe
before assuming a bigger one is cheaper per run.

Where credit is paid by the second (Modal), follow "Spend as little as the job allows" in `modal-gpu-ops`:
prepare data for free first, request little CPU and memory, keep little on volumes.

## Before every launch
- Other sessions active: the quotas are shared, so agree who uses what first (`resource-negotiation`).
- Estimate hours from a measured rate, and check the remaining quota on the chosen source against it.
- Leave a margin: about 10 % of Kaggle hours, $1 of Modal credit (the launcher enforces it).
- Record in the PR which source was used and roughly what it consumed.

## Never
- Buy units or credit (`colab pay`, `hf billing credits purchase-link`), add a card, or raise a spend limit.
- Use a second account to get around a quota.

Per-source commands: `kaggle-ops`, `modal-gpu-ops`, `colab-gpu-ops`, `hf-hub-ops`; waiting for a full queue:
`gpu-capacity-wait`.
