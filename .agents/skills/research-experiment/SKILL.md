---
name: research-experiment
description: >-
  End-to-end research and experimentation workflow for ai-detection-unet-gpu.
  Use when conducting ML research against a baseline, paper, or existing PR,
  diagnosing forgetting or learnability, managing a 5-10 hour training budget,
  running cross-evaluation, reporting findings in a PR, or gracefully shutting
  down a Colab/Kaggle GPU instance at the end of a run.
---

# Research & Experimentation Workflow

Follow this structured loop whenever conducting model, loss, adaptation, or training research in `ai-detection-unet-gpu`.

## 1. Scope & Time Budget Allocation (Typically 5–10 Hours)

Before launching long runs, inspect the target baseline (config, checkpoint, paper, or existing PR) and divide the wall-clock budget intentionally:

1. **Setup & Baseline Verification (~10–15%)**: Verify GPU health, `nvidia-smi`, dataset access, and baseline metrics (or confirm published baseline numbers from `docs/` / PR history).
2. **Fast Diagnostic & Small-Scale Probes (~25–35%)**: Validate hypotheses on smaller data/step budgets before committing to full training.
3. **Full Training of Winning Method(s) (~35–45%)**: Scale up only once small experiments confirm real signal.
4. **Cross-Evaluation & Verification (~10–15%)**: Run standardized cross-dataset benchmarks (`sid-cross-eval`) under identical settings for baseline and candidate.
5. **Reporting, Sync & Shutdown (~5%)**: Commit clean code/configs/docs, update or open PR, sync checkpoints if needed, and schedule delayed instance shutdown.

## 2. Small Experiments & Learnability Diagnostics

- **Test hypotheses small first**: Use reduced epochs/steps, subsampled splits, or focused ablations to compare candidate mechanisms quickly.
- **Allow enough steps for learnability**: Some architectures, adapters, contrastive losses, or anti-forgetting setups **only begin showing learnability after a few hundred steps**. Do NOT abandon a hypothesis after 10–50 flat steps; run a few hundred steps and inspect gradient flow, logit distributions, foreground ratio, and validation IoU/Dice trends.
- **Diagnose collapse / non-learning early**:
  - Enable `nn-toolbox` debug / learnability diagnostics when loss plateaus or masks collapse to all-0 or all-1.
  - Check input normalization (`data.normalize: false` vs. ImageNet normalization—many forensic models like FOCAL expect unnormalized `[0, 1]` inputs or custom normalization).
  - Verify whether pretrained weights actually loaded (`allow_random_init: false` where expected) and whether frozen vs. trainable parameter groups match the design.
- **Combating catastrophic forgetting**: When adapting pretrained forensic models (e.g., FOCAL, DetectiveSAMv2, MaskCLIP) to a single domain (like CASIA-v2.0), evaluate both in-domain validation and out-of-domain cross-eval early. Techniques proven in this repo include PEFT/LoRA, small bounded residual adapters, L2-SP anchor regularization, WiSE-FT weight interpolation, and balanced domain sampling.

## 3. Scaling Up & Stopping Criteria

- Promote a method to full training only when small-scale probes show clear, repeatable gains over the baseline without severe cross-domain degradation.
- Monitor live GPU utilization during full training (see `.agents/skills/gpu-ops-and-debugging/SKILL.md`) so hours are not wasted on 0%/100% I/O stalls.
- **When to stop iterating**: Stop researching and transition to final cross-evaluation + PR reporting only when you are **reasonably confident the method delivers a verified improvement** over the baseline (or when remaining time budget must be reserved for cross-eval, tests, and reporting).

## 4. Standardized Cross-Evaluation

Always evaluate baseline and candidate checkpoints with identical evaluation configs, sample caps, precision, and post-processing settings:

```bash
# Example: MVSS-v1 cross-dataset protocol
sid-cross-eval \
  --cross-configs configs/cross-eval/MVSS-v1-protocol.yaml \
  --checkpoints outputs/RUN/<experiment>/checkpoints/checkpoint_best.pt \
  --samples-per-dataset 120
```

- For direct evaluation of pretrained experts without `--checkpoint`, pass `--model-configs <config_or_dir>`.
- If evaluating on dual-GPU Kaggle instances, confirm `--data-parallel` is active (or check both GPUs are utilized).
- Sync valuable checkpoints to Hugging Face Hub via `sid-push` when requested or part of the experiment workflow.

## 5. Reporting Results in the PR

Check whether a PR already exists for the current branch (`gh pr list --head "$(git branch --show-current)"`); **reuse and update the existing PR** if one exists. Include in the PR description (and optionally a markdown report in `docs/`):

- **Hypothesis & Motivation**: What failure mode or baseline limitation was targeted.
- **Changes Summary**: Architectural, loss, data, or config changes (with exact config paths).
- **Experimental Progression**: Brief table of small-scale probes / ablations (including negative results so future agents do not repeat dead ends).
- **Main Benchmark Table**: Side-by-side baseline vs. new method metrics (overall IoU, Dice/F1, AUROC, plus per-dataset breakdown on MVSS-v1-protocol).
- **Exact Reproduction Commands**: Training, cross-evaluation, and test commands.
- **Upstream Bugs Encountered**: Any third-party workarounds or links to PRs opened on owner-owned repos (`khangtruong-ui/*`).

## 6. Graceful Delayed Instance Shutdown (Cloud GPU Sessions)

When finishing an autonomous cloud GPU research session that requires shutting down the compute instance:

1. **Verify completion FIRST**:
   - All code, configs, tests, and docs are committed and pushed to the remote branch.
   - The PR is created or updated with the complete report.
   - Any checkpoints meant to be preserved are uploaded (`sid-push`).
2. **Sleep 60 seconds BEFORE shutdown**: Always run a 1-minute delay in a detached background process right before your final response so the agent has enough time to finish generating and sending its final answer before the runtime terminates.

### Google Colab Shutdown
```bash
nohup bash -c 'sleep 60 && python -c "from google.colab import runtime; runtime.unassign()"' >/dev/null 2>&1 &
```

### Kaggle Shutdown
> **Important**: Agents often cannot reliably tell whether a remote SSH session is running on a Kaggle instance (environment variables like `KAGGLE_KERNEL_RUN_TYPE` may be absent in SSH shells), **but cloud GPU research sessions have a high chance of being on Kaggle**.

Check for `kaggle-ssh-blocker` and schedule the delayed stop:
```bash
if command -v kaggle-ssh-blocker >/dev/null 2>&1; then
  nohup bash -c 'sleep 60 && kaggle-ssh-blocker --stop' >/dev/null 2>&1 &
elif python -c "import google.colab" >/dev/null 2>&1; then
  nohup bash -c 'sleep 60 && python -c "from google.colab import runtime; runtime.unassign()"' >/dev/null 2>&1 &
fi
```

Never trigger instance shutdown unless concluding a cloud GPU session where shutdown is appropriate or requested, and never trigger it before `git push` and PR updates have succeeded.
