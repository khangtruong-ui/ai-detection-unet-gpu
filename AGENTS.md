# AGENTS.md — AI Agent Guide for `ai-detection-unet-gpu` (`sid-unet`)

This document provides repository context, operating rules, workflows, and hardware/research strategies for AI coding and research agents working in **`khangtruong-ui/ai-detection-unet-gpu`** (`sid-unet`).

> **Workspace Skills**: Detailed step-by-step runbooks live under `.agents/skills/`:
> - `.agents/skills/research-experiment/SKILL.md` — Autonomous research loop, time-budgeting (5–10h), learnability probes, Hugging Face checkpoint repo creation & sync, cross-eval, PR reporting, and delayed cloud instance shutdown (Colab / Kaggle).
> - `.agents/skills/gpu-ops-and-debugging/SKILL.md` — Kaggle/Colab GPU setup (`nvidia-smi` fix), monitoring & fixing erratic 0%/100% GPU utilization, multi-GPU DDP/DataParallel, and precision gotchas.
> - `.agents/skills/research-brainstorm/SKILL.md` — When a research path stalls: diagnose where the error is, propose varied directions with kill tests, open a docs-only draft PR.
> - `.agents/skills/testing-and-pr-workflow/SKILL.md` — Long-running test management (4–5 min/test, timeouts, hang triage), PR reuse policy, adding dependencies, and owner-owned vs. third-party upstream bug handling.
> - `.agents/skills/model-and-dataflow-dev/SKILL.md` — Integrating models from papers and modifying dataset/data-flow pipelines.
> - `.agents/skills/session-start-sync/SKILL.md` — **Run first every session**: pull outdated `main`, check out the open PR, keep skills shared between agents (`scripts/sync.sh`).
> - `.agents/skills/controller-machine-guard/SKILL.md` — The host VM is for coding only: what may run on it, plus disk/RAM and remote quotas; `scripts/status.sh`.
> - `.agents/skills/colab-gpu-ops/SKILL.md` — Drive Colab GPU runtimes with the `colab` CLI (login, run, usage, stop).
> - `.agents/skills/kaggle-ops/SKILL.md` — Kaggle quota, kernels on GPU, datasets and models via the `kaggle` CLI.
> - `.agents/skills/hf-hub-ops/SKILL.md` — Hugging Face `hf` CLI: login, repos, upload/download, credits, cache cleanup.
> - `.agents/skills/gpu-capacity-wait/SKILL.md` — Crowded Colab/Kaggle runtimes: prepare first, retry safely, queue enough useful work per session.
> - `.agents/skills/skill-authoring/SKILL.md` — Agents write or update skills while coding and push them with the PR.
> - `.agents/skills/research-intelligence/SKILL.md` — Discover research opportunities across papers, repos, issues, and adjacent fields (inference-only by default, verified citations/dates).
> - `.agents/skills/paper-code-investigation/SKILL.md` — Verify papers against official code, forks, commit history, weights, licenses, provenance, and omitted details.
> - `.agents/skills/hypothesis-generation/SKILL.md` — Generate multiple competing, falsifiable hypotheses (including artifact/null rivals) from evidence and contradictions.
> - `.agents/skills/experimental-design/SKILL.md` — Design cost-tiered experiments (CPU/synthetic before GPU) with controls, baselines, ablations, and approval gates.
> - `.agents/skills/benchmark-audit/SKILL.md` — Audit dataset integrity, leakage, preprocessing, metrics, empty-mask handling, threshold sensitivity, and authentic-image FPR.
> - `.agents/skills/failure-analysis/SKILL.md` — Convert misses, FPs/FNs, boundary errors, and classical-transform sensitivity into structured failure taxonomies and tests.
>
> **Compatibility**: `.claude/skills` is a symlink to `.agents/skills`, so Claude Code (which reads `.claude/skills/`) and Antigravity share one copy. Add new skills under `.agents/skills/` only. Any agent that updates a skill updates it for both.

---

## 0. Where Code Runs (read this first)

The owner's agent sessions run on a **small GCP VM that is for coding only, not for execution** (about 2 GB RAM, 2 vCPUs, 15 GB disk, no swap, no GPU). This rule overrides any instruction below or in a skill to run, test or analyse something "locally".

- **On the VM**: read and edit code; `git` / `gh`; drive Colab, Kaggle and Hugging Face from their CLIs; download small files (logs, JSON metrics, reports); static checks such as `python -m py_compile` and `bash -n`.
- **Not on the VM**, not even on CPU: installing `torch` or this project, `pytest`, `sid-*` training, inference or evaluation, analysis of cached probability maps, dataset or checkpoint downloads.
- **Run those on a Colab or Kaggle runtime.** A CPU-only runtime is enough for CPU work, so do not spend GPU quota on it. If no runtime is available, say the step was not run; do not fall back to the VM.
- **Two different machines to release**:
  - A *remote runtime* (Colab, Kaggle, Vast.ai): release it once its jobs finish and the results are saved. Section 5 "Delayed Instance Shutdown" is about these only.
  - The *host VM*: powering it off follows the owner's user-level instruction on that machine, not this repo. When the owner says "don't shut down the instance", they mean this VM; still release the remote runtimes.

Somewhere else (your own clone on a larger machine, or inside a Colab/Kaggle runtime), these limits do not apply.

---

## 1. Repository Overview

`sid-unet` is a config-driven PyTorch framework for AI-generated and tampered image localization (binary segmentation) and 3-class classification (`0: Real`, `1: Fully AI`, `2: Partially AI / Tampered`).

- **Repository Owner**: `khangtruong-ui` (GitHub) / `KhangTruong` (Hugging Face Hub).
- **Owner-Maintained Dependencies** (editable via PR — see [Section 4](#4-external-vs-owner-owned-dependency-bugs)):
  - `parquet-dataset-loader` (`https://github.com/khangtruong-ui/parquet-dataset-loader`)
  - `nn-toolbox` (`https://github.com/khangtruong-ui/nn-toolbox`)
  - `sam3-distil` (`https://github.com/khangtruong-ui/sam3-distil`)

### Key Directory Layout

| Path | Purpose |
| :--- | :--- |
| `sid_unet/models/` | All model architectures (`unet.py` contains `build_model()`, `__init__.py` exports public classes). |
| `sid_unet/dataset/` | Data loading (`loader.py`, `PDLDataLoader`, `CUDAPrefetcher`), mask synthesis (`mask_utils.py`), transforms (`transforms.py`). |
| `sid_unet/training/` | `trainer.py` (DDP, AMP, grad accum, checkpointing, OOM recovery), `bootstrapping.py`, `hard_mining.py`, `callbacks.py`. |
| `sid_unet/losses/` | Segmentation & auxiliary losses (`bce.py`, `dice.py`, `focal.py`, `combined.py`, `auxiliary.py`). |
| `sid_unet/metrics/` | `segmentation.py` (IoU, Dice/F1, O(1) AUROC), `classification.py`, `confidence.py`. |
| `sid_unet/utils/` | Config (`config.py`), distributed (`distributed.py`), precision (`precision.py`), memory (`memory.py`), checkpointing (`checkpoint.py`), network/GPU telemetry (`network.py`), reporting (`report.py`). |
| `sid_unet/cache/` | Latent/feature caching to Parquet & Hugging Face Hub (`sid-cache`). |
| `configs/experiments/` | Per-architecture training YAML configs (see `configs/experiments/README.md`). |
| `configs/cross-eval/` | Standardized cross-dataset benchmarks, notably `MVSS-v1-protocol.yaml` (`KhangTruong/Tampered-Images-Combined-Dataset-Fake`). |
| `docs/` | Architecture notes, forensic audit reports, optimization logs, and requirement specs. |
| `tests/` | Pytest unit and integration suites (`conftest.py` handles GPU cache cleanup and OOM retry hooks). |

### Core CLI Entrypoints (`pyproject.toml`)

- **Training & Eval**: `sid-train`, `sid-eval`, `sid-cross-eval`, `sid-predict`, `sid-illu`
- **Hugging Face Checkpoints & Cache**: `sid-push`, `sid-pull`, `sid-checkpoint`, `sid-cache` / `sid-dataset-cache`
- **Utilities & Process Control**: `sid-copy-config`, `sid-check-8bit`, `sid-tui` / `sid-top`, `sid-tail`, `sid-kill`

---

## 2. Common Tasks

Agents on this repository commonly handle:

1. **Research & Score Improvement**: Improve localization/detection metrics against a baseline, an integrated paper, or an existing PR; diagnose/fix catastrophic forgetting, cross-domain generalization failure, or poor learnability; checkpoint winning runs to Hugging Face Hub; validate via cross-evaluation (`sid-cross-eval`).
2. **Bug Fixes**: Reproduce and fix bugs in training, evaluation, DDP/DataParallel, mixed precision (`fp16`/`bf16`/`fp8`), checkpoint resumption, or data loading, accompanied by regression tests.
3. **Feature Development**: Add CLI capabilities, training utilities, post-processing options, checkpoint sync features, or config options.
4. **Data Flow Modifications**: Add filtering conditions, balanced domain sampling, custom dataset adapters, mask synthesis rules, augmentations, or caching paths in `sid_unet/dataset/`.
5. **Paper Model Integration**: Implement new architectures from papers under `sid_unet/models/`, register them in `build_model()` (`sid_unet/models/unet.py`) and `sid_unet/models/__init__.py`, add YAML configs in `configs/experiments/`, add optional dependencies in `pyproject.toml`, ensure pretrained weights load properly (no silent random init when pretrained weights are expected), document in `docs/` and `configs/experiments/README.md`, and add tests.

---

## 3. Common Sub-Tasks & Engineering Standards

### Pull Requests & Branch Hygiene
- Work on a dedicated branch (`feat/...`, `fix/...`, `research/...`, `docs/...`) unless the user explicitly asks to push directly to `main`.
- **Reuse existing PRs**: Before opening a new PR, always check whether the current branch already has an open PR (`gh pr list --head "$(git branch --show-current)"` or `gh pr view`). **If a PR already exists for the current branch, push to that branch and update the existing PR instead of opening a duplicate.**
- Keep PR descriptions thorough: include root cause or motivation, architecture/data changes, exact commands run, test results, metric tables (baseline vs. new), Hugging Face checkpoint repo links (when applicable), and any upstream bug reports.
- Never commit large temporary outputs, checkpoints (`*.pt`, `*.pth`), logs, or ad-hoc root-level JSON dumps to Git (use Hugging Face Hub for checkpoints).

### Testing Discipline & Timeout Management
- **Run tests on a remote runtime, never on the host VM** ([Section 0](#0-where-code-runs-read-this-first)).
- **Tests commonly run for 4–5 minutes each.** `pyproject.toml` configures `pytest-timeout` with `timeout = 240` (`addopts = "-v --tb=short --timeout=240"`).
- Run targeted test files first (e.g., `pytest tests/test_<area>.py`) before running broader suites, and configure tool/shell timeouts generously enough to accommodate 4–5 minute tests.
- **Time out long-hanging tests**: If a test hangs beyond a reasonable bound (e.g., DataLoader worker deadlock, stalled Hugging Face download, CUDA/NCCL lockup, or missing mock), kill/time it out explicitly (e.g., `pytest --timeout=300 ...` or `timeout 600 pytest ...`), inspect where it stalled, and fix the hang or missing mock rather than waiting indefinitely.
- Always write tests for new features, models, data-flow conditions, and bug fixes (regression tests). Prefer lightweight synthetic tensors/mocked weights in unit tests so tests remain deterministic and fast where possible.

### Adding New Dependencies
- Register new dependencies in `pyproject.toml`:
  - Core requirements in `[project].dependencies`, or architecture-specific extras in `[project.optional-dependencies]` (and mirror into the `all` extra when appropriate).
  - Git-sourced packages should also be declared under `[tool.uv.sources]`.
- Guard optional heavy imports lazily (inside constructors/functions or `try/except ImportError`) so unrelated models, CLIs, and tests continue to work without every optional extra installed.

---

## 4. External vs. Owner-Owned Dependency Bugs

When a bug originates inside a dependency rather than directly inside `ai-detection-unet-gpu`, follow this strict rule based on repository ownership:

1. **Third-party / remote repo NOT owned by `khangtruong-ui`** (not editable by the owner):
   - Document the upstream bug clearly in the `ai-detection-unet-gpu` PR (package name, version, root cause, stack trace, and mitigation).
   - Fix, guard against, or work around the issue inside `ai-detection-unet-gpu` (with a regression test).
2. **Owner-owned repo under `khangtruong-ui/`** (e.g., `nn-toolbox`, `parquet-dataset-loader`, `sam3-distil`):
   - **Clone that dependency repository** to a separate directory outside this repo (e.g., `/tmp/<dep-name>` or `../<dep-name>`).
   - Create a fix branch, implement the fix with tests, verify it against `ai-detection-unet-gpu`, and **open a PR on that dependency repository**.
   - Reference the upstream PR URL in the `ai-detection-unet-gpu` PR (and vice versa).

---

## 5. Research Workflow & Hugging Face Checkpointing

See `.agents/skills/research-experiment/SKILL.md` for the full runbook.

### Time Budget & Iteration Strategy
- **Anchor to a Reference**: Research is typically benchmarked against a baseline config, an integrated paper, or an existing PR (e.g., fixing catastrophic forgetting, improving learnability, or beating baseline MVSS-v1 IoU/Dice/AUROC).
- **Respect the Time Budget (Typically 5–10 Hours)**: Budget time explicitly across:
  1. Environment check & baseline verification
  2. Fast diagnostic / small-scale hypothesis experiments
  3. Full training of the winning candidate(s) with Hugging Face checkpointing
  4. Standardized cross-evaluation (`sid-cross-eval`, e.g., `configs/cross-eval/MVSS-v1-protocol.yaml`)
  5. Cleanup, checkpoint sync (`sid-push`), PR report, and graceful shutdown
- **Start Small, but Don't Quit Too Early**:
  - Test hypotheses with smaller/shorter runs first before committing hours to full training.
  - **Important**: Some methods only exhibit learnability after **a few hundred steps**. Do not discard a promising idea after only 10–50 steps; run enough steps to observe genuine gradient/metric movement (and use `nn-toolbox` / debug diagnostics when diagnosing flat loss or collapsed predictions).
- **Scale Up & Stopping Criterion**:
  - Once smaller runs validate the hypothesis, train the full configuration.
  - Only stop iterating and declare completion when you are reasonably confident the method yields a real, reproducible improvement (or when remaining time must be reserved for cross-eval and reporting).

### Hugging Face Hub Checkpointing (Allowed for Research)
- **Creating HF Repos Is Allowed**: For most research experiments, you are explicitly allowed to **create a Hugging Face Hub model repository** under the owner's namespace (`KhangTruong/<experiment-name>`) to store checkpoints, logs, and resume state—especially critical on ephemeral cloud GPU instances (Kaggle/Colab/Vast.ai).
- **During Training**: Pass `--hf-repo KhangTruong/<experiment-name> --push-to-hub` to `sid-train` (automatically creates the repo if missing, syncs checkpoints, and supports auto-resumption via `--resume-repo`).
- **Post-Run / Manual Sync**: Use `sid-push --repo KhangTruong/<experiment-name> --dir <output_dir>` to upload `checkpoint_best.pt` / `checkpoint_latest.pt`, and `sid-pull --repo KhangTruong/<experiment-name>` to retrieve checkpoints later.
- **Document the Repo**: Always record the Hugging Face repository ID/URL and checkpoint filename in the PR description so results are reproducible.

### Cross-Evaluation & PR Reporting
- Run `sid-cross-eval` comparing baseline vs. new method on identical splits/settings, and report full per-dataset tables, ablations, negative results, Hugging Face checkpoint repo links, and reproduction commands in the PR.

### Delayed Instance Shutdown (Cloud GPU Sessions)
- When concluding an autonomous cloud GPU session and shutting down the instance, **always push all Git commits, update the PR, and finish Hugging Face checkpoint sync (`sid-push`) FIRST**.
- **Sleep for 1 minute (`sleep 60`) in a detached background process BEFORE triggering shutdown** so the agent has enough time to finish generating and delivering its final response!
- **Google Colab**:
  ```bash
  nohup bash -c 'sleep 60 && python -c "from google.colab import runtime; runtime.unassign()"' >/dev/null 2>&1 &
  ```
- **Kaggle** (note: agents often cannot reliably detect whether the host is Kaggle when env vars are stripped over SSH, but cloud GPU sessions have a high chance of running on Kaggle):
  ```bash
  nohup bash -c 'sleep 60 && kaggle-ssh-blocker --stop' >/dev/null 2>&1 &
  ```

---

## 6. Software, GPU & Hardware Operations

See `.agents/skills/gpu-ops-and-debugging/SKILL.md` for the full runbook. Key checks:

- **Kaggle Missing `nvidia-smi` Fix**: Some Kaggle instances have a working GPU but `nvidia-smi` is missing from `PATH` or NVIDIA libraries are not on `LD_LIBRARY_PATH`. Run:
  ```bash
  export PATH=/opt/bin:$PATH && export LD_LIBRARY_PATH=/usr/local/nvidia/lib64:$LD_LIBRARY_PATH
  ```
- **Monitor GPU Utilization During Runs**:
  - Periodically check GPU utilization during training and cross-evaluation (`nvidia-smi`, `nvidia-smi dmon -s u -d 2`, or `sid-tui`).
  - **Watch for erratic GPU utilization** (e.g., sharp spikes oscillating between **100% and 0%**). This typically signals a host/I/O bottleneck rather than compute saturation:
    - DataLoader / Parquet row-group stalls (`CUDAPrefetcher`, `num_workers`, `save_to_disk`, `parquet-dataset-loader`).
    - CPU-bound transforms or post-processing blocking the GPU loop.
    - Frequent `.item()` / `.cpu()` / `torch.cuda.synchronize()` barriers inside tight batch loops.
    - Multi-GPU imbalance on dual-GPU Kaggle instances (GPU 0 busy, GPU 1 idle — verify DDP or `sid-cross-eval --data-parallel`).
    - Under-sized batches (check `batch_size: -1` auto-batch-sizing where supported).
- **DDP & Precision Safety**:
  - Never lazily call `self.register_buffer(...)` on CPU inside `forward()` — register buffers in `__init__` so DDP `nccl` buffer sync does not fail with `No backend type associated with device type cpu`.
  - Respect hardware precision limits (e.g., Tesla T4 SM 7.5 lacks native `bf16`; Ampere deformable attention may require guarding cuDNN SDP/benchmark; check `sid_unet/utils/precision.py`).
