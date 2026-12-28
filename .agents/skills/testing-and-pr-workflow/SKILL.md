---
name: testing-and-pr-workflow
description: >-
  Testing, timeout management, dependency addition, upstream bug handling, and
  PR workflow for ai-detection-unet-gpu. Use when running or writing pytest
  suites, timing out hanging tests, adding packages to pyproject.toml, fixing
  bugs in owner-owned vs. third-party dependencies, or opening/updating PRs.
---

# Testing, Dependency & Pull Request Workflow

Use this runbook for everyday software engineering tasks in `ai-detection-unet-gpu`.

## 1. Running Tests & Handling Long/Hanging Tests

**Where**: on a Colab or Kaggle runtime (CPU-only is fine for CPU tests), never on the host VM (AGENTS.md §0).
Push the branch, clone it on the runtime, install there, run `pytest` there. On the VM, stop at static checks
(`python -m py_compile <files>`), and report tests you could not run remotely as not run.

- **Expected Runtime**: Many test files in `tests/` load real or heavy PyTorch pipelines and **commonly take 4–5 minutes each**.
- **Built-in Per-Test Timeout**: `pyproject.toml` sets `pytest-timeout` defaults:
  ```toml
  timeout = 240
  addopts = "-v --tb=short --timeout=240"
  ```
- **Best Practices**:
  1. Run targeted test files related to your change first before running wider suites:
     ```bash
     pytest tests/test_<target>.py
     ```
  2. Set generous shell/command timeouts when running pytest so healthy 4–5 minute tests are not prematurely cut off, while still capping runaway runs (e.g., `timeout 600 pytest tests/test_<target>.py --timeout=300`).
  3. **Explicitly time out and diagnose hanging tests**: If a test stalls past its expected runtime, kill it rather than waiting indefinitely. Common hang causes:
     - PyTorch DataLoader multiprocessing worker deadlock or unclosed `CUDAPrefetcher` thread.
     - Unmocked Hugging Face / Google Drive / HTTP download stalling on network or auth.
     - CUDA / NCCL deadlock in multi-GPU tests.
  4. If GPU VRAM fragmentation occurs between tests, `tests/conftest.py` automatically clears CUDA cache and supports `MAX_TEST_RETRIES` (defaults to `1` to prevent hang loops).

## 2. Writing New Tests

- Add unit tests for every new model, loss, dataset condition, CLI flag, or utility, and add a focused regression test for every bug fix.
- Keep unit tests fast and deterministic where possible: mock remote downloads, use small synthetic tensors (`B=2`, `H=64` or `128`), and verify shapes, gradients, config loading, edge cases, and serialization/resume behavior.

## 3. Adding New Dependencies

When a feature or paper model requires a new package:

1. Add it to `pyproject.toml`:
   - Core runtime dependencies go under `[project].dependencies`.
   - Model- or task-specific dependencies go under `[project.optional-dependencies]` in a dedicated extra AND in the `all` extra when appropriate.
   - Git-sourced dependencies must also be added under `[tool.uv.sources]`.
2. **Lazy-import optional packages** inside model constructors or helper functions (with a clear `ImportError` installation hint) so importing `sid_unet` or running unrelated tests never fails when optional extras are absent.

## 4. Handling Bugs in Remote / External Dependencies

Always determine who owns the buggy dependency repository before deciding where to fix it:

### Case A: Third-Party Repo NOT Owned by `khangtruong-ui` (Not Editable by Owner)
Examples: `torch`, `diffusers`, `transformers`, `timm`, `sam2`, `peft`, `torchao`, `huggingface_hub`, `openai/CLIP`, `datasets`.
1. Reproduce and isolate the exact upstream bug (package version, traceback, minimal trigger).
2. Implement a clean workaround, version guard, or avoidance patch inside `ai-detection-unet-gpu` (with a regression test).
3. **Report the upstream bug clearly in the PR description** (what broke upstream, why, and how this repo works around it).

### Case B: Owner-Owned Repo Under `khangtruong-ui/`
Examples: `khangtruong-ui/nn-toolbox`, `khangtruong-ui/parquet-dataset-loader`, `khangtruong-ui/sam3-distil`.
1. **Clone the dependency repo** outside this repository (e.g., `/tmp/<repo-name>` or `../<repo-name>`):
   ```bash
   git clone https://github.com/khangtruong-ui/<repo-name>.git /tmp/<repo-name>
   ```
2. Create a descriptive fix branch in that cloned repo, fix the root cause, and add/run its unit tests.
3. Verify the fix end-to-end against `ai-detection-unet-gpu` (e.g., editable install `pip install -e /tmp/<repo-name>` on the remote runtime).
4. Push the fix branch and **open a PR on that dependency repository** (or reuse an existing PR if that branch already has one).
5. Cross-link the dependency PR URL inside the `ai-detection-unet-gpu` PR description.

## 5. Opening or Updating Pull Requests

Always check for an existing PR on the current branch **before** creating a new one:

```bash
CURRENT_BRANCH="$(git branch --show-current)"
gh pr list --head "$CURRENT_BRANCH" --state open
```

- **If an open PR already exists for the current branch**: Push your commits to the same branch and update the existing PR title/body (`gh pr edit`) or post a structured update comment (`gh pr comment`). **Never open a duplicate PR.**
- **If no PR exists** (and the user did not ask to push directly to `main`): Create a clean feature/fix/research branch, push it, and open a PR with `gh pr create`.
- **Draft while unfinished, ready when finished.** Open PRs with `gh pr create --draft`. When you resume work on a ready
  PR, move it back first: `gh pr ready <n> --undo`. Run `gh pr ready <n>` only when the planned work is done: results
  written up and pushed, runtimes released, nothing still running. If you stop early, leave it draft and say what is
  left.
- **Body or comment?** The body is the **current state** (verdict, main table, what is open, what was not checked):
  rewrite it when a conclusion changes, do not append "Updated ..." sections. Use a **comment** (`gh pr comment`) for
  what belongs to a point in time: a plan with its drop rules before the runs, one batch of results, a dropped
  experiment and why, long side tables. A reader should get the verdict from the body alone.
- Before pushing, run `git status` and `git diff --stat` to ensure no stray checkpoints, logs, or ad-hoc root JSON files are staged.

## Field notes
- `gh pr edit` on this repo can print a "Projects (classic) is being deprecated" GraphQL error and **silently leave the body unchanged**. Use `gh api -X PATCH repos/<owner>/<repo>/pulls/<n> -F body=@file.md`, then read it back.
- `reports/` is in `.gitignore`: put anything that belongs in a PR under `docs/`.
