---
name: session-start-sync
description: >-
  Run FIRST at the start of every work session in ai-detection-unet-gpu: bring
  main up to date with origin/main (pull and switch if outdated), check out the
  open PR if one exists, and verify the skills directory is shared between
  Claude Code and Antigravity. Also defines the shared-skills editing rule.
---

# Session Start Sync

## 1. At the beginning of work (before editing anything)
```bash
.agents/skills/session-start-sync/scripts/sync.sh
```
What it does, in order:
1. Fetches `origin`. If local `main` is behind `origin/main` (and not diverged) it **pulls (ff-only) and switches to `main`**.
2. If an **open PR** authored by the user exists, it **checks out that PR's branch** (`gh pr checkout`) and fast-forwards it. With several open PRs it lists them: ask the user which to continue. With none, you stay on the current branch (the script switches to `main` only when local `main` was behind); check which branch you are on and create a `feat|fix|research|docs/...` branch before committing (never commit to `main`).
3. Verifies `.claude/skills -> ../.agents/skills` and restores the symlink if missing.

It refuses to switch/pull when the tree has uncommitted changes (reports instead). Resolve that first (commit or stash), then rerun.
Afterwards continue on the checked-out PR branch: **push to it and update that PR instead of opening a new one** (see `testing-and-pr-workflow`).

## 2. Shared skills rule (Claude Code and Antigravity see the same files)
- The **only** copy of each skill is `.agents/skills/<name>/SKILL.md`. `.claude/skills` is a symlink to it, so an edit by either agent is instantly visible to the other.
- Add or update skills by writing into `.agents/skills/` (writing via `.claude/skills/` also works, as it resolves to the same files). **Never** replace the symlink with a copied directory.
- When a task teaches you something reusable (a command that worked, a pitfall), update the relevant skill in the same PR; list new skills in the AGENTS.md "Workspace Skills" block. Full rules: `skill-authoring`.
- New/changed skills are loaded by a fresh session; tell the user to restart if they need them immediately.
- Skills must stay agent-neutral: plain Markdown + `name`/`description` frontmatter, no tool names specific to one agent.
