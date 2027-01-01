---
name: session-start-sync
description: >-
  Run FIRST at the start of every work session in ai-detection-unet-gpu: update
  main from origin, see the open PRs, choose the branch that fits the task, and
  verify the skills directory is shared between Claude Code and Antigravity.
  Also defines the shared-skills editing rule.
---

# Session Start Sync

## 1. At the beginning of work (before editing anything)
```bash
.agents/skills/session-start-sync/scripts/sync.sh
```
It fetches `origin`, fast-forwards local `main`, lists the open PRs and restores the `.claude/skills` symlink if
missing. It does **not** switch branches.

## 2. Choose the branch to start the plan
The agent picks the branch from the task, and says which one and why in one line:

| The task | Start on |
|---|---|
| continues or fixes an open PR | that PR's branch (`gh pr checkout <n>`, then `git pull --ff-only`) |
| builds on work that is not merged yet | a new branch off that PR's branch; say so in the new PR |
| is anything else | a new `feat|fix|research|docs/<topic>` branch off up-to-date `main` |

- An open PR is not by itself a reason to work on it.
- Never commit to `main` unless the user asks for it.
- Ask only when the choice changes what gets merged and the task does not settle it.
- Do not switch over uncommitted changes that are not yours.

Then push to that branch; if it already has an open PR, update it instead of opening another
(`testing-and-pr-workflow`).

## 3. Shared skills rule (Claude Code and Antigravity see the same files)
- The **only** copy of each skill is `.agents/skills/<name>/SKILL.md`. `.claude/skills` is a symlink to it, so an edit by either agent is instantly visible to the other.
- Add or update skills by writing into `.agents/skills/` (writing via `.claude/skills/` also works, as it resolves to the same files). **Never** replace the symlink with a copied directory.
- When a task teaches you something reusable (a command that worked, a pitfall), update the relevant skill in the same PR; list new skills in the AGENTS.md "Workspace Skills" block. Full rules: `skill-authoring`.
- New/changed skills are loaded by a fresh session; tell the user to restart if they need them immediately.
- Skills must stay agent-neutral: plain Markdown + `name`/`description` frontmatter, no tool names specific to one agent.
