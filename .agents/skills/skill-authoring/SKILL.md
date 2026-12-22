---
name: skill-authoring
description: >-
  Write or update workspace skills while coding and ship them in the same pull
  request. Use when a task teaches something reusable (a working command, a
  pitfall, a repeatable procedure), or when asked to add or change a skill.
---

# Writing Skills While You Code

Agents may add new skills on their own during any task. No separate permission is needed; the
skill is reviewed with the PR that carries it.

## When
Write one when a future session would otherwise have to rediscover it: a multi-step procedure,
an environment quirk, a failure and its fix. Do **not** write one for a one-off detail, or for
what the code, `docs/` or AGENTS.md already say.

**Update before creating**: check `.agents/skills/` first and extend the closest skill (for a
small finding, a "Field notes" bullet is enough).

## How
1. Create `.agents/skills/<kebab-name>/SKILL.md` with `name` (same as the folder) and a
   `description` that says what it does and **when to use it** (agents pick skills by this text).
2. Keep it short: steps, exact commands, pitfalls. Put reusable scripts in `<skill>/scripts/`.
3. Only record what you actually ran or checked; mark anything unverified as such.
4. No tokens, credentials, emails or other personal data.
5. Keep it agent-neutral (plain Markdown). Never replace the `.claude/skills` symlink.
6. Add a line for a new skill to the "Workspace Skills" block in AGENTS.md.

## Ship it with the PR
- Commit on the task's branch, never directly on `main`; a separate `docs(skills): ...` commit
  keeps review easy.
- Push to the branch's existing PR if there is one; otherwise it goes in the PR you open for the
  task (`testing-and-pr-workflow`). A skill-only change gets its own `docs/...` branch and PR.
- Mention the added or changed skills in the PR description.
- Push before any cloud instance shutdown, so the lesson is not lost with the VM.

A new skill is picked up by a fresh session; tell the user if they need it immediately.
