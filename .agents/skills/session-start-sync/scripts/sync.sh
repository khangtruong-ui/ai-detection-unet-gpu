#!/usr/bin/env bash
# Session-start sync: (1) update local main, (2) report open PRs, (3) make sure Claude Code and
# Antigravity share the same skills dir. It never switches branches: the agent picks the branch
# that fits the task (see ../SKILL.md).
set -u
cd "$(git rev-parse --show-toplevel)" || exit 1
say(){ printf '[sync] %s\n' "$*"; }

# 3. shared skills: .claude/skills must be a symlink to ../.agents/skills
if [ ! -L .claude/skills ] || [ "$(readlink .claude/skills)" != "../.agents/skills" ]; then
  if [ -e .claude/skills ] && [ ! -L .claude/skills ]; then
    say "WARNING: .claude/skills is a real directory; merge it into .agents/skills by hand, then replace it with a symlink."
  else
    mkdir -p .claude && ln -sfn ../.agents/skills .claude/skills && say "restored .claude/skills -> ../.agents/skills"
  fi
fi

git fetch origin --prune --quiet || { say "fetch failed (offline?); staying put"; exit 0; }
cur=$(git branch --show-current)

# 1. fast-forward local main
read -r ahead behind < <(git rev-list --left-right --count main...origin/main)
if [ "$behind" -gt 0 ] && [ "$ahead" -gt 0 ]; then
  say "main has diverged from origin/main (ahead $ahead, behind $behind): resolve manually"
elif [ "$behind" -gt 0 ]; then
  if [ "$cur" != main ]; then
    git fetch . origin/main:main --quiet && say "local main updated (+$behind)" || say "could not update local main"
  elif [ -z "$(git status --porcelain --untracked-files=no)" ]; then
    git merge --ff-only --quiet origin/main && say "main updated (+$behind)"
  else
    say "main is $behind behind but the tree is dirty: commit or stash, then rerun"
  fi
fi

# 2. open PRs, for the agent to choose from
say "open PRs:"
gh pr list --state open --json number,headRefName,isDraft,title \
  --template '{{range .}}  #{{.number}} {{.headRefName}}{{if .isDraft}} (draft){{end}}: {{.title}}{{"\n"}}{{else}}  none{{"\n"}}{{end}}' \
  || say "could not list PRs (gh)"

say "on: $cur @ $(git rev-parse --short HEAD). Choose the branch for this task before editing."
