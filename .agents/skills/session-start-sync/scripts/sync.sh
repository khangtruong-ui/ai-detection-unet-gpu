#!/usr/bin/env bash
# Session-start sync: (1) keep main current, (2) check out an open PR if there is one,
# (3) make sure Claude Code and Antigravity share the same skills dir.
# Never discards work: refuses to switch branches when the tree is dirty.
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

if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  say "working tree has uncommitted changes on '$cur'; NOT switching/pulling. Commit or stash first."
  exit 0
fi

# 1. main behind origin/main -> fast-forward and switch to it
read -r ahead behind < <(git rev-list --left-right --count main...origin/main)
if [ "$behind" -gt 0 ] && [ "$ahead" -eq 0 ]; then
  say "main is $behind commit(s) behind origin/main: pulling and switching to main"
  git switch main --quiet && git pull --ff-only --quiet && cur=main
elif [ "$behind" -gt 0 ]; then
  say "main has diverged from origin/main (ahead $ahead, behind $behind): resolve manually"
fi

# 2. open PR -> check it out (mine first; several -> list and let the user choose)
mine=$(gh pr list --state open --author "@me" --json number,headRefName,title 2>/dev/null)
n=$(printf '%s' "${mine:-[]}" | python3 -c 'import sys,json;print(len(json.load(sys.stdin)))' 2>/dev/null || echo 0)
if [ "$n" = "0" ]; then
  all=$(gh pr list --state open --json number,headRefName,title,author 2>/dev/null)
  say "no open PR of yours; open PRs: ${all:-none}"
elif [ "$n" = "1" ]; then
  num=$(printf '%s' "$mine" | python3 -c 'import sys,json;print(json.load(sys.stdin)[0]["number"])')
  say "open PR #$num found: checking it out"
  gh pr checkout "$num" >/dev/null && git pull --ff-only --quiet 2>/dev/null
else
  say "several open PRs of yours; ask the user which to continue:"
  printf '%s\n' "$mine"
fi
say "now on: $(git branch --show-current) @ $(git rev-parse --short HEAD)"
