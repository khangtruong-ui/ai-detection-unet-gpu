---
name: hf-hub-ops
description: >-
  Manage Hugging Face Hub resources with the `hf` CLI: login by token, create
  and list model/dataset repos, upload/download checkpoints and datasets,
  check storage and credits, and clean the local HF cache. Use for checkpoint
  sync (sid-push/sid-pull), dataset or model lookup, or HF disk/quota concerns.
---

# Hugging Face Hub Operations (`hf` CLI)

## Setup / login
`UV_NO_CACHE=1 uv tool install huggingface_hub`.
Login (human supplies the token from https://huggingface.co/settings/tokens, **write** scope for pushes):
`hf auth login --token hf_xxx --no-add-to-git-credential` (or `! hf auth login`). Token is stored in `~/.cache/huggingface/token`.
In cloud sessions use env `HF_TOKEN` instead. Check: `hf auth whoami`. Never echo the token or commit it.

## Common commands
```bash
hf repos create KhangTruong/<exp> --repo-type model [--private]
hf repos list                                         # your repos with storage info
hf upload KhangTruong/<exp> ./out/checkpoint_best.pt checkpoints/checkpoint_best.pt --commit-message "..."
hf download KhangTruong/<exp> checkpoints/checkpoint_best.pt --local-dir /tmp/ck       # or --include '*.pt'
hf download <dataset> --repo-type dataset --include 'train-0000*.parquet' --local-dir /tmp/ds
hf models ls --search <term> --limit 10     hf datasets ls --search <term> --limit 10
hf billing credits info                     # credits / quota
hf cache ls   |  hf cache prune -y  |  hf cache rm model/<id>   # reclaim controller disk
hf jobs --help                              # run compute on HF infrastructure, if the account has it
```
Project wrappers (preferred for checkpoints): `sid-push --repo KhangTruong/<exp> --dir <out>`, `sid-pull --repo ...`, `sid-train --hf-repo ... --push-to-hub`.

## Rules
- Checkpoints go to **model repos under `KhangTruong/`** (allowed by AGENTS.md); never commit `*.pt` to Git. Record repo ID + filename in the PR.
- Set `HF_HOME`/`--local-dir` under `/tmp` on the controller and delete after use; inspect size first (`hf models info`, `hf repos list`) — controller disk is ~10 GB.
- Large uploads: `hf upload` is resumable; use `--include/--exclude` instead of whole directories.
- Deleting repos/files (`hf repos delete`, `delete-files`) is irreversible: confirm with the user first.
