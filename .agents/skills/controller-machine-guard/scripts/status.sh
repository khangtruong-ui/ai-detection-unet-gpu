#!/usr/bin/env bash
# One-shot status of the CONTROLLING machine (disk/RAM) and remote GPU quotas.
# Read-only. Safe to run often. Usage: status.sh [--clean]   (--clean = safe cache purge)
export PATH="$HOME/.local/bin:$PATH"
WARN_GB=${WARN_GB:-3}   # warn when free disk on / is below this many GB
hr(){ printf '\n== %s ==\n' "$1"; }

hr "Disk (controller)"; df -h / /tmp | awk 'NR==1||!seen[$6]++'
free_gb=$(df -BG --output=avail / | tail -1 | tr -dc 0-9)
[ "$free_gb" -lt "$WARN_GB" ] && echo "!! LOW DISK: ${free_gb}G free (< ${WARN_GB}G). Run: $0 --clean"
hr "Biggest caches"; du -sh ~/.cache/* ~/.local/share/uv ~/.cache/huggingface ~/.cache/uv ~/.cache/pip /tmp/* 2>/dev/null | sort -rh | head -8
hr "RAM"; free -h | head -2

hr "Kaggle quota (weekly GPU/TPU hours)"
command -v kaggle >/dev/null && kaggle quota 2>&1 | head -5 || echo "kaggle not installed"
hr "Hugging Face"
if command -v hf >/dev/null; then hf auth whoami 2>&1 | head -2; else echo "hf not installed"; fi
hr "Colab"
if command -v colab >/dev/null; then
  # Only query when a token exists; otherwise colab would block on an interactive OAuth prompt.
  out=$(timeout 20 colab usage </dev/null 2>&1 | head -6)
  case "$out" in *oauth2/auth*|"") out="";; esac
  [ -n "$out" ] && echo "$out" || echo "colab: not logged in (human step: run '! colab sessions' and paste the code)"
else echo "colab not installed"; fi

hr "Modal (this month; free credit \$30, charged past it)"
if command -v modal >/dev/null; then timeout 30 modal billing summary </dev/null 2>&1 | head -12; else echo "modal not installed"; fi

if [ "$1" = "--clean" ]; then
  hr "Cleaning (safe caches only)"
  command -v uv >/dev/null && uv cache clean 2>&1 | tail -1
  pip cache purge 2>&1 | tail -1
  command -v hf >/dev/null && hf cache prune -y 2>&1 | tail -2
  find /tmp -maxdepth 1 -user "$USER" -mtime +1 -name 'pytest-*' -exec rm -rf {} + 2>/dev/null
  df -h / | tail -1
fi
