#!/bin/bash
# 手动备份 A100 到原生 Drive。挂载未确认时停止，已有文件校验失败时保留原件。
set -euo pipefail
umask 077
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SESSION=a100-ninfer
export PATH="$HOME/.local/bin:/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin"
[ "$(python3 "$ROOT/scripts/ninfer/colab_state.py" session "$SESSION")" = ONLINE ] || {
  echo '未确认 A100 在线，跳过备份' >&2; exit 1; }
bash "$ROOT/scripts/ninfer/mount-drive.sh" "$SESSION" || {
  echo '未确认 Drive 挂载，跳过备份' >&2; exit 1; }
colab upload -s "$SESSION" "$ROOT/scripts/ninfer/restore_cache.py" /content/restore_cache.py
colab ssh -s "$SESSION" -- 'mkdir -p /content/logs && { setsid nohup python3 -u /content/restore_cache.py a100 --backup > /content/logs/cache-a100.log 2>&1 </dev/null & }'
echo '已提交 A100 备份，进度及结果见 /content/logs/cache-a100.log'
