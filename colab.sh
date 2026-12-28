#!/bin/bash
# Run from any directory. The terminal remains available for Drive consent.
set -eu
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
window="$here/scripts/ninfer/daily-window.sh"
case "${1:-}" in
  start)
    [ "$#" -le 2 ] || { echo '用法：bash colab.sh start [auto|g4|h100|a100|a100_std|l4|t4]' >&2; exit 2; }
    exec python3 -B "$here/scripts/ninfer/start_drive.py" --background "${2:-auto}" ;;
  status|stop) exec /bin/bash "$window" "$1" ;;
  -h|--help) echo '命令行辅助入口：bash colab.sh start [auto|g4|h100|a100|a100_std|l4|t4]  或  bash colab.sh status|stop（推荐使用网页控制台 docker compose up -d）' ;;
esac
exec python3 -B "$here/scripts/ninfer/start_drive.py" "$@"
