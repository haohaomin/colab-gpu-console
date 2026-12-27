#!/bin/bash
# Observe an existing deployment via the file API. Never take over SSH or change the VM.
set -uo pipefail
umask 077
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
STATUS="$ROOT/private/probe-a100.status"
LOG="$ROOT/private/logs/probe-a100.log"
SESSION=a100-ninfer
export PATH="$HOME/.local/bin:/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin"
export COLAB_CLI_REQUEST_TIMEOUT=30
mkdir -p "$ROOT/private/logs"
TMP="$(mktemp -d)" || exit 1
trap 'rm -f "$TMP/deploy.log"; rmdir "$TMP"' EXIT
DOMAIN="$(awk -F= '/^LLM_SUBDOMAIN=/{print $2;exit}' "$ROOT/private/credentials/ninfer.env" | tr -d "\"'[:space:]")"
report() { printf '%s %s %s\n' "$1" "$(date '+%F %T')" "$2" | tee "$STATUS" >>"$LOG"; }
probe() {
  case "$(python3 "$ROOT/scripts/ninfer/colab_state.py" session "$SESSION")" in
    ONLINE) ;;
    OFFLINE) report GONE '会话已离线'; return 2 ;;
    *) report UNKNOWN '会话查询未确认'; return 0 ;;
  esac
  if ! colab download -s "$SESSION" /content/logs/deploy-a100.log "$TMP/deploy.log" >/dev/null 2>&1; then
    report UNKNOWN '会话在线，暂时未读到部署日志'; return 0
  fi
  local stage
  stage="$(LC_ALL=C awk '
    /安装基础依赖/{stage="安装依赖"}
    /CACHE stage=/{stage=substr($0,1,180)}
    /hf-cli|HF Hub/{stage="Hugging Face 下载"}
    /Cloning into/{stage="克隆源码"}
    /CMake|Configuring|Generating/{stage="配置构建"}
    match($0,/\[[0-9]+\/[0-9]+\]/){stage="编译 " substr($0,RSTART,RLENGTH)}
    /启动 supervise.py|serve_alive=/{stage="服务启动中"}
    /DEPLOY_FAILED/{stage="FAILED"}
    END{print stage}' "$TMP/deploy.log")"
  if [ "$stage" = FAILED ]; then report FAILED '远端部署失败'; return 2; fi
  if [ "$stage" = '服务启动中' ] && [ -n "$DOMAIN" ] && [ "$(curl -sm 10 -o /dev/null -w '%{http_code}' "https://${DOMAIN}/health")" = 200 ]; then
    report HEALTHY '部署已启动，公网健康检查通过'; return 2
  fi
  report DEPLOYING "${stage:-远程部署中}"
}
while true; do
  probe || break
  [ "${1:-}" = --once ] && break
  sleep 60
done
