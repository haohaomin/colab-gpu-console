#!/bin/bash
# 部署 G4（rtx5090-release）：解耦本地 SSH 连接，采用远端 nohup 后台部署与容错轮询
set -euo pipefail
umask 077

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SESSION="${NINFER_SESSION:-g4-ninfer}"
ENV_FILE="$ROOT/private/credentials/ninfer.env"
LOG="${NINFER_DEPLOY_LOG:-$ROOT/private/logs/deploy-g4.log}"

export PATH="$HOME/.local/bin:/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin"
mkdir -p "$ROOT/private/logs"

stamp() { date '+%F %T'; }
note() { printf '%s %s\n' "$(stamp)" "$*" | tee -a "$LOG"; }

[ -f "$ENV_FILE" ] || { note "缺少 $ENV_FILE"; exit 1; }
set -a
# shellcheck disable=SC1090
. "$ENV_FILE"
set +a

if ! colab sessions 2>/dev/null | grep -q "\[$SESSION\]"; then
  note "会话 $SESSION 不在线，先抢卡"
  exit 1
fi

# ---------- 渲染并上传配置与部署脚本 ----------
TMPD="$(mktemp -d)"
trap 'rm -rf "$TMPD"' EXIT
note "渲染并上传配置"
python3 "$ROOT/scripts/ninfer/render_config.py" "$TMPD" >>"$LOG" 2>&1 || {
  note "配置渲染失败"; exit 1; }

colab upload -s "$SESSION" "$TMPD/ninfer.local.toml" /content/ninfer.local.toml >>"$LOG" 2>&1
colab upload -s "$SESSION" "$TMPD/frpc.toml" /content/frpc.toml >>"$LOG" 2>&1
colab upload -s "$SESSION" "$ROOT/scripts/ninfer/supervise.py" /content/supervise.py >>"$LOG" 2>&1
colab upload -s "$SESSION" "$ROOT/scripts/ninfer/restore_cache.py" /content/restore_cache.py >>"$LOG" 2>&1
colab upload -s "$SESSION" "$ROOT/scripts/ninfer/deploy-g4-remote.sh" /content/deploy-g4-remote.sh >>"$LOG" 2>&1

bash "$ROOT/scripts/ninfer/mount-drive.sh" "$SESSION" || note "Drive 挂载未确认，若未挂载将使用本地缓存或备用源"

# ---------- 远端解耦启动 ----------
note "启动远程部署（后台）"
colab ssh --force -s "$SESSION" -- bash -lc '
  chmod 600 /content/ninfer.local.toml /content/frpc.toml
  chmod +x /content/deploy-g4-remote.sh
  mkdir -p /content/logs
  if pgrep -f "^bash /content/deploy-g4-remote\.sh" >/dev/null; then
    echo "already running"
  else
    setsid nohup bash /content/deploy-g4-remote.sh >/content/logs/deploy-g4.log 2>&1 </dev/null &
    echo "started"
  fi
' >>"$LOG" 2>&1

# ---------- 轮询服务就绪状态 ----------
note "等待部署完成（解压约 1-3 分钟，若编译约 10-20 分钟）"
deadline=$(( $(date +%s) + 2400 ))
while [ "$(date +%s)" -lt "$deadline" ]; do
  sleep 30
  tail_out="$(colab ssh --force -s "$SESSION" -- tail -3 /content/logs/deploy-g4.log 2>/dev/null || true)"
  printf '%s %s\n' "$(stamp)" "$(echo "$tail_out" | tr '\n' ' ' | cut -c1-200)" >>"$LOG"

  case "$tail_out" in
    *DEPLOY_FAILED*) note "远程部署失败，见远端日志"; exit 1 ;;
  esac

  if colab ssh --force -s "$SESSION" -- 'curl -sf -m 5 http://127.0.0.1:18080/health' >/dev/null 2>&1; then
    note "后端已就绪，验证公网"
    if curl -sf -m 20 "https://${LLM_SUBDOMAIN}/health" >/dev/null 2>&1; then
      note "G4 部署完成，公网健康检查通过"
      exit 0
    fi
  fi
done

note "等待服务超时，检查 $LOG 与 /content/logs/deploy-g4.log"
exit 1
