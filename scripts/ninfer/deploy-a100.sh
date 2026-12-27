#!/bin/bash
# 在已抢到的 Colab A100 会话上一键部署 NInfer-all。
#
# 本地执行：
#   bash scripts/ninfer/deploy-a100.sh
#
# 做的事：渲染 A100 配置 -> 上传配置与部署脚本 -> 后台启动远程部署
#         -> 轮询日志直到成功或失败。脚本可重复执行：已完成的步骤会跳过。
#
# 前提：private/credentials/ninfer.env 存在，a100-ninfer 会话在线。
#
# 环境变量（可选）：
#   NINFER_SESSION         会话名，默认 a100-ninfer
#   NINFER_DEPLOY_LOG      本地日志路径，默认 private/logs/deploy-a100.log
#   NINFER_PUBLIC_CHECK    1 时校验公网 /health；测试会话可设 0，只验后端
#   NINFER_RENDER_VPS_HOST 渲染 frpc 用的 VPS 地址，默认取 ninfer.env；
#                          测试会话可设 127.0.0.1，避免连生产 frps

set -uo pipefail
umask 077

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ENV_FILE="$ROOT/private/credentials/ninfer.env"
SESSION="${NINFER_SESSION:-a100-ninfer}"
LOG="${NINFER_DEPLOY_LOG:-$ROOT/private/logs/deploy-a100.log}"
PUBLIC_CHECK="${NINFER_PUBLIC_CHECK:-1}"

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

# ---------- 渲染并上传配置 ----------
TMPD="$(mktemp -d)"
trap 'rm -rf "$TMPD"' EXIT
if ! VPS_HOST="${NINFER_RENDER_VPS_HOST:-$VPS_HOST}" \
  python3 "$ROOT/scripts/ninfer/render_config_a100.py" "$TMPD" >>"$LOG" 2>&1; then
  note "配置渲染失败"
  exit 1
fi

note "上传配置与部署脚本"
colab upload -s "$SESSION" "$TMPD/ninfer-a100.ini" /content/ninfer-a100.ini >>"$LOG" 2>&1 || {
  note "上传 ninfer-a100.ini 失败"; exit 1; }
colab upload -s "$SESSION" "$TMPD/frpc.toml" /content/frpc.toml >>"$LOG" 2>&1 || {
  note "上传 frpc.toml 失败"; exit 1; }
colab upload -s "$SESSION" "$ROOT/scripts/ninfer/supervise.py" /content/supervise.py >>"$LOG" 2>&1 || {
  note "上传 supervise.py 失败"; exit 1; }
colab upload -s "$SESSION" "$ROOT/scripts/ninfer/restore_cache.py" /content/restore_cache.py >>"$LOG" 2>&1 || {
  note "上传恢复脚本失败"; exit 1; }
colab upload -s "$SESSION" "$ROOT/scripts/ninfer/deploy-a100-remote.sh" \
  /content/deploy-a100-remote.sh >>"$LOG" 2>&1 || {
  note "上传远程部署脚本失败"; exit 1; }

bash "$ROOT/scripts/ninfer/mount-drive.sh" "$SESSION" || note "Drive 挂载未确认，若未挂载将使用本地缓存或备用源"

# ---------- 后台启动 ----------
note "启动远程部署（后台）"
colab ssh --force -s "$SESSION" -- bash -lc '
  chmod 600 /content/ninfer-a100.ini /content/frpc.toml
  chmod +x /content/deploy-a100-remote.sh
  mkdir -p /content/logs
  # pgrep -f 会匹配到执行本判断的 bash -lc 自身命令行（原文里含脚本路径），
  # 所以用行首锚定，只认真正的 "bash /content/deploy-a100-remote.sh" 进程
  if pgrep -f "^bash /content/deploy-a100-remote\.sh" >/dev/null; then
    echo "already running"
  else
    setsid nohup bash /content/deploy-a100-remote.sh >/content/logs/deploy-a100.log 2>&1 </dev/null &
    echo "started"
  fi
' >>"$LOG" 2>&1

# ---------- 轮询 ----------
note "等待部署完成（编译约 20-40 分钟，下载约 10-30 分钟）"
deadline=$(( $(date +%s) + 7200 ))
while [ "$(date +%s)" -lt "$deadline" ]; do
  sleep 60
  tail_out="$(colab ssh --force -s "$SESSION" -- tail -3 /content/logs/deploy-a100.log 2>/dev/null || true)"
  printf '%s %s\n' "$(stamp)" "$(echo "$tail_out" | tr '\n' ' ' | cut -c1-200)" >>"$LOG"

  case "$tail_out" in
    *DEPLOY_FAILED*) note "远程部署失败，见日志"; exit 1 ;;
  esac

  if colab ssh --force -s "$SESSION" -- 'curl -sf -m 5 http://127.0.0.1:18080/health' >/dev/null 2>&1; then
    if [ "$PUBLIC_CHECK" != "1" ]; then
      note "后端已就绪（本次跳过公网检查）"
      exit 0
    fi
    note "后端已就绪，验证公网"
    if curl -sf -m 20 "https://${LLM_SUBDOMAIN}/health" >/dev/null 2>&1; then
      note "A100 部署完成，公网健康检查通过"
      exit 0
    fi
    note "后端就绪但公网不通，检查 frpc 与 Nginx"
    exit 1
  fi
done

note "等待超时（2 小时）"
exit 1
