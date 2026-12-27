#!/bin/bash
# NInfer Colab 自愈脚本
#
# 每 2 分钟由 launchd 调用一次；连续 2 次公网检查失败后分层诊断：
#   申请 G4 -> 装依赖 -> 编译 -> 拉权重 -> 上传配置 -> 启动守护。
#
# 依赖：
#   - 本机已安装 google-colab-cli 并完成 OAuth
#   - private/credentials/ninfer.env（600，含 VPS_HOST/API_TOKEN/FRP_TOKEN）
#
# 注意：脚本不会打印任何令牌；配置在本地渲染后上传，临时目录用后即删。

set -uo pipefail
umask 077

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ENV_FILE="$ROOT/private/credentials/ninfer.env"
STATE="$ROOT/private/ninfer-selfheal.state"
LOGDIR="$ROOT/private/logs"
LOG="$LOGDIR/ninfer-selfheal.log"
LOCK="$ROOT/private/.ninfer-selfheal.lock"
SESSION="g4-ninfer"

export PATH="$HOME/.local/bin:/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin"

mkdir -p "$LOGDIR"
log() { printf '%s %s\n' "$(date '+%F %T')" "$*" >>"$LOG"; }

if ! mkdir "$LOCK" 2>/dev/null; then
  log "已有自愈任务在运行，退出"
  exit 0
fi
trap 'rmdir "$LOCK" 2>/dev/null' EXIT

if [ ! -f "$ENV_FILE" ]; then
  log "缺少 $ENV_FILE"
  exit 1
fi
set -a
# shellcheck disable=SC1090
. "$ENV_FILE"
set +a

PUBLIC_HEALTH="https://${LLM_SUBDOMAIN}/health"
health_ok() { curl -sf -m 15 "$PUBLIC_HEALTH" >/dev/null 2>&1; }

if health_ok; then
  echo 0 >"$STATE"
  exit 0
fi

fails=$(( $(cat "$STATE" 2>/dev/null || echo 0) + 1 ))
echo "$fails" >"$STATE"
log "健康检查失败 $fails/2"
if [ "$fails" -lt 2 ]; then
  exit 0
fi

log "公网不可用，检查 Colab 会话"
probe() { python3 "$ROOT/scripts/ninfer/colab_state.py" "$1" "$SESSION" 2>>"$LOG"; }
state="$(probe exclusive)"
if [ "$state" = ONLINE ]; then
  case "$(probe backend)" in
    HEALTHY) log "后端健康，检查边缘层，保留会话"; exit 0 ;;
    UNHEALTHY) ;;
    *) log "后端探测无结论，保留会话"; exit 0 ;;
  esac

  log "会话存在但后端不可用，尝试重启内核守护"
  colab restart-kernel -s "$SESSION" >>"$LOG" 2>&1 || true
  nohup colab exec -s "$SESSION" -f "$ROOT/scripts/ninfer/supervise.py" --timeout 86400 >>"$LOG" 2>&1 &
  for _ in $(seq 1 24); do
    if health_ok; then
      log "守护重启后恢复"
      exit 0
    fi
    sleep 5
  done
  log "公网仍不可用，保留会话，下轮重新诊断"
  exit 0
elif [ "$state" != OFFLINE ]; then
  log "会话状态未知或有其他任务，暂停重建"
  exit 0
fi

log "开始重建会话"
echo 0 >"$STATE"

allocated=0
for i in 1 2 3 4 5; do
  if [ "$i" -gt 1 ] && [ "$(probe exclusive)" != OFFLINE ]; then
    log "上次申请结果待确认，暂停重复申请"
    exit 0
  fi
  if colab new -s "$SESSION" --gpu G4 >>"$LOG" 2>&1; then
    allocated=1
    break
  fi
  log "G4 分配失败，第 $i 次"
  sleep $((i * 30))
done
if [ "$allocated" -ne 1 ]; then
  log "G4 连续分配失败，放弃"
  exit 1
fi
log "G4 已分配"

for _ in $(seq 1 36); do
  colab ssh --force -s "$SESSION" -- true >/dev/null 2>&1 && break
  sleep 5
done

log "使用统一 G4 部署流程，阶段详情见 deploy-g4.log"
if ! bash "$ROOT/scripts/ninfer/deploy-g4.sh" >>"$LOG" 2>&1; then
  log "G4 部署失败，检查 deploy-g4.log"
  exit 1
fi
log "重建成功"
