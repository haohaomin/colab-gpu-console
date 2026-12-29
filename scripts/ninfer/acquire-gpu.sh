#!/bin/bash
# 并行抢 Colab GPU：G4 与 A100 80GB 同时进行，谁先抢到用谁。
#
# 用法：
#   acquire-gpu.sh <标识> <会话名> <GPU 型号> [colab new 额外参数...]
#
#   acquire-gpu.sh g4   g4-ninfer   G4
#   acquire-gpu.sh a100 a100-ninfer A100 --high-mem
#
# 两个实例同时跑时，第一个成功的一方会原子地写 winner 文件；另一方
# 下一次循环发现 winner 不是自己，就停掉自己刚申请的会话并退出，
# 保证同一时间只占用一台机器。G4 实例先启动，因此同等条件下 G4 优先。
#
# 状态文件：private/acquire-<标识>.status
#   ATTEMPT      <时间> 第 N 次（<GPU>）
#   FAIL         <时间> <完整单行错误，最多 600 字>
#   CIRCUIT_OPEN <时间> 连续失败 N 次，已自动熔断（<GPU>）
#   OCCUPIED     <时间> <GPU> | 检测到同账号云端已有在线实例，已自动停止本端抢卡
#   READY        <时间> <GPU>
#   YIELDED      <时间> <先抢到的标识>
#   TIMEOUT      <时间>
#
# 环境变量：
#   ACQUIRE_DEADLINE         截止时间（epoch 秒），0 表示不限
#   ACQUIRE_INTERVAL         初始重试间隔秒数，默认 90
#   ACQUIRE_MAX_INTERVAL     指数退避上限秒数，默认 600
#   ACQUIRE_CIRCUIT_BREAKER  连续失败熔断次数阈值（0 表示不熔断），默认 20
#   COLAB_ASSIGN_BACKEND     分配通道：api（默认，走官方 Colab API v1beta 异步 LRO）或 cli（回退老 colab new）

set -uo pipefail
umask 077

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PRIVATE_DIR="${COLAB_PRIVATE_DIR:-$ROOT/private}"
SLUG="$1"
SESSION="$2"
GPU="$3"
shift 3
# bash 3.2 下空数组在 set -u 时展开会报错，这里拼成字符串按词切分
EXTRA="$*"

LOG="$PRIVATE_DIR/logs/acquire-gpu.log"
STATUS="$PRIVATE_DIR/acquire-${SLUG}.status"
WINNER="$PRIVATE_DIR/acquire-gpu.winner"
ACCT_ID="${COLAB_ACCOUNT_ID:-default}"
[[ "$ACCT_ID" =~ ^[a-z0-9][a-z0-9_-]{0,31}$ ]] || ACCT_ID="default"
if [ "$ACCT_ID" = "default" ]; then
  RATE_STATE="$PRIVATE_DIR/.colab-api-rate.json"
else
  RATE_STATE="$PRIVATE_DIR/.colab-api-rate-${ACCT_ID}.json"
fi
INTERVAL="${ACQUIRE_INTERVAL:-90}"
MAX_INTERVAL="${ACQUIRE_MAX_INTERVAL:-600}"
CIRCUIT_BREAKER="${ACQUIRE_CIRCUIT_BREAKER:-20}"
DEADLINE="${ACQUIRE_DEADLINE:-0}"
ASSIGN_BACKEND="${COLAB_ASSIGN_BACKEND:-api}"
RATE_LIMIT_MAX="${COLAB_RATE_LIMIT_MAX_PER_MIN:-2}"
RATE_LIMIT_WINDOW="${COLAB_RATE_LIMIT_WINDOW:-62}"
START_DELAY="${ACQUIRE_START_DELAY:-0}"
PRIORITY_INDEX="${ACQUIRE_PRIORITY_INDEX:-0}"

[[ "$INTERVAL" =~ ^[0-9]+$ ]] && [ "$INTERVAL" -ge 5 ] || INTERVAL=90
[[ "$MAX_INTERVAL" =~ ^[0-9]+$ ]] && [ "$MAX_INTERVAL" -ge "$INTERVAL" ] || MAX_INTERVAL="$INTERVAL"
[[ "$CIRCUIT_BREAKER" =~ ^[0-9]+$ ]] || CIRCUIT_BREAKER=20
[[ "$START_DELAY" =~ ^[0-9]+$ ]] || START_DELAY=0
[[ "$PRIORITY_INDEX" =~ ^[0-9]+$ ]] || PRIORITY_INDEX=0

export PATH="${PATH:+${PATH}:}$HOME/.local/bin:/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin"
# 关闭 CLI 内部长重试，由外层统一控制指数退避与熔断
export COLAB_CLI_ASSIGN_RETRIES=0
export COLAB_CLI_REQUEST_TIMEOUT=60
mkdir -p "$PRIVATE_DIR/logs"

stamp() { date '+%F %T'; }
log() { printf '%s [%s] %s\n' "$(stamp)" "$SLUG" "$*" >>"$LOG"; }
attempt=0
fail_streak=0
unknown_streak=0

# 按连续失败次数计算退避秒数：前 3 次维持基础间隔，之后每 3 次翻倍直到上限，并加小幅抖动（总时长不超过上限）
calc_backoff_wait() {
  local streak="$1"
  local wait_sec="$INTERVAL"
  if [ "$streak" -ge 4 ]; then
    local step=$(( (streak - 1) / 3 ))
    [ "$step" -gt 4 ] && step=4
    local mult=1
    local i=0
    while [ "$i" -lt "$step" ]; do
      mult=$((mult * 2))
      i=$((i + 1))
    done
    wait_sec=$((INTERVAL * mult))
  fi
  # 加入 0~10%（上限 15s）抖动，再按 MAX_INTERVAL 严格封顶
  local jitter_cap=$((wait_sec / 10))
  [ "$jitter_cap" -gt 15 ] && jitter_cap=15
  if [ "$jitter_cap" -gt 0 ]; then
    local jitter=$(( RANDOM % (jitter_cap + 1) ))
    wait_sec=$((wait_sec + jitter))
  fi
  if [ "$wait_sec" -gt "$MAX_INTERVAL" ]; then
    wait_sec="$MAX_INTERVAL"
  fi
  if [ "$DEADLINE" -gt 0 ]; then
    local now rem
    now="$(date +%s)"
    rem=$((DEADLINE - now))
    if [ "$rem" -le 0 ]; then
      wait_sec=1
    elif [ "$wait_sec" -gt "$rem" ]; then
      wait_sec="$rem"
    fi
  fi
  echo "$wait_sec"
}

# 纯缺货（NO_RUNTIMES）短退避：通道本身正常且未限流，靠全局 2/min 节流器保底不撞 429
calc_short_stock_wait() {
  local base="$INTERVAL"
  [ "$base" -gt 55 ] && base=55
  local jitter=$(( RANDOM % 9 ))
  local wait_sec=$((base + jitter))
  if [ "$wait_sec" -gt "$MAX_INTERVAL" ]; then
    wait_sec="$MAX_INTERVAL"
  fi
  if [ "$DEADLINE" -gt 0 ]; then
    local now rem
    now="$(date +%s)"
    rem=$((DEADLINE - now))
    if [ "$rem" -le 0 ]; then
      wait_sec=1
    elif [ "$wait_sec" -gt "$rem" ]; then
      wait_sec="$rem"
    fi
  fi
  echo "$wait_sec"
}

is_quota_cap_err() {
  local low
  low="$(printf '%s' "$1" | tr '[:upper:]' '[:lower:]')"
  case "$low" in
    *too_many_active_runtimes*|*"too many active runtimes"*|*toomanyassignments*|*too_many_assignments*|*"too many assignments"*|*"too many sessions"*|*"max concurrent"*|*"maximum concurrent assignments"*|*"exceeded maximum concurrent"*)
      return 0 ;;
    *) return 1 ;;
  esac
}

is_no_runtimes_err() {
  local low
  low="$(printf '%s' "$1" | tr '[:upper:]' '[:lower:]')"
  case "$low" in
    *429*|*rate_limit*|*rate\ limit*) return 1 ;;
    *no_runtimes*|*"generic::resource_exhausted: assignwithretry"*|*"no runtimes available"*) return 0 ;;
    *) return 1 ;;
  esac
}

# 可中断睡眠：收到 SIGTERM/SIGINT 时一并终止 sleep 子进程，杜绝孤儿进程
interruptible_sleep() {
  local secs="$1"
  [ "$secs" -gt 0 ] || return 0
  sleep "$secs" &
  local spid=$!
  trap 'kill "$spid" 2>/dev/null || true; wait "$spid" 2>/dev/null || true; exit 0' TERM INT
  wait "$spid" 2>/dev/null || true
  trap - TERM INT
}

# 尚未分配时退出，不释放可能由其他任务创建的同名会话
yield_if_lost() {
  [ -f "$WINNER" ] || return 1
  other="$(cat "$WINNER" 2>/dev/null)"
  [ -n "$other" ] && [ "$other" != "$SLUG" ] || return 1
  log "已由 $other 抢到，本路退出"
  echo "YIELDED $(stamp) $other" >"$STATUS"
  exit 0
}

# 抢到后原子占位，避免多路同时成功
claim_winner() {
  ( set -C; echo "$SLUG" >"$WINNER" ) 2>/dev/null
}

# 多机型池按优先级小幅错峰启动，保证高优先级机型先拿配额槽位
if [ "$START_DELAY" -gt 0 ]; then
  interruptible_sleep "$START_DELAY"
fi

while true; do
  if [ "$DEADLINE" -gt 0 ] && [ "$(date +%s)" -ge "$DEADLINE" ]; then
    echo "TIMEOUT $(stamp)" >"$STATUS"
    log "TIMEOUT（到截止时间仍未抢到）"
    exit 2
  fi

  yield_if_lost

  # 之前某次请求超时但实际建成了会话，这里认领；若检测到同账号已有外部/其他实例则立即停止本端抢卡
  probe_err_tmp="$(mktemp "${TMPDIR:-/tmp}/probe-${SLUG}.XXXXXX")"
  state="$(python3 "$ROOT/scripts/ninfer/colab_state.py" allocate "$SESSION" 2>"$probe_err_tmp")"
  probe_reason="$(tr '\r\n' ' ' <"$probe_err_tmp" | sed -E 's/[[:space:]]+/ /g; s/^ //; s/ $//')"
  rm -f "$probe_err_tmp"
  [ -n "$probe_reason" ] && printf '%s\n' "$probe_reason" >>"$LOG"
  if [ "$state" = ONLINE ]; then
    if claim_winner; then
      echo "READY $(stamp) $GPU" >"$STATUS"
      log "READY（会话已存在）"
      exit 0
    fi
    yield_if_lost || {
      echo "READY $(stamp) $GPU" >"$STATUS"
      log "READY（会话已存在，winner 为本路）"
      exit 0
    }
  elif [ "$state" = OCCUPIED ]; then
    occ_note="${probe_reason:-同账号云端已有运行中实例}"
    echo "OCCUPIED $(stamp) ${GPU} | 检测到该账号云端已有在线/未认领实例（${occ_note}），已自动停止本端抢卡" >"$STATUS"
    log "OCCUPIED 检测到同账号云端已有在线/未认领实例（${occ_note}），立即自动停止本端抢卡（绝不释放外部机器，请去「云端已有实例」接管或换号）"
    exit 4
  elif [ "$state" != OFFLINE ]; then
    unknown_streak=$((unknown_streak + 1))
    u_wait="$(calc_backoff_wait "$unknown_streak")"
    log "会话、机型或余额未确认（连续 ${unknown_streak} 次，退避 ${u_wait}s），暂停申请"
    echo "UNKNOWN $(stamp) ${GPU}（连续 ${unknown_streak} 次未确认，退避 ${u_wait}s）" >"$STATUS"
    interruptible_sleep "$u_wait"
    continue
  fi
  unknown_streak=0
  yield_if_lost
  if [ "$DEADLINE" -gt 0 ] && [ "$(date +%s)" -ge "$DEADLINE" ]; then
    continue
  fi

  # 全局 2/min 配额节流：避免多机型并发时触发 Colab API 429 RESOURCE_EXHAUSTED
  if [ "$ASSIGN_BACKEND" != "cli" ] && [ -f "$ROOT/scripts/ninfer/rate_limiter.py" ]; then
    slot_wait="$(python3 "$ROOT/scripts/ninfer/rate_limiter.py" "$RATE_STATE" --max "$RATE_LIMIT_MAX" --window "$RATE_LIMIT_WINDOW" 2>/dev/null || echo 0)"
    if [[ "$slot_wait" =~ ^[1-9][0-9]*$ ]]; then
      # 按优先级附加微小错峰，保证高优先级机型先醒抢槽位；同时按 DEADLINE 严格截断
      slot_wait=$((slot_wait + PRIORITY_INDEX))
      if [ "$DEADLINE" -gt 0 ]; then
        now_s="$(date +%s)"
        rem_s=$((DEADLINE - now_s))
        if [ "$rem_s" -le 0 ]; then
          continue
        elif [ "$slot_wait" -gt "$rem_s" ]; then
          slot_wait="$rem_s"
        fi
      fi
      echo "ATTEMPT $(stamp) 等待配额槽位 ${slot_wait}s（${GPU}，防 429）" >"$STATUS"
      interruptible_sleep "$slot_wait"
      continue
    fi
  fi

  attempt=$((attempt + 1))
  echo "ATTEMPT $(stamp) 第 ${attempt} 次（${GPU}）" >"$STATUS"
  interrupted=0
  out_tmp="$(mktemp "${TMPDIR:-/tmp}/acquire-${SLUG}.XXXXXX")"
  assign_pid=""
  # 后台执行分配命令并在 trap 中立即转发 SIGTERM 给子进程，彻底避免 95 秒阻塞胜者或停止流程
  trap 'interrupted=1; [ -n "${assign_pid:-}" ] && kill -TERM "$assign_pid" 2>/dev/null || true' TERM INT
  # shellcheck disable=SC2086
  if [ "$ASSIGN_BACKEND" = "cli" ] || [ ! -f "$ROOT/scripts/ninfer/colab_api_assign.py" ]; then
    colab new -s "$SESSION" --gpu "$GPU" $EXTRA >"$out_tmp" 2>&1 &
  else
    python3 "$ROOT/scripts/ninfer/colab_api_assign.py" -s "$SESSION" --gpu "$GPU" $EXTRA >"$out_tmp" 2>&1 &
  fi
  assign_pid=$!
  wait "$assign_pid" 2>/dev/null || true
  if [ "$interrupted" = 1 ]; then
    # 再 wait 一次确保子进程完成 SIGTERM 后的优雅释放
    wait "$assign_pid" 2>/dev/null || true
  fi
  trap - TERM INT
  output="$(cat "$out_tmp" 2>/dev/null || true)"
  rm -f "$out_tmp"
  if [ "$interrupted" = 1 ]; then
    if echo "$output" | grep -q 'Session READY'; then
      colab stop -s "$SESSION" >>"$LOG" 2>&1 || log "停止时分配成功但释放未确认，请核对 colab usage"
    else
      log "申请中断，已通知在途分配优雅取消，请核对 colab usage"
    fi
    exit 0
  fi
  if echo "$output" | grep -q "Session READY"; then
    if claim_winner; then
      echo "READY $(stamp) $GPU" >"$STATUS"
      log "READY（${GPU}）"
      exit 0
    fi
    other="$(cat "$WINNER" 2>/dev/null || echo unknown)"
    log "抢到 $GPU 但 $other 已先成功，释放本会话"
    colab stop -s "$SESSION" >>"$LOG" 2>&1 || true
    echo "YIELDED $(stamp) $other" >"$STATUS"
    exit 0
  fi

  # 保留完整单行错误信息（按 Unicode 字符安全截断状态摘要，避免 GNU cut 切裂 UTF-8 中文）
  full_err="$(printf '%s\n' "$output" | tr '\r\n' '  ' | sed -E 's/[[:space:]]+/ /g; s/^ //; s/ $//')"
  [ -n "$full_err" ] || full_err="未知错误（无输出）"
  status_err="$(python3 -c 'import sys; print(sys.stdin.read()[:600], end="")' <<<"$full_err" 2>/dev/null || printf '%s' "${full_err:0:600}")"

  # 服务端明确返回单账号并发已满（如别处刚抢到实例），立即停止本端抢卡绝不空转或误杀外部机器
  if is_quota_cap_err "$full_err"; then
    echo "OCCUPIED $(stamp) ${GPU} | 触发 Google 单账号并发上限（账号云端已有活跃实例），已自动停止本端抢卡 | ${status_err}" >"$STATUS"
    log "OCCUPIED 触发 Google 单账号并发上限（同账号云端已有活跃实例），立即自动停止本端抢卡：${full_err}"
    exit 4
  fi

  fail_streak=$((fail_streak + 1))

  if [ "$CIRCUIT_BREAKER" -gt 0 ] && [ "$fail_streak" -ge "$CIRCUIT_BREAKER" ]; then
    echo "CIRCUIT_OPEN $(stamp) 连续失败 ${fail_streak} 次（${GPU}），已自动熔断 | ${status_err}" >"$STATUS"
    log "FAIL (连败 ${fail_streak} 次) ${full_err}"
    log "CIRCUIT_OPEN 连续失败 ${fail_streak} 次（达到熔断阈值 ${CIRCUIT_BREAKER}），已停止盲目重试；建议在控制台执行「连通性自检」或切换机型/时段"
    exit 3
  fi

  if is_no_runtimes_err "$full_err"; then
    wait_sec="$(calc_short_stock_wait)"
  else
    wait_sec="$(calc_backoff_wait "$fail_streak")"
  fi
  echo "FAIL $(stamp) (连败 ${fail_streak} 次，退避 ${wait_sec}s) ${status_err}" >"$STATUS"
  log "FAIL (连败 ${fail_streak} 次，退避 ${wait_sec}s) ${full_err}"
  interruptible_sleep "$wait_sec"
done
