#!/bin/bash
# 每日抢机窗口：到点开抢，到点收盘，并支持按真实在线使用时长自动收盘。
#
# 用法：
#   bash scripts/ninfer/daily-window.sh start [HH:MM|forever] [auto|g4|a100] [today|tomorrow]
#   bash scripts/ninfer/daily-window.sh stop
#   bash scripts/ninfer/daily-window.sh status
#
# 可选环境变量：
#   ACQUIRE_INTERVAL         抢卡初始重试间隔秒数（默认 90）
#   ACQUIRE_MAX_INTERVAL     抢卡指数退避上限秒数（默认 600）
#   ACQUIRE_CIRCUIT_BREAKER  连续失败熔断次数阈值（0 表示不熔断，默认 20）
#   KEEPALIVE_INTERVAL         保活只读探测间隔秒数（默认 300）
#   REAPPLY_ON_RECYCLE         运行中会话被回收后是否自动重抢（true/false，默认 true）
#   REAPPLY_ON_DEPLOY_RECYCLE  部署途中会话被回收时是否自动回退状态并重抢（true/false，默认 true）
#   MAX_USAGE_SECONDS          累计实际在线使用上限秒数（0 表示不限；排队和部署期不计入）

set -uo pipefail
umask 077

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PRIVATE_DIR="${COLAB_PRIVATE_DIR:-$ROOT/private}"
STATUS="$PRIVATE_DIR/daily-window.status"
PIDFILE="$PRIVATE_DIR/daily-window.pid"
METAFILE="$PRIVATE_DIR/daily-window.meta"
LOG="$PRIVATE_DIR/logs/daily-window.log"
WINNER="$PRIVATE_DIR/acquire-gpu.winner"
LOCKDIR="$PRIVATE_DIR/.ninfer-selfheal.lock"
EXPLICIT_STOP_FILE="$PRIVATE_DIR/.explicit-stop-release"
RESUME_FILE="$PRIVATE_DIR/.resume-on-boot"
PAUSEFILE="$PRIVATE_DIR/daily-window.paused"
SELF="${BASH_SOURCE[0]}"
workers=""
deploy_pid=""
keep_pid=""

export PATH="${PATH:+${PATH}:}$HOME/.local/bin:/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin"
mkdir -p "$PRIVATE_DIR/logs"

DOMAIN="$(grep -E '^LLM_SUBDOMAIN=' "$PRIVATE_DIR/credentials/ninfer.env" 2>/dev/null | cut -d= -f2- | tr -d "\"'[:space:]")"
LOCAL_PORT="$(grep -E '^LOCAL_FORWARD_PORT=' "$PRIVATE_DIR/credentials/ninfer.env" 2>/dev/null | cut -d= -f2- | tr -d "\"'[:space:]")"
LOCAL_PORT="${LOCAL_PORT:-${COLAB_LOCAL_LLM_PORT:-18080}}"

stamp() { date '+%F %T'; }
note() { printf '%s %s\n' "$(stamp)" "$*" >>"$LOG"; }
report() { echo "$1 $(stamp) ${2:-}" >"$STATUS"; }

write_meta() {
  local tmp="${METAFILE}.tmp.$$"
  # 保留 server.py 运行中补写回磁盘的算力计量字段，防止被脚本内存空值抹除（仅 cmd_start 新轮显式清空）
  if [ "${META_FORCE_RESET_USAGE:-0}" != "1" ] && [ -f "$METAFILE" ]; then
    local _disk_sb _disk_lr _disk_fc
    _disk_sb="$(grep -E '^START_BALANCE=' "$METAFILE" 2>/dev/null | tail -n 1 | cut -d= -f2- || true)"
    _disk_lr="$(grep -E '^LAST_RATE=' "$METAFILE" 2>/dev/null | tail -n 1 | cut -d= -f2- || true)"
    _disk_fc="$(grep -E '^FINAL_CONSUMED_CU=' "$METAFILE" 2>/dev/null | tail -n 1 | cut -d= -f2- || true)"
    [ -z "${META_START_BALANCE:-}" ] && [ -n "$_disk_sb" ] && META_START_BALANCE="$_disk_sb"
    [ -n "$_disk_lr" ] && META_LAST_RATE="$_disk_lr"
    [ -z "${META_FINAL_CONSUMED_CU:-}" ] && [ -n "$_disk_fc" ] && META_FINAL_CONSUMED_CU="$_disk_fc"
  fi
  cat >"$tmp" <<EOF
RUN_STARTED_AT=${META_RUN_STARTED_AT:-0}
ACQUIRE_STARTED_AT=${META_ACQUIRE_STARTED_AT:-${META_RUN_STARTED_AT:-0}}
RUN_STOPPED_AT=${META_RUN_STOPPED_AT:-0}
MODE=${META_MODE:-auto}
GPU_POOL=${META_GPU_POOL:-g4,a100}
TARGET_MACHINES=${META_TARGET_MACHINES:-1}
END_SPEC=${META_END_SPEC:-forever}
END_DAY=${META_END_DAY:-today}
END_EPOCH=${META_END_EPOCH:-0}
MAX_USAGE_SECONDS=${META_MAX_USAGE_SECONDS:-0}
RETRY_WAIT=${META_RETRY_WAIT:-90}
MAX_RETRY_WAIT=${META_MAX_RETRY_WAIT:-600}
CIRCUIT_BREAKER=${META_CIRCUIT_BREAKER:-20}
KEEPALIVE_INTERVAL=${META_KEEPALIVE_INTERVAL:-120}
KEEPALIVE_MODE=${META_KEEPALIVE_MODE:-dual}
KEEPALIVE_TORCH_ENABLED=${META_KEEPALIVE_TORCH_ENABLED:-true}
KEEPALIVE_TORCH_INTERVAL=${META_KEEPALIVE_TORCH_INTERVAL:-300}
REAPPLY_ON_RECYCLE=${META_REAPPLY_ON_RECYCLE:-true}
REAPPLY_ON_DEPLOY_RECYCLE=${META_REAPPLY_ON_DEPLOY_RECYCLE:-true}
ROUND=${META_ROUND:-1}
ONLINE_SINCE=${META_ONLINE_SINCE:-0}
ACCUMULATED_USAGE_SECONDS=${META_ACCUMULATED_USAGE_SECONDS:-0}
START_BALANCE=${META_START_BALANCE:-}
LAST_RATE=${META_LAST_RATE:-}
FINAL_CONSUMED_CU=${META_FINAL_CONSUMED_CU:-}
EOF
  mv -f "$tmp" "$METAFILE"
}

# 显式停止标记带 120s TTL 校验：防止历史异常残留文件导致未来热发版误调 colab stop
is_explicit_stop_active() {
  [ -f "$EXPLICIT_STOP_FILE" ] || return 1
  local now ts age
  now="$(date +%s)"
  ts="$(head -n 1 "$EXPLICIT_STOP_FILE" 2>/dev/null | tr -dc '0-9')"
  if [[ "$ts" =~ ^[1-9][0-9]{8,}$ ]]; then
    age=$((now - ts))
    if [ "$age" -ge -10 ] && [ "$age" -le 120 ]; then
      return 0
    fi
    rm -f "$EXPLICIT_STOP_FILE"
    return 1
  fi
  local mtime
  mtime="$(stat -f %m "$EXPLICIT_STOP_FILE" 2>/dev/null || stat -c %Y "$EXPLICIT_STOP_FILE" 2>/dev/null || echo 0)"
  if [[ "$mtime" =~ ^[1-9][0-9]*$ ]] && [ $((now - mtime)) -le 120 ]; then
    return 0
  fi
  rm -f "$EXPLICIT_STOP_FILE"
  return 1
}

write_resume_marker() {
  local tmp="${RESUME_FILE}.tmp.$$"
  local is_paused=0
  [ -f "$PAUSEFILE" ] && is_paused=1
  cat >"$tmp" <<EOF
DETACHED_AT=$(date +%s)
END_EPOCH=${META_END_EPOCH:-0}
MODE=${META_MODE:-auto}
TARGET_MACHINES=${META_TARGET_MACHINES:-1}
PAUSED=${is_paused}
EOF
  mv -f "$tmp" "$RESUME_FILE"
}

# 容器热重启/发版无损脱离：仅停本地子进程与保活，严禁调用 colab stop 释放云端机器
detach_for_restart() {
  note "收到容器重启信号，执行无损脱离（保留云端会话与计费上下文，不释放显卡）"
  flush_usage_segment
  stop_children
  write_resume_marker
  rm -f "$PIDFILE"
  report PHASE "热重启保留云端会话，等待新容器自动续接"
  exit 0
}

resolve_pool_from_args() {
  local mode="$1"
  local raw_pool="${2:-}"
  local out="" item
  if [ -n "$raw_pool" ]; then
    IFS=',' read -r -a _items <<< "$raw_pool"
    for item in "${_items[@]}"; do
      item="$(echo "$item" | tr '[:upper:]' '[:lower:]' | tr -d ' ')"
      [ "$item" = "a100_hm" ] && item="a100"
      case "$item" in
        g4|h100|a100|a100_std|l4|t4)
          case ",$out," in
            *,"$item",*) ;;
            *) out="${out:+${out},}${item}" ;;
          esac ;;
      esac
    done
  fi
  if [ -z "$out" ]; then
    case "$mode" in
      g4) out="g4" ;;
      a100) out="a100" ;;
      *) out="g4,a100" ;;
    esac
  fi
  echo "$out"
}

gpu_spec_for_slug() {
  case "$1" in
    g4) echo "g4-ninfer G4" ;;
    h100) echo "h100-ninfer H100" ;;
    a100) echo "a100-ninfer A100 --high-mem" ;;
    a100_std) echo "a100_std-ninfer A100" ;;
    l4) echo "l4-ninfer L4" ;;
    t4) echo "t4-ninfer T4" ;;
    *) return 1 ;;
  esac
}

# 今天的 HH:MM -> epoch；格式不对返回空
end_epoch_of() {
  local day="${2:-today}"
  local target_day
  if [ "$day" = tomorrow ]; then
    target_day="$(date -v+1d '+%Y-%m-%d' 2>/dev/null || date -d '+1 day' '+%Y-%m-%d')"
  else
    target_day="$(date '+%Y-%m-%d')"
  fi
  date -j -f '%Y-%m-%d %H:%M' "$target_day $1" '+%s' 2>/dev/null ||
    date -d "$target_day $1" '+%s' 2>/dev/null
}

running_pid() {
  [ -f "$PIDFILE" ] || return 1
  local p
  p="$(cat "$PIDFILE" 2>/dev/null)"
  [[ "$p" =~ ^[1-9][0-9]*$ ]] && kill -0 "$p" 2>/dev/null &&
    ps -p "$p" -o command= | grep -Fq 'daily-window.sh _run ' && echo "$p"
}

current_usage_seconds() {
  local base="${META_ACCUMULATED_USAGE_SECONDS:-0}"
  local since="${META_ONLINE_SINCE:-0}"
  if [ "$since" -gt 0 ]; then
    local now
    now="$(date +%s)"
    if [ "$now" -gt "$since" ]; then
      echo $((base + now - since))
      return
    fi
  fi
  echo "$base"
}

flush_usage_segment() {
  local since="${META_ONLINE_SINCE:-0}"
  if [ "$since" -gt 0 ]; then
    local now
    now="$(date +%s)"
    if [ "$now" -gt "$since" ]; then
      META_ACCUMULATED_USAGE_SECONDS=$(( ${META_ACCUMULATED_USAGE_SECONDS:-0} + now - since ))
    fi
    META_ONLINE_SINCE=0
    write_meta
  fi
}

usage_budget_open() {
  local limit="${META_MAX_USAGE_SECONDS:-0}"
  if [ "$limit" -le 0 ]; then
    return 0
  fi
  local used
  used="$(current_usage_seconds)"
  [ "$used" -lt "$limit" ]
}

window_open() {
  if [ "$end_epoch" -ne 0 ] && [ "$(date +%s)" -ge "$end_epoch" ]; then
    return 1
  fi
  usage_budget_open
}

stop_keepalive_procs() {
  local pf kp
  for pf in "$PRIVATE_DIR"/keepalive-*.pid; do
    [ -f "$pf" ] || continue
    kp="$(cat "$pf" 2>/dev/null || true)"
    if [[ "$kp" =~ ^[1-9][0-9]*$ ]]; then
      kill -TERM "$kp" 2>/dev/null || true
    fi
    rm -f "$pf"
  done
  pkill -f "$ROOT/scripts/ninfer/keepalive.sh" 2>/dev/null || true
  rm -f "$PRIVATE_DIR"/keepalive-*.meta.json 2>/dev/null || true
}

stop_children() {
  local child running
  running="$(jobs -pr)"
  for child in $workers $deploy_pid $keep_pid; do
    if grep -qx "$child" <<<"$running"; then kill -TERM "$child" 2>/dev/null || true; fi
  done
  for child in $workers; do wait "$child" 2>/dev/null || true; done
  workers=""; deploy_pid=""; keep_pid=""
  stop_keepalive_procs
  local fpf fwd_pid
  for fpf in "$PRIVATE_DIR"/local-forward.pid "$PRIVATE_DIR"/local-forward-*.pid; do
    [ -f "$fpf" ] || continue
    fwd_pid="$(cat "$fpf" 2>/dev/null || true)"
    [ -n "$fwd_pid" ] && kill "$fwd_pid" 2>/dev/null || true
    rm -f "$fpf"
  done
}

keepalive_alive_for() {
  local sess="$1"
  pgrep -f "keepalive\\.sh ${sess}([[:space:]]|\$)" >/dev/null 2>&1
}

start_keepalive_detached() {
  local sess="$1"
  local interval="${META_KEEPALIVE_INTERVAL:-${KEEPALIVE_INTERVAL:-120}}"
  if keepalive_alive_for "$sess"; then
    return 0
  fi
  # 使用 setsid 将保活进程放入独立会话/进程组，避免暂停调度（SIGSTOP）连同保活一起冻结
  if command -v setsid >/dev/null 2>&1; then
    KEEPALIVE_MODE="${META_KEEPALIVE_MODE:-${KEEPALIVE_MODE:-dual}}" \
      KEEPALIVE_TORCH_ENABLED="${META_KEEPALIVE_TORCH_ENABLED:-${KEEPALIVE_TORCH_ENABLED:-true}}" \
      KEEPALIVE_TORCH_INTERVAL="${META_KEEPALIVE_TORCH_INTERVAL:-${KEEPALIVE_TORCH_INTERVAL:-300}}" \
      setsid nohup bash "$ROOT/scripts/ninfer/keepalive.sh" "$sess" "$interval" >>"$LOG" 2>&1 </dev/null &
  else
    KEEPALIVE_MODE="${META_KEEPALIVE_MODE:-${KEEPALIVE_MODE:-dual}}" \
      KEEPALIVE_TORCH_ENABLED="${META_KEEPALIVE_TORCH_ENABLED:-${KEEPALIVE_TORCH_ENABLED:-true}}" \
      KEEPALIVE_TORCH_INTERVAL="${META_KEEPALIVE_TORCH_INTERVAL:-${KEEPALIVE_TORCH_INTERVAL:-300}}" \
      nohup bash "$ROOT/scripts/ninfer/keepalive.sh" "$sess" "$interval" >>"$LOG" 2>&1 </dev/null &
  fi
  keep_pid=$!
}

probe() { python3 "$ROOT/scripts/ninfer/colab_state.py" "$1" "$2" 2>>"$LOG"; }

health_ok() {
  if [ -n "$DOMAIN" ]; then
    curl -sf -m 15 "https://${DOMAIN}/health" >/dev/null 2>&1
  else
    curl -sf -m 10 "http://127.0.0.1:${LOCAL_PORT}/health" >/dev/null 2>&1
  fi
}

winner_session() {
  case "$(cat "$WINNER" 2>/dev/null)" in
    g4) echo "g4-ninfer" ;;
    h100) echo "h100-ninfer" ;;
    a100) echo "a100-ninfer" ;;
    a100_std) echo "a100_std-ninfer" ;;
    l4) echo "l4-ninfer" ;;
    t4) echo "t4-ninfer" ;;
  esac
}

# 收盘：停保活、停抢卡、停会话、清残留；重复执行无副作用
shutdown_window() {
  local why="$1"
  note "收盘：$why"
  flush_usage_segment
  local s
  stop_children
  s="$(winner_session)"
  if [ -n "$s" ]; then
    if ! colab stop -s "$s" >>"$LOG" 2>&1 && [ "$(probe session "$s")" != OFFLINE ]; then
      note "停止 $s 未确认，请核对 colab usage"
      report STOP_PENDING "$s 请核对 colab usage 并重试 stop"
      rm -f "$PIDFILE"
      return 1
    fi
  fi
  local should_reapply="${REAPPLY_ON_RECYCLE:-true}"
  if [ "$why" = "会话被回收" ] && [ "$should_reapply" = "true" ] && window_open; then
    note "会话被回收，按策略自动进入下一轮申请"
    rm -f "$WINNER"
    rmdir "$LOCKDIR" 2>/dev/null || true
    META_ROUND=$(( ${META_ROUND:-1} + 1 ))
    write_meta
    return 2
  fi
  rm -f "$WINNER" "$PIDFILE" "$EXPLICIT_STOP_FILE" "$RESUME_FILE"
  rmdir "$LOCKDIR" 2>/dev/null || true
  META_RUN_STOPPED_AT="$(date +%s)"
  write_meta
  report STOPPED "$why"
  note "已停止"
}

# 仅在连续确认后端故障后执行
restart_supervise() {
  local sess="$1"
  note "重启内核与守护：$sess"
  colab restart-kernel -s "$sess" >>"$LOG" 2>&1 || true
  nohup colab exec -s "$sess" -f "$ROOT/scripts/ninfer/supervise.py" --timeout 86400 >>"$LOG" 2>&1 &
  sleep 90 & wait $!
}

# 沙箱或权限不足时早退：colab 不可用、项目目录不可写都会让后续动作白做
preflight() {
  if ! colab sessions >/dev/null 2>&1; then
    echo "colab 命令不可用（可能是沙箱拦截），请在沙箱外重试" >&2
    exit 3
  fi
  if ! : >"$PRIVATE_DIR/.write-probe" 2>/dev/null; then
    echo "项目目录不可写（可能是沙箱拦截），请在沙箱外重试" >&2
    exit 3
  fi
  rm -f "$PRIVATE_DIR/.write-probe"
}

cmd_start() {
  preflight
  local end="${1:-20:00}"
  local mode="${2:-auto}"
  local end_day="${3:-today}"
  local end_epoch resolved_pool
  case "$mode" in auto|g4|a100|pool|custom) ;; *) echo '请选择 auto、g4、a100 或 pool'; exit 2 ;; esac
  resolved_pool="$(resolve_pool_from_args "$mode" "${GPU_POOL:-}")"
  if [ "$end" = forever ]; then
    end_epoch=0
  else
    end_epoch="$(end_epoch_of "$end" "$end_day")"
  fi
  if [ -z "$end_epoch" ]; then
    echo "结束时刻格式应为 HH:MM"
    exit 1
  fi
  META_MAX_USAGE_SECONDS="${MAX_USAGE_SECONDS:-0}"
  META_ACCUMULATED_USAGE_SECONDS=0
  META_ONLINE_SINCE=0
  if ! window_open; then
    echo "现在已过 $end 的结束时刻，今天不启动"
    exit 1
  fi
  local pid
  pid="$(running_pid)" && { echo "已在运行（pid ${pid}）"; exit 0; }
  if [ -f "$WINNER" ] && grep -q '^STOP_PENDING ' "$STATUS" 2>/dev/null; then
    echo "上次停止未确认，请先检查 colab usage 并重试 stop"
    exit 1
  fi
  # 清理上一场残留的胜负记录、锁、热重启标记与旧抢卡/保活/集群槽位状态文件，避免串显旧日期记录
  rm -f "$WINNER" \
    "$EXPLICIT_STOP_FILE" \
    "$RESUME_FILE" \
    "$PRIVATE_DIR"/acquire-*.status \
    "$PRIVATE_DIR"/keepalive-*-ninfer*.status \
    "$PRIVATE_DIR/cluster-slots.json"
  rmdir "$LOCKDIR" 2>/dev/null || true

  local target_machines="${TARGET_MACHINES:-1}"
  [[ "$target_machines" =~ ^[1-5]$ ]] || target_machines=1

  META_RUN_STARTED_AT="$(date +%s)"
  META_ACQUIRE_STARTED_AT="$META_RUN_STARTED_AT"
  META_RUN_STOPPED_AT=0
  META_MODE="$mode"
  META_GPU_POOL="$resolved_pool"
  META_TARGET_MACHINES="$target_machines"
  META_END_SPEC="$end"
  META_END_DAY="$end_day"
  META_END_EPOCH="$end_epoch"
  META_RETRY_WAIT="${ACQUIRE_INTERVAL:-90}"
  META_MAX_RETRY_WAIT="${ACQUIRE_MAX_INTERVAL:-600}"
  META_CIRCUIT_BREAKER="${ACQUIRE_CIRCUIT_BREAKER:-20}"
  META_KEEPALIVE_INTERVAL="${KEEPALIVE_INTERVAL:-120}"
  META_KEEPALIVE_MODE="${KEEPALIVE_MODE:-dual}"
  META_KEEPALIVE_TORCH_ENABLED="${KEEPALIVE_TORCH_ENABLED:-true}"
  META_KEEPALIVE_TORCH_INTERVAL="${KEEPALIVE_TORCH_INTERVAL:-300}"
  META_REAPPLY_ON_RECYCLE="${REAPPLY_ON_RECYCLE:-true}"
  META_REAPPLY_ON_DEPLOY_RECYCLE="${REAPPLY_ON_DEPLOY_RECYCLE:-true}"
  META_ROUND=1
  META_START_BALANCE="${START_BALANCE:-}"
  META_LAST_RATE="${LAST_RATE:-}"
  META_FINAL_CONSUMED_CU=""
  META_FORCE_RESET_USAGE=1 write_meta

  nohup bash "$SELF" _run "$end_epoch" "$mode" </dev/null >>"$LOG" 2>&1 &
  pid=$!
  echo "$pid" >"$PIDFILE"
  report RUNNING "pid=$pid 结束=$end_day $end"
  note "窗口启动 pid=$pid 结束=$end_day $end 机型=$resolved_pool 时长上限=${META_MAX_USAGE_SECONDS}s"
  echo "已启动（pid ${pid}，机型 ${resolved_pool}，结束 $end_day ${end}）"
}

# 容器热重启后无损续接既有运行态（不清空 winner / meta / cluster-slots）
cmd_resume() {
  local pid
  pid="$(running_pid)" && { echo "已在运行（pid ${pid}）"; exit 0; }
  if [ ! -f "$METAFILE" ]; then
    echo "缺少元数据文件，无法续接"
    rm -f "$RESUME_FILE"
    exit 1
  fi
  # shellcheck disable=SC1090
  . "$METAFILE"
  local end_epoch="${END_EPOCH:-0}"
  local mode="${MODE:-auto}"
  local resolved_pool
  resolved_pool="$(resolve_pool_from_args "$mode" "${GPU_POOL:-}")"
  META_MAX_USAGE_SECONDS="${MAX_USAGE_SECONDS:-0}"
  META_ACCUMULATED_USAGE_SECONDS="${ACCUMULATED_USAGE_SECONDS:-0}"
  META_ONLINE_SINCE="${ONLINE_SINCE:-0}"
  META_TARGET_MACHINES="${TARGET_MACHINES:-1}"
  if ! window_open; then
    echo "窗口已过截止时间或时长上限，跳过续接"
    rm -f "$RESUME_FILE"
    exit 1
  fi
  rm -f "$EXPLICIT_STOP_FILE" "$RESUME_FILE" "$PAUSEFILE"
  RESUME_EXISTING=1 nohup bash "$SELF" _run "$end_epoch" "$mode" </dev/null >>"$LOG" 2>&1 &
  pid=$!
  echo "$pid" >"$PIDFILE"
  report RUNNING "pid=${pid} 热重启自动续接"
  note "热重启自动续接窗口 pid=${pid} 机型=${resolved_pool} 目标台数=${META_TARGET_MACHINES}"
  echo "已无损续接（pid ${pid}，机型 ${resolved_pool}）"
}

# 内部：常驻主循环，由 start 用 nohup 拉起
cmd_run() {
  local end_epoch="$1" mode="${2:-auto}"
  # 加载开盘写入的元数据
  if [ -f "$METAFILE" ]; then
    # shellcheck disable=SC1090
    . "$METAFILE"
    META_RUN_STARTED_AT="${RUN_STARTED_AT:-$(date +%s)}"
    META_ACQUIRE_STARTED_AT="${ACQUIRE_STARTED_AT:-$META_RUN_STARTED_AT}"
    META_RUN_STOPPED_AT="${RUN_STOPPED_AT:-0}"
    META_MODE="${MODE:-$mode}"
    META_GPU_POOL="$(resolve_pool_from_args "$META_MODE" "${GPU_POOL:-}")"
    META_TARGET_MACHINES="${TARGET_MACHINES:-1}"
    META_END_SPEC="${END_SPEC:-forever}"
    META_END_DAY="${END_DAY:-today}"
    META_END_EPOCH="${END_EPOCH:-$end_epoch}"
    META_MAX_USAGE_SECONDS="${MAX_USAGE_SECONDS:-${MAX_USAGE_SECONDS:-0}}"
    META_RETRY_WAIT="${RETRY_WAIT:-${ACQUIRE_INTERVAL:-90}}"
    META_MAX_RETRY_WAIT="${MAX_RETRY_WAIT:-${ACQUIRE_MAX_INTERVAL:-600}}"
    META_CIRCUIT_BREAKER="${CIRCUIT_BREAKER:-${ACQUIRE_CIRCUIT_BREAKER:-20}}"
    META_KEEPALIVE_INTERVAL="${KEEPALIVE_INTERVAL:-120}"
    META_KEEPALIVE_MODE="${KEEPALIVE_MODE:-dual}"
    META_KEEPALIVE_TORCH_ENABLED="${KEEPALIVE_TORCH_ENABLED:-true}"
    META_KEEPALIVE_TORCH_INTERVAL="${KEEPALIVE_TORCH_INTERVAL:-300}"
    META_REAPPLY_ON_RECYCLE="${REAPPLY_ON_RECYCLE:-true}"
    META_REAPPLY_ON_DEPLOY_RECYCLE="${REAPPLY_ON_DEPLOY_RECYCLE:-true}"
    META_ROUND="${ROUND:-1}"
    META_ONLINE_SINCE="${ONLINE_SINCE:-0}"
    META_ACCUMULATED_USAGE_SECONDS="${ACCUMULATED_USAGE_SECONDS:-0}"
    META_START_BALANCE="${START_BALANCE:-}"
    META_LAST_RATE="${LAST_RATE:-}"
    META_FINAL_CONSUMED_CU="${FINAL_CONSUMED_CU:-}"
  else
    META_RUN_STARTED_AT="$(date +%s)"
    META_ACQUIRE_STARTED_AT="$META_RUN_STARTED_AT"
    META_RUN_STOPPED_AT=0
    META_MODE="$mode"
    META_GPU_POOL="$(resolve_pool_from_args "$mode" "${GPU_POOL:-}")"
    META_TARGET_MACHINES="${TARGET_MACHINES:-1}"
    META_END_SPEC="forever"
    META_END_DAY="today"
    META_END_EPOCH="$end_epoch"
    META_MAX_USAGE_SECONDS="${MAX_USAGE_SECONDS:-0}"
    META_RETRY_WAIT="${ACQUIRE_INTERVAL:-90}"
    META_MAX_RETRY_WAIT="${ACQUIRE_MAX_INTERVAL:-600}"
    META_CIRCUIT_BREAKER="${ACQUIRE_CIRCUIT_BREAKER:-20}"
    META_KEEPALIVE_INTERVAL="${KEEPALIVE_INTERVAL:-120}"
    META_KEEPALIVE_MODE="${KEEPALIVE_MODE:-dual}"
    META_KEEPALIVE_TORCH_ENABLED="${KEEPALIVE_TORCH_ENABLED:-true}"
    META_KEEPALIVE_TORCH_INTERVAL="${KEEPALIVE_TORCH_INTERVAL:-300}"
    META_REAPPLY_ON_RECYCLE="${REAPPLY_ON_RECYCLE:-true}"
    META_REAPPLY_ON_DEPLOY_RECYCLE="${REAPPLY_ON_DEPLOY_RECYCLE:-true}"
    META_ROUND=1
    META_ONLINE_SINCE=0
    META_ACCUMULATED_USAGE_SECONDS=0
    META_START_BALANCE="${START_BALANCE:-}"
    META_LAST_RATE="${LAST_RATE:-}"
    META_FINAL_CONSUMED_CU=""
    write_meta
  fi

  # 目标台数 >= 2 时交由多槽位并发编排器运行（保持 PID 为 daily-window.sh _run，兼容全部启停与暂停信号）
  if [[ "${META_TARGET_MACHINES:-1}" =~ ^[2-5]$ ]] && [ -f "$ROOT/scripts/ninfer/slot_orchestrator.py" ]; then
    local orch_pid=""
    trap 'if ! is_explicit_stop_active; then write_resume_marker; fi; [ -n "${orch_pid:-}" ] && kill -TERM "$orch_pid" 2>/dev/null || true; [ -n "${orch_pid:-}" ] && wait "$orch_pid" 2>/dev/null || true; rm -f "$PIDFILE"; exit 0' TERM INT
    note "常驻进程开始（多机模式，目标 ${META_TARGET_MACHINES} 台，resume=${RESUME_EXISTING:-0}），pid $$"
    RESUME_EXISTING="${RESUME_EXISTING:-0}" \
      TARGET_MACHINES="$META_TARGET_MACHINES" \
      GPU_POOL="$META_GPU_POOL" \
      META_RUN_STARTED_AT="$META_RUN_STARTED_AT" \
      META_END_EPOCH="$META_END_EPOCH" \
      META_MAX_USAGE_SECONDS="$META_MAX_USAGE_SECONDS" \
      ACQUIRE_INTERVAL="$META_RETRY_WAIT" \
      ACQUIRE_MAX_INTERVAL="$META_MAX_RETRY_WAIT" \
      ACQUIRE_CIRCUIT_BREAKER="$META_CIRCUIT_BREAKER" \
      KEEPALIVE_INTERVAL="$META_KEEPALIVE_INTERVAL" \
      KEEPALIVE_MODE="$META_KEEPALIVE_MODE" \
      KEEPALIVE_TORCH_ENABLED="$META_KEEPALIVE_TORCH_ENABLED" \
      KEEPALIVE_TORCH_INTERVAL="$META_KEEPALIVE_TORCH_INTERVAL" \
      REAPPLY_ON_RECYCLE="$META_REAPPLY_ON_RECYCLE" \
      REAPPLY_ON_DEPLOY_RECYCLE="$META_REAPPLY_ON_DEPLOY_RECYCLE" \
      python3 "$ROOT/scripts/ninfer/slot_orchestrator.py" >>"$LOG" 2>&1 &
    orch_pid=$!
    wait "$orch_pid" || true
    rm -f "$PIDFILE"
    return 0
  fi

  trap 'if is_explicit_stop_active; then shutdown_window "收到停止信号"; exit $?; else detach_for_restart; fi' TERM INT
  note "常驻进程开始（resume=${RESUME_EXISTING:-0}），pid $$"
  local sess="" deployed=0 unhealthy=0 state backend attempt=0 resume_fastpath="${RESUME_EXISTING:-0}"

  while window_open; do
    # ---- 1. 保证有会话 ----
    sess="$(winner_session)"
    state=OFFLINE
    if [ -n "$sess" ]; then
      state="$(probe session "$sess")"
      case "$state" in
        ONLINE) ;;
        OFFLINE)
          if [ "${REAPPLY_ON_RECYCLE:-true}" = "true" ] && usage_budget_open; then
            shutdown_window "会话被回收"
            state=OFFLINE
          else
            note "会话 $sess 已消失，按策略结束调度"
            shutdown_window "会话被回收"
            return 0
          fi ;;
        *) unhealthy=0; report PHASE "$sess 状态未知，保留会话"; sleep 60 & wait $!; continue ;;
      esac
    fi
    if [ "$state" = OFFLINE ]; then
      flush_usage_segment
      [ -n "$sess" ] && note "会话 $sess 已消失，重新抢卡（计时已重置归零）"
      # 每次进入或重新进入排队抢卡，立即刷新 ACQUIRE_STARTED_AT 使前端秒表归 0:00 重新计时
      META_ACQUIRE_STARTED_AT="$(date +%s)"
      write_meta
      report PHASE "抢卡 $(date '+%H:%M')"
      stop_children
      rm -f "$WINNER" "$PRIVATE_DIR"/acquire-*.status
      deployed=0
      attempt=0
      unhealthy=0
      IFS=',' read -r -a pool_arr <<< "${META_GPU_POOL:-g4,a100}"
      local idx=0 slug spec_line
      for slug in "${pool_arr[@]}"; do
        spec_line="$(gpu_spec_for_slug "$slug" 2>/dev/null)" || continue
        # 前 2 路立即并发，第 3 路起按优先级小幅错峰并受全局 2/min 配额槽位保护
        local start_delay=0
        if [ "$idx" -ge 2 ]; then
          start_delay=$(( (idx - 1) * 3 ))
        fi
        # shellcheck disable=SC2086
        ACQUIRE_DEADLINE="$end_epoch" \
          ACQUIRE_INTERVAL="${META_RETRY_WAIT:-90}" \
          ACQUIRE_MAX_INTERVAL="${META_MAX_RETRY_WAIT:-600}" \
          ACQUIRE_CIRCUIT_BREAKER="${META_CIRCUIT_BREAKER:-20}" \
          ACQUIRE_START_DELAY="$start_delay" \
          ACQUIRE_PRIORITY_INDEX="$idx" \
          bash "$ROOT/scripts/ninfer/acquire-gpu.sh" "$slug" $spec_line >>"$LOG" 2>&1 &
        workers="${workers:+${workers} }$!"
        idx=$((idx + 1))
      done
      local workers_alive=1 running_jobs wp occupied_hit=0 st_file
      while window_open && [ ! -s "$WINNER" ]; do
        occupied_hit=0
        for slug in "${pool_arr[@]}"; do
          st_file="$PRIVATE_DIR/acquire-${slug}.status"
          if grep -q '^OCCUPIED ' "$st_file" 2>/dev/null; then
            occupied_hit=1
            break
          fi
        done
        [ "$occupied_hit" -eq 1 ] && break

        workers_alive=0
        running_jobs="$(jobs -pr)"
        for wp in $workers; do
          if grep -qx "$wp" <<<"$running_jobs"; then
            workers_alive=1
            break
          fi
        done
        [ "$workers_alive" -eq 1 ] || break
        sleep 5 & wait $!
      done
      if [ ! -s "$WINNER" ]; then
        if [ "$occupied_hit" -eq 0 ]; then
          for slug in "${pool_arr[@]}"; do
            st_file="$PRIVATE_DIR/acquire-${slug}.status"
            if grep -q '^OCCUPIED ' "$st_file" 2>/dev/null; then
              occupied_hit=1
              break
            fi
          done
        fi
        if [ "$occupied_hit" -eq 1 ]; then
          # 同账号云端已有外部/未认领实例：立即停掉其余在睡抢卡进程并优雅收盘，WINNER 为空故绝不误杀外部机器
          running_jobs="$(jobs -pr)"
          for wp in $workers; do
            if grep -qx "$wp" <<<"$running_jobs"; then
              kill -TERM "$wp" 2>/dev/null || true
            fi
          done
          for wp in $workers; do wait "$wp" 2>/dev/null || true; done
          workers=""
          shutdown_window "检测到同账号云端已有在线实例，已自动停止本端抢卡"
          return 0
        fi
        # 仅当全部已启动抢卡子进程均已退出，且全部已启用机型均已熔断时才判定为熔断收盘
        if [ "$workers_alive" -eq 0 ]; then
          local all_circuit_open=1
          for slug in "${pool_arr[@]}"; do
            st_file="$PRIVATE_DIR/acquire-${slug}.status"
            if ! grep -q '^CIRCUIT_OPEN ' "$st_file" 2>/dev/null; then
              all_circuit_open=0
              break
            fi
          done
          if [ "$all_circuit_open" -eq 1 ]; then
            shutdown_window "连续抢卡失败触发熔断"
            return 0
          fi
          if window_open; then
            shutdown_window "抢卡子进程异常退出"
            return 1
          fi
        fi
        break
      fi
      # 一方已抢到，立即终止其余仍在退避睡眠中的抢卡子进程，避免长时间残留
      running_jobs="$(jobs -pr)"
      for wp in $workers; do
        if grep -qx "$wp" <<<"$running_jobs"; then
          kill -TERM "$wp" 2>/dev/null || true
        fi
      done
      for wp in $workers; do wait "$wp" 2>/dev/null || true; done
      workers=""
      sess="$(winner_session)"
      [ -n "$sess" ] || { sleep 1; continue; }
      report PHASE "已抢到 $sess $(date '+%H:%M')"
      note "抢到 $sess"
    fi

    # ---- 抢到机器立刻拉起独立会话保活 ----
    if [ -n "$sess" ] && ! keepalive_alive_for "$sess"; then
      note "抢到即拉起保活：$sess"
      start_keepalive_detached "$sess"
    fi

    # ---- 热重启无感续接快路径：会话在线且推理服务已健康时跳过重部署（UNKNOWN 时复探 2 次防误重部署） ----
    if [ "$deployed" -eq 0 ] && [ "$attempt" -eq 0 ] && [ "$resume_fastpath" = "1" ] && [ -n "$sess" ]; then
      resume_fastpath=0
      local _rb_ok=0 _rb_try _rb_st=""
      if health_ok; then
        _rb_ok=1
      else
        for _rb_try in 1 2 3; do
          _rb_st="$(probe backend "$sess")"
          if [ "$_rb_st" = "HEALTHY" ]; then
            _rb_ok=1
            break
          elif [ "$_rb_st" = "UNHEALTHY" ]; then
            break
          fi
          [ "$_rb_try" -lt 3 ] && { sleep 5 & wait $!; }
        done
      fi
      if [ "$_rb_ok" -eq 1 ]; then
        deployed=1
        if [ "${META_ONLINE_SINCE:-0}" -le 0 ]; then
          META_ONLINE_SINCE="$(date +%s)"
          write_meta
        fi
        note "热重启无感续接成功：${sess} 已在线且推理服务健康，跳过重部署并已恢复双保险保活"
        report PHASE "${sess} 服务正常 $(date '+%H:%M')"
      fi
    fi

    # ---- 2. 按机型部署 ----
    if [ "$deployed" -eq 0 ] && [ "$attempt" -gt 0 ]; then
      case "$(probe backend "$sess")" in
        HEALTHY)
          deployed=1
          META_ONLINE_SINCE="$(date +%s)"
          write_meta
          note "$sess 后端已恢复" ;;
        UNHEALTHY)
          if [ "$attempt" -ge 3 ]; then
            if [ "$end_epoch" -eq 0 ] && usage_budget_open; then
              note "$sess 连续三次部署失败且确认后端异常，释放后重新申请"
              if colab stop -s "$sess" >>"$LOG" 2>&1; then
                rm -f "$WINNER"
              fi
              sleep 60 & wait $!
              continue
            fi
            note "$sess 连续三次部署失败且已确认后端异常，提前结束窗口避免继续计费"
            shutdown_window "部署失败"
            return 1
          fi ;;
        *) report PHASE "$sess 部署状态未知，暂缓重试"; sleep 60 & wait $!; continue ;;
      esac
    fi
    if [ "$deployed" -eq 0 ]; then
      report PHASE "部署 $sess $(date '+%H:%M')"
      note "开始部署 $sess"
      window_open || break
      attempt=$((attempt + 1))
      local win_slug="${sess%-ninfer}"
      if [ -f "$ROOT/scripts/ninfer/deploy-unified.sh" ] && { [ -f "$PRIVATE_DIR/active-deploy-plan.json" ] || [ ! -f "$ROOT/scripts/ninfer/deploy-${win_slug}.sh" ]; }; then
        NINFER_SESSION="$sess" NINFER_GPU_ID="$win_slug" \
          bash "$ROOT/scripts/ninfer/deploy-unified.sh" >>"$LOG" 2>&1 &
      else
        bash "$ROOT/scripts/ninfer/deploy-${win_slug}.sh" >>"$LOG" 2>&1 &
      fi
      deploy_pid=$!
      local deploy_rc=0
      wait "$deploy_pid" || deploy_rc=$?
      deploy_pid=""
      if [ "$deploy_rc" -eq 0 ]; then
        deployed=1
        META_ONLINE_SINCE="$(date +%s)"
        write_meta
        note "$sess 部署完成"
      else
        local post_deploy_state=""
        if [ "$deploy_rc" -eq 42 ]; then
          post_deploy_state="OFFLINE"
        else
          post_deploy_state="$(probe session "$sess")"
        fi
        if [ "$post_deploy_state" = "OFFLINE" ]; then
          note "部署途中会话 $sess 已被平台回收（deploy_rc=${deploy_rc}）"
          flush_usage_segment
          stop_children
          rm -f "$WINNER" "$PRIVATE_DIR"/acquire-*.status
          rmdir "$LOCKDIR" 2>/dev/null || true
          deployed=0
          attempt=0
          unhealthy=0
          sess=""
          if [ "${META_REAPPLY_ON_DEPLOY_RECYCLE:-true}" = "true" ] && window_open; then
            META_ROUND=$(( ${META_ROUND:-1} + 1 ))
            META_ACQUIRE_STARTED_AT="$(date +%s)"
            write_meta
            note "已开启部署中回收自动回退：重置为排队抢卡（第 ${META_ROUND} 轮，计时已归零）"
            report PHASE "部署中被回收，自动回退重抢 $(date '+%H:%M')"
            continue
          fi
          shutdown_window "部署途中会话被回收（未开启自动重抢）"
          return 0
        fi
        note "$sess 部署失败（第 ${attempt} 次，rc=${deploy_rc}），下一轮重新核对"
        report PHASE "$sess 部署未确认"
        sleep 30 & wait $!
        continue
      fi
    fi

    # ---- 3. 保活 ----
    if ! keepalive_alive_for "$sess"; then
      note "拉起保活：$sess"
      start_keepalive_detached "$sess"
    fi

    # ---- 4. 分 5 分钟巡逻，期间每 60 秒看一次健康 ----
    local i
    for i in $(seq 1 5); do
      window_open || break
      sleep 60 & wait $!
      window_open || break
      case "$(probe session "$sess")" in
        OFFLINE) note "会话 $sess 消失"; flush_usage_segment; break ;;
        ONLINE) ;;
        *) report PHASE "$sess 状态未知，保留会话"; unhealthy=0; continue ;;
      esac
      if health_ok; then
        unhealthy=0
        report PHASE "$sess 服务正常 $(date '+%H:%M')"
        continue
      fi
      backend="$(probe backend "$sess")"
      note "公网异常，$sess 后端=${backend:-UNKNOWN}"
      case "$backend" in
        HEALTHY) unhealthy=0; report PHASE "$sess 后端健康，检查公网链路" ;;
        UNHEALTHY)
          unhealthy=$((unhealthy + 1))
          report PHASE "$sess 后端连续异常 $unhealthy 次"
          if [ "$unhealthy" -eq 2 ] && window_open; then
            restart_supervise "$sess"
          fi ;;
        *) unhealthy=0; report PHASE "$sess 后端状态未知" ;;
      esac
    done
  done

  if ! usage_budget_open; then
    shutdown_window "达到累计使用时长上限"
  else
    shutdown_window "到结束时刻"
  fi
}

list_active_sessions() {
  local listing
  listing="$(colab sessions 2>>"$LOG")" || return 1
  # 常规会话返回会话名，孤儿会话 [?] 返回真实 endpoint ID，确保 cmd_stop 可彻底释放无主实例
  printf '%s\n' "$listing" | python3 -c '
import re, sys
for raw in sys.stdin:
    m = re.match(r"^\[([^\]]+)\]\s+(\S+)\s+\|\s+Hardware:", raw.strip())
    if not m: continue
    name, ep = m.group(1).strip(), m.group(2).strip()
    print(ep if name == "?" else name)
'
}

stop_independent_slot_workers() {
  local spf spid scmd i
  for spf in "$PRIVATE_DIR"/slot-*.pid; do
    [ -f "$spf" ] || continue
    spid="$(cat "$spf" 2>/dev/null || true)"
    if [[ "$spid" =~ ^[1-9][0-9]*$ ]]; then
      scmd="$(ps -p "$spid" -o command= 2>/dev/null || true)"
      if [[ "$scmd" == *"slot_worker.py"* ]]; then
        note "收到手动收盘，停止独立槽位进程 pid=$spid"
        kill -TERM -- "-$spid" 2>/dev/null || kill -TERM "$spid" 2>/dev/null || true
        for i in $(seq 1 15); do
          kill -0 "$spid" 2>/dev/null || break
          sleep 0.3
        done
      fi
    fi
    rm -f "$spf" "${spf%.pid}.paused"
  done
}

stop_extra_account_sessions() {
  # 遍历 accounts.json 中全部已登记的非默认 Colab 账号，分别在其隔离 HOME 沙箱中释放活跃云端会话
  [ -f "$PRIVATE_DIR/accounts/accounts.json" ] || return 0
  python3 -B - "$ROOT" "$PRIVATE_DIR" <<'PY' >>"$LOG" 2>&1
import re, subprocess, sys
from pathlib import Path

root = Path(sys.argv[1])
priv = Path(sys.argv[2])
sys.path.insert(0, str(root))
from app import account_pool

failed = 0
for acct in account_pool.list_accounts(priv):
    aid = acct["id"]
    if aid == account_pool.DEFAULT_ACCOUNT_ID:
        continue
    if not account_pool.has_account_token(priv, aid):
        continue
    rc, out, err = account_pool.run_colab_cli_for_account(priv, aid, ["sessions"], timeout=20)
    if rc != 0:
        print(f"[multi-stop] 账号 {aid} 查询会话失败 rc={rc}: {(err or out).strip()[:160]}")
        failed = 1
        continue
    targets = []
    for line in (out or "").splitlines():
        m = re.match(r"^\s*\[([^\]]+)\]\s+", line)
        if not m:
            continue
        name = m.group(1).strip()
        if name == "?":
            ep_m = re.search(r"\b((?:gpu|tpu|cpu|m)-[a-z0-9-]+)\b", line, re.I)
            if ep_m:
                targets.append(ep_m.group(1))
        elif re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", name):
            targets.append(name)
    for tgt in dict.fromkeys(targets):
        rc_s, out_s, err_s = account_pool.run_colab_cli_for_account(priv, aid, ["stop", "-s", tgt], timeout=35)
        comb = ((out_s or "") + " " + (err_s or "")).lower()
        if rc_s == 0 or "not found" in comb:
            print(f"[multi-stop] 已释放非默认账号 {aid} 云端会话：{tgt}")
        else:
            print(f"[multi-stop] 释放非默认账号 {aid} 会话失败：{tgt} rc={rc_s}")
            failed = 1
sys.exit(failed)
PY
}

cmd_stop() {
  # 仅用户显式调用 stop 时写入带时间戳的显式释放标记（120s TTL），允许常驻进程执行 colab stop 释放显卡
  date +%s >"$EXPLICIT_STOP_FILE"
  rm -f "$RESUME_FILE"
  stop_independent_slot_workers
  local pid pgid
  pid="$(running_pid)"
  if [ -n "$pid" ]; then
    note "收到手动收盘，通知常驻进程 pid=$pid"
    # 若之前处于暂停（SIGSTOP）状态，先唤醒进程组再发 SIGTERM，避免挂死无法收盘
    pgid="$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' ' || true)"
    if [[ "$pgid" =~ ^[1-9][0-9]*$ ]]; then
      kill -CONT -- "-$pgid" 2>/dev/null || true
    fi
    kill -CONT "$pid" 2>/dev/null || true
    kill -TERM "$pid" 2>/dev/null
    local i
    for i in $(seq 1 30); do
      running_pid >/dev/null || break
      sleep 2
    done
    if running_pid >/dev/null; then
      rm -f "$EXPLICIT_STOP_FILE"
      echo '仍在等待在途请求结束，请稍后查看 status 和 colab usage'
      return 1
    fi
  fi
  stop_keepalive_procs
  local fpf fwd_pid
  for fpf in "$PRIVATE_DIR"/local-forward.pid "$PRIVATE_DIR"/local-forward-*.pid; do
    [ -f "$fpf" ] || continue
    fwd_pid="$(cat "$fpf" 2>/dev/null || true)"
    [ -n "$fwd_pid" ] && kill "$fwd_pid" 2>/dev/null || true
    rm -f "$fpf"
  done
  # 常驻进程已自行收盘时这里是空操作；没有常驻进程时由这里兜底
  if [ -f "$WINNER" ]; then
    shutdown_window "手动收盘" || { rm -f "$EXPLICIT_STOP_FILE"; echo "停止结果待核对"; return 1; }
  else
    local active name remaining failed=0
    active="$(list_active_sessions)" || {
      report STOP_PENDING "无法查询云端会话，停止结果未确认"
      rm -f "$PIDFILE" "$EXPLICIT_STOP_FILE"
      echo '无法查询云端会话，请核对 colab usage 与日志'
      return 1
    }
    if [ -n "$active" ]; then
      note "未发现本地胜出记录，释放云端已有会话"
      while IFS= read -r name; do
        [ -n "$name" ] || continue
        if colab stop -s "$name" >>"$LOG" 2>&1; then
          note "已释放云端会话：$name"
        else
          note "释放云端会话未确认：$name"
          failed=1
        fi
      done <<< "$active"
      remaining="$(list_active_sessions)" || {
        report STOP_PENDING "释放后无法复查云端会话"
        rm -f "$PIDFILE" "$EXPLICIT_STOP_FILE"
        echo '释放后无法复查云端会话，请核对 colab usage 与日志'
        return 1
      }
      if [ "$failed" -ne 0 ] || [ -n "$remaining" ]; then
        report STOP_PENDING "已有机器释放未确认，请核对 colab usage"
        rm -f "$PIDFILE" "$EXPLICIT_STOP_FILE"
        echo '已有机器释放未确认，请核对 colab usage 与日志'
        return 1
      fi
    fi
    rm -f "$PIDFILE" "$EXPLICIT_STOP_FILE" "$RESUME_FILE"
    rmdir "$LOCKDIR" 2>/dev/null || true
    if [ -n "$active" ]; then
      report STOPPED "手动收盘并释放已有机器"
    else
      report STOPPED "手动收盘"
    fi
  fi
  stop_extra_account_sessions || {
    report STOP_PENDING "部分非默认 Colab 账号云端会话释放未确认，请核对各账号用量与日志"
    rm -f "$EXPLICIT_STOP_FILE"
    echo "部分非默认账号停止结果待核对，请查看日志"
    return 1
  }
  rm -f "$EXPLICIT_STOP_FILE" "$RESUME_FILE"
  echo "已停止。若申请时中断，请用 colab usage 核对云端分配。"
}

cmd_status() {
  cat "$STATUS" 2>/dev/null || echo "无状态文件"
  local pid
  pid="$(running_pid)"
  if [ -n "$pid" ]; then
    echo "常驻进程在跑：pid $pid"
  else
    echo "常驻进程未在跑"
  fi
  local sess
  sess="$(winner_session)"
  [ -n "$sess" ] && echo "本场胜者：$sess"
  pgrep -fl 'keepalive.sh|acquire-gpu.sh' 2>/dev/null || true
}

case "${1:-}" in
  start) cmd_start "${2:-20:00}" "${3:-auto}" "${4:-today}" ;;
  resume) cmd_resume ;;
  stop) cmd_stop ;;
  status) cmd_status ;;
  _running) running_pid ;;
  _run) cmd_run "${2:?缺少结束时刻}" "${3:-auto}" ;;
  *)
    echo "用法：$0 {start [HH:MM] | resume | stop | status}"
    exit 1
    ;;
esac
