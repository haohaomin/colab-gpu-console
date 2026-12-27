#!/bin/bash
# 双保险真保活脚本（v6.0）：
#   1. 控制面核对：通过 colab_state.py 交叉确认会话分配存在（OFFLINE 立即退出，UNKNOWN 绝不误杀）；
#   2. 活跃面真保活（KEEPALIVE_MODE=dual，默认）：每轮通过 stdin 管道调用短连接 `colab exec`
#      刷新官方 Runtime Proxy Token、激活 Jupyter 内核执行态并探测 127.0.0.1:18080/health；
#   3. 零残留轻量 Torch CUDA 微计算（KEEPALIVE_TORCH_ENABLED=true，默认每 300s 一次）：
#      先用零显存占用的 nvidia-smi 核对空闲显存 >= 1536 MiB，再在短命子进程中跑一次
#      256x256 FP16 微计算后立刻退出子进程，100% 归还 CUDA primary context 绝不常驻吃显存；
#      关闭 Torch 时全程不 import torch；
#   4. 兼容纯只读模式（KEEPALIVE_MODE=readonly），并支持 SIGTERM 秒级中断退出。
set -uo pipefail
umask 077

SESSION="${1:-}"
INTERVAL="${2:-${KEEPALIVE_INTERVAL:-120}}"
if [[ ! "$SESSION" =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.-]*$ || ! "$INTERVAL" =~ ^[1-9][0-9]*$ ]]; then
  echo "用法：$0 <会话名> [正整数间隔秒数]" >&2
  exit 1
fi

MODE="${KEEPALIVE_MODE:-dual}"
case "$MODE" in
  dual|readonly) ;;
  *) MODE="dual" ;;
esac
TORCH_ENABLED="${KEEPALIVE_TORCH_ENABLED:-true}"
TORCH_INTERVAL="${KEEPALIVE_TORCH_INTERVAL:-300}"
TORCH_MIN_FREE_MB="${KEEPALIVE_TORCH_MIN_FREE_MB:-1536}"
[[ "$TORCH_INTERVAL" =~ ^[1-9][0-9]*$ ]] || TORCH_INTERVAL=300
[[ "$TORCH_MIN_FREE_MB" =~ ^[1-9][0-9]*$ ]] || TORCH_MIN_FREE_MB=1536

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
STATUS="$ROOT/private/keepalive-${SESSION}.status"
LOG="$ROOT/private/logs/keepalive-${SESSION}.log"
PIDFILE="$ROOT/private/keepalive-${SESSION}.pid"
export PATH="${PATH:+${PATH}:}$HOME/.local/bin:/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin"
export COLAB_CLI_REQUEST_TIMEOUT=45

mkdir -p "$ROOT/private/logs" || exit 1
echo "$$" >"$PIDFILE"
spid=""
cleanup_ka() {
  [ -n "${spid:-}" ] && kill "$spid" 2>/dev/null || true
  rm -f "$PIDFILE"
}
trap 'cleanup_ka; exit 0' TERM INT
trap 'cleanup_ka' EXIT

stamp() { date '+%F %T'; }
report() {
  local tmp="${STATUS}.tmp.$$"
  printf '%s %s %s\n' "$1" "$(stamp)" "${2:-}" >"$tmp" && mv -f "$tmp" "$STATUS"
  printf '%s %s %s\n' "$(stamp)" "$1" "${2:-}" >>"$LOG"
}

run_kernel_heartbeat() {
  local do_torch="$1"
  local min_free="$2"
  local py_code
  py_code="import subprocess, sys, time, urllib.request
t0 = time.monotonic()
hcode = '0'
try:
    with urllib.request.urlopen('http://127.0.0.1:18080/health', timeout=3) as r:
        hcode = str(r.status)
except Exception:
    hcode = '0'
free_mb = -1
free_tag = '-'
try:
    out = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
        stderr=subprocess.DEVNULL, text=True, timeout=5
    ).strip().splitlines()
    if out:
        free_mb = int(float(out[0].strip()))
        free_tag = f'{free_mb / 1024.0:.1f}G'
except Exception:
    pass
torch_tag = 'off'
if ${do_torch}:
    if free_mb >= 0 and free_mb < ${min_free}:
        torch_tag = 'skip_low_vram'
    else:
        sub_code = (
            'import time, torch\n'
            'if not torch.cuda.is_available(): print(\"no_cuda\"); raise SystemExit(0)\n'
            'ts = time.monotonic()\n'
            'a = torch.randn((256, 256), device=\"cuda\", dtype=torch.float16)\n'
            'b = torch.randn((256, 256), device=\"cuda\", dtype=torch.float16)\n'
            '_ = float((a @ b).sum().item())\n'
            'torch.cuda.synchronize()\n'
            'print(f\"{(time.monotonic() - ts) * 1000.0:.1f}ms\")\n'
        )
        try:
            r = subprocess.run([sys.executable, '-c', sub_code], capture_output=True, text=True, timeout=18)
            line = (r.stdout or '').strip().splitlines()
            torch_tag = line[-1].strip() if (r.returncode == 0 and line) else 'none'
        except Exception:
            torch_tag = 'none'
print(f'HB_OK kernel=OK torch={torch_tag} free={free_tag} health={hcode} rtt={int((time.monotonic()-t0)*1000)}ms', flush=True)
"
  # google-colab-cli 0.8.1 exec 无 -c 选项，内联代码须通过 stdin 管道传入
  printf '%s\n' "$py_code" | colab exec -s "$SESSION" --timeout 35 2>>"$LOG"
}

count=0
last_torch_epoch=0
if [ "$MODE" = "dual" ]; then
  if [ "$TORCH_ENABLED" = "true" ]; then
    report START "双保险真保活启动（内核每 ${INTERVAL}s + 轻量 Torch 每 ${TORCH_INTERVAL}s，安全显存余量 ${TORCH_MIN_FREE_MB}MiB）"
  else
    report START "双保险真保活启动（内核与官方通道每 ${INTERVAL}s，Torch 关闭）"
  fi
else
  report START "只读监测启动，间隔 ${INTERVAL}s"
fi

while true; do
  state="$(python3 "$ROOT/scripts/ninfer/colab_state.py" session "$SESSION" 2>>"$LOG")" || state=UNKNOWN
  case "$state" in
    ONLINE)
      count=$((count + 1))
      if [ "$MODE" = "dual" ]; then
        now_ep="$(date +%s)"
        do_torch="False"
        if [ "$TORCH_ENABLED" = "true" ] && [ $((now_ep - last_torch_epoch)) -ge "$TORCH_INTERVAL" ]; then
          do_torch="True"
        fi
        hb_out=""
        hb_rc=0
        hb_out="$(run_kernel_heartbeat "$do_torch" "$TORCH_MIN_FREE_MB")" || hb_rc=$?
        hb_line="$(printf '%s\n' "$hb_out" | grep -E 'HB_OK ' | tail -n 1 || true)"
        if [ "$hb_rc" -eq 0 ] && [ -n "$hb_line" ]; then
          if [ "$do_torch" = "True" ]; then
            last_torch_epoch="$now_ep"
          fi
          meta_kv="${hb_line#*HB_OK }"
          report ALIVE "第 ${count} 次双保险真保活在线（mode=dual ${meta_kv}）"
        else
          # exec 偶发网络抖动或内核正忙：云端列表仍确认 ONLINE，严禁误杀
          report ALIVE "第 ${count} 次保活在线（mode=dual exec_warn=rc${hb_rc}，云端会话仍在列表）"
        fi
      else
        report ALIVE "第 ${count} 次只读巡检在线（mode=readonly 会话仍在分配列表）"
      fi
      ;;
    OFFLINE)
      report GONE "会话不在列表，分配数量已核对，结束原因未知"
      exit 1
      ;;
    *)
      report UNKNOWN "会话状态无法确认，等待下次检查"
      ;;
  esac
  sleep "$INTERVAL" &
  spid=$!
  wait "$spid" || exit 0
  spid=""
done
