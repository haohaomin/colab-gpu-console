#!/usr/bin/env python3
"""Colab API 创建配额全局滑动窗口节流器（默认 2 次 / 62 秒）。

多机型并发抢卡时，所有 acquire-gpu.sh 子进程共用同一个锁文件，
防止勾选 3~6 种 GPU 时瞬间撞上 Google Colab API 2/min 配额返回 429。

用法：
  python3 rate_limiter.py <state_file> [--max 2] [--window 62]
输出：
  0       → 已原子获取本次请求槽位，可立即发起申请
  <N>     → 当前窗口已满，请至少等待 N 秒后再试（不占位）
"""

import argparse
import fcntl
import json
import math
import time
from pathlib import Path


def try_acquire(state_file: Path, max_per_window: int = 2, window_seconds: float = 62.0) -> int:
    state_file.parent.mkdir(parents=True, exist_ok=True)
    lock_file = state_file.with_suffix(state_file.suffix + ".lock")
    with open(lock_file, "a+", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            now = time.time()
            timestamps = []
            if state_file.is_file():
                try:
                    data = json.loads(state_file.read_text(encoding="utf-8"))
                    if isinstance(data, list):
                        timestamps = [float(x) for x in data if isinstance(x, (int, float))]
                except Exception:
                    timestamps = []
            cutoff = now - window_seconds
            timestamps = [t for t in timestamps if t > cutoff]
            timestamps.sort()
            if len(timestamps) < max_per_window:
                timestamps.append(now)
                tmp = state_file.with_suffix(state_file.suffix + ".tmp")
                tmp.write_text(json.dumps(timestamps), encoding="utf-8")
                tmp.replace(state_file)
                return 0
            oldest = timestamps[0]
            wait = max(1, int(math.ceil((oldest + window_seconds) - now)))
            return wait
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("state_file")
    parser.add_argument("--max", dest="max_req", type=int, default=2)
    parser.add_argument("--window", type=float, default=62.0)
    args = parser.parse_args()
    wait = try_acquire(Path(args.state_file), max_per_window=max(1, args.max_req), window_seconds=max(5.0, args.window))
    print(wait)


if __name__ == "__main__":
    main()
