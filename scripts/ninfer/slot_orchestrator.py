#!/usr/bin/env python3
"""Colab 多机并发 / 热备槽位编排器（v6.0）。

由 daily-window.sh _run 在 TARGET_MACHINES >= 2 时调用：
- 按 target_machines（2~3）派生独立槽位线程，每个槽位独立推进 acquiring -> deploying -> online；
- 支持同机型多开（如 g4-ninfer + g4-ninfer-2）与兼容混机型补位两用；
- 所有槽位共享全局 2 次/分钟 rate_limiter.py 防 429；
- 每个槽位独立维护 acquire_started_at，回收或部署中回退重抢瞬间立刻归零计时并清零连败退避首试；
- 同机部署非 42 失败最多就地重试 3 次，严禁抛弃在线机重抢造成孤儿泄漏；
- 若补位槽触发 Google 单号并发上限（TooManyAssignmentsError），仅该槽降频标注 quota_cap，绝不影响已在线节点；
- 独立 io_lock + 唯一临时文件原子落盘，无多线程写盘竞态；
- 收到 SIGTERM 或到达截止时间/在线时长上限时，先等待线程退出再并发释放全部活跃槽位并核对退出，零僵尸进程。
"""

import json
import os
import random
import re
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT / "app") not in sys.path:
    sys.path.insert(0, str(ROOT / "app"))
import timing_history  # noqa: E402

PRIVATE_DIR = Path(os.environ.get("COLAB_PRIVATE_DIR") or (ROOT / "private")).expanduser().resolve()
LOG_DIR = PRIVATE_DIR / "logs"
WINDOW_LOG = LOG_DIR / "daily-window.log"
ACQUIRE_LOG = LOG_DIR / "acquire-gpu.log"
STATUS_FILE = PRIVATE_DIR / "daily-window.status"
META_FILE = PRIVATE_DIR / "daily-window.meta"
SLOTS_FILE = PRIVATE_DIR / "cluster-slots.json"
ACTIVE_PLAN_FILE = PRIVATE_DIR / "active-deploy-plan.json"
RATE_STATE = PRIVATE_DIR / ".colab-api-rate.json"
GATEWAY_INTERNAL_PORT_BASE = 18100
EXPLICIT_STOP_FILE = PRIVATE_DIR / ".explicit-stop-release"
RESUME_FILE = PRIVATE_DIR / ".resume-on-boot"

GPU_SPECS = {
    "g4": ("G4", False),
    "h100": ("H100", False),
    "a100": ("A100", True),
    "a100_std": ("A100", False),
    "l4": ("L4", False),
    "t4": ("T4", False),
}


def stamp():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def short_hm():
    return datetime.now().strftime("%H:%M")


def _pid_cmdline_matches(pid: int, keywords) -> bool:
    if pid <= 1:
        return False
    cmd = ""
    proc_cmd = Path(f"/proc/{pid}/cmdline")
    if proc_cmd.is_file():
        try:
            cmd = proc_cmd.read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="ignore")
        except OSError:
            cmd = ""
    if not cmd:
        try:
            p = subprocess.run(["ps", "-p", str(pid), "-o", "command="], capture_output=True, text=True, timeout=2)
            cmd = (p.stdout or "").strip()
        except Exception:
            return False
    low = cmd.lower()
    return any(k.lower() in low for k in keywords)


QUOTA_CAP_KEYWORDS = (
    "toomanyassignments",
    "too_many_assignments",
    "too many assignments",
    "too many sessions",
    "max concurrent",
    "maximum concurrent assignments",
    "exceeded maximum concurrent",
    "too_many_active_runtimes",
    "too many active runtimes",
)


def is_quota_cap_error(err_text: str) -> bool:
    low = str(err_text or "").lower()
    return any(k in low for k in QUOTA_CAP_KEYWORDS)


def env_int(name, default, low=0, high=10**9):
    try:
        v = int(float(os.environ.get(name, default)))
    except (TypeError, ValueError):
        v = default
    return max(low, min(high, v))


def env_bool(name, default=True):
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return str(raw).strip().lower() in ("1", "true", "yes", "on")


def session_name_for_slot(slug, slot_id):
    return f"{slug}-ninfer" if slot_id == 1 else f"{slug}-ninfer-{slot_id}"


def atomic_write_text(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}"
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def is_explicit_stop_active(ttl_seconds=120):
    """检查是否存在有效期内（默认 120s）的显式释放标记，过期残留自动清理防误释放显卡。"""
    if not EXPLICIT_STOP_FILE.is_file():
        return False
    now = time.time()
    try:
        first_line = EXPLICIT_STOP_FILE.read_text(encoding="utf-8", errors="ignore").splitlines()[0].strip()
        if first_line.isdigit() and len(first_line) >= 9:
            age = now - int(first_line)
            if -10 <= age <= ttl_seconds:
                return True
            EXPLICIT_STOP_FILE.unlink(missing_ok=True)
            return False
    except Exception:
        pass
    try:
        age = now - EXPLICIT_STOP_FILE.stat().st_mtime
        if age <= ttl_seconds:
            return True
    except OSError:
        return False
    EXPLICIT_STOP_FILE.unlink(missing_ok=True)
    return False


class ClusterOrchestrator:
    def __init__(self):
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.io_lock = threading.Lock()
        self.active_procs = set()
        self.keepalive_procs = {}  # sess_name -> Popen
        self.known_sessions = set()  # 所有曾被分配且尚未明确释放的会话，用于兜底释放防泄漏
        self.all_circuit_open = False

        self.target_machines = env_int("TARGET_MACHINES", 2, 1, 5)
        raw_pool = os.environ.get("GPU_POOL", "g4")
        pool = []
        for item in raw_pool.split(","):
            s = item.strip().lower()
            if s == "a100_hm":
                s = "a100"
            if s in GPU_SPECS and s not in pool:
                pool.append(s)
        self.gpu_pool = pool or ["g4"]

        self.end_epoch = env_int("META_END_EPOCH", 0, 0, 2**31 - 1)
        self.max_usage_seconds = env_int("META_MAX_USAGE_SECONDS", 0, 0, 86400 * 30)
        self.retry_wait = env_int("ACQUIRE_INTERVAL", 90, 5, 600)
        self.max_retry_wait = max(self.retry_wait, env_int("ACQUIRE_MAX_INTERVAL", 600, 30, 1800))
        self.circuit_breaker = env_int("ACQUIRE_CIRCUIT_BREAKER", 20, 0, 200)
        self.keepalive_interval = env_int("KEEPALIVE_INTERVAL", 120, 10, 1800)
        self.keepalive_mode = os.environ.get("KEEPALIVE_MODE", "dual").strip().lower()
        if self.keepalive_mode not in ("dual", "readonly"):
            self.keepalive_mode = "dual"
        self.keepalive_torch_enabled = env_bool("KEEPALIVE_TORCH_ENABLED", True)
        self.keepalive_torch_interval = env_int("KEEPALIVE_TORCH_INTERVAL", 300, 60, 1800)
        self.reapply_on_recycle = env_bool("REAPPLY_ON_RECYCLE", True)
        self.reapply_on_deploy_recycle = env_bool("REAPPLY_ON_DEPLOY_RECYCLE", True)
        self.assign_backend = os.environ.get("COLAB_ASSIGN_BACKEND", "api").strip().lower()
        self.rate_limit_max = env_int("COLAB_RATE_LIMIT_MAX_PER_MIN", 2, 1, 20)
        self.rate_limit_window = env_int("COLAB_RATE_LIMIT_WINDOW", 62, 10, 300)

        # 读取冻结的异构多机计划（若存在 machines 数组，则每个槽位拥有独立机型池、模型与内部回环端口）
        plan_machines = []
        default_model = {}
        try:
            if ACTIVE_PLAN_FILE.is_file():
                plan_data = json.loads(ACTIVE_PLAN_FILE.read_text(encoding="utf-8"))
                if isinstance(plan_data, dict):
                    default_model = plan_data.get("selectedModel") or {}
                    if isinstance(plan_data.get("machines"), list) and plan_data["machines"]:
                        plan_machines = plan_data["machines"][:5]
        except Exception:
            plan_machines = []

        if plan_machines:
            self.target_machines = len(plan_machines)

        now = int(time.time())
        self.run_started_at = env_int("META_RUN_STARTED_AT", now, 0, 2**31 - 1) or now
        self.resume_existing = env_bool("RESUME_EXISTING", False)
        self._resumed_slots = {}
        self.accumulated_usage_seconds = 0
        self.slot_configs = {}
        self.slots = {}
        for sid in range(1, self.target_machines + 1):
            m_cfg = plan_machines[sid - 1] if sid - 1 < len(plan_machines) else None
            if isinstance(m_cfg, dict):
                s_pool = [
                    str(g).strip().lower() for g in (m_cfg.get("gpuPool") or self.gpu_pool)
                    if str(g).strip().lower() in GPU_SPECS
                ] or list(self.gpu_pool)
                s_model = m_cfg.get("selectedModel") if isinstance(m_cfg.get("selectedModel"), dict) else None
                s_label = str(m_cfg.get("label") or f"机器 #{sid}").strip() or f"机器 #{sid}"
                s_ka_only = bool(m_cfg.get("keepaliveOnly", False))
                s_specs = m_cfg.get("specs_by_gpu") if isinstance(m_cfg.get("specs_by_gpu"), dict) else {}
                s_port = int(m_cfg.get("internalPort") or (GATEWAY_INTERNAL_PORT_BASE + sid))
            else:
                s_pool = list(self.gpu_pool)
                s_model = default_model if isinstance(default_model, dict) and default_model else None
                s_label = f"机器 #{sid}"
                s_ka_only = False
                s_specs = {}
                s_port = GATEWAY_INTERNAL_PORT_BASE + sid

            self.slot_configs[sid] = {
                "slot_id": sid,
                "label": s_label,
                "gpu_pool": s_pool,
                "hetero": isinstance(m_cfg, dict),
                "selected_model": s_model,
                "keepalive_only": s_ka_only,
                "specs_by_gpu": s_specs,
                "internal_port": s_port,
            }
            pref_slug = s_pool[0] if m_cfg else s_pool[(sid - 1) % len(s_pool)]
            self.slots[sid] = {
                "run_id": timing_history.generate_run_id(sid, ts=now),
                "slot_id": sid,
                "label": s_label,
                "state": "acquiring",
                "session": "",
                "gpu": "",
                "gpu_pool": list(s_pool),
                "preferred_gpu": pref_slug,
                "model_id": "" if s_ka_only else str((s_model or {}).get("model_id") or (s_model or {}).get("id") or ""),
                "model_name": "仅保活（不部署模型）" if s_ka_only else str((s_model or {}).get("name") or ""),
                "modality": "" if s_ka_only else str((s_model or {}).get("modality") or ""),
                "engine": "" if s_ka_only else str((s_model or {}).get("engine") or ""),
                "keepalive_only": s_ka_only,
                "internal_port": s_port,
                "round": 1,
                "acquire_started_at": now,
                "acquired_at": 0,
                "deploy_started_at": 0,
                "online_since": 0,
                "paused_seconds": 0,
                "deploy_retries": 0,
                "attempts_round": 0,
                "fail_streak": 0,
                "next_retry_at": 0,
                "last_error": "",
                "quota_cap": False,
                "deploy_log": str(LOG_DIR / f"deploy-slot-{sid}.log"),
                "stage_timings": {},
                "updated_at": stamp(),
            }
        if self.resume_existing:
            self._load_resume_state()

    def _load_resume_state(self):
        """热重启续接时从磁盘恢复累计在线时长与各槽位会话信息。"""
        try:
            if META_FILE.is_file():
                for ln in META_FILE.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if ln.startswith("ACCUMULATED_USAGE_SECONDS="):
                        self.accumulated_usage_seconds = max(0, int(ln.split("=", 1)[1].strip() or "0"))
                        break
        except Exception:
            pass
        try:
            if not SLOTS_FILE.is_file():
                return
            data = json.loads(SLOTS_FILE.read_text(encoding="utf-8"))
            for item in data.get("slots") or []:
                sid = int(item.get("slot_id") or 0)
                if sid not in self.slots:
                    continue
                prev_sess = str(item.get("session") or "").strip()
                prev_gpu = str(item.get("gpu") or "").strip().lower()
                prev_state = str(item.get("state") or "").strip().lower()
                if prev_sess and prev_state in ("online", "deploying"):
                    s = self.slots[sid]
                    s["session"] = prev_sess
                    s["gpu"] = prev_gpu or s["preferred_gpu"]
                    s["state"] = prev_state
                    s["round"] = max(1, int(item.get("round") or 1))
                    s["acquire_started_at"] = int(item.get("acquire_started_at") or s["acquire_started_at"])
                    s["acquired_at"] = int(item.get("acquired_at") or 0)
                    s["deploy_started_at"] = int(item.get("deploy_started_at") or s["acquired_at"] or 0)
                    s["online_since"] = int(item.get("online_since") or 0)
                    if item.get("run_id"):
                        s["run_id"] = str(item["run_id"])
                    self.known_sessions.add(prev_sess)
                    self._resumed_slots[sid] = {
                        "session": prev_sess,
                        "gpu": s["gpu"],
                        "state": prev_state,
                    }
        except Exception:
            pass

    def log_window(self, msg):
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        try:
            with self.io_lock:
                with open(WINDOW_LOG, "a", encoding="utf-8") as f:
                    f.write(f"{stamp()} {msg}\n")
        except OSError:
            pass

    def log_acquire(self, slug, slot_id, msg):
        """写标准格式供 server.py parse_acquire_log_metrics 与 humanize_log_text 精准解析。"""
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        try:
            with self.io_lock:
                with open(ACQUIRE_LOG, "a", encoding="utf-8") as f:
                    f.write(f"{stamp()} [{slug}] {msg} [槽位{slot_id}]\n")
        except OSError:
            pass

    def current_usage_seconds(self):
        now = int(time.time())
        with self.lock:
            total = self.accumulated_usage_seconds
            for s in self.slots.values():
                if s["state"] == "online" and s["online_since"] > 0:
                    total += max(0, now - s["online_since"])
            return total

    def window_open(self):
        if self.stop_event.is_set():
            return False
        if self.end_epoch > 0 and int(time.time()) >= self.end_epoch:
            return False
        if self.max_usage_seconds > 0 and self.current_usage_seconds() >= self.max_usage_seconds:
            return False
        return True

    def _sync_slot_history(self, slot_snapshot, status_override=None, end_reason="", ended_at=0):
        s = dict(slot_snapshot or {})
        run_id = str(s.get("run_id") or "").strip()
        if not run_id:
            return
        now = int(time.time())
        st_raw = str(status_override or s.get("state") or "running").strip().lower()
        if st_raw in ("acquiring", "paused", "deploying"):
            hist_status = "running"
        elif st_raw in timing_history.ALL_STATUSES:
            hist_status = st_raw
        else:
            hist_status = "running"
        is_terminal = hist_status in timing_history.TERMINAL_STATUSES
        end_ts = int(ended_at or (now if is_terminal else 0))
        stages = timing_history.build_stage_timings(
            state=s.get("state") or "acquiring",
            acquire_started_at=int(s.get("acquire_started_at") or 0),
            acquired_at=int(s.get("acquired_at") or 0),
            deploy_started_at=int(s.get("deploy_started_at") or 0),
            online_since=int(s.get("online_since") or 0),
            ended_at=end_ts,
            paused_seconds=int(s.get("paused_seconds") or 0),
            keepalive_only=bool(s.get("keepalive_only")),
            attempts_round=int(s.get("attempts_round") or 0),
            deploy_retries=int(s.get("deploy_retries") or 0),
            deploy_log_path=s.get("deploy_log") or "",
            now_ts=now,
        )
        retention_cfg = None
        if is_terminal:
            cfg_file = PRIVATE_DIR / "console_config.json"
            if cfg_file.is_file():
                try:
                    retention_cfg = timing_history.normalize_retention_config(
                        json.loads(cfg_file.read_text(encoding="utf-8")).get("historyRetention")
                    )
                except Exception:
                    retention_cfg = timing_history.normalize_retention_config({})
        timing_history.upsert_run(
            {
                "run_id": run_id,
                "slot_id": int(s.get("slot_id") or 1),
                "slot_label": str(s.get("label") or f"机器 #{s.get('slot_id', 1)}"),
                "account_id": "default",
                "gpu_pool": list(s.get("gpu_pool") or []),
                "acquired_gpu": str(s.get("gpu") or ""),
                "session_name": str(s.get("session") or ""),
                "model_id": str(s.get("model_id") or ""),
                "model_name": str(s.get("model_name") or ""),
                "engine": str(s.get("engine") or ""),
                "modality": str(s.get("modality") or ""),
                "keepalive_only": bool(s.get("keepalive_only")),
                "cache_source": str(stages.get("cache_source") or "none"),
                "round_num": int(s.get("round") or 1),
                "attempts_count": int(s.get("attempts_round") or 0),
                "deploy_retries": int(s.get("deploy_retries") or 0),
                "paused_seconds": int(s.get("paused_seconds") or 0),
                "started_at": int(s.get("acquire_started_at") or now),
                "acquired_at": int(s.get("acquired_at") or 0),
                "online_at": int(s.get("online_since") or 0),
                "ended_at": end_ts,
                "acquire_duration_s": int((stages.get("acquire") or {}).get("duration_s") or 0),
                "deploy_duration_s": int((stages.get("deploy") or {}).get("duration_s") or 0),
                "cold_start_duration_s": int(stages.get("cold_start_duration_s") or 0),
                "online_duration_s": int((stages.get("online") or {}).get("duration_s") or 0),
                "stage_timings": stages,
                "status": hist_status,
                "end_reason": str(end_reason or s.get("last_error") or ""),
                "updated_at": now,
            },
            db_path=timing_history.get_db_path(PRIVATE_DIR),
            retention_cfg=retention_cfg,
        )

    def write_snapshot(self, stopped_at=0):
        now = int(time.time())
        with self.io_lock:
            with self.lock:
                for s in self.slots.values():
                    s["stage_timings"] = timing_history.build_stage_timings(
                        state=s.get("state") or "acquiring",
                        acquire_started_at=int(s.get("acquire_started_at") or 0),
                        acquired_at=int(s.get("acquired_at") or 0),
                        deploy_started_at=int(s.get("deploy_started_at") or 0),
                        online_since=int(s.get("online_since") or 0),
                        ended_at=int(stopped_at or 0),
                        paused_seconds=int(s.get("paused_seconds") or 0),
                        keepalive_only=bool(s.get("keepalive_only")),
                        attempts_round=int(s.get("attempts_round") or 0),
                        deploy_retries=int(s.get("deploy_retries") or 0),
                        deploy_log_path=s.get("deploy_log") or "",
                        now_ts=now,
                    )
                slots_list = [dict(self.slots[k]) for k in sorted(self.slots)]
                online_slots = [s for s in slots_list if s["state"] == "online"]
                deploy_slots = [s for s in slots_list if s["state"] == "deploying"]
                acq_slots = [s for s in slots_list if s["state"] == "acquiring"]
                earliest_acq = min((s["acquire_started_at"] for s in acq_slots if s["acquire_started_at"] > 0), default=0)
                earliest_online = min((s["online_since"] for s in online_slots if s["online_since"] > 0), default=0)
                max_round = max((s["round"] for s in slots_list), default=1)
                acc_usage = self.accumulated_usage_seconds
                payload = {
                    "schema_version": 1,
                    "target_machines": self.target_machines,
                    "online_count": len(online_slots),
                    "deploying_count": len(deploy_slots),
                    "acquiring_count": len(acq_slots),
                    "gpu_pool": list(self.gpu_pool),
                    "updated_at": stamp(),
                    "slots": slots_list,
                }
                if online_slots:
                    sess_names = ",".join(s["session"] for s in online_slots)
                    phase_line = f"PHASE {stamp()} 集群在线 {len(online_slots)}/{self.target_machines} ({sess_names}) 服务正常 {short_hm()}"
                elif deploy_slots:
                    sess_names = ",".join(s["session"] for s in deploy_slots)
                    phase_line = f"PHASE {stamp()} 部署 {sess_names} ({len(deploy_slots)}/{self.target_machines}) {short_hm()}"
                else:
                    phase_line = f"PHASE {stamp()} 多机抢卡 0/{self.target_machines} {short_hm()}"

            try:
                atomic_write_text(SLOTS_FILE, json.dumps(payload, ensure_ascii=False, indent=2))
            except OSError:
                pass
            if not self.stop_event.is_set():
                try:
                    atomic_write_text(STATUS_FILE, phase_line + "\n")
                except OSError:
                    pass
            try:
                if META_FILE.is_file():
                    lines = META_FILE.read_text(encoding="utf-8", errors="ignore").splitlines()
                    kv = {}
                    order = []
                    for ln in lines:
                        if "=" in ln:
                            k, v = ln.split("=", 1)
                            if k not in kv:
                                order.append(k)
                            kv[k] = v
                    kv["ROUND"] = str(max_round)
                    if earliest_acq > 0:
                        kv["ACQUIRE_STARTED_AT"] = str(earliest_acq)
                    kv["TARGET_MACHINES"] = str(self.target_machines)
                    kv["ONLINE_SINCE"] = str(earliest_online)
                    kv["ACCUMULATED_USAGE_SECONDS"] = str(acc_usage)
                    if stopped_at > 0:
                        kv["RUN_STOPPED_AT"] = str(stopped_at)
                    for k in ("ROUND", "ACQUIRE_STARTED_AT", "TARGET_MACHINES", "ONLINE_SINCE", "ACCUMULATED_USAGE_SECONDS", "RUN_STOPPED_AT"):
                        if k in kv and k not in order:
                            order.append(k)
                    atomic_write_text(META_FILE, "\n".join(f"{k}={kv[k]}" for k in order) + "\n")
            except OSError:
                pass

    def _run_cancellable(self, cmd, env=None, timeout=120, log_file=None):
        import tempfile as _tf
        fh = None
        tmp_cap = None
        proc = None
        if log_file is not None:
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            fh = open(log_file, "a", encoding="utf-8")
            stdout_target = fh
        else:
            tmp_cap = _tf.TemporaryFile(mode="w+t", encoding="utf-8", errors="replace")
            stdout_target = tmp_cap
        stderr_target = subprocess.STDOUT
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(ROOT),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=stdout_target,
                stderr=stderr_target,
                text=True,
                start_new_session=True,
            )
            with self.lock:
                self.active_procs.add(proc)
            deadline = time.monotonic() + timeout
            out = ""
            while True:
                rc = proc.poll()
                if rc is not None:
                    if tmp_cap is not None:
                        try:
                            tmp_cap.seek(0)
                            out = tmp_cap.read() or ""
                        except Exception:
                            out = ""
                    return rc, out
                if self.stop_event.is_set() or time.monotonic() >= deadline:
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                    except OSError:
                        try:
                            proc.terminate()
                        except OSError:
                            pass
                    try:
                        proc.wait(timeout=8)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                        except OSError:
                            pass
                        try:
                            proc.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            pass
                    if tmp_cap is not None:
                        try:
                            tmp_cap.seek(0)
                            out = tmp_cap.read() or ""
                        except Exception:
                            out = ""
                    return (130 if self.stop_event.is_set() else 124), out
                time.sleep(0.4)
        finally:
            if proc is not None:
                with self.lock:
                    self.active_procs.discard(proc)
            if fh is not None:
                fh.close()
            if tmp_cap is not None:
                try:
                    tmp_cap.close()
                except OSError:
                    pass

    def probe_session_with_reason(self, sess_name, mode="session"):
        """线程安全探测云端会话状态，直接返回 (state, reason) 元组避免多线程共享属性竞态。"""
        rc, out = self._run_cancellable(
            ["python3", str(ROOT / "scripts" / "ninfer" / "colab_state.py"), mode, sess_name],
            timeout=30,
        )
        raw_lines = [ln.strip() for ln in (out or "").splitlines() if ln.strip()]
        valid_states = ("ONLINE", "OFFLINE", "UNKNOWN", "OCCUPIED")
        status_lines = [ln for ln in raw_lines if ln in valid_states]
        diag_lines = [ln for ln in raw_lines if ln not in valid_states]
        reason = diag_lines[-1][:140] if diag_lines else (f"rc={rc}" if rc != 0 else "")
        state = status_lines[-1] if (rc == 0 and status_lines) else "UNKNOWN"
        return state, reason

    def probe_session(self, sess_name, mode="session"):
        state, _ = self.probe_session_with_reason(sess_name, mode=mode)
        return state

    def start_keepalive(self, sess_name):
        with self.lock:
            old = self.keepalive_procs.get(sess_name)
            if old is not None and old.poll() is None:
                return
            self.keepalive_procs.pop(sess_name, None)
        pid_file = PRIVATE_DIR / f"keepalive-{sess_name}.pid"
        if pid_file.is_file():
            try:
                kp = int(pid_file.read_text(encoding="utf-8").strip())
                os.kill(kp, 0)
                return
            except Exception:
                pass
        env = os.environ.copy()
        env["KEEPALIVE_MODE"] = self.keepalive_mode
        env["KEEPALIVE_TORCH_ENABLED"] = "true" if self.keepalive_torch_enabled else "false"
        env["KEEPALIVE_TORCH_INTERVAL"] = str(self.keepalive_torch_interval)
        with open(WINDOW_LOG, "a", encoding="utf-8") as lf:
            proc = subprocess.Popen(
                ["bash", str(ROOT / "scripts" / "ninfer" / "keepalive.sh"), sess_name, str(self.keepalive_interval)],
                cwd=str(ROOT),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=lf,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        with self.lock:
            self.keepalive_procs[sess_name] = proc

    def stop_keepalive(self, sess_name):
        if not sess_name:
            return
        with self.lock:
            proc = self.keepalive_procs.pop(sess_name, None)
        if proc is not None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except OSError:
                try:
                    proc.terminate()
                except OSError:
                    pass
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except OSError:
                    pass
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    pass
        pid_file = PRIVATE_DIR / f"keepalive-{sess_name}.pid"
        if pid_file.is_file():
            try:
                kp = int(pid_file.read_text(encoding="utf-8").strip())
                if _pid_cmdline_matches(kp, ("keepalive.sh", "bash")):
                    try:
                        os.killpg(os.getpgid(kp), signal.SIGTERM)
                    except OSError:
                        os.kill(kp, signal.SIGTERM)
            except Exception:
                pass
            pid_file.unlink(missing_ok=True)

    def stop_local_forward(self, sess_name):
        if not sess_name:
            return
        fwd_pid_file = PRIVATE_DIR / f"local-forward-{sess_name}.pid"
        if not fwd_pid_file.is_file():
            return
        try:
            fp = int(fwd_pid_file.read_text(encoding="utf-8").strip())
            if fp > 1 and _pid_cmdline_matches(fp, ("ssh", "colab")):
                try:
                    os.kill(fp, signal.SIGTERM)
                except OSError:
                    pass
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline:
                    try:
                        os.kill(fp, 0)
                    except OSError:
                        break
                    time.sleep(0.1)
                else:
                    try:
                        os.kill(fp, signal.SIGKILL)
                    except OSError:
                        pass
        except Exception:
            pass
        fwd_pid_file.unlink(missing_ok=True)

    def calc_backoff(self, streak):
        wait_sec = self.retry_wait
        if streak >= 4:
            step = min(4, (streak - 1) // 3)
            wait_sec = self.retry_wait * (2 ** step)
        jitter_cap = min(15, wait_sec // 10)
        if jitter_cap > 0:
            wait_sec += random.randint(0, jitter_cap)
        return min(self.max_retry_wait, wait_sec)

    def wait_rate_slot(self, slot_id):
        if self.assign_backend == "cli":
            return 0
        rl = ROOT / "scripts" / "ninfer" / "rate_limiter.py"
        if not rl.is_file():
            return 0
        try:
            p = subprocess.run(
                ["python3", str(rl), str(RATE_STATE), "--max", str(self.rate_limit_max), "--window", str(self.rate_limit_window)],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=10,
            )
            w = int((p.stdout or "0").strip() or "0")
            return max(0, w + (slot_id - 1)) if w > 0 else 0
        except Exception:
            return 0

    def reset_slot_for_reacquire(self, slot_id, inc_round=False, prev_status="recycled", prev_reason="槽位下线，自动重抢"):
        now = int(time.time())
        with self.lock:
            prev_snap = dict(self.slots[slot_id])
            s = self.slots[slot_id]
            if inc_round:
                s["round"] = int(s["round"]) + 1
            s["run_id"] = timing_history.generate_run_id(slot_id, ts=now)
            s["state"] = "acquiring"
            s["session"] = ""
            s["gpu"] = ""
            s["acquire_started_at"] = now
            s["acquired_at"] = 0
            s["deploy_started_at"] = 0
            s["online_since"] = 0
            s["paused_seconds"] = 0
            s["deploy_retries"] = 0
            s["attempts_round"] = 0
            s["fail_streak"] = 0
            s["next_retry_at"] = 0
            s["last_error"] = ""
            s["quota_cap"] = False
            s["updated_at"] = stamp()
            new_snap = dict(s)
        self._sync_slot_history(prev_snap, status_override=prev_status, end_reason=prev_reason, ended_at=now)
        self._sync_slot_history(new_snap, status_override="running")
        self.write_snapshot()

    def slot_worker(self, slot_id):
        with self.lock:
            resumed = self._resumed_slots.pop(slot_id, None)
        if slot_id > 1 and not resumed:
            self.stop_event.wait(min(6, (slot_id - 1) * 3))

        sc = self.slot_configs.get(slot_id) or {}
        slot_pool = list(sc.get("gpu_pool") or self.gpu_pool)
        keepalive_only = bool(sc.get("keepalive_only", False))
        internal_port = int(sc.get("internal_port") or (GATEWAY_INTERNAL_PORT_BASE + slot_id))
        specs_by_gpu = sc.get("specs_by_gpu") or {}

        while self.window_open():
            # 阶段 1：独立抢卡（热重启续接且原会话仍在线时直接跳过抢卡；异构槽按专属池顺序，同构多机错峰轮转）
            rotated = slot_pool if (sc.get("hetero") and slot_pool) else (
                self.gpu_pool[(slot_id - 1) % len(self.gpu_pool):] + self.gpu_pool[:(slot_id - 1) % len(self.gpu_pool)]
            )
            acquired_slug = ""
            acquired_sess = ""
            skip_deploy_after_resume = False
            cand_idx = 0

            if resumed and resumed.get("session"):
                prev_sess = resumed["session"]
                prev_gpu = resumed.get("gpu") or rotated[0]
                prev_state = resumed.get("state") or ""
                resumed = None
                st = "UNKNOWN"
                for probe_try in range(3):
                    st = self.probe_session(prev_sess, mode="session")
                    if st in ("ONLINE", "OFFLINE"):
                        break
                    # 瞬时 UNKNOWN 时绝不丢弃在线机：立刻拉起保活兜底并短退避复探
                    self.start_keepalive(prev_sess)
                    if probe_try < 2 and self.window_open():
                        self.stop_event.wait(8)
                if st == "ONLINE" or (st != "OFFLINE" and prev_state == "online"):
                    acquired_slug, acquired_sess = prev_gpu, prev_sess
                    with self.lock:
                        self.known_sessions.add(prev_sess)
                    if prev_state == "online":
                        skip_deploy_after_resume = True
                        self.log_window(f"槽位 {slot_id} 热重启无感续接：{prev_sess} 云端状态={st}，跳过重部署并立即恢复双保险保活")
                    else:
                        self.log_window(f"槽位 {slot_id} 热重启续接：{prev_sess} 云端状态={st}（原处于部署态），继续完成部署并恢复保活")
                elif st == "OFFLINE":
                    self.log_window(f"槽位 {slot_id} 热重启续接发现 {prev_sess} 已确认下线，回退重新抢卡")
                    self.reset_slot_for_reacquire(slot_id, inc_round=False)
                else:
                    # 原部署态遇到持续 UNKNOWN：保留会话先拉保活再继续部署复查，不制造孤儿
                    acquired_slug, acquired_sess = prev_gpu, prev_sess
                    with self.lock:
                        self.known_sessions.add(prev_sess)
                    self.log_window(f"槽位 {slot_id} 热重启续接探测 {prev_sess} 暂不可知（UNKNOWN），保守保留会话与保活")

            while self.window_open() and not acquired_sess:
                slug = rotated[cand_idx % len(rotated)]
                cand_idx += 1
                api_gpu, high_mem = GPU_SPECS[slug]
                sess_name = session_name_for_slot(slug, slot_id)

                st, probe_reason = self.probe_session_with_reason(sess_name, mode="multi_allocate")
                if st == "ONLINE":
                    acquired_slug, acquired_sess = slug, sess_name
                    with self.lock:
                        self.known_sessions.add(sess_name)
                    self.log_acquire(slug, slot_id, f"READY session={sess_name}（已存在直接认领）")
                    break
                if st != "OFFLINE":
                    reason = probe_reason or "状态未明"
                    with self.lock:
                        self.slots[slot_id]["last_error"] = f"云端会话状态未确认（{reason}），15s 后复探"
                        self.slots[slot_id]["updated_at"] = stamp()
                    self.log_acquire(slug, slot_id, f"PROBE state={st} reason={reason}（15s 后复探）")
                    self.write_snapshot()
                    self.stop_event.wait(15)
                    continue

                slot_wait = self.wait_rate_slot(slot_id)
                if slot_wait > 0:
                    with self.lock:
                        self.slots[slot_id]["next_retry_at"] = int(time.time()) + slot_wait
                        self.slots[slot_id]["updated_at"] = stamp()
                    self.write_snapshot()
                    self.stop_event.wait(slot_wait)
                    continue

                if not self.window_open():
                    break

                with self.lock:
                    self.slots[slot_id]["attempts_round"] += 1
                    self.slots[slot_id]["preferred_gpu"] = slug
                    self.slots[slot_id]["next_retry_at"] = 0
                    self.slots[slot_id]["updated_at"] = stamp()
                self.write_snapshot()

                if self.assign_backend == "cli":
                    cmd = ["colab", "new", "-s", sess_name, "--gpu", api_gpu]
                    if high_mem:
                        cmd.append("--high-mem")
                else:
                    cmd = ["python3", str(ROOT / "scripts" / "ninfer" / "colab_api_assign.py"), "-s", sess_name, "--gpu", api_gpu]
                    if high_mem:
                        cmd.append("--high-mem")

                rc, out = self._run_cancellable(cmd, timeout=110)
                if "Session READY" in out:
                    with self.lock:
                        self.known_sessions.add(sess_name)
                    if self.stop_event.is_set():
                        return
                    acquired_slug, acquired_sess = slug, sess_name
                    self.log_acquire(slug, slot_id, f"READY session={sess_name}")
                    break
                if self.stop_event.is_set():
                    return

                raw_out = (out or "").strip()
                if "Traceback (most recent call last):" in raw_out:
                    tb_lines = [ln.strip() for ln in raw_out.splitlines() if ln.strip()]
                    tail_err = tb_lines[-1] if tb_lines else raw_out
                    one_line = f"分配脚本异常：{tail_err}"[:500]
                else:
                    one_line = re.sub(r"\s+", " ", raw_out)[:500] or f"分配失败 rc={rc}"
                is_quota_cap = is_quota_cap_error(one_line)

                with self.lock:
                    s = self.slots[slot_id]
                    if is_quota_cap:
                        s["state"] = "quota_cap"
                        s["quota_cap"] = True
                        s["last_error"] = "Google 单账号并发上限（账号下已有在线实例占满名额），降频每 5 分钟复探"
                        s["next_retry_at"] = int(time.time()) + 300
                        s["updated_at"] = stamp()
                        wait_s = 300
                    else:
                        s["state"] = "acquiring"
                        s["quota_cap"] = False
                        s["fail_streak"] += 1
                        wait_s = self.calc_backoff(s["fail_streak"])
                        s["last_error"] = one_line
                        s["next_retry_at"] = int(time.time()) + wait_s
                        s["updated_at"] = stamp()
                        streak_now = s["fail_streak"]
                self.write_snapshot()

                if is_quota_cap:
                    self.log_acquire(slug, slot_id, f"QUOTA_CAP Google 单账号并发上限，降频每 5 分钟复探（{one_line}）")
                    self.log_window(f"槽位 {slot_id} 触发 Google 单账号并发上限，降频每 5 分钟复探，不影响在线槽位")
                    self.stop_event.wait(300)
                    with self.lock:
                        if self.slots[slot_id]["state"] == "quota_cap":
                            self.slots[slot_id]["state"] = "acquiring"
                            self.slots[slot_id]["quota_cap"] = False
                            self.slots[slot_id]["updated_at"] = stamp()
                    self.write_snapshot()
                    continue

                self.log_acquire(slug, slot_id, f"FAIL (连败 {streak_now} 次，退避 {wait_s}s) {one_line}")
                if self.circuit_breaker > 0 and streak_now >= self.circuit_breaker:
                    with self.lock:
                        self.slots[slot_id]["state"] = "circuit_open"
                        self.slots[slot_id]["updated_at"] = stamp()
                        snap_cb = dict(self.slots[slot_id])
                        all_cb = all(v["state"] == "circuit_open" for v in self.slots.values())
                        if all_cb:
                            self.all_circuit_open = True
                    self._sync_slot_history(snap_cb, status_override="circuit_open", end_reason=f"连续失败 {streak_now} 次触发熔断")
                    self.write_snapshot()
                    self.log_acquire(slug, slot_id, f"CIRCUIT_OPEN 连续失败 {streak_now} 次（达到熔断阈值 {self.circuit_breaker}）")
                    self.log_window(f"槽位 {slot_id} 连续失败 {streak_now} 次触发熔断")
                    if all_cb:
                        self.stop_event.set()
                    return
                self.stop_event.wait(wait_s)

            if not acquired_sess or not self.window_open():
                break

            # 阶段 2：抢到即拉起双保险真保活；热重启续接或仅保活直接上线，否则按专属 deploy-spec 最多重试 3 次部署
            self.start_keepalive(acquired_sess)
            deployed_ok = False
            recycled_during_deploy = False

            if skip_deploy_after_resume:
                deployed_ok = True
            elif keepalive_only:
                self.log_window(f"槽位 {slot_id}（{sc.get('label', f'机器 #{slot_id}')}）抢到 {acquired_sess}（{acquired_slug.upper()}），配置为仅保活模式，直接进入在线护航态")
                now_acq = int(time.time())
                with self.lock:
                    s = self.slots[slot_id]
                    s["state"] = "online"
                    s["session"] = acquired_sess
                    s["gpu"] = acquired_slug
                    s["acquired_at"] = now_acq
                    s["deploy_started_at"] = now_acq
                    s["online_since"] = now_acq
                    s["fail_streak"] = 0
                    s["next_retry_at"] = 0
                    s["last_error"] = ""
                    s["updated_at"] = stamp()
                    snap = dict(s)
                self._sync_slot_history(snap, status_override="online")
                self.write_snapshot()
                deployed_ok = True
            else:
                self.log_window(f"槽位 {slot_id}（{sc.get('label', f'机器 #{slot_id}')}）抢到 {acquired_sess}（{acquired_slug.upper()}），立即拉起双保险保活并部署")
                now_acq = int(time.time())
                with self.lock:
                    s = self.slots[slot_id]
                    s["state"] = "deploying"
                    s["session"] = acquired_sess
                    s["gpu"] = acquired_slug
                    s["acquired_at"] = now_acq
                    s["deploy_started_at"] = now_acq
                    s["fail_streak"] = 0
                    s["next_retry_at"] = 0
                    s["last_error"] = ""
                    s["updated_at"] = stamp()
                    snap = dict(s)
                self._sync_slot_history(snap, status_override="running")
                self.write_snapshot()

                for deploy_attempt in range(1, 4):
                    if not self.window_open():
                        break
                    deploy_env = os.environ.copy()
                    deploy_env["NINFER_SESSION"] = acquired_sess
                    deploy_env["NINFER_GPU_ID"] = acquired_slug
                    deploy_env["NINFER_SLOT_ID"] = str(slot_id)
                    deploy_env["NINFER_LOCAL_FORWARD_PORT"] = str(internal_port)
                    deploy_env["NINFER_DEPLOY_LOG"] = str(LOG_DIR / f"deploy-slot-{slot_id}.log")
                    # 为异构槽位写出专属临时 deploy-spec，避免各槽位互相覆盖
                    slot_spec = specs_by_gpu.get(acquired_slug)
                    if isinstance(slot_spec, dict) and slot_spec:
                        spec_path = PRIVATE_DIR / f"deploy-spec-slot-{slot_id}-{int(time.time())}.json"
                        try:
                            atomic_write_text(spec_path, json.dumps(slot_spec, ensure_ascii=False, indent=2))
                            deploy_env["NINFER_DEPLOY_SPEC"] = str(spec_path)
                        except OSError:
                            pass
                    deploy_rc, _ = self._run_cancellable(
                        ["bash", str(ROOT / "scripts" / "ninfer" / "deploy-unified.sh")],
                        env=deploy_env,
                        timeout=3600,
                        log_file=WINDOW_LOG,
                    )
                    if self.stop_event.is_set():
                        return
                    if deploy_rc == 0:
                        deployed_ok = True
                        break

                    post_state = "OFFLINE" if deploy_rc == 42 else self.probe_session(acquired_sess, mode="session")
                    if post_state == "OFFLINE":
                        recycled_during_deploy = True
                        self.stop_keepalive(acquired_sess)
                        self.stop_local_forward(acquired_sess)
                        with self.lock:
                            self.known_sessions.discard(acquired_sess)
                        self.log_window(f"槽位 {slot_id} 部署途中 {acquired_sess} 被回收（rc={deploy_rc}）")
                        break
                    with self.lock:
                        self.slots[slot_id]["deploy_retries"] = deploy_attempt
                    self.log_window(f"槽位 {slot_id}（{acquired_sess}）第 {deploy_attempt}/3 次部署未确认（rc={deploy_rc}），仍在同机复查重试")
                    if deploy_attempt < 3:
                        self.stop_event.wait(30)

            if not self.window_open():
                break

            if recycled_during_deploy:
                if self.reapply_on_deploy_recycle and self.window_open():
                    self.log_window(f"槽位 {slot_id} 自动回退重抢并重置排队计时")
                    self.reset_slot_for_reacquire(slot_id, inc_round=True, prev_status="recycled", prev_reason="部署途中会话被回收")
                    continue
                with self.lock:
                    snap = dict(self.slots[slot_id])
                    self.slots[slot_id]["state"] = "stopped"
                    self.slots[slot_id]["session"] = ""
                    self.slots[slot_id]["updated_at"] = stamp()
                self._sync_slot_history(snap, status_override="recycled", end_reason="部署途中会话被回收")
                self.write_snapshot()
                return

            if not deployed_ok:
                # 同机连续 3 次部署均失败：主动释放该故障机器防白扣费，再按策略归零重抢或停止槽位
                self.stop_keepalive(acquired_sess)
                self.stop_local_forward(acquired_sess)
                self.log_window(f"槽位 {slot_id}（{acquired_sess}）连续 3 次部署失败，主动释放故障实例避免白扣费")
                try:
                    subprocess.run(["colab", "stop", "-s", acquired_sess], stdin=subprocess.DEVNULL, capture_output=True, timeout=35)
                except Exception as stop_exc:
                    self.log_window(f"槽位 {slot_id} 释放故障实例 {acquired_sess} 异常：{stop_exc}")
                with self.lock:
                    self.known_sessions.discard(acquired_sess)
                if self.reapply_on_deploy_recycle and self.window_open():
                    self.reset_slot_for_reacquire(slot_id, inc_round=True, prev_status="deploy_failed", prev_reason="同机连续 3 次部署失败")
                    continue
                with self.lock:
                    snap = dict(self.slots[slot_id])
                    self.slots[slot_id]["state"] = "stopped"
                    self.slots[slot_id]["session"] = ""
                    self.slots[slot_id]["updated_at"] = stamp()
                self._sync_slot_history(snap, status_override="deploy_failed", end_reason="同机连续 3 次部署失败")
                self.write_snapshot()
                return

            # 阶段 3：在线巡检（仅保活模式已在阶段 2 落盘 online_since，避免重复覆写与误导日志）
            if not keepalive_only:
                self.log_window(f"槽位 {slot_id}（{acquired_sess}）部署完成并加入统一路由/负载均衡池")
                with self.lock:
                    s = self.slots[slot_id]
                    s["state"] = "online"
                    if not s.get("online_since"):
                        s["online_since"] = int(time.time())
                    s["updated_at"] = stamp()
                    snap = dict(s)
                self._sync_slot_history(snap, status_override="online")
                self.write_snapshot()

            while self.window_open():
                self.stop_event.wait(45)
                if not self.window_open():
                    break
                st = self.probe_session(acquired_sess, mode="session")
                if st == "OFFLINE":
                    now = int(time.time())
                    with self.lock:
                        snap_off = dict(self.slots[slot_id])
                        since = self.slots[slot_id]["online_since"]
                        if since > 0:
                            self.accumulated_usage_seconds += max(0, now - since)
                        self.known_sessions.discard(acquired_sess)
                    self.stop_keepalive(acquired_sess)
                    self.stop_local_forward(acquired_sess)
                    self.log_window(f"槽位 {slot_id} 会话 {acquired_sess} 已下线")
                    if self.reapply_on_recycle and self.window_open():
                        self.log_window(f"槽位 {slot_id} 按策略立刻重置计时重抢下一轮")
                        self.reset_slot_for_reacquire(slot_id, inc_round=True, prev_status="recycled", prev_reason="在线运行中会话已下线，自动重抢")
                        break
                    self._sync_slot_history(snap_off, status_override="recycled", end_reason="在线运行中会话已下线", ended_at=now)
                    with self.lock:
                        self.slots[slot_id]["online_since"] = 0
                        self.slots[slot_id]["state"] = "stopped"
                        self.slots[slot_id]["session"] = ""
                        self.slots[slot_id]["updated_at"] = stamp()
                    self.write_snapshot()
                    return
                self.start_keepalive(acquired_sess)

    def shutdown_all(self, threads, reason="收到停止信号"):
        self.stop_event.set()
        self.log_window(f"多机集群开始收盘：{reason}")
        with self.lock:
            procs = list(self.active_procs)
        for p in procs:
            try:
                os.killpg(os.getpgid(p.pid), signal.SIGTERM)
            except OSError:
                try:
                    p.terminate()
                except OSError:
                    pass
        # 先等待工作线程安全收敛，消除线程写 session 与收盘释放的竞态窗口
        for t in threads:
            t.join(timeout=12)

        now = int(time.time())
        shutdown_snaps = []
        with self.lock:
            sessions = set(self.known_sessions)
            for s in self.slots.values():
                if s.get("state") in ("acquiring", "deploying", "online", "paused"):
                    shutdown_snaps.append(dict(s))
                if s["session"]:
                    sessions.add(s["session"])
                if s["online_since"] > 0:
                    self.accumulated_usage_seconds += max(0, now - s["online_since"])
                    s["online_since"] = 0
            ka_names = set(self.keepalive_procs.keys()) | sessions
        for snap in shutdown_snaps:
            st_final = "cancelled" if not snap.get("acquired_at") else "stopped"
            self._sync_slot_history(snap, status_override=st_final, end_reason=reason, ended_at=now)
        for sess in ka_names:
            self.stop_keepalive(sess)
            self.stop_local_forward(sess)
        if sessions:
            def _stop_one(sn):
                try:
                    subprocess.run(["colab", "stop", "-s", sn], stdin=subprocess.DEVNULL, capture_output=True, timeout=35)
                except Exception:
                    pass
            with ThreadPoolExecutor(max_workers=len(sessions)) as ex:
                list(ex.map(_stop_one, sorted(sessions)))
        with self.lock:
            self.known_sessions.clear()
            for s in self.slots.values():
                s["state"] = "stopped"
                s["session"] = ""
                s["online_since"] = 0
                s["updated_at"] = stamp()
        self.write_snapshot(stopped_at=now)
        try:
            with self.io_lock:
                atomic_write_text(STATUS_FILE, f"STOPPED {stamp()} {reason}\n")
        except OSError:
            pass
        self.log_window("多机集群已全部停止")

    def detach_all(self, threads, reason="容器热重启无损脱离"):
        """热重启/发版无损脱离：先立刻刷盘状态与累计时长，再在 2.5s 内停本地子进程与保活，绝不调用 colab stop。"""
        self.stop_event.set()
        self.log_window(f"多机集群执行无损脱离（保留云端会话，不释放显卡）：{reason}")
        # 1) 信号到达第一时间先结算累计时长并原子落盘，彻底规避容器 SIGKILL 前未落盘竞态
        now = int(time.time())
        with self.lock:
            for s in self.slots.values():
                if s["state"] == "online" and s["online_since"] > 0:
                    self.accumulated_usage_seconds += max(0, now - s["online_since"])
                    s["online_since"] = 0
                s["updated_at"] = stamp()
            procs = list(self.active_procs)
        self.write_snapshot(stopped_at=0)

        # 2) 终止在途抢卡/部署子进程，并用共享 2.5s 总截止时间收敛工作线程
        for p in procs:
            try:
                os.killpg(os.getpgid(p.pid), signal.SIGTERM)
            except OSError:
                try:
                    p.terminate()
                except OSError:
                    pass
        join_deadline = time.monotonic() + 2.5
        for t in threads:
            rem = max(0.05, join_deadline - time.monotonic())
            t.join(timeout=rem)

        with self.lock:
            ka_names = set(self.keepalive_procs.keys()) | set(self.known_sessions)
            for s in self.slots.values():
                if s["session"]:
                    ka_names.add(s["session"])
        for sess in ka_names:
            self.stop_keepalive(sess)
        self.write_snapshot(stopped_at=0)
        try:
            with self.io_lock:
                atomic_write_text(STATUS_FILE, f"PHASE {stamp()} 热重启保留云端会话，等待新容器自动续接\n")
        except OSError:
            pass
        self.log_window("多机集群无损脱离完成（已保留 cluster-slots.json 供新容器自动接管）")

    def run(self):
        def _sig(_signum, _frame):
            self.stop_event.set()

        signal.signal(signal.SIGTERM, _sig)
        signal.signal(signal.SIGINT, _sig)
        self.log_window(f"多机槽位编排器启动：目标 {self.target_machines} 台，机型池 {','.join(self.gpu_pool)}，保活 {self.keepalive_mode}，resume={self.resume_existing}")
        self.write_snapshot()

        threads = []
        for sid in range(1, self.target_machines + 1):
            t = threading.Thread(target=self.slot_worker, args=(sid,), daemon=False, name=f"slot-{sid}")
            t.start()
            threads.append(t)

        while not self.stop_event.is_set() and any(t.is_alive() for t in threads):
            if not self.window_open():
                break
            time.sleep(1)

        if self.all_circuit_open:
            self.shutdown_all(threads, reason="连续抢卡失败触发熔断")
        elif self.end_epoch > 0 and int(time.time()) >= self.end_epoch:
            self.shutdown_all(threads, reason="到结束时刻")
        elif self.max_usage_seconds > 0 and self.current_usage_seconds() >= self.max_usage_seconds:
            self.shutdown_all(threads, reason="达到累计使用时长上限")
        elif is_explicit_stop_active():
            self.shutdown_all(threads, reason="收到停止信号")
        else:
            self.detach_all(threads, reason="收到容器重启信号")


if __name__ == "__main__":
    ClusterOrchestrator().run()
