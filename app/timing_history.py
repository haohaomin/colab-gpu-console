"""抢占机器阶段耗时与历史持久化模块（100% Python 标准库，零新增依赖）。

职责：
1. 维护 ${COLAB_PRIVATE_DIR}/acquire-history.db（SQLite WAL 模式、0600 权限）单轮单行 UPSERT；
2. 双源融合解析部署 5 子阶段（优先 STAGE_MARK 埋点，缺省平滑回退旧日志锚点，带文件指纹缓存）；
3. 提供跨进程并发容错（锁超时降级跳过、绝不阻塞主流程）、僵尸活跃记录自愈封口；
4. 提供按机型聚合统计、筛选分页、脱敏 JSON 导出，以及基于 TTL/条数上限的节流清理与 dry_run 预演。
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import secrets
import sqlite3
import sys
import threading
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent

DB_FILENAME = "acquire-history.db"
DEFAULT_RETENTION_DAYS = 30
MIN_RETENTION_DAYS = 0
MAX_RETENTION_DAYS = 3650
DEFAULT_MAX_RECORDS = 1000
MIN_MAX_RECORDS = 50
MAX_MAX_RECORDS = 10000
AUTO_PRUNE_MIN_INTERVAL_SEC = 600
AUTO_PRUNE_WRITE_THRESHOLD = 20
INCREMENTAL_VACUUM_DELETE_THRESHOLD = 200

ACTIVE_STATUSES = frozenset({"running", "online"})
TERMINAL_STATUSES = frozenset({
    "stopped",
    "recycled",
    "deploy_failed",
    "cancelled",
    "circuit_open",
    "quota_cap",
    "blocked",
    "interrupted",
})
ALL_STATUSES = ACTIVE_STATUSES | TERMINAL_STATUSES

DEPLOY_SUBSTAGE_ORDER = (
    "upload_config",
    "env_deps",
    "model_fetch",
    "engine_setup",
    "service_ready",
)
DEPLOY_SUBSTAGE_LABELS = {
    "upload_config": "配置与凭据上传",
    "env_deps": "远端环境与依赖",
    "model_fetch": "模型权重拉取",
    "engine_setup": "推理引擎准备",
    "service_ready": "加载显存与探活",
}
VALID_CACHE_SOURCES = frozenset({"drive_api", "drive_mount", "drive", "hf", "mixed", "local", "none"})

_BEARER_RE = re.compile(r"\b(Bearer)\s+[^\s\"',}]+", re.I)
_HF_RE = re.compile(r"\bhf_[A-Za-z0-9]{10,}\b")
_SK_RE = re.compile(r"\bsk-[A-Za-z0-9]{16,}\b")
_GH_RE = re.compile(r"\bgh[pousr]_[A-Za-z0-9]{16,}\b")
_YA29_RE = re.compile(r"\bya29\.[A-Za-z0-9._-]{8,}\b")
_KV_SECRET_RE = re.compile(
    r"([\"']?(?:api[_-]?key|token|authorization|secret|password|access_token|refresh_token)[\"']?"
    r"(?:\s*[:=]\s*|\s+)[\"']?)[^\s\"',;})]+",
    re.I,
)
_STAGE_MARK_RE = re.compile(
    r"STAGE_MARK\s+key=([a-z0-9_]+)\s+state=([a-z_]+)\s+ts=(\d+)(.*)"
)
_STAGE_SOURCE_RE = re.compile(r"\bsource=([A-Za-z0-9_.-]+)")
_STAGE_DETAIL_RE = re.compile(r"\bdetail=(.+)$")
_CACHE_LINE_RE = re.compile(
    r"CACHE\s+stage=(\S+)\s+asset=(\S+)\s+result=(\S+)\s+seconds=([0-9.]+)"
)
_LOG_TS_RE = re.compile(r"^(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2})\b")

_PARSE_CACHE_LOCK = threading.Lock()
_PARSE_CACHE: dict[tuple[str, int, int, int], dict] = {}
_PARSE_CACHE_MAX = 64

_PRUNE_THROTTLE_LOCK = threading.Lock()
_PRUNE_THROTTLE_STATE: dict[str, dict[str, int]] = {}
_INIT_DB_LOCK = threading.Lock()
_INITIALIZED_DBS: set[str] = set()


def get_private_dir(private_dir: pathlib.Path | str | None = None) -> pathlib.Path:
    if private_dir is not None and str(private_dir).strip():
        return pathlib.Path(private_dir).expanduser()
    env_val = str(os.environ.get("COLAB_PRIVATE_DIR") or "").strip()
    if env_val:
        return pathlib.Path(env_val).expanduser()
    return ROOT / "private"


def get_db_path(private_dir: pathlib.Path | str | None = None) -> pathlib.Path:
    return get_private_dir(private_dir) / DB_FILENAME


def clamp_int(val, lo: int, hi: int, default: int) -> int:
    try:
        n = int(val)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, n))


def redact_text(text: object, max_len: int = 500) -> str:
    """统一脱敏敏感凭据，确保落盘与导出不包含明文令牌或密钥。"""
    s = str(text or "")
    if not s:
        return ""
    s = _HF_RE.sub("hf_***", s)
    s = _SK_RE.sub("sk-***", s)
    s = _GH_RE.sub("gh_***", s)
    s = _YA29_RE.sub("ya29.***", s)
    s = _BEARER_RE.sub(r"\1 ***", s)
    s = _KV_SECRET_RE.sub(r"\1***", s)
    s = re.sub(r"[\r\n\t]+", " ", s).strip()
    if max_len > 0 and len(s) > max_len:
        s = s[: max_len - 1] + "…"
    return s


def generate_run_id(slot_id: int, ts: int | None = None) -> str:
    sid = clamp_int(slot_id, 1, 99, 1)
    now = int(time.time()) if ts is None else int(ts)
    return f"slot{sid}-{now}-{secrets.token_hex(2)}"


def normalize_retention_config(raw: dict | None = None) -> dict:
    data = raw if isinstance(raw, dict) else {}
    days_raw = data.get("retentionDays", data.get("retention_days", DEFAULT_RETENTION_DAYS))
    max_raw = data.get("maxRecords", data.get("max_records", DEFAULT_MAX_RECORDS))
    auto_raw = data.get("autoPrune", data.get("auto_prune", True))
    return {
        "retentionDays": clamp_int(days_raw, MIN_RETENTION_DAYS, MAX_RETENTION_DAYS, DEFAULT_RETENTION_DAYS),
        "maxRecords": clamp_int(max_raw, MIN_MAX_RECORDS, MAX_MAX_RECORDS, DEFAULT_MAX_RECORDS),
        "autoPrune": bool(auto_raw) if auto_raw is not None else True,
    }


def _safe_chmod(path: pathlib.Path, mode: int) -> None:
    try:
        if path.exists():
            os.chmod(path, mode)
    except OSError:
        pass


def _ensure_private_permissions(db_path: pathlib.Path) -> None:
    try:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        _safe_chmod(db_path.parent, 0o700)
    except OSError:
        pass
    for p in (db_path, pathlib.Path(f"{db_path}-wal"), pathlib.Path(f"{db_path}-shm")):
        _safe_chmod(p, 0o600)


def _connect(db_path: pathlib.Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    _safe_chmod(db_path.parent, 0o700)
    conn = sqlite3.connect(str(db_path), timeout=5.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA busy_timeout=5000")
    conn.execute("PRAGMA auto_vacuum=INCREMENTAL")
    return conn


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS acquire_runs (
    run_id TEXT PRIMARY KEY,
    slot_id INTEGER NOT NULL,
    slot_label TEXT NOT NULL DEFAULT '',
    account_id TEXT NOT NULL DEFAULT 'default',
    account_label TEXT NOT NULL DEFAULT '',
    gpu_pool_json TEXT NOT NULL DEFAULT '[]',
    acquired_gpu TEXT NOT NULL DEFAULT '',
    session_name TEXT NOT NULL DEFAULT '',
    model_id TEXT NOT NULL DEFAULT '',
    model_name TEXT NOT NULL DEFAULT '',
    engine TEXT NOT NULL DEFAULT '',
    modality TEXT NOT NULL DEFAULT '',
    keepalive_only INTEGER NOT NULL DEFAULT 0,
    cache_source TEXT NOT NULL DEFAULT 'none',
    round_num INTEGER NOT NULL DEFAULT 1,
    attempts_count INTEGER NOT NULL DEFAULT 0,
    deploy_retries INTEGER NOT NULL DEFAULT 0,
    paused_seconds INTEGER NOT NULL DEFAULT 0,
    started_at INTEGER NOT NULL DEFAULT 0,
    acquired_at INTEGER NOT NULL DEFAULT 0,
    online_at INTEGER NOT NULL DEFAULT 0,
    ended_at INTEGER NOT NULL DEFAULT 0,
    acquire_duration_s INTEGER NOT NULL DEFAULT 0,
    deploy_duration_s INTEGER NOT NULL DEFAULT 0,
    cold_start_duration_s INTEGER NOT NULL DEFAULT 0,
    online_duration_s INTEGER NOT NULL DEFAULT 0,
    stages_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'running',
    end_reason TEXT NOT NULL DEFAULT '',
    updated_at INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_runs_started_at ON acquire_runs(started_at DESC);
CREATE INDEX IF NOT EXISTS idx_runs_status_ended ON acquire_runs(status, ended_at);
CREATE INDEX IF NOT EXISTS idx_runs_gpu_started ON acquire_runs(acquired_gpu, started_at DESC);
CREATE INDEX IF NOT EXISTS idx_runs_slot_started ON acquire_runs(slot_id, started_at DESC);
"""


def init_db(db_path: pathlib.Path | str | None = None) -> pathlib.Path:
    path = pathlib.Path(db_path) if db_path is not None else get_db_path()
    conn = _connect(path)
    try:
        conn.executescript(_SCHEMA_SQL)
        conn.commit()
    finally:
        conn.close()
    _ensure_private_permissions(path)
    with _INIT_DB_LOCK:
        _INITIALIZED_DBS.add(str(path.resolve()))
    return path


def _ensure_db_schema_on_conn(conn: sqlite3.Connection, path: pathlib.Path) -> None:
    key = str(path.resolve())
    with _INIT_DB_LOCK:
        already = key in _INITIALIZED_DBS
    if already and path.is_file():
        return
    conn.executescript(_SCHEMA_SQL)
    conn.commit()
    with _INIT_DB_LOCK:
        _INITIALIZED_DBS.add(key)


def _parse_log_line_ts(line: str) -> int:
    m = _LOG_TS_RE.match(line.strip())
    if not m:
        return 0
    try:
        return int(time.mktime(time.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")))
    except (ValueError, OverflowError):
        return 0


def _infer_cache_source(sources: set[str], keepalive_only: bool = False) -> str:
    if keepalive_only:
        return "none"
    clean = {s for s in sources if s and s != "none"}
    if not clean:
        return "none"
    has_drive = any(s in ("drive_api", "drive_mount", "drive") for s in clean)
    has_hf = "hf" in clean
    if has_drive and has_hf:
        return "mixed"
    if "drive_api" in clean:
        return "drive_api"
    if "drive_mount" in clean:
        return "drive_mount"
    if "drive" in clean:
        return "drive"
    if has_hf:
        return "hf"
    if "local" in clean:
        return "local"
    return "none"


def _parse_deploy_log_static(path: pathlib.Path, deploy_started_at: int) -> dict:
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return {"marks": {}, "sources": [], "has_marks": False}

    lines = text.splitlines()
    # 若提供 deploy_started_at，优先按 STAGE_MARK Unix epoch ts=（避免跨时区偏差）定位本轮起始行；
    # 若整份日志尚无任何 >= threshold 的新行，直接返回空结果，严禁回退 0 串读上一轮旧部署日志！
    start_idx = 0
    if deploy_started_at > 0:
        threshold = max(0, int(deploy_started_at) - 3)
        found_idx = -1
        for idx, raw in enumerate(lines):
            m = _STAGE_MARK_RE.search(raw)
            if m:
                if int(m.group(3)) >= threshold:
                    found_idx = idx
                    break
                continue
            ts_line = _parse_log_line_ts(raw)
            if ts_line >= threshold:
                found_idx = idx
                break
        if found_idx < 0:
            return {"marks": {}, "sources": [], "has_marks": False}
        start_idx = found_idx
    # 若该文件内包含多次部署，取最后一次 upload_config start 或 “渲染并上传配置” 之后的行
    last_reset = start_idx
    for idx in range(start_idx, len(lines)):
        ln = lines[idx]
        if "STAGE_MARK key=upload_config state=start" in ln or "渲染并上传配置（会话" in ln:
            last_reset = idx
    scoped = lines[last_reset:]

    marks: dict[str, dict] = {}
    sources: set[str] = set()
    has_marks = False

    for raw in scoped:
        cm = _CACHE_LINE_RE.search(raw)
        if cm:
            c_stage = cm.group(1).strip().lower()
            c_res = cm.group(3).strip().lower()
            if c_res in ("hit", "ok", "success", "downloaded"):
                if c_stage in ("drive_api", "drive_mount", "drive", "hf", "local"):
                    sources.add(c_stage)

        m = _STAGE_MARK_RE.search(raw)
        if not m:
            continue
        key, st, ts_str, rest = m.group(1), m.group(2), m.group(3), m.group(4) or ""
        if key not in DEPLOY_SUBSTAGE_LABELS:
            continue
        has_marks = True
        ts_val = clamp_int(ts_str, 0, 2**31 - 1, 0)
        entry = marks.setdefault(key, {
            "key": key,
            "name": DEPLOY_SUBSTAGE_LABELS[key],
            "state": "pending",
            "started_at": 0,
            "ended_at": 0,
            "source": "",
            "detail": "",
        })
        sm = _STAGE_SOURCE_RE.search(rest)
        if sm:
            src = sm.group(1).strip().lower()
            if src in VALID_CACHE_SOURCES:
                entry["source"] = src
                if src != "none":
                    sources.add(src)
        dm = _STAGE_DETAIL_RE.search(rest)
        if dm:
            entry["detail"] = redact_text(dm.group(1).strip(), max_len=160)

        if st == "start":
            entry["state"] = "running"
            if not entry["started_at"] or ts_val >= entry["started_at"]:
                entry["started_at"] = ts_val
                entry["ended_at"] = 0
        elif st in ("done", "ok"):
            entry["state"] = "done"
            if not entry["started_at"]:
                entry["started_at"] = ts_val
            entry["ended_at"] = max(entry["started_at"], ts_val)
        elif st in ("fail", "error"):
            entry["state"] = "fail"
            if not entry["started_at"]:
                entry["started_at"] = ts_val
            entry["ended_at"] = max(entry["started_at"], ts_val)
        elif st in ("skip", "skipped"):
            entry["state"] = "skipped"
            entry["started_at"] = ts_val
            entry["ended_at"] = ts_val

    if has_marks:
        return {"marks": marks, "sources": sorted(sources), "has_marks": True}

    # 旧版无 STAGE_MARK 日志平滑回退解析
    fallback_order: list[tuple[str, int, str]] = []
    cache_seconds_total = 0.0
    for raw in scoped:
        ts_val = _parse_log_line_ts(raw)
        if "渲染并上传配置" in raw or "已直传短效云盘" in raw:
            fallback_order.append(("upload_config", ts_val, "配置与凭据上传"))
        elif "开始远端统一部署" in raw or "安装 zstd" in raw or "安装并校验官方 frpc" in raw or "启动远程部署" in raw:
            fallback_order.append(("env_deps", ts_val, "远端环境与依赖检查"))
        elif "CACHE stage=" in raw or "开始恢复" in raw or "CACHE source_plan" in raw or "hf download" in raw:
            cm = _CACHE_LINE_RE.search(raw)
            if cm:
                try:
                    cache_seconds_total += float(cm.group(4))
                except ValueError:
                    pass
                src = cm.group(1).strip().lower()
                if src in VALID_CACHE_SOURCES and src != "none":
                    sources.add(src)
            fallback_order.append(("model_fetch", ts_val, redact_text(raw, 100)))
        elif any(k in raw for k in ("llama-server", "sd-server", "vLLM-Omni", "ninfer-serve", "源码编译", "预编译")):
            fallback_order.append(("engine_setup", ts_val, redact_text(raw, 100)))
        elif any(k in raw for k in ("SUPERVISING:", "新批次后端已就绪", "统一部署完成", "健康检查通过")):
            fallback_order.append(("service_ready", ts_val, redact_text(raw, 100)))

    seen_first_ts: dict[str, int] = {}
    seen_last_ts: dict[str, int] = {}
    seen_detail: dict[str, str] = {}
    for k, ts_val, det in fallback_order:
        if k not in seen_first_ts and ts_val > 0:
            seen_first_ts[k] = ts_val
        if ts_val > 0:
            seen_last_ts[k] = ts_val
        seen_detail[k] = det

    deployed_done = any("统一部署完成" in ln for ln in scoped)
    deployed_fail = any("远程部署失败" in ln or "DEPLOY_FAILED" in ln for ln in scoped)
    highest_idx = -1
    for i, k in enumerate(DEPLOY_SUBSTAGE_ORDER):
        if k in seen_detail:
            highest_idx = i

    for i, k in enumerate(DEPLOY_SUBSTAGE_ORDER):
        if i > highest_idx:
            continue
        st_ts = seen_first_ts.get(k, 0)
        next_ts = 0
        for nxt in DEPLOY_SUBSTAGE_ORDER[i + 1:]:
            if nxt in seen_first_ts:
                next_ts = seen_first_ts[nxt]
                break
        end_ts = next_ts if next_ts > 0 else seen_last_ts.get(k, st_ts)
        if i < highest_idx or deployed_done:
            st_val = "done"
        elif deployed_fail:
            st_val = "fail"
        else:
            st_val = "running"
            end_ts = 0
        dur_override = int(round(cache_seconds_total)) if (k == "model_fetch" and cache_seconds_total > 0 and st_val == "done") else 0
        marks[k] = {
            "key": k,
            "name": DEPLOY_SUBSTAGE_LABELS[k],
            "state": st_val,
            "started_at": st_ts,
            "ended_at": end_ts if st_val != "running" else 0,
            "duration_override_s": dur_override,
            "source": _infer_cache_source(sources) if k == "model_fetch" else "",
            "detail": seen_detail.get(k, ""),
        }

    return {"marks": marks, "sources": sorted(sources), "has_marks": False}


def parse_deploy_stage_marks(
    log_path: pathlib.Path | str | None,
    deploy_started_at: int = 0,
    now_ts: int | None = None,
    keepalive_only: bool = False,
) -> dict:
    """解析部署日志中的 5 个部署子阶段耗时（带文件 mtime/size 指纹缓存）。"""
    now = int(time.time()) if now_ts is None else int(now_ts)
    if keepalive_only:
        return {
            "substages": [
                {
                    "key": k,
                    "name": DEPLOY_SUBSTAGE_LABELS[k],
                    "state": "skipped",
                    "started_at": 0,
                    "ended_at": 0,
                    "duration_s": 0,
                    "source": "",
                    "detail": "仅保活模式跳过部署",
                }
                for k in DEPLOY_SUBSTAGE_ORDER
            ],
            "cache_source": "none",
            "has_marks": False,
        }

    static_data = {"marks": {}, "sources": [], "has_marks": False}
    if log_path:
        path = pathlib.Path(log_path)
        try:
            st = path.stat()
            cache_key = (str(path), st.st_mtime_ns, st.st_size, int(deploy_started_at or 0))
            with _PARSE_CACHE_LOCK:
                cached = _PARSE_CACHE.get(cache_key)
            if cached is None:
                cached = _parse_deploy_log_static(path, int(deploy_started_at or 0))
                with _PARSE_CACHE_LOCK:
                    if len(_PARSE_CACHE) >= _PARSE_CACHE_MAX:
                        _PARSE_CACHE.clear()
                    _PARSE_CACHE[cache_key] = cached
            static_data = cached
        except OSError:
            pass

    marks = static_data.get("marks") or {}
    substages = []
    for k in DEPLOY_SUBSTAGE_ORDER:
        m = marks.get(k)
        if not m:
            substages.append({
                "key": k,
                "name": DEPLOY_SUBSTAGE_LABELS[k],
                "state": "pending",
                "started_at": 0,
                "ended_at": 0,
                "duration_s": 0,
                "source": "",
                "detail": "",
            })
            continue
        st_val = str(m.get("state") or "pending")
        s_at = int(m.get("started_at") or 0)
        e_at = int(m.get("ended_at") or 0)
        override_s = int(m.get("duration_override_s") or 0)
        if override_s > 0:
            dur = override_s
        elif st_val == "running" and s_at > 0:
            dur = max(0, now - s_at)
        elif s_at > 0 and e_at >= s_at:
            dur = max(0, e_at - s_at)
        else:
            dur = 0
        substages.append({
            "key": k,
            "name": DEPLOY_SUBSTAGE_LABELS[k],
            "state": st_val,
            "started_at": s_at,
            "ended_at": e_at,
            "duration_s": dur,
            "source": str(m.get("source") or ""),
            "detail": redact_text(m.get("detail") or "", max_len=160),
        })

    return {
        "substages": substages,
        "cache_source": _infer_cache_source(set(static_data.get("sources") or []), keepalive_only=False),
        "has_marks": bool(static_data.get("has_marks")),
    }


def build_stage_timings(
    state: str,
    acquire_started_at: int = 0,
    acquired_at: int = 0,
    deploy_started_at: int = 0,
    online_since: int = 0,
    ended_at: int = 0,
    paused_seconds: int = 0,
    keepalive_only: bool = False,
    attempts_round: int = 0,
    deploy_retries: int = 0,
    deploy_log_path: pathlib.Path | str | None = None,
    substages_override: list | None = None,
    cache_source_override: str = "",
    now_ts: int | None = None,
) -> dict:
    """汇总顶层 3 阶段 + 部署 5 子阶段结构化耗时（兼容旧版状态文件无 stage_timings 场景）。"""
    now = int(time.time()) if now_ts is None else int(now_ts)
    st = str(state or "").strip().lower()
    acq_start = max(0, int(acquire_started_at or 0))
    acq_end = max(0, int(acquired_at or 0))
    dep_start = max(0, int(deploy_started_at or acq_end or 0))
    on_start = max(0, int(online_since or 0))
    end_t = max(0, int(ended_at or 0))
    paused_s = max(0, int(paused_seconds or 0))

    # 顶层 1：acquire（排队抢卡）
    if acq_start > 0 and acq_end >= acq_start:
        acq_state = "done"
        acq_raw = max(0, acq_end - acq_start)
        acq_ended = acq_end
    elif acq_start > 0 and st in ("acquiring", "paused"):
        acq_state = "paused" if st == "paused" else "running"
        acq_raw = max(0, now - acq_start)
        acq_ended = 0
    elif acq_start > 0 and end_t >= acq_start:
        acq_state = "fail" if st in ("circuit_open", "quota_cap", "blocked", "deploy_failed") else "done"
        acq_raw = max(0, end_t - acq_start)
        acq_ended = end_t
    else:
        acq_state = "done" if acq_end > 0 else "pending"
        acq_raw = 0
        acq_ended = acq_end

    acq_effective = max(0, acq_raw - paused_s)

    # 顶层 2：deploy（载入部署）
    if keepalive_only:
        dep_state = "skipped"
        dep_dur = 0
        dep_ended = dep_start
    elif dep_start > 0 and on_start >= dep_start:
        dep_state = "done"
        dep_dur = max(0, on_start - dep_start)
        dep_ended = on_start
    elif st == "deploying" and dep_start > 0:
        dep_state = "running"
        dep_dur = max(0, now - dep_start)
        dep_ended = 0
    elif dep_start > 0 and end_t >= dep_start:
        dep_state = "fail" if st == "deploy_failed" else "done"
        dep_dur = max(0, end_t - dep_start)
        dep_ended = end_t
    else:
        dep_state = "done" if (st == "online" and on_start > 0) else "pending"
        dep_dur = 0
        dep_ended = on_start if dep_state == "done" else 0

    # 顶层 3：online（在线服务）
    if on_start > 0 and st == "online" and end_t == 0:
        on_state = "running"
        on_dur = max(0, now - on_start)
        on_ended = 0
    elif on_start > 0 and end_t >= on_start:
        on_state = "done"
        on_dur = max(0, end_t - on_start)
        on_ended = end_t
    else:
        on_state = "pending"
        on_dur = 0
        on_ended = 0

    if isinstance(substages_override, list) and substages_override:
        substages = substages_override
        cache_source = cache_source_override or "none"
    elif keepalive_only:
        parsed = parse_deploy_stage_marks(None, deploy_started_at=0, now_ts=now, keepalive_only=True)
        substages = parsed["substages"]
        cache_source = "none"
    elif dep_start <= 0 and st not in ("deploying", "online"):
        # 尚未进入部署阶段（如 acquiring/paused/cancelled），绝不读取同槽位上一轮遗留部署日志
        substages = [
            {
                "key": k,
                "name": DEPLOY_SUBSTAGE_LABELS[k],
                "state": "pending",
                "started_at": 0,
                "ended_at": 0,
                "duration_s": 0,
                "source": "",
                "detail": "",
            }
            for k in DEPLOY_SUBSTAGE_ORDER
        ]
        cache_source = cache_source_override or "none"
    else:
        parsed = parse_deploy_stage_marks(
            deploy_log_path,
            deploy_started_at=dep_start,
            now_ts=now,
            keepalive_only=False,
        )
        substages = parsed["substages"]
        cache_source = cache_source_override or parsed["cache_source"]

    # 若已在线上线完成，所有残留 running/pending 子阶段收口展示（防日志尾部未刷新）
    if dep_state == "done" and not keepalive_only:
        for sub in substages:
            if sub.get("state") == "running":
                sub["state"] = "done"
                if on_start > 0 and sub.get("started_at", 0) > 0:
                    sub["ended_at"] = on_start
                    sub["duration_s"] = max(0, on_start - int(sub["started_at"]))

    cold_start_s = acq_raw + dep_dur
    cold_start_effective_s = acq_effective + dep_dur

    return {
        "acquire": {
            "key": "acquire",
            "name": "排队抢卡",
            "state": acq_state,
            "started_at": acq_start,
            "ended_at": acq_ended,
            "duration_s": acq_raw,
            "effective_duration_s": acq_effective,
            "paused_seconds": paused_s,
            "attempts": max(0, int(attempts_round or 0)),
        },
        "deploy": {
            "key": "deploy",
            "name": "载入部署",
            "state": dep_state,
            "started_at": dep_start,
            "ended_at": dep_ended,
            "duration_s": dep_dur,
            "retries": max(0, int(deploy_retries or 0)),
            "cache_source": cache_source if cache_source in VALID_CACHE_SOURCES else "none",
            "substages": substages,
        },
        "online": {
            "key": "online",
            "name": "在线服务",
            "state": on_state,
            "started_at": on_start,
            "ended_at": on_ended,
            "duration_s": on_dur,
        },
        "cold_start_duration_s": cold_start_s,
        "cold_start_effective_duration_s": cold_start_effective_s,
        "cache_source": cache_source if cache_source in VALID_CACHE_SOURCES else "none",
    }


def _sanitize_stages_payload(stages: dict | list | None) -> dict:
    if not isinstance(stages, dict):
        return {}
    clean = json.loads(json.dumps(stages, ensure_ascii=False))
    dep = clean.get("deploy")
    if isinstance(dep, dict) and isinstance(dep.get("substages"), list):
        for sub in dep["substages"]:
            if isinstance(sub, dict) and "detail" in sub:
                sub["detail"] = redact_text(sub.get("detail") or "", max_len=160)
    return clean


def upsert_run(
    record: dict,
    db_path: pathlib.Path | str | None = None,
    retention_cfg: dict | None = None,
) -> bool:
    """单轮运行原子 UPSERT；发生锁超时或 I/O 异常时脱敏记日志并降级返回 False，绝不抛异常阻断主流程。"""
    if not isinstance(record, dict):
        return False
    run_id = str(record.get("run_id") or "").strip()
    if not run_id:
        return False

    path = pathlib.Path(db_path) if db_path is not None else get_db_path()
    now = int(time.time())
    status = str(record.get("status") or "running").strip().lower()
    if status not in ALL_STATUSES:
        status = "running"

    gpu_pool = record.get("gpu_pool")
    if isinstance(gpu_pool, (list, tuple)):
        gpu_pool_json = json.dumps([str(g).strip().lower() for g in gpu_pool if str(g).strip()], ensure_ascii=False)
    elif isinstance(record.get("gpu_pool_json"), str):
        gpu_pool_json = record["gpu_pool_json"]
    else:
        gpu_pool_json = "[]"

    stages_obj = _sanitize_stages_payload(record.get("stage_timings") or record.get("stages") or {})
    stages_json = json.dumps(stages_obj, ensure_ascii=False)

    cache_source = str(record.get("cache_source") or stages_obj.get("cache_source") or "none").strip().lower()
    if cache_source not in VALID_CACHE_SOURCES:
        cache_source = "none"

    acq_dur = max(0, int(record.get("acquire_duration_s") or (stages_obj.get("acquire") or {}).get("duration_s") or 0))
    dep_dur = max(0, int(record.get("deploy_duration_s") or (stages_obj.get("deploy") or {}).get("duration_s") or 0))
    cold_dur = max(0, int(record.get("cold_start_duration_s") or (acq_dur + dep_dur)))
    on_dur = max(0, int(record.get("online_duration_s") or (stages_obj.get("online") or {}).get("duration_s") or 0))
    paused_s = max(0, int(record.get("paused_seconds") or (stages_obj.get("acquire") or {}).get("paused_seconds") or 0))

    params = (
        run_id,
        clamp_int(record.get("slot_id", 1), 1, 99, 1),
        redact_text(record.get("slot_label") or f"机器 #{record.get('slot_id', 1)}", 80),
        redact_text(record.get("account_id") or "default", 40),
        redact_text(record.get("account_label") or "", 120),
        gpu_pool_json,
        str(record.get("acquired_gpu") or "").strip().lower()[:32],
        redact_text(record.get("session_name") or "", 80),
        redact_text(record.get("model_id") or "", 160),
        redact_text(record.get("model_name") or "", 200),
        redact_text(record.get("engine") or "", 40),
        redact_text(record.get("modality") or "", 40),
        1 if record.get("keepalive_only") else 0,
        cache_source,
        max(1, int(record.get("round_num") or 1)),
        max(0, int(record.get("attempts_count") or 0)),
        max(0, int(record.get("deploy_retries") or 0)),
        paused_s,
        max(0, int(record.get("started_at") or now)),
        max(0, int(record.get("acquired_at") or 0)),
        max(0, int(record.get("online_at") or 0)),
        max(0, int(record.get("ended_at") or 0)),
        acq_dur,
        dep_dur,
        cold_dur,
        on_dur,
        stages_json,
        status,
        redact_text(record.get("end_reason") or "", 300),
        max(0, int(record.get("updated_at") or now)),
    )

    try:
        conn = _connect(path)
        try:
            _ensure_db_schema_on_conn(conn, path)
            with conn:
                conn.execute(
                    """
                    INSERT INTO acquire_runs (
                        run_id, slot_id, slot_label, account_id, account_label,
                        gpu_pool_json, acquired_gpu, session_name, model_id, model_name,
                        engine, modality, keepalive_only, cache_source,
                        round_num, attempts_count, deploy_retries, paused_seconds,
                        started_at, acquired_at, online_at, ended_at,
                        acquire_duration_s, deploy_duration_s, cold_start_duration_s, online_duration_s,
                        stages_json, status, end_reason, updated_at
                    ) VALUES (
                        ?, ?, ?, ?, ?,
                        ?, ?, ?, ?, ?,
                        ?, ?, ?, ?,
                        ?, ?, ?, ?,
                        ?, ?, ?, ?,
                        ?, ?, ?, ?,
                        ?, ?, ?, ?
                    )
                    ON CONFLICT(run_id) DO UPDATE SET
                        slot_label=excluded.slot_label,
                        account_id=excluded.account_id,
                        account_label=excluded.account_label,
                        gpu_pool_json=excluded.gpu_pool_json,
                        acquired_gpu=CASE WHEN excluded.acquired_gpu != '' THEN excluded.acquired_gpu ELSE acquire_runs.acquired_gpu END,
                        session_name=CASE WHEN excluded.session_name != '' THEN excluded.session_name ELSE acquire_runs.session_name END,
                        model_id=CASE WHEN excluded.model_id != '' THEN excluded.model_id ELSE acquire_runs.model_id END,
                        model_name=CASE WHEN excluded.model_name != '' THEN excluded.model_name ELSE acquire_runs.model_name END,
                        engine=CASE WHEN excluded.engine != '' THEN excluded.engine ELSE acquire_runs.engine END,
                        modality=CASE WHEN excluded.modality != '' THEN excluded.modality ELSE acquire_runs.modality END,
                        keepalive_only=excluded.keepalive_only,
                        cache_source=CASE WHEN excluded.cache_source != 'none' THEN excluded.cache_source ELSE acquire_runs.cache_source END,
                        round_num=excluded.round_num,
                        attempts_count=MAX(acquire_runs.attempts_count, excluded.attempts_count),
                        deploy_retries=MAX(acquire_runs.deploy_retries, excluded.deploy_retries),
                        paused_seconds=MAX(acquire_runs.paused_seconds, excluded.paused_seconds),
                        started_at=CASE WHEN acquire_runs.started_at > 0 THEN acquire_runs.started_at ELSE excluded.started_at END,
                        acquired_at=CASE WHEN excluded.acquired_at > 0 THEN excluded.acquired_at ELSE acquire_runs.acquired_at END,
                        online_at=CASE WHEN excluded.online_at > 0 THEN excluded.online_at ELSE acquire_runs.online_at END,
                        ended_at=CASE WHEN excluded.ended_at > 0 THEN excluded.ended_at ELSE acquire_runs.ended_at END,
                        acquire_duration_s=MAX(acquire_runs.acquire_duration_s, excluded.acquire_duration_s),
                        deploy_duration_s=MAX(acquire_runs.deploy_duration_s, excluded.deploy_duration_s),
                        cold_start_duration_s=MAX(acquire_runs.cold_start_duration_s, excluded.cold_start_duration_s),
                        online_duration_s=MAX(acquire_runs.online_duration_s, excluded.online_duration_s),
                        stages_json=excluded.stages_json,
                        status=excluded.status,
                        end_reason=CASE WHEN excluded.end_reason != '' THEN excluded.end_reason ELSE acquire_runs.end_reason END,
                        updated_at=excluded.updated_at
                    """,
                    params,
                )
        finally:
            conn.close()
        _ensure_private_permissions(path)
    except (sqlite3.Error, OSError) as exc:
        sys.stderr.write(f"[timing_history] 降级跳过历史写入（{redact_text(exc, 160)}）\n")
        return False

    # 写入节流自动清理（仅当显式传入 retention_cfg 且开启 autoPrune）
    if retention_cfg is not None:
        norm = normalize_retention_config(retention_cfg)
        if norm["autoPrune"]:
            _maybe_throttled_auto_prune(path, norm, now)
    return True


def _maybe_throttled_auto_prune(db_path: pathlib.Path, norm_cfg: dict, now: int) -> None:
    key = str(db_path)
    should_run = False
    with _PRUNE_THROTTLE_LOCK:
        st = _PRUNE_THROTTLE_STATE.setdefault(key, {"last_ts": 0, "writes": 0})
        st["writes"] += 1
        if (now - st["last_ts"] >= AUTO_PRUNE_MIN_INTERVAL_SEC) or (st["writes"] >= AUTO_PRUNE_WRITE_THRESHOLD):
            st["last_ts"] = now
            st["writes"] = 0
            should_run = True
    if should_run:
        try:
            prune_history(mode="expired", retention_cfg=norm_cfg, dry_run=False, db_path=db_path, now_ts=now)
        except Exception as exc:
            sys.stderr.write(f"[timing_history] 节流自动清理跳过（{redact_text(exc, 140)}）\n")


def close_stale_active_runs(
    active_slot_run_ids: dict[int, str] | None = None,
    db_path: pathlib.Path | str | None = None,
    now_ts: int | None = None,
) -> int:
    """将失去对应活跃进程的 running/online 僵尸记录按 updated_at 自动封口为 interrupted。"""
    path = pathlib.Path(db_path) if db_path is not None else get_db_path()
    if not path.is_file():
        return 0
    active_map = active_slot_run_ids if isinstance(active_slot_run_ids, dict) else {}
    now = int(time.time()) if now_ts is None else int(now_ts)
    closed = 0
    try:
        conn = _connect(path)
        try:
            rows = conn.execute(
                "SELECT run_id, slot_id, online_at, started_at, updated_at, online_duration_s "
                "FROM acquire_runs WHERE status IN ('running', 'online')"
            ).fetchall()
            to_close = []
            for r in rows:
                sid = int(r["slot_id"])
                rid = str(r["run_id"])
                live_rid = active_map.get(sid)
                # live_rid 为空串表示槽位虽存活但尚无 run_id（老进程），保护不误封；None 表示槽位已无活进程
                if sid in active_map and (live_rid == "" or live_rid == rid):
                    continue
                end_t = int(r["updated_at"] or r["started_at"] or now)
                on_at = int(r["online_at"] or 0)
                on_dur = int(r["online_duration_s"] or 0)
                if on_at > 0 and end_t >= on_at:
                    on_dur = max(on_dur, end_t - on_at)
                to_close.append((end_t, on_dur, now, rid))
            if to_close:
                with conn:
                    conn.executemany(
                        "UPDATE acquire_runs SET status='interrupted', ended_at=?, online_duration_s=?, "
                        "end_reason=CASE WHEN end_reason='' THEN '进程异常退出或容器重启，已自动封口' ELSE end_reason END, "
                        "updated_at=? WHERE run_id=? AND status IN ('running', 'online')",
                        to_close,
                    )
                closed = len(to_close)
        finally:
            conn.close()
    except (sqlite3.Error, OSError) as exc:
        sys.stderr.write(f"[timing_history] 僵尸记录自愈封口跳过（{redact_text(exc, 140)}）\n")
    return closed


def _row_to_dict(row: sqlite3.Row) -> dict:
    try:
        gpu_pool = json.loads(row["gpu_pool_json"] or "[]")
    except Exception:
        gpu_pool = []
    try:
        stages = json.loads(row["stages_json"] or "{}")
    except Exception:
        stages = {}
    return {
        "run_id": row["run_id"],
        "slot_id": int(row["slot_id"]),
        "slot_label": row["slot_label"],
        "account_id": row["account_id"],
        "account_label": row["account_label"],
        "gpu_pool": gpu_pool if isinstance(gpu_pool, list) else [],
        "acquired_gpu": row["acquired_gpu"],
        "session_name": row["session_name"],
        "model_id": row["model_id"],
        "model_name": row["model_name"],
        "engine": row["engine"],
        "modality": row["modality"],
        "keepalive_only": bool(row["keepalive_only"]),
        "cache_source": row["cache_source"],
        "round_num": int(row["round_num"]),
        "attempts_count": int(row["attempts_count"]),
        "deploy_retries": int(row["deploy_retries"]),
        "paused_seconds": int(row["paused_seconds"]),
        "started_at": int(row["started_at"]),
        "acquired_at": int(row["acquired_at"]),
        "online_at": int(row["online_at"]),
        "ended_at": int(row["ended_at"]),
        "acquire_duration_s": int(row["acquire_duration_s"]),
        "deploy_duration_s": int(row["deploy_duration_s"]),
        "cold_start_duration_s": int(row["cold_start_duration_s"]),
        "online_duration_s": int(row["online_duration_s"]),
        "stage_timings": stages if isinstance(stages, dict) else {},
        "status": row["status"],
        "end_reason": redact_text(row["end_reason"], 300),
        "updated_at": int(row["updated_at"]),
    }


def _build_filter_where(filters: dict | None, now_ts: int) -> tuple[str, list]:
    f = filters if isinstance(filters, dict) else {}
    clauses = []
    params: list = []

    slot_raw = str(f.get("slot_id") or "").strip()
    if slot_raw and slot_raw.lower() != "all":
        sid = clamp_int(slot_raw, 1, 99, -1)
        if sid > 0:
            clauses.append("slot_id = ?")
            params.append(sid)

    gpu_raw = str(f.get("gpu") or "").strip().lower()
    if gpu_raw and gpu_raw != "all" and re.match(r"^[a-z0-9_-]{1,24}$", gpu_raw):
        clauses.append("acquired_gpu = ?")
        params.append(gpu_raw)

    status_raw = str(f.get("status") or "").strip().lower()
    if status_raw and status_raw != "all" and status_raw in ALL_STATUSES:
        clauses.append("status = ?")
        params.append(status_raw)

    model_raw = str(f.get("model") or "").strip()
    if model_raw and model_raw.lower() != "all":
        like_pat = f"%{model_raw[:120]}%"
        clauses.append("(model_name LIKE ? OR model_id LIKE ?)")
        params.extend([like_pat, like_pat])

    days_raw = f.get("days")
    if days_raw is not None and str(days_raw).strip() not in ("", "0", "all"):
        days = clamp_int(days_raw, 0, MAX_RETENTION_DAYS, 0)
        if days > 0:
            cutoff = max(0, now_ts - days * 86400)
            clauses.append("started_at >= ?")
            params.append(cutoff)

    where_sql = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    return where_sql, params


def _get_db_size_bytes(db_path: pathlib.Path) -> int:
    total = 0
    for p in (db_path, pathlib.Path(f"{db_path}-wal"), pathlib.Path(f"{db_path}-shm")):
        try:
            if p.is_file():
                total += p.stat().st_size
        except OSError:
            pass
    return total


def query_history_runs(
    filters: dict | None = None,
    db_path: pathlib.Path | str | None = None,
    retention_cfg: dict | None = None,
    now_ts: int | None = None,
) -> dict:
    """分页筛选查询历史记录，并返回按机型聚合统计与存储占用信息。"""
    path = pathlib.Path(db_path) if db_path is not None else get_db_path()
    now = int(time.time()) if now_ts is None else int(now_ts)
    norm_ret = normalize_retention_config(retention_cfg)
    f = filters if isinstance(filters, dict) else {}
    limit = clamp_int(f.get("limit", 50), 1, 200, 50)
    offset = clamp_int(f.get("offset", 0), 0, 100000, 0)

    if not path.is_file():
        return {
            "runs": [],
            "total": 0,
            "limit": limit,
            "offset": offset,
            "gpu_stats": [],
            "storage": {
                "total_records": 0,
                "active_records": 0,
                "terminal_records": 0,
                "db_size_bytes": 0,
                "db_filename": path.name,
            },
            "retention": norm_ret,
        }

    where_sql, params = _build_filter_where(f, now)
    conn = _connect(path)
    try:
        total = int(conn.execute(f"SELECT COUNT(*) FROM acquire_runs{where_sql}", params).fetchone()[0])
        rows = conn.execute(
            f"SELECT * FROM acquire_runs{where_sql} ORDER BY started_at DESC, updated_at DESC LIMIT ? OFFSET ?",
            [*params, limit, offset],
        ).fetchall()

        # 按机型聚合：running 进行中轮次不计入上线成功率分母，进入过 online（status='online' 或 online_at>0）记为上线成功
        gpu_where = f"{where_sql} AND acquired_gpu != ''" if where_sql else " WHERE acquired_gpu != ''"
        gpu_rows = conn.execute(
            f"""
            SELECT
                acquired_gpu AS gpu,
                COUNT(*) AS runs_count,
                SUM(CASE WHEN status != 'running' THEN 1 ELSE 0 END) AS finished_count,
                SUM(CASE WHEN status = 'online' OR online_at > 0 OR online_duration_s > 0 THEN 1 ELSE 0 END) AS online_count,
                AVG(acquire_duration_s) AS avg_acquire_s,
                AVG(CASE WHEN keepalive_only = 0 THEN deploy_duration_s END) AS avg_deploy_s,
                AVG(cold_start_duration_s) AS avg_cold_start_s
            FROM acquire_runs{gpu_where}
            GROUP BY acquired_gpu
            ORDER BY runs_count DESC, acquired_gpu ASC
            """,
            params,
        ).fetchall()

        gpu_stats = []
        for gr in gpu_rows:
            fin = int(gr["finished_count"] or 0)
            ok = int(gr["online_count"] or 0)
            gpu_stats.append({
                "gpu": str(gr["gpu"]),
                "runs_count": int(gr["runs_count"] or 0),
                "finished_count": fin,
                "online_count": ok,
                "online_rate": round(ok * 100 / fin) if fin > 0 else None,
                "avg_acquire_s": int(round(gr["avg_acquire_s"] or 0)),
                "avg_deploy_s": int(round(gr["avg_deploy_s"] or 0)),
                "avg_cold_start_s": int(round(gr["avg_cold_start_s"] or 0)),
            })

        total_all = int(conn.execute("SELECT COUNT(*) FROM acquire_runs").fetchone()[0])
        active_all = int(
            conn.execute("SELECT COUNT(*) FROM acquire_runs WHERE status IN ('running', 'online')").fetchone()[0]
        )
    finally:
        conn.close()

    return {
        "runs": [_row_to_dict(r) for r in rows],
        "total": total,
        "limit": limit,
        "offset": offset,
        "gpu_stats": gpu_stats,
        "storage": {
            "total_records": total_all,
            "active_records": active_all,
            "terminal_records": max(0, total_all - active_all),
            "db_size_bytes": _get_db_size_bytes(path),
            "db_filename": path.name,
        },
        "retention": norm_ret,
    }


def prune_history(
    mode: str = "expired",
    retention_cfg: dict | None = None,
    run_id: str = "",
    dry_run: bool = False,
    db_path: pathlib.Path | str | None = None,
    now_ts: int | None = None,
) -> dict:
    """按 TTL/条数上限/全部/单条清理历史终态记录；强制保护 running/online 活跃记录不被删除。"""
    path = pathlib.Path(db_path) if db_path is not None else get_db_path()
    now = int(time.time()) if now_ts is None else int(now_ts)
    norm_ret = normalize_retention_config(retention_cfg)
    clean_mode = str(mode or "expired").strip().lower()
    if clean_mode not in ("expired", "all", "single"):
        clean_mode = "expired"

    if not path.is_file():
        return {
            "ok": True,
            "mode": clean_mode,
            "dry_run": bool(dry_run),
            "matched": 0,
            "deleted": 0,
            "by_ttl": 0,
            "by_cap": 0,
            "active_protected": 0,
            "estimated_freed_bytes": 0,
            "protected_active": False,
        }

    conn = _connect(path)
    try:
        active_protected = int(
            conn.execute("SELECT COUNT(*) FROM acquire_runs WHERE status IN ('running', 'online')").fetchone()[0]
        )

        target_ids: list[str] = []
        by_ttl = 0
        by_cap = 0
        protected_active = False

        if clean_mode == "single":
            rid = str(run_id or "").strip()
            if rid:
                row = conn.execute("SELECT run_id, status FROM acquire_runs WHERE run_id = ?", (rid,)).fetchone()
                if row is not None:
                    if row["status"] in ACTIVE_STATUSES:
                        protected_active = True
                    else:
                        target_ids.append(str(row["run_id"]))
        elif clean_mode == "all":
            rows = conn.execute(
                "SELECT run_id FROM acquire_runs WHERE status NOT IN ('running', 'online')"
            ).fetchall()
            target_ids = [str(r["run_id"]) for r in rows]
        else:
            # expired：先按 retentionDays > 0 清理超时终态，再按 maxRecords 截断最旧终态
            ttl_set: set[str] = set()
            if norm_ret["retentionDays"] > 0:
                cutoff = max(0, now - norm_ret["retentionDays"] * 86400)
                rows = conn.execute(
                    """
                    SELECT run_id FROM acquire_runs
                    WHERE status NOT IN ('running', 'online')
                      AND COALESCE(NULLIF(ended_at, 0), updated_at, started_at) < ?
                    """,
                    (cutoff,),
                ).fetchall()
                ttl_set = {str(r["run_id"]) for r in rows}
                by_ttl = len(ttl_set)

            # 计算扣除 TTL 删除后剩余总记录数，如仍超过 maxRecords，删最旧终态
            term_rows = conn.execute(
                """
                SELECT run_id FROM acquire_runs
                WHERE status NOT IN ('running', 'online')
                ORDER BY COALESCE(NULLIF(ended_at, 0), updated_at, started_at) DESC, started_at DESC
                """
            ).fetchall()
            surviving_terms = [str(r["run_id"]) for r in term_rows if str(r["run_id"]) not in ttl_set]
            allowed_terms = max(0, norm_ret["maxRecords"] - active_protected)
            cap_ids = surviving_terms[allowed_terms:] if len(surviving_terms) > allowed_terms else []
            by_cap = len(cap_ids)
            target_ids = list(ttl_set) + cap_ids

        matched = len(target_ids)
        deleted = 0
        if not dry_run and target_ids:
            with conn:
                for i in range(0, len(target_ids), 200):
                    chunk = target_ids[i:i + 200]
                    placeholders = ",".join("?" for _ in chunk)
                    cur = conn.execute(
                        f"DELETE FROM acquire_runs WHERE run_id IN ({placeholders}) "
                        "AND status NOT IN ('running', 'online')",
                        chunk,
                    )
                    deleted += int(cur.rowcount or 0)
            if deleted > INCREMENTAL_VACUUM_DELETE_THRESHOLD:
                try:
                    conn.execute("PRAGMA incremental_vacuum(64)")
                except sqlite3.Error:
                    pass
    finally:
        conn.close()

    if not dry_run and deleted > 0:
        _ensure_private_permissions(path)

    return {
        "ok": True,
        "mode": clean_mode,
        "dry_run": bool(dry_run),
        "matched": matched,
        "deleted": deleted,
        "by_ttl": by_ttl,
        "by_cap": by_cap,
        "active_protected": active_protected,
        "estimated_freed_bytes": matched * 2048,
        "protected_active": protected_active,
    }


def export_history_runs(
    filters: dict | None = None,
    db_path: pathlib.Path | str | None = None,
    retention_cfg: dict | None = None,
    now_ts: int | None = None,
) -> dict:
    """导出脱敏后的历史 JSON 数据（最多 2000 条，二次校验无敏感明文）。"""
    f = dict(filters or {})
    f["limit"] = 200
    f["offset"] = 0
    now = int(time.time()) if now_ts is None else int(now_ts)
    all_runs: list[dict] = []
    gpu_stats = []
    retention = normalize_retention_config(retention_cfg)
    for page in range(10):
        f["offset"] = page * 200
        res = query_history_runs(f, db_path=db_path, retention_cfg=retention_cfg, now_ts=now)
        if page == 0:
            gpu_stats = res["gpu_stats"]
            retention = res["retention"]
        batch = res["runs"]
        all_runs.extend(batch)
        if len(batch) < 200 or len(all_runs) >= res["total"]:
            break

    # 二次脱敏防线
    for item in all_runs:
        item["end_reason"] = redact_text(item.get("end_reason") or "", 300)
        item["account_label"] = redact_text(item.get("account_label") or "", 120)
        st = item.get("stage_timings")
        if isinstance(st, dict):
            item["stage_timings"] = _sanitize_stages_payload(st)

    return {
        "exported_at": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(now)),
        "redacted": True,
        "count": len(all_runs),
        "retention": retention,
        "gpu_stats": gpu_stats,
        "runs": all_runs,
    }
