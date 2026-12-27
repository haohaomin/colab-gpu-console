#!/usr/bin/env python3
"""Colab 自动化控制台服务（仅依赖 Python 标准库）

提供网页控制台与真实调度脚本的端到端控制、全链路可观测性与安全防护，
支持本机直接运行和 Docker 容器部署。
"""

import hmac
import http.server
import ipaddress
import json
import os
import re
import signal
import socket
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

_APP_DIR = str(Path(__file__).resolve().parent)
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

import model_catalog  # noqa: E402

APP_VERSION = "6.1.0"
HOST = os.environ.get("COLAB_CONSOLE_HOST", "127.0.0.1")
PORT = int(os.environ.get("COLAB_CONSOLE_PORT", "18888"))
CONSOLE_AUTH_TOKEN = os.environ.get("COLAB_CONSOLE_AUTH_TOKEN", "").strip()
ROOT = Path(__file__).resolve().parent.parent
PRIVATE_DIR = ROOT / "private"
LOG_DIR = PRIVATE_DIR / "logs"
CONFIG_FILE = PRIVATE_DIR / "console_config.json"
ACTIVE_PLAN_FILE = PRIVATE_DIR / "active-deploy-plan.json"
PAUSE_FILE = PRIVATE_DIR / "daily-window.paused"
PID_FILE = PRIVATE_DIR / "daily-window.pid"
META_FILE = PRIVATE_DIR / "daily-window.meta"
STATUS_FILE = PRIVATE_DIR / "daily-window.status"
WINNER_FILE = PRIVATE_DIR / "acquire-gpu.winner"
STOPPING_FILE = PRIVATE_DIR / "console.stop-requested"
SLOTS_FILE = PRIVATE_DIR / "cluster-slots.json"
HOST_RUNTIME_DIR = Path(os.environ.get("COLAB_HOST_RUNTIME_DIR", "/host-runtime"))

GPU_SLUGS = model_catalog.VALID_GPU_IDS
GPU_SLUG_PATTERN = "|".join(re.escape(s) for s in GPU_SLUGS)

MAX_POST_BYTES = 65536
SESSION_NAME_RE = re.compile(r"^[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,63}$")
ENDPOINT_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{3,120}$")
_BEARER_SECRET_RE = re.compile(r"\b(Bearer)\s+[^\s\"',}]+", re.I)
_KV_SECRET_RE = re.compile(
    r"([\"']?(?:api[_-]?key|token|authorization|secret|password)[\"']?(?:\s*[:=]\s*|\s+)[\"']?)[^\s\"',}]+",
    re.I,
)


def redact_secrets(text):
    """对返回前端或落盘的日志/输出做统一密钥脱敏。"""
    if not text:
        return ""
    s = _BEARER_SECRET_RE.sub(r"\1 ***", str(text))
    return _KV_SECRET_RE.sub(r"\1***", s)


def _is_non_public_ip(ip_obj):
    if getattr(ip_obj, "ipv4_mapped", None) is not None:
        ip_obj = ip_obj.ipv4_mapped
    return (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    )


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """禁止 Webhook 请求跟随 3xx 重定向，防止重定向至内网/云元数据地址绕过 SSRF 防护。"""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(req.full_url, code, "Webhook redirect blocked for SSRF protection", headers, fp)


def validate_webhook_url(url, resolve_dns=False):
    """校验 Webhook 地址，拦截回环、内网与云元数据地址（防 SSRF）。"""
    u = str(url or "").strip()
    if not u:
        return False, "Webhook 地址不能为空"
    if len(u) > 512:
        return False, "Webhook 地址过长"
    parsed = urllib.parse.urlparse(u)
    if parsed.scheme not in ("http", "https"):
        return False, "仅支持 http:// 或 https:// Webhook 地址"
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        return False, "Webhook 缺少有效主机名"
    if host in ("localhost", "ip6-localhost", "ip6-loopback") or host.endswith((".localhost", ".local", ".internal")):
        return False, "出于防 SSRF 安全策略，禁止向本机或内网域名发送 Webhook"
    try:
        ip_obj = ipaddress.ip_address(host)
        if _is_non_public_ip(ip_obj):
            return False, "出于防 SSRF 安全策略，禁止向回环/内网/云元数据 IP 发送 Webhook"
        return True, ""
    except ValueError:
        pass
    if resolve_dns:
        try:
            infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM)
        except socket.gaierror:
            return False, f"无法解析 Webhook 主机名：{host}"
        if not infos:
            return False, f"Webhook 主机名无可用解析结果：{host}"
        for info in infos:
            addr = info[4][0]
            try:
                if _is_non_public_ip(ipaddress.ip_address(addr)):
                    return False, "Webhook 域名解析到了内网或保留地址，已拒绝发送"
            except ValueError:
                return False, "Webhook 解析地址异常"
    return True, ""

SOURCE_ZH = {
    "window": "调度",
    "acquire": "抢卡",
    "deploy": "部署",
    "keepalive": "保活",
    "host": "宿主机",
    "console": "控制台",
    "system": "系统",
}

TAG_ZH = {
    "RETRY": "重试",
    "START": "启动",
    "STOP": "停止",
    "ACQUIRE": "抢卡",
    "KEEPALIVE": "保活",
    "CACHE": "缓存",
    "HEALTHY": "就绪",
    "PAUSE": "暂停",
    "RESUME": "恢复",
    "CONFIG": "配置",
    "ERROR": "错误",
    "WARN": "告警",
    "INFO": "信息",
    "ACTION": "操作",
    "SYSTEM": "系统",
}

CACHE_STAGE_ZH = {
    "restore": "恢复",
    "unpack": "解压",
    "runtime": "运行环境恢复",
    "weights": "模型权重恢复",
    "drive": "原生云盘",
    "drive_api": "云盘直连下载",
    "hf": "HF 下载",
    "upload": "上传",
}

CACHE_RESULT_ZH = {
    "ok": "成功",
    "hit": "命中缓存",
    "hit_drive": "命中原生 Drive 缓存",
    "hit_drive_api": "命中云盘直连缓存",
    "hit_rclone": "命中 rclone 缓存",
    "downloaded": "下载完成",
    "miss": "未命中缓存",
    "skipped": "已跳过",
}


def humanize_log_text(text):
    """将英文 CLI/脚本日志转译为易懂的简体中文提示，同时保留关键状态码与参数。"""
    s = (text or "").strip()
    if not s:
        return ""

    # 1. 抢卡日志：[g4] CIRCUIT_OPEN ... / [a100_std] FAIL (连败 N 次，退避 Xs) ...
    m_cb = re.match(rf"^(?:\[({GPU_SLUG_PATTERN})\]\s+)?CIRCUIT_OPEN\s+(.*)$", s, re.I)
    if m_cb:
        gpu = (m_cb.group(1) or "").upper()
        prefix = f"{gpu} " if gpu else ""
        return f"{prefix}自动熔断：{m_cb.group(2).strip()}"

    m = re.match(rf"^(?:\[({GPU_SLUG_PATTERN})\]\s+)?FAIL\s+(.*)$", s, re.I)
    if m:
        gpu = (m.group(1) or "").upper()
        prefix = f"{gpu} " if gpu else ""
        detail = m.group(2).strip()
        meta_prefix = ""
        m_meta = re.match(r"^(\(连败\s*\d+\s*次[^)]*\))\s*(.*)$", detail)
        if m_meta:
            meta_prefix = m_meta.group(1) + " "
            detail = m_meta.group(2).strip()
        dl = detail.lower()
        if "no_runtimes" in dl:
            return f"{prefix}{meta_prefix}当前无可用算力（Colab API 返回 NO_RUNTIMES，将按退避策略重试）"
        if "resource_exhausted" in dl or " 429" in dl or "code=429" in dl:
            return f"{prefix}{meta_prefix}触发 Colab API 创建频控（每分钟上限 2 次），将自动退避重试"
        if "project_error" in dl or "permission_denied" in dl:
            return f"{prefix}{meta_prefix}Colab API 项目权限未就绪，请检查 GCP 项目启用状态"
        if "http 503" in dl or "503" in dl:
            return f"{prefix}{meta_prefix}暂不可用（Colab 返回 HTTP 503，可能为该机型无货、区域容量枯竭或临时受限）"
        if any(k in dl for k in ("401", "403", "unauthorized", "credential", "token", "login", "auth")):
            return f"{prefix}{meta_prefix}申请失败：Colab 登录授权可能已过期，请重新执行 colab auth"
        if any(k in dl for k in ("quota", "limit", "usage limit")):
            return f"{prefix}{meta_prefix}申请失败：账号算力配额暂受限"
        if any(k in dl for k in ("_ssl", "ssl", "connection without response", "timed out", "timeout", "connectionerror", "remotedisconnected")):
            return f"{prefix}{meta_prefix}申请遇到网络波动（连接中断或超时）"
        return f"{prefix}{meta_prefix}申请失败（{detail[:260]}）"

    m = re.match(rf"^(?:\[({GPU_SLUG_PATTERN})\]\s+)?READY\s+session=(\S+)(.*)$", s, re.I)
    if m:
        gpu = (m.group(1) or "").upper()
        sess = m.group(2)
        return f"{gpu + ' ' if gpu else ''}抢卡成功，已分配云端会话「{sess}」"

    m = re.match(rf"^\[({GPU_SLUG_PATTERN})\]\s+(.*)$", s, re.I)
    if m:
        gpu = m.group(1).upper()
        rest = m.group(2).strip()
        if rest.startswith("申请中断"):
            return f"{gpu} {rest.replace('colab usage', '算力用量')}"

    # 2. 窗口启动与常驻进程日志中文化
    m = re.match(r"^窗口启动\s+pid=(\d+)\s+结束=(\S+)(?:\s+(\S+))?(.*)$", s)
    if m:
        pid_s, p1, p2, tail = m.group(1), m.group(2), m.group(3) or "", (m.group(4) or "").strip()
        if p1 == "forever" or p2 == "forever":
            end_zh = "不自动停止"
        else:
            day_zh = {"today": "今日", "tomorrow": "次日"}.get(p1, p1)
            end_zh = f"{day_zh} {p2} 自动收盘" if p2 else f"{day_zh} 自动收盘"
        extra = ""
        m_mode = re.search(r"机型=(\S+)", tail)
        if m_mode:
            mode_zh = {"g4": "仅 G4", "a100": "仅 A100", "auto": "G4/A100 双路"}.get(m_mode.group(1), m_mode.group(1))
            extra += f"，目标机型：{mode_zh}"
        m_limit = re.search(r"时长上限=(\d+)s", tail)
        if m_limit and int(m_limit.group(1)) > 0:
            extra += f"，在线上限：{int(m_limit.group(1)) // 60} 分钟"
        return f"调度窗口已启动（进程 {pid_s}，策略：{end_zh}{extra}）"

    m = re.match(r"^常驻进程开始[，,\s]*pid\s+(\d+)$", s)
    if m:
        return f"调度常驻守护已就绪（进程 {m.group(1)}）"

    m = re.match(r"^收到手动收盘[，,\s]*通知常驻进程\s+pid=(\d+)$", s)
    if m:
        return f"收到手动停止指令，正在通知调度进程（{m.group(1)}）优雅收盘"

    # 3. Colab CLI 英文输出
    m = re.match(r"^\[colab\]\s+Stopping session '([^']+)'\.\.\.$", s)
    if m:
        return f"正在通知 Colab 停止并释放会话「{m.group(1)}」…"
    if s == "[colab] Session terminated.":
        return "Colab 会话已成功终止释放"
    m = re.match(r"^\[colab\]\s+Session '([^']+)' not found\.$", s)
    if m:
        return f"云端未找到会话「{m.group(1)}」（可能已释放或被回收）"
    m = re.match(r"^\[colab\]\s+Creating session '([^']+)'\.\.\.$", s)
    if m:
        return f"正在向 Colab 申请创建会话「{m.group(1)}」…"
    m = re.match(r"^\[colab\]\s+Uploaded\s+'[^']+'\s+to\s+'([^']+)'$", s)
    if m:
        return f"已上传配置/脚本到远端 {m.group(1)}"
    if s.startswith("[colab] Upload failed:"):
        return "远端文件上传失败（Colab 节点返回异常，稍后将重试）"
    if s.startswith("[colab] --force: killing stale SSH sessions"):
        return "正在清理残留的远端 SSH 连接…"
    if s.startswith("[colab] Pruned "):
        return "已自动清理失效的本地会话记录"

    # 4. 缓存恢复结构化日志
    m = re.match(r"^(?:DEPLOYING\s+\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}\s+)?CACHE\s+stage=(\S+)\s+asset=(\S+)\s+result=(\S+)\s+seconds=([0-9.]+)$", s)
    if m:
        st, asset, res, secs = m.group(1), m.group(2), m.group(3), m.group(4)
        st_zh = CACHE_STAGE_ZH.get(st, st)
        if res.startswith("fallback"):
            res_zh = "未命中，已回退备用源"
        else:
            res_zh = CACHE_RESULT_ZH.get(res, res)
        return f"缓存{st_zh}（{asset}）：{res_zh}，耗时 {secs} 秒"

    # 5. 保活日志去英文状态头
    m = re.match(r"^(START|ALIVE|GONE|UNKNOWN)\s+(.*)$", s)
    if m:
        kind, body = m.group(1), m.group(2).strip()
        if kind == "START":
            return body if body else "独立保活巡检已启动"
        if kind == "ALIVE":
            return body if body else "保活只读巡检在线"
        if kind == "GONE":
            return body if body else "检测到云端会话已下线"
        return body if body else "云端会话状态暂未确认"

    # 6. 远端守护循环心跳：05:14:57 serve True frpc True ...
    if re.search(r"\bserve\s+(True|False)\s+frpc\s+(True|False)\b", s):
        pairs = re.findall(r"serve\s+(True|False)\s+frpc\s+(True|False)", s)
        serve_ok, frpc_ok = pairs[-1]
        return f"远端守护巡检：推理引擎{'在线' if serve_ok == 'True' else '离线'}，frp 隧道{'在线' if frpc_ok == 'True' else '离线'}"

    # 7. 其他常见第三方英文提示
    if "rclone's shared Google Drive client_id" in s:
        return "提示：rclone 当前使用公共 Google Drive 客户端标识（属常规提示，不影响拉取缓存）"
    if s.startswith("TIMEOUT"):
        return s.replace("TIMEOUT", "等待超时", 1)
    if s.startswith("DEPLOYING "):
        return re.sub(r"^DEPLOYING\s+\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}\s*", "部署进度：", s)
    if "Traceback (most recent call last)" in s:
        return "远端命令抛出异常回溯（Traceback，点击「显示原文」或悬停可看完整栈）"
    if s.startswith(("╭─", "╰─")):
        cleaned = s.strip("╭╰─╮╯ ")
        return cleaned if cleaned else ""
    if s.startswith("│"):
        cleaned = s.strip("│ ").strip()
        return cleaned[:240] if cleaned else ""

    return s

SESSION_CACHE_TTL = 15.0
SESSION_CACHE_LOCK = threading.Lock()
SESSION_CACHE = {
    "checked_monotonic": 0.0,
    "checked_at": "",
    "known": False,
    "items": [],
    "error": "",
    "consecutive_failures": 0,
    "refreshing": False,
}

STOP_LOCK = threading.Lock()
OP_LOCK = threading.Lock()
DIAG_LOCK = threading.Lock()
ACTIVE_OP_STATE = {"kind": ""}

USAGE_CACHE_TTL = 45.0
USAGE_CACHE_LOCK = threading.Lock()
USAGE_CACHE = {
    "checked_monotonic": 0.0,
    "checked_at": "",
    "known": False,
    "balance": None,
    "rate": None,
    "assignments": None,
    "error": "",
    "consecutive_failures": 0,
    "refreshing": False,
}

HEALTH_CACHE_TTL = 15.0
HEALTH_CACHE_LOCK = threading.Lock()
HEALTH_CACHE = {
    "checked_monotonic": 0.0,
    "checked_at": "",
    "known": False,
    "ok": False,
    "code": None,
    "url": "",
    "error": "",
    "refreshing": False,
}

VPS_CACHE_TTL = 30.0
VPS_CACHE_LOCK = threading.Lock()
VPS_CACHE = {
    "checked_monotonic": 0.0,
    "checked_at": "",
    "known": False,
    "ok": False,
    "host": "",
    "port": 7000,
    "latency_ms": None,
    "error": "",
    "refreshing": False,
}

NOTIFY_LOCK = threading.Lock()
NOTIFY_STATE = {
    "initialized": False,
    "has_machine": False,
    "public_ok": False,
    "circuit_open": False,
    "session": "",
}

DEFAULT_CONFIG = {
    "mode": "both",
    "gpuPool": ["g4", "a100"],
    "targetMachines": 1,
    "selectedModel": model_catalog.BUILTIN_BY_ID["qwen4-35b-a3b-iq3-xxs-v3"],
    "autoCacheDrive": True,
    "retryWait": 90,
    "maxRetryWait": 600,
    "circuitBreaker": 20,
    "reapply": True,
    "reapplyOnDeployRecycle": True,
    "autoStartEnabled": False,
    "autoStartHour": "09",
    "autoStartMinute": "00",
    "interval": 120,
    "keepaliveMode": "dual",
    "keepaliveTorchEnabled": True,
    "keepaliveTorchInterval": 300,
    "stopMode": "at",
    "stopDay": "today",
    "stopHour": "20",
    "stopMinute": "00",
    "stopDuration": 120,
    "browserNotify": False,
    "webhookUrl": "",
}


def clamp_int(value, low, high, fallback):
    try:
        num = int(float(value))
    except (TypeError, ValueError):
        return fallback
    return max(low, min(high, num))


def _derive_mode_from_pool(pool):
    if pool == ["g4"]:
        return "g4"
    if pool == ["a100"]:
        return "a100"
    if set(pool) == {"g4", "a100"}:
        return "both"
    return "custom"


def normalize_config(raw):
    """规范化策略配置：兼容历史 mode 字段与 v5.0 多机型池/模型/Drive 回传配置。"""
    src = raw if isinstance(raw, dict) else {}

    raw_pool = src.get("gpuPool")
    raw_mode = str(src.get("mode", "") or "").lower()

    gpu_pool = []
    if isinstance(raw_pool, list) and raw_pool:
        seen = set()
        for item in raw_pool:
            gid = str(item or "").strip().lower()
            if gid == "a100_hm":
                gid = "a100"
            if gid in model_catalog.GPU_BY_ID and gid not in seen:
                seen.add(gid)
                gpu_pool.append(gid)
    elif isinstance(raw_pool, str) and raw_pool.strip():
        seen = set()
        for item in raw_pool.split(","):
            gid = item.strip().lower()
            if gid == "a100_hm":
                gid = "a100"
            if gid in model_catalog.GPU_BY_ID and gid not in seen:
                seen.add(gid)
                gpu_pool.append(gid)

    if not gpu_pool:
        if raw_mode == "g4":
            gpu_pool = ["g4"]
        elif raw_mode == "a100":
            gpu_pool = ["a100"]
        else:
            gpu_pool = ["g4", "a100"]

    if raw_mode in ("both", "g4", "a100") and "gpuPool" not in src:
        mode = raw_mode
    else:
        mode = _derive_mode_from_pool(gpu_pool)

    # 若未显式指定 selectedModel，则按所选机型池匹配默认内置模型
    raw_model = src.get("selectedModel")
    if isinstance(raw_model, dict) and raw_model:
        selected_model = model_catalog.normalize_selected_model(raw_model)
    else:
        default_model_id = (
            "qwen4-35b-a3b-allowa4"
            if gpu_pool == ["g4"]
            else "qwen4-35b-a3b-iq3-xxs-v3"
        )
        selected_model = model_catalog.normalize_selected_model(
            model_catalog.BUILTIN_BY_ID[default_model_id]
        )

    stop_mode = str(src.get("stopMode", DEFAULT_CONFIG["stopMode"])).lower()
    if stop_mode == "manual":
        stop_mode = "forever"
    if stop_mode not in ("at", "duration", "forever"):
        stop_mode = DEFAULT_CONFIG["stopMode"]

    stop_day = str(src.get("stopDay", DEFAULT_CONFIG["stopDay"])).lower()
    if stop_day not in ("today", "tomorrow"):
        stop_day = "today"

    stop_hour = str(clamp_int(src.get("stopHour", 20), 0, 23, 20)).zfill(2)
    stop_minute = str(clamp_int(src.get("stopMinute", 0), 0, 59, 0)).zfill(2)
    auto_start_hour = str(clamp_int(src.get("autoStartHour", 9), 0, 23, 9)).zfill(2)
    auto_start_minute = str(clamp_int(src.get("autoStartMinute", 0), 0, 59, 0)).zfill(2)

    webhook = str(src.get("webhookUrl", "") or "").strip()
    if webhook:
        if len(webhook) > 512:
            webhook = webhook[:512]
        ok_wh, _ = validate_webhook_url(webhook, resolve_dns=False)
        if not ok_wh:
            webhook = ""

    retry_wait = clamp_int(src.get("retryWait", 90), 5, 600, 90)
    max_retry_wait = clamp_int(src.get("maxRetryWait", 600), max(retry_wait, 30), 1800, max(retry_wait, 600))
    circuit_breaker = clamp_int(src.get("circuitBreaker", 20), 0, 200, 20)
    target_machines = clamp_int(src.get("targetMachines", 1), 1, 3, 1)
    keepalive_mode = str(src.get("keepaliveMode", "dual") or "dual").strip().lower()
    if keepalive_mode not in ("dual", "readonly"):
        keepalive_mode = "dual"
    keepalive_torch_interval = clamp_int(src.get("keepaliveTorchInterval", 300), 60, 1800, 300)

    return {
        "mode": mode,
        "gpuPool": gpu_pool,
        "targetMachines": target_machines,
        "selectedModel": selected_model,
        "autoCacheDrive": bool(src.get("autoCacheDrive", True)),
        "retryWait": retry_wait,
        "maxRetryWait": max_retry_wait,
        "circuitBreaker": circuit_breaker,
        "reapply": bool(src.get("reapply", True)),
        "reapplyOnDeployRecycle": bool(src.get("reapplyOnDeployRecycle", True)),
        "autoStartEnabled": bool(src.get("autoStartEnabled", False)),
        "autoStartHour": auto_start_hour,
        "autoStartMinute": auto_start_minute,
        "interval": clamp_int(src.get("interval", 120), 10, 1800, 120),
        "keepaliveMode": keepalive_mode,
        "keepaliveTorchEnabled": bool(src.get("keepaliveTorchEnabled", True)),
        "keepaliveTorchInterval": keepalive_torch_interval,
        "stopMode": stop_mode,
        "stopDay": stop_day,
        "stopHour": stop_hour,
        "stopMinute": stop_minute,
        "stopDuration": clamp_int(src.get("stopDuration", 120), 10, 1440, 120),
        "browserNotify": bool(src.get("browserNotify", False)),
        "webhookUrl": webhook,
    }


def load_config():
    if CONFIG_FILE.exists():
        try:
            data = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
            return normalize_config(data)
        except Exception:
            pass
    return DEFAULT_CONFIG.copy()


def save_config(cfg):
    clean = normalize_config(cfg)
    PRIVATE_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG_FILE.write_text(json.dumps(clean, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        os.chmod(CONFIG_FILE, 0o600)
    except OSError:
        pass
    return clean


def read_status_line():
    return read_status_file(STATUS_FILE)


def read_status_file(path):
    if not path.exists():
        return ""
    try:
        return path.read_text(encoding="utf-8", errors="ignore").strip()
    except OSError:
        return ""


def read_tail(path, max_bytes=65536):
    """只读取文件末尾若干字节，避免每次轮询加载超大日志。"""
    text, _ = read_tail_with_meta(path, max_bytes=max_bytes)
    return text


def read_tail_with_meta(path, max_bytes=65536):
    """读取文件末尾若干字节并返回 (文本, 是否发生字节截断)；截断时丢弃首段残缺半行。"""
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            truncated = size > max_bytes
            if truncated:
                f.seek(max(0, size - max_bytes), os.SEEK_SET)
                data = f.read()
                if b"\n" in data:
                    data = data.split(b"\n", 1)[1]
            else:
                f.seek(0, os.SEEK_SET)
                data = f.read()
        return data.decode("utf-8", errors="ignore"), truncated
    except OSError:
        return "", False


def read_env_kv(path):
    """内部只读解析 env 文件，绝不直接向前端序列化。"""
    result = {}
    try:
        for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key:
                result[key] = val
    except OSError:
        pass
    return result


def parse_status_timestamp(status_line):
    """从状态行中提取 YYYY-MM-DD HH:MM:SS 并转为时间戳。"""
    match = re.search(r"\b(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\b", status_line or "")
    if not match:
        return 0
    try:
        return int(datetime.strptime(match.group(1), "%Y-%m-%d %H:%M:%S").timestamp())
    except ValueError:
        return 0


def load_active_deploy_plan():
    if not ACTIVE_PLAN_FILE.is_file():
        return None
    try:
        data = json.loads(ACTIVE_PLAN_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def save_active_deploy_plan(cfg):
    """启动时冻结本次运行的模型、机型池与回传配置，运行中改配置绝不污染活跃任务。"""
    drive_files = model_catalog.scan_drive_files(PRIVATE_DIR, force=False).get("files") or []
    drive_map = {f["name"]: f for f in drive_files}
    match = model_catalog.evaluate_strict_match(
        cfg.get("selectedModel"),
        cfg.get("gpuPool"),
        drive_files_by_name=drive_map,
        strict=True,
        verify_remote_hf=True,
    )
    if not match["valid"]:
        raise ValueError("；".join(match["errors"]))
    plan = {
        "schema_version": 1,
        "gpuPool": list(match["gpu_pool"]),
        "selectedModel": match["model"],
        "autoCacheDrive": bool(cfg.get("autoCacheDrive", True)),
        "frozen_at": datetime.now().isoformat(timespec="seconds"),
    }
    PRIVATE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = ACTIVE_PLAN_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    tmp.replace(ACTIVE_PLAN_FILE)
    return plan


def read_runtime_meta(running=True, stopped_at_ts=0):
    """读取 daily-window.sh 落盘的真实运行期元数据。"""
    raw = read_env_kv(META_FILE)
    if not raw:
        return None
    mode_map = {"auto": "both", "g4": "g4", "a100": "a100"}
    raw_mode = raw.get("MODE", "auto")
    raw_pool_str = (raw.get("GPU_POOL") or "").strip()
    if raw_pool_str:
        gpu_pool = [
            ("a100" if g == "a100_hm" else g)
            for g in (s.strip().lower() for s in raw_pool_str.split(","))
            if ("a100" if g == "a100_hm" else g) in model_catalog.GPU_BY_ID
        ]
    else:
        gpu_pool = ["g4"] if raw_mode == "g4" else (["a100"] if raw_mode == "a100" else ["g4", "a100"])
    if not gpu_pool:
        gpu_pool = ["g4", "a100"]

    max_usage = clamp_int(raw.get("MAX_USAGE_SECONDS", 0), 0, 86400 * 7, 0)
    end_spec = raw.get("END_SPEC", "forever")
    end_day = raw.get("END_DAY", "today")
    if max_usage > 0:
        stop_mode = "duration"
        stop_hour, stop_minute = "20", "00"
    elif end_spec == "forever":
        stop_mode = "forever"
        stop_hour, stop_minute = "20", "00"
    else:
        stop_mode = "at"
        parts = end_spec.split(":")
        stop_hour = parts[0].zfill(2) if len(parts) == 2 else "20"
        stop_minute = parts[1].zfill(2) if len(parts) == 2 else "00"

    run_started_at = clamp_int(raw.get("RUN_STARTED_AT", 0), 0, 2**31 - 1, 0)
    acquire_started_at = clamp_int(raw.get("ACQUIRE_STARTED_AT", run_started_at), 0, 2**31 - 1, run_started_at)
    run_stopped_at = clamp_int(raw.get("RUN_STOPPED_AT", 0), 0, 2**31 - 1, 0)
    online_since = clamp_int(raw.get("ONLINE_SINCE", 0), 0, 2**31 - 1, 0)
    accumulated = clamp_int(raw.get("ACCUMULATED_USAGE_SECONDS", 0), 0, 86400 * 30, 0)
    now_ts = int(time.time())
    if running:
        used_seconds = accumulated + (max(0, now_ts - online_since) if online_since > 0 else 0)
        elapsed_seconds = max(0, now_ts - run_started_at) if run_started_at > 0 else 0
    else:
        end_ts = run_stopped_at or stopped_at_ts
        used_seconds = accumulated + (max(0, end_ts - online_since) if (online_since > 0 and end_ts > 0) else 0)
        elapsed_seconds = max(0, end_ts - run_started_at) if (run_started_at > 0 and end_ts > 0) else 0

    retry_wait_meta = clamp_int(raw.get("RETRY_WAIT", 90), 5, 600, 90)
    max_retry_meta = clamp_int(raw.get("MAX_RETRY_WAIT", max(retry_wait_meta, 600)), max(retry_wait_meta, 30), 1800, max(retry_wait_meta, 600))
    cb_meta = clamp_int(raw.get("CIRCUIT_BREAKER", 20), 0, 200, 20)
    target_machines_meta = clamp_int(raw.get("TARGET_MACHINES", 1), 1, 3, 1)
    ka_mode_meta = str(raw.get("KEEPALIVE_MODE", "dual") or "dual").strip().lower()
    if ka_mode_meta not in ("dual", "readonly"):
        ka_mode_meta = "dual"
    ka_torch_enabled_meta = str(raw.get("KEEPALIVE_TORCH_ENABLED", "true")).lower() == "true"
    ka_torch_interval_meta = clamp_int(raw.get("KEEPALIVE_TORCH_INTERVAL", 300), 60, 1800, 300)
    active_plan = load_active_deploy_plan()
    return {
        "run_started_at": run_started_at,
        "acquire_started_at": acquire_started_at,
        "run_stopped_at": run_stopped_at,
        "elapsed_seconds": elapsed_seconds,
        "online_since": online_since,
        "used_seconds": used_seconds,
        "max_usage_seconds": max_usage,
        "round": clamp_int(raw.get("ROUND", 1), 1, 9999, 1),
        "target_machines": target_machines_meta,
        "active_plan": active_plan,
        "active_policy": {
            "mode": mode_map.get(raw_mode, _derive_mode_from_pool(gpu_pool)),
            "gpuPool": gpu_pool,
            "targetMachines": target_machines_meta,
            "selectedModel": (active_plan or {}).get("selectedModel"),
            "autoCacheDrive": (active_plan or {}).get("autoCacheDrive", True),
            "retryWait": retry_wait_meta,
            "maxRetryWait": max_retry_meta,
            "circuitBreaker": cb_meta,
            "interval": clamp_int(raw.get("KEEPALIVE_INTERVAL", 120), 10, 1800, 120),
            "keepaliveMode": ka_mode_meta,
            "keepaliveTorchEnabled": ka_torch_enabled_meta,
            "keepaliveTorchInterval": ka_torch_interval_meta,
            "reapply": str(raw.get("REAPPLY_ON_RECYCLE", "true")).lower() == "true",
            "reapplyOnDeployRecycle": str(raw.get("REAPPLY_ON_DEPLOY_RECYCLE", "true")).lower() == "true",
            "stopMode": stop_mode,
            "stopDay": end_day if end_day in ("today", "tomorrow") else "today",
            "stopHour": stop_hour,
            "stopMinute": stop_minute,
            "stopDuration": max(1, max_usage // 60) if max_usage > 0 else 120,
            "endSpec": end_spec,
        },
    }


def is_policy_dirty(cfg, runtime_meta):
    """判断已保存的配置是否与当前运行中策略（含机型池、台数、保活模式与回传开关）不一致。"""
    if not runtime_meta:
        return False
    ap = runtime_meta.get("active_policy") or {}
    keys = [
        "mode", "targetMachines", "retryWait", "maxRetryWait", "circuitBreaker",
        "interval", "keepaliveMode", "keepaliveTorchEnabled", "keepaliveTorchInterval",
        "reapply", "reapplyOnDeployRecycle", "stopMode",
    ]
    if any(cfg.get(k) != ap.get(k) for k in keys):
        return True
    if list(cfg.get("gpuPool") or []) != list(ap.get("gpuPool") or []):
        return True
    active_model = ap.get("selectedModel")
    if isinstance(active_model, dict):
        cur_model = cfg.get("selectedModel") or {}
        if (cur_model.get("id") != active_model.get("id")) or (cur_model.get("file") != active_model.get("file")):
            return True
        if bool(cfg.get("autoCacheDrive", True)) != bool(ap.get("autoCacheDrive", True)):
            return True
    if cfg.get("stopMode") == "at":
        return any(cfg.get(k) != ap.get(k) for k in ("stopDay", "stopHour", "stopMinute"))
    if cfg.get("stopMode") == "duration":
        return cfg.get("stopDuration") != ap.get("stopDuration")
    return False


def get_running_process():
    """只把仍在执行 daily-window.sh _run 的非僵尸进程视为运行中。"""
    if not PID_FILE.exists():
        return None, False
    try:
        pid_str = PID_FILE.read_text(encoding="utf-8").strip()
        if not pid_str.isdigit():
            return None, False
        pid = int(pid_str)
        proc = subprocess.run(
            ["ps", "-p", str(pid), "-o", "pid=,stat=,command="],
            text=True,
            capture_output=True,
            timeout=2,
        )
        parts = proc.stdout.strip().split(None, 2)
        if len(parts) < 3 or parts[0] != str(pid):
            return None, False
        state, command = parts[1].upper(), parts[2]
        if "Z" in state or "X" in state:
            return None, False
        if "daily-window.sh" not in command or "_run" not in command:
            return None, False
        return pid, bool(PAUSE_FILE.exists() or "T" in state)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None, False


def parse_sessions_output(output):
    """解析只读 colab sessions 输出；支持识别孤儿会话 [?] 及其真实 endpoint ID。"""
    items = []
    saw_known_marker = False
    saw_empty = False
    seen = set()
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("[colab] Pruned "):
            continue
        if line == "[colab] No active sessions found on server.":
            saw_known_marker = True
            saw_empty = True
            continue
        matched = re.match(
            r"^\[([^\]]+)\]\s+(\S+)\s+\|\s+Hardware:\s+([^|]+)\|(?:\s+Shape:\s+([^|]+)\|)?",
            line,
        )
        if not matched:
            return False, [], "会话列表格式无法确认"
        name = matched.group(1).strip()
        endpoint = matched.group(2).strip()
        hw = matched.group(3).strip().upper()
        shape = (matched.group(4) or "").strip().upper()
        dedup_key = (name, endpoint) if name == "?" else (name, "")
        if dedup_key in seen:
            return False, [], "会话列表中存在重复项"
        seen.add(dedup_key)
        saw_known_marker = True
        orphaned = (name == "?")
        short_ep = endpoint[-8:] if len(endpoint) > 8 else endpoint
        items.append({
            "name": name,
            "endpoint": endpoint,
            "hardware": hw,
            "shape": shape,
            "orphaned": orphaned,
            "display_name": f"未登记 {hw} 实例（{short_ep}）" if orphaned else name,
        })
    if not saw_known_marker or (saw_empty and items):
        return False, [], "会话列表未包含可确认标记或内容矛盾"
    return True, items, ""


def _snapshot_session_cache():
    return {
        "known": SESSION_CACHE["known"],
        "items": [dict(item) for item in SESSION_CACHE["items"]],
        "checked_at": SESSION_CACHE["checked_at"],
        "error": SESSION_CACHE["error"],
        "consecutive_failures": SESSION_CACHE["consecutive_failures"],
    }


def _refresh_cloud_sessions():
    try:
        proc = subprocess.run(
            ["colab", "sessions"],
            stdin=subprocess.DEVNULL,
            text=True,
            capture_output=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        known, items, error = False, [], f"查询不可用（{type(exc).__name__}）"
    else:
        if proc.returncode == 0:
            known, items, error = parse_sessions_output(proc.stdout)
        else:
            hint = (proc.stderr or proc.stdout or "").strip().splitlines()
            tail = hint[-1][:120] if hint else ""
            known, items = False, []
            error = f"查询返回码 {proc.returncode}" + (f"：{tail}" if tail else "")
    checked_at = datetime.now().strftime("%H:%M:%S")
    with SESSION_CACHE_LOCK:
        failures = 0 if known else SESSION_CACHE["consecutive_failures"] + 1
        SESSION_CACHE.update({
            "checked_monotonic": time.monotonic(),
            "checked_at": checked_at,
            "known": known,
            "items": items,
            "error": error,
            "consecutive_failures": failures,
            "refreshing": False,
        })
        return _snapshot_session_cache()


def get_cloud_sessions(force=False):
    """读取云端活跃会话，带短缓存与后台异步刷新，避免阻塞轮询请求。"""
    now = time.monotonic()
    with SESSION_CACHE_LOCK:
        cached = SESSION_CACHE
        if not force and cached["checked_monotonic"]:
            if now - cached["checked_monotonic"] >= SESSION_CACHE_TTL and not cached["refreshing"]:
                cached["refreshing"] = True
                threading.Thread(target=_refresh_cloud_sessions, daemon=True).start()
            return _snapshot_session_cache()
        cached["refreshing"] = True
    return _refresh_cloud_sessions()


def has_child_process(pid, needle):
    if not pid:
        return False
    try:
        proc = subprocess.run(
            ["pgrep", "-P", str(pid), "-f", needle],
            text=True,
            capture_output=True,
            timeout=2,
        )
        return proc.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def is_keepalive_running(session_name=""):
    """检测独立会话（setsid）运行的保活进程。"""
    if session_name:
        pid_path = PRIVATE_DIR / f"keepalive-{session_name}.pid"
        if pid_path.exists():
            try:
                kp = int(pid_path.read_text(encoding="utf-8").strip())
                proc = subprocess.run(
                    ["ps", "-p", str(kp), "-o", "stat=,command="],
                    text=True,
                    capture_output=True,
                    timeout=2,
                )
                out = proc.stdout.strip()
                if out and "Z" not in out.split()[0].upper() and "keepalive.sh" in out:
                    return True
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
    pattern = rf"keepalive\.sh {re.escape(session_name)}(\s|$)" if session_name else "keepalive.sh"
    try:
        proc = subprocess.run(
            ["pgrep", "-f", pattern],
            text=True,
            capture_output=True,
            timeout=2,
        )
        return proc.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def parse_keepalive_info(active_sess, pid, cfg):
    """解析保活状态，兼容双保险内核+Torch新格式、带计数格式与旧只读格式。"""
    is_valid_sess = bool(active_sess and active_sess != "?" and SESSION_NAME_RE.match(active_sess))
    running_proc = (is_keepalive_running(active_sess) if is_valid_sess else False) or (
        has_child_process(pid, "keepalive.sh") if is_valid_sess else False
    )
    cfg_mode = str((cfg or {}).get("keepaliveMode", "dual") or "dual").lower()
    cfg_torch = bool((cfg or {}).get("keepaliveTorchEnabled", True))
    default_mode_label = (
        "双保险真保活（内核+Torch）"
        if (cfg_mode == "dual" and cfg_torch)
        else ("双保险真保活（仅内核）" if cfg_mode == "dual" else "只读查询会话列表")
    )
    info = {
        "status": "IDLE",
        "count": 0,
        "last_beat": "-",
        "next_beat": "-",
        "mode": default_mode_label,
        "mode_code": cfg_mode,
        "torch_enabled": cfg_torch,
        "torch_info": "",
        "free_vram": "",
        "remote_health": "",
        "exec_ok": True,
        "process_running": running_proc,
        "detail": "",
    }
    if not is_valid_sess:
        return info

    kp_file = PRIVATE_DIR / f"keepalive-{active_sess}.status"
    if not kp_file.exists():
        if running_proc:
            info["status"] = "STARTING"
        return info

    txt = kp_file.read_text(encoding="utf-8", errors="ignore").strip()
    if not txt:
        return info

    head_match = re.match(
        r"^(ALIVE|START|GONE|UNKNOWN)\s+(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2})\s*(.*)$",
        txt,
    )
    if not head_match:
        return info

    kind, last_time_str, detail = head_match.group(1), head_match.group(2), head_match.group(3).strip()
    info["detail"] = detail
    info["last_beat"] = last_time_str.split(" ")[-1]

    # 解析双保险内核 + Torch 结构化字段
    if "mode=readonly" in detail or "只读" in detail:
        info["mode_code"] = "readonly"
        info["mode"] = "只读查询会话列表"
    elif "mode=dual" in detail or "双保险" in detail:
        info["mode_code"] = "dual"
        m_torch = re.search(r"\btorch=([^\s）)]+)", detail)
        m_free = re.search(r"\bfree=([^\s）)]+)", detail)
        m_hlth = re.search(r"\bhealth=([^\s）)]+)", detail)
        if m_torch:
            info["torch_info"] = m_torch.group(1)
        if m_free and m_free.group(1) != "-":
            info["free_vram"] = m_free.group(1)
        if m_hlth:
            info["remote_health"] = m_hlth.group(1)
        if "exec_warn=" in detail:
            info["exec_ok"] = False
        if info["torch_info"] and info["torch_info"] not in ("off", "none"):
            info["mode"] = "双保险真保活（内核+Torch）"
        else:
            info["mode"] = "双保险真保活（内核+通道）"

    cnt_match = re.search(r"第\s*(\d+)\s*次", detail)
    count = int(cnt_match.group(1)) if cnt_match else 0

    if kind == "ALIVE" and count == 0:
        # 兼容旧格式：从 keepalive-<sess>.log 最后一次 START 之后统计 ALIVE 次数
        kp_log = LOG_DIR / f"keepalive-{active_sess}.log"
        if kp_log.exists():
            lines = read_tail(kp_log, max_bytes=65536).splitlines()
            start_idx = 0
            for idx, line in enumerate(lines):
                if " START " in line:
                    start_idx = idx
            count = sum(1 for line in lines[start_idx:] if " ALIVE " in line)
        if count == 0:
            count = 1

    info["count"] = count
    if kind == "ALIVE":
        info["status"] = "ONLINE" if (running_proc or pid) else "STALE"
    elif kind == "START":
        info["status"] = "STARTING" if running_proc else "IDLE"
    elif kind == "GONE":
        info["status"] = "GONE"
    else:
        info["status"] = "UNKNOWN"

    if kind in ("ALIVE", "START") and running_proc:
        try:
            last_dt = datetime.strptime(last_time_str, "%Y-%m-%d %H:%M:%S")
            next_dt = last_dt + timedelta(seconds=int(cfg.get("interval", 120)))
            info["next_beat"] = next_dt.strftime("%H:%M:%S")
        except Exception:
            pass
    return info


def is_stopping():
    if not STOPPING_FILE.exists():
        return False
    try:
        age = time.time() - STOPPING_FILE.stat().st_mtime
    except OSError:
        return False
    if age > 300:
        try:
            STOPPING_FILE.unlink(missing_ok=True)
        except OSError:
            pass
        return False
    return True


def watch_stop_process(proc):
    try:
        proc.wait()
    finally:
        pid, _ = get_running_process()
        if not pid:
            try:
                STOPPING_FILE.unlink(missing_ok=True)
            except OSError:
                pass


def parse_acquire_log_metrics(log_path, slugs=GPU_SLUGS, since_epoch=0, default_interval=90):
    """解析抢卡日志，输出尝试次数、连败数、退避间隔、熔断态与完整错误。"""
    text = read_tail(log_path, max_bytes=262144)
    today = datetime.now().strftime("%Y-%m-%d")
    per_slug = {}
    for slug in slugs:
        per_slug[slug] = {
            "attempts_today": 0,
            "attempts_round": 0,
            "fail_streak": 0,
            "last_error": "",
            "last_error_zh": "",
            "last_attempt_at": "",
            "next_retry_at": 0,
            "retry_interval": default_interval,
            "explicit_wait": 0,
            "circuit_open": False,
            "circuit_reason": "",
        }

    times_by_slug = {slug: [] for slug in slugs}
    for raw in text.splitlines():
        m = re.match(
            rf"^(\d{{4}}-\d{{2}}-\d{{2}}) (\d{{2}}:\d{{2}}:\d{{2}}) \[({GPU_SLUG_PATTERN})\] (.*)$",
            raw.strip(),
        )
        if not m:
            continue
        day, clock, slug, body = m.group(1), m.group(2), m.group(3), m.group(4)
        if slug not in per_slug:
            continue
        ts_str = f"{day} {clock}"
        try:
            dt = datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S")
            ts_epoch = int(dt.timestamp())
        except ValueError:
            continue

        is_today = (day == today)
        is_round = (since_epoch > 0 and ts_epoch >= since_epoch - 5)
        entry = per_slug[slug]

        if body.startswith("FAIL"):
            if is_today:
                entry["attempts_today"] += 1
            if is_round:
                entry["attempts_round"] += 1
            if is_round or (since_epoch == 0 and is_today):
                m_streak = re.search(r"连败\s*(\d+)\s*次", body)
                if m_streak:
                    entry["fail_streak"] = int(m_streak.group(1))
                else:
                    entry["fail_streak"] += 1
                entry["last_error"] = body[:600]
                entry["last_error_zh"] = humanize_log_text(f"[{slug}] {body}")
                entry["last_attempt_at"] = clock
                entry["circuit_open"] = False
                entry["circuit_reason"] = ""
                entry["explicit_wait"] = 0
                m_wait = re.search(r"退避\s*(\d+)s", body)
                if m_wait:
                    entry["explicit_wait"] = int(m_wait.group(1))
                times_by_slug[slug].append(ts_epoch)
        elif body.startswith("CIRCUIT_OPEN"):
            if is_round or (since_epoch == 0 and is_today):
                m_cb_streak = re.search(r"连续失败\s*(\d+)\s*次", body)
                if m_cb_streak:
                    entry["fail_streak"] = int(m_cb_streak.group(1))
                entry["circuit_open"] = True
                entry["circuit_reason"] = body[len("CIRCUIT_OPEN"):].strip()[:300]
                entry["last_attempt_at"] = clock
        elif body.startswith("READY"):
            if is_today:
                entry["attempts_today"] += 1
            if is_round:
                entry["attempts_round"] += 1
            if is_round or (since_epoch == 0 and is_today):
                entry["fail_streak"] = 0
                entry["last_error"] = ""
                entry["last_error_zh"] = ""
                entry["last_attempt_at"] = clock
                entry["explicit_wait"] = 0
                entry["circuit_open"] = False
                entry["circuit_reason"] = ""
                times_by_slug[slug].append(ts_epoch)

    for slug, ts_list in times_by_slug.items():
        entry = per_slug[slug]
        explicit_wait = entry.pop("explicit_wait", 0)
        if ts_list and entry["fail_streak"] > 0 and not entry["circuit_open"]:
            if explicit_wait > 0:
                entry["retry_interval"] = explicit_wait
            else:
                recent = ts_list[-4:]
                gaps = [
                    max(5, cur - prev)
                    for prev, cur in zip(recent, recent[1:])
                ]
                if gaps:
                    entry["retry_interval"] = int(sum(gaps) / len(gaps))
            entry["next_retry_at"] = ts_list[-1] + entry["retry_interval"]
    return per_slug


def get_external_runtime():
    """探测宿主机侧调度窗口（经只读挂载），同时统计 G4 与 A100 抢卡尝试。"""
    result = {
        "available": False,
        "active": False,
        "phase": "",
        "status_line": "",
        "attempts_today": 0,
        "fail_streak": 0,
        "last_error": "",
        "next_retry_at": 0,
        "retry_interval": 90,
        "log_age_seconds": None,
        "note": "",
    }
    if not HOST_RUNTIME_DIR.is_dir():
        return result
    result["available"] = True

    status_line = read_status_file(HOST_RUNTIME_DIR / "daily-window.status")
    result["status_line"] = status_line
    result["phase"] = status_line.split(None, 1)[0] if status_line else ""

    log_age = None
    for log_name in ("daily-window.log", "acquire-gpu.log", "deploy-unified.log", "deploy-g4.log", "deploy-a100.log"):
        log_path = HOST_RUNTIME_DIR / "logs" / log_name
        if not log_path.exists():
            continue
        try:
            age = time.time() - log_path.stat().st_mtime
        except OSError:
            continue
        if log_age is None or age < log_age:
            log_age = age
    result["log_age_seconds"] = round(log_age) if log_age is not None else None
    result["active"] = result["phase"] in ("PHASE", "RUNNING", "STOP_PENDING")

    metrics = parse_acquire_log_metrics(
        HOST_RUNTIME_DIR / "logs" / "acquire-gpu.log",
        slugs=GPU_SLUGS,
    )
    result["attempts_today"] = sum(metrics[s]["attempts_today"] for s in GPU_SLUGS)
    result["fail_streak"] = max((metrics[s]["fail_streak"] for s in GPU_SLUGS), default=0)
    latest_slug = max(GPU_SLUGS, key=lambda s: metrics[s]["next_retry_at"])
    result["last_error"] = metrics[latest_slug]["last_error"] or next((metrics[s]["last_error"] for s in GPU_SLUGS if metrics[s]["last_error"]), "")
    result["last_error_zh"] = metrics[latest_slug]["last_error_zh"] or next((metrics[s]["last_error_zh"] for s in GPU_SLUGS if metrics[s]["last_error_zh"]), "")
    result["next_retry_at"] = metrics[latest_slug]["next_retry_at"]
    result["retry_interval"] = metrics[latest_slug]["retry_interval"]

    if result["active"] and log_age is not None and log_age > 600:
        result["note"] = "宿主机状态显示运行中，但最近 10 分钟无新日志，请核对窗口是否仍在推进"
    return result


def _snapshot_cache(cache_dict):
    return {k: v for k, v in cache_dict.items() if k not in ("checked_monotonic", "refreshing")}


def _refresh_colab_usage():
    result = {
        "checked_at": datetime.now().strftime("%H:%M:%S"),
        "known": False,
        "balance": None,
        "rate": None,
        "assignments": None,
        "error": "",
    }
    try:
        proc = subprocess.run(
            ["colab", "usage"],
            stdin=subprocess.DEVNULL,
            text=True,
            capture_output=True,
            timeout=15,
        )
        if proc.returncode == 0:
            balance = re.findall(
                r"^Current balance: (\d+(?:\.\d+)?) compute units$", proc.stdout, re.M
            )
            rate = re.findall(r"^Usage rate: (\d+(?:\.\d+)?)/hr$", proc.stdout, re.M)
            assigns = re.findall(r"^Active assignments: (\d+)$", proc.stdout, re.M)
            if len(balance) == 1 and len(rate) == 1 and len(assigns) == 1:
                result.update(
                    known=True,
                    balance=float(balance[0]),
                    rate=float(rate[0]),
                    assignments=int(assigns[0]),
                )
            else:
                result["error"] = "用量输出格式无法确认"
        else:
            hint = (proc.stderr or proc.stdout or "").strip().splitlines()
            tail = hint[-1][:120] if hint else ""
            result["error"] = f"查询返回码 {proc.returncode}" + (f"：{tail}" if tail else "")
    except (OSError, subprocess.SubprocessError) as exc:
        result["error"] = f"查询不可用（{type(exc).__name__}）"
    with USAGE_CACHE_LOCK:
        failures = 0 if result["known"] else USAGE_CACHE["consecutive_failures"] + 1
        result["consecutive_failures"] = failures
        USAGE_CACHE.update(result)
        USAGE_CACHE["checked_monotonic"] = time.monotonic()
        USAGE_CACHE["refreshing"] = False
        return _snapshot_cache(USAGE_CACHE)


def get_colab_usage(force=False):
    """只读查询算力余额与消耗速率，带短缓存与后台异步刷新。"""
    now = time.monotonic()
    with USAGE_CACHE_LOCK:
        if not force and USAGE_CACHE["checked_monotonic"]:
            if now - USAGE_CACHE["checked_monotonic"] >= USAGE_CACHE_TTL and not USAGE_CACHE["refreshing"]:
                USAGE_CACHE["refreshing"] = True
                threading.Thread(target=_refresh_colab_usage, daemon=True).start()
            return _snapshot_cache(USAGE_CACHE)
        USAGE_CACHE["refreshing"] = True
    return _refresh_colab_usage()


def resolve_local_api_token():
    """在未配 ninfer.env 的无 VPS 本机直连模式下，读取持久化随机本地令牌（绝不暴露给前端）。"""
    tok_file = PRIVATE_DIR / "credentials" / "local-api.token"
    if tok_file.is_file():
        try:
            return tok_file.read_text(encoding="utf-8", errors="ignore").strip()
        except OSError:
            pass
    return ""


def resolve_endpoint_info():
    """读取对话入口摘要（自动识别 VPS 固定公网 vs 无 VPS 本机转发模式，绝不暴露密钥）。"""
    kv = read_env_kv(PRIVATE_DIR / "credentials" / "ninfer.env")
    vps_host = (kv.get("VPS_HOST") or "").strip()
    frp_token = (kv.get("FRP_TOKEN") or "").strip()
    subdomain = (kv.get("LLM_SUBDOMAIN") or "").strip()
    model_id = (kv.get("MODEL_ID") or "qwen4-35b-a3b-uncensored").strip()
    local_port = clamp_int(
        kv.get("LOCAL_FORWARD_PORT") or os.environ.get("COLAB_LOCAL_LLM_PORT") or 18080,
        1024,
        65535,
        18080,
    )
    has_vps_frp = bool(vps_host and frp_token and subdomain)
    if has_vps_frp:
        return {
            "access_mode": "vps_frp",
            "access_label": "VPS 固定公网",
            "access_hint": f"给 AI 客户端填的固定地址：https://{subdomain}/v1（未开机显示 502 属正常待机）",
            "subdomain": subdomain,
            "health_url": f"https://{subdomain}/health",
            "base_url": f"https://{subdomain}",
            "vps_host": vps_host,
            "local_port": local_port,
            "model_id": model_id,
            "env_ready": bool(kv.get("API_TOKEN")),
        }
    return {
        "access_mode": "local_forward",
        "access_label": "本机直连转发",
        "access_hint": f"未配置 VPS/域名，已自动切换本机转发：http://127.0.0.1:{local_port}/v1（免域名免 VPS）",
        "subdomain": f"127.0.0.1:{local_port}",
        "health_url": f"http://127.0.0.1:{local_port}/health",
        "base_url": f"http://127.0.0.1:{local_port}",
        "vps_host": "",
        "local_port": local_port,
        "model_id": model_id,
        "env_ready": True,
    }


def _refresh_public_health():
    ep = resolve_endpoint_info()
    result = {
        "checked_at": datetime.now().strftime("%H:%M:%S"),
        "known": False,
        "ok": False,
        "code": None,
        "url": ep["health_url"],
        "error": "",
    }
    try:
        req = urllib.request.Request(
            ep["health_url"],
            headers={"User-Agent": f"colab-gpu-console/{APP_VERSION} (health probe)"},
        )
        with urllib.request.urlopen(req, timeout=4) as resp:
            result.update(known=True, ok=(resp.status == 200), code=resp.status)
    except urllib.error.HTTPError as exc:
        result.update(known=True, ok=False, code=exc.code)
    except Exception as exc:
        result["error"] = type(exc).__name__
    with HEALTH_CACHE_LOCK:
        HEALTH_CACHE.update(result)
        HEALTH_CACHE["checked_monotonic"] = time.monotonic()
        HEALTH_CACHE["refreshing"] = False
        return _snapshot_cache(HEALTH_CACHE)


def get_public_health(force=False):
    """检查公网推理服务健康端点（带短缓存与后台异步刷新）。"""
    now = time.monotonic()
    with HEALTH_CACHE_LOCK:
        if not force and HEALTH_CACHE["checked_monotonic"]:
            if now - HEALTH_CACHE["checked_monotonic"] >= HEALTH_CACHE_TTL and not HEALTH_CACHE["refreshing"]:
                HEALTH_CACHE["refreshing"] = True
                threading.Thread(target=_refresh_public_health, daemon=True).start()
            return _snapshot_cache(HEALTH_CACHE)
        HEALTH_CACHE["refreshing"] = True
    return _refresh_public_health()


def _refresh_vps_tunnel_status():
    ep = resolve_endpoint_info()
    vps_host = ep["vps_host"]
    result = {
        "checked_at": datetime.now().strftime("%H:%M:%S"),
        "mode": ep["access_mode"],
        "known": False,
        "ok": False,
        "host": vps_host,
        "port": 7000 if ep["access_mode"] == "vps_frp" else ep["local_port"],
        "latency_ms": None,
        "error": "",
    }
    if ep["access_mode"] == "local_forward":
        result.update(
            known=True,
            ok=True,
            host="127.0.0.1",
            latency_ms=0.0,
            error="",
        )
    else:
        t0 = time.monotonic()
        try:
            with socket.create_connection((vps_host, 7000), timeout=3):
                result.update(
                    known=True,
                    ok=True,
                    latency_ms=round((time.monotonic() - t0) * 1000, 1),
                )
        except OSError as exc:
            result.update(
                known=True,
                ok=False,
                error=f"7000 端口不可达（{type(exc).__name__}），请检查 VPS frps 与防火墙",
            )
    with VPS_CACHE_LOCK:
        VPS_CACHE.update(result)
        VPS_CACHE["checked_monotonic"] = time.monotonic()
        VPS_CACHE["refreshing"] = False
        return _snapshot_cache(VPS_CACHE)


def get_vps_tunnel_status(force=False):
    """探测 VPS 侧 frps 7000/tcp 控制端口连通性（带短缓存与后台异步刷新）。"""
    now = time.monotonic()
    with VPS_CACHE_LOCK:
        if not force and VPS_CACHE["checked_monotonic"]:
            if now - VPS_CACHE["checked_monotonic"] >= VPS_CACHE_TTL and not VPS_CACHE["refreshing"]:
                VPS_CACHE["refreshing"] = True
                threading.Thread(target=_refresh_vps_tunnel_status, daemon=True).start()
            return _snapshot_cache(VPS_CACHE)
        VPS_CACHE["refreshing"] = True
    return _refresh_vps_tunnel_status()


def fetch_status_probes(force=False):
    """并行拉取四项外部探针（冷启动或强制刷新时缩短总耗时）。"""
    with ThreadPoolExecutor(max_workers=4) as pool:
        f_cloud = pool.submit(get_cloud_sessions, force)
        f_usage = pool.submit(get_colab_usage, force)
        f_health = pool.submit(get_public_health, force)
        f_vps = pool.submit(get_vps_tunnel_status, force)
        return {
            "cloud": f_cloud.result(),
            "usage": f_usage.result(),
            "public_health": f_health.result(),
            "vps_tunnel": f_vps.result(),
        }


def get_drive_cache_status():
    """真实读取本地 rclone 凭据状态与最近一次部署缓存恢复记录，替代假演练开关。"""
    rclone_path = PRIVATE_DIR / "credentials" / "rclone.conf"
    rclone_ready = False
    rclone_remotes = []
    if rclone_path.is_file():
        try:
            text = rclone_path.read_text(encoding="utf-8", errors="ignore")
            rclone_remotes = re.findall(r"^\[([^\]]+)\]", text, re.M)
            rclone_ready = "gdrive" in rclone_remotes
        except OSError:
            pass

    ep = resolve_endpoint_info()

    last_cache = None
    for log_name in ("deploy-unified.log", "deploy-g4.log", "deploy-a100.log"):
        for base in (LOG_DIR, HOST_RUNTIME_DIR / "logs"):
            lf = base / log_name
            if not lf.is_file():
                continue
            tail = read_tail(lf, max_bytes=65536)
            matches = re.findall(
                r"CACHE stage=(\S+) asset=(\S+) result=(\S+) seconds=([0-9.]+)",
                tail,
            )
            if matches:
                stage, asset, res, secs = matches[-1]
                mtime = datetime.fromtimestamp(lf.stat().st_mtime).strftime("%m-%d %H:%M")
                last_cache = {
                    "stage": stage,
                    "asset": asset,
                    "result": res,
                    "seconds": float(secs),
                    "updated_at": mtime,
                }
                break
        if last_cache:
            break

    if rclone_ready:
        channel_text = "原生 Drive + 云盘直连 API（零 rclone 防风控）就绪"
        channel_state = "ready"
    else:
        channel_text = "仅原生 Drive / HF 备用（未配置本地 rclone.conf [gdrive]）"
        channel_state = "degraded"

    return {
        "env_ready": ep["env_ready"],
        "rclone_ready": rclone_ready,
        "rclone_remotes": rclone_remotes,
        "channel_state": channel_state,
        "channel_text": channel_text,
        "last_cache": last_cache,
    }


def detect_deploy_substage(session_name="", min_mtime=0, allow_completed=True, log_override=None):
    """从最近部署日志推断细分部署阶段；支持 min_mtime 与 allow_completed 防旧日志串台。"""
    if session_name == "?":
        return ""
    if log_override is not None:
        candidates = [Path(log_override)]
    else:
        candidates = [LOG_DIR / "deploy-unified.log"]
        slug = re.sub(r"-ninfer(?:-\d+)?$", "", (session_name or "").lower())
        if slug in model_catalog.GPU_BY_ID:
            candidates.insert(0, LOG_DIR / f"deploy-{slug}.log")
        elif "a100" in (session_name or "").lower():
            candidates.append(LOG_DIR / "deploy-a100.log")
        else:
            candidates.append(LOG_DIR / "deploy-g4.log")

    lf = None
    best_mtime = 0.0
    for cand in candidates:
        if not cand.is_file():
            continue
        try:
            mt = cand.stat().st_mtime
        except OSError:
            continue
        if min_mtime and mt < (float(min_mtime) - 5.0):
            continue
        if time.time() - mt <= 3600 and mt >= best_mtime:
            best_mtime = mt
            lf = cand
    if lf is None:
        return ""
    tail = read_tail(lf, max_bytes=32768)
    lines = [line.strip() for line in tail.splitlines() if line.strip()]
    if not lines:
        return ""
    # 反向定位最近一次部署批次起点，截断之前的历史追加日志，彻底杜绝跨轮/重试串台
    batch_start = 0
    for idx in range(len(lines) - 1, -1, -1):
        ln = lines[idx]
        if ("已生成 deploy-spec.json" in ln) or ("使用指定 deploy-spec.json" in ln) or ("渲染并上传配置" in ln):
            batch_start = idx
            break
    batch_lines = lines[batch_start:]
    if min_mtime:
        filtered = []
        keep_following = False
        for ln in batch_lines:
            ts_v = parse_status_timestamp(ln)
            if ts_v > 0:
                keep_following = ts_v >= (int(min_mtime) - 5)
            if keep_following or ts_v == 0:
                filtered.append(ln)
        if filtered:
            batch_lines = filtered
        else:
            return ""
    recent_lines = batch_lines[-30:]
    # 倒序扫描最新真实阶段信号，忽略纯文件上传提示，彻底避免上传 supervise.py 误判为“拉起守护”
    for line in reversed(recent_lines):
        if line.startswith("[colab] Uploaded "):
            continue
        if "部署完成，公网健康检查通过" in line or "本机直连转发健康检查通过" in line:
            return "部署完成，入口健康检查通过" if allow_completed else ""
        if "DEPLOY_FAILED" in line or "远程部署失败" in line or "部署失败" in line:
            return "远端部署报错，请查日志"
        if "后台回传 Drive" in line:
            return "推理在线，后台回传 Drive 中"
        if "新批次后端已就绪" in line or ("后端已就绪" in line and "验证公网" in line):
            return "后端就绪，验证对话链路"
        if "SUPERVISING:" in line or "启动 supervise.py" in line:
            return "拉起推理引擎与隧道守护"
        m_build = re.search(r"\[(\d+/\d+)\]\s+(?:Building|Linking)\b", line)
        if m_build:
            return f"正在编译推理引擎（{m_build.group(1)}）"
        if "回退源码编译" in line or "cmake" in line.lower():
            return "缓存未命中，源码编译中"
        if "CACHE stage=drive_api" in line or "CACHE stage=rclone" in line or "CACHE stage=drive" in line:
            return "从 Google 云盘极速拉取缓存"
        if "CACHE stage=hf" in line or "hf download" in line or "Downloaded" in line:
            return "从 Hugging Face 下载权重"
        if "开始恢复" in line or "CACHE source_plan" in line or "CACHE stage=" in line:
            return "核对云盘缓存与权重"
        if "下载 llama-server" in line or "llama-server" in line:
            return "准备 llama.cpp 推理引擎"
        if "安装 rclone" in line or "下载并校验官方 rclone" in line or "安装 frpc" in line or "安装 zstd" in line:
            return "安装系统依赖与隧道"
        if "启动远程部署" in line:
            return "已下发远端脚本，等待启动"
        if "渲染并上传配置" in line or "已生成云盘直连凭据" in line:
            return "渲染并上传配置与凭据"
    return ""


def get_auth_health(cloud, usage):
    """识别 Colab CLI OAuth 授权失效或持续查询失败。"""
    err_blob = f"{cloud.get('error', '')} {usage.get('error', '')}".lower()
    auth_keywords = ("auth", "token", "credential", "login", "unauthorized", "401", "expired", "keyring")
    if any(k in err_blob for k in auth_keywords):
        return {
            "ok": False,
            "state": "auth_error",
            "msg": "Colab 登录凭据可能已过期，请在宿主机执行 docker compose run --rm colab-gpu-console colab sessions 重新授权。",
        }
    if not cloud.get("known") and not usage.get("known") and (
        cloud.get("consecutive_failures", 0) >= 2 or usage.get("consecutive_failures", 0) >= 2
    ):
        return {
            "ok": False,
            "state": "degraded",
            "msg": f"连续无法查询 Colab 账户状态（{cloud.get('error') or usage.get('error')}），请检查网络或重新执行 colab auth。",
        }
    return {"ok": True, "state": "ok", "msg": ""}


def send_webhook_async(webhook_url, title, body):
    """后台异步发送 Webhook 通知（兼容通用 JSON / 飞书 / 钉钉，内置防 SSRF 校验）。"""
    ok_static, _ = validate_webhook_url(webhook_url, resolve_dns=False)
    if not ok_static:
        return

    def _worker():
        ok_dns, _ = validate_webhook_url(webhook_url, resolve_dns=True)
        if not ok_dns:
            return
        text = f"[Colab 控制台] {title}\n{body}"
        if "feishu" in webhook_url or "larksuite" in webhook_url:
            payload = {"msg_type": "text", "content": {"text": text}}
        elif "dingtalk" in webhook_url:
            payload = {"msgtype": "text", "text": {"content": text}}
        else:
            payload = {
                "title": f"Colab 控制台：{title}",
                "text": text,
                "content": text,
                "timestamp": datetime.now().isoformat(timespec="seconds"),
            }
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            webhook_url,
            data=data,
            headers={
                "Content-Type": "application/json; charset=utf-8",
                "User-Agent": f"colab-gpu-console/{APP_VERSION}",
            },
            method="POST",
        )
        try:
            opener = urllib.request.build_opener(_NoRedirectHandler())
            with opener.open(req, timeout=8):
                pass
        except Exception:
            pass

    threading.Thread(target=_worker, daemon=True).start()


def maybe_dispatch_notifications(cfg, has_machine, session_text, public_ok, circuit_open=False, circuit_msg=""):
    webhook = cfg.get("webhookUrl") or ""
    with NOTIFY_LOCK:
        if not NOTIFY_STATE["initialized"]:
            NOTIFY_STATE.update(
                initialized=True,
                has_machine=has_machine,
                public_ok=public_ok,
                circuit_open=circuit_open,
                session=session_text,
            )
            return
        prev_machine = NOTIFY_STATE["has_machine"]
        prev_public = NOTIFY_STATE["public_ok"]
        prev_circuit = NOTIFY_STATE.get("circuit_open", False)
        prev_sess = NOTIFY_STATE["session"]
        NOTIFY_STATE.update(
            has_machine=has_machine,
            public_ok=public_ok,
            circuit_open=circuit_open,
            session=session_text,
        )

    if not webhook:
        return
    active_plan = load_active_deploy_plan()
    model_title = (
        ((active_plan or {}).get("selectedModel") or {}).get("name")
        or (cfg.get("selectedModel") or {}).get("name")
        or resolve_endpoint_info()["model_id"]
    )
    if has_machine and not prev_machine:
        send_webhook_async(webhook, "已抢到 GPU 实例", f"会话 {session_text} 已上线，正在自动部署 {model_title}。")
    elif public_ok and not prev_public:
        ep = resolve_endpoint_info()
        send_webhook_async(webhook, "推理服务已上线", f"公网健康检查通过：{ep['base_url']}（模型 {model_title}）。")
    elif prev_machine and not has_machine:
        send_webhook_async(webhook, "GPU 会话已下线", f"原会话 {prev_sess} 已结束或被回收。")
    elif circuit_open and not prev_circuit:
        send_webhook_async(
            webhook,
            "抢卡连续失败已熔断",
            circuit_msg or "连续抢卡失败已达到熔断阈值并自动停止，建议在控制台执行轻量连通性自检或切换机型/时段。",
        )


def build_acquire_alert(
    pid,
    status_line,
    g4_status,
    a100_status,
    acquire_metrics,
    cfg,
    runtime_meta=None,
    has_existing_machine=False,
    status_by_slug=None,
):
    """综合判断连续失败预警或自动熔断状态，按生效机型池精准判定，避免跨轮误报。"""
    active_policy = (runtime_meta.get("active_policy") if isinstance(runtime_meta, dict) else None) or cfg
    raw_pool = active_policy.get("gpuPool")
    if isinstance(raw_pool, list) and raw_pool:
        active_slugs = tuple(g for g in raw_pool if g in model_catalog.GPU_BY_ID)
    else:
        eff_mode = str(active_policy.get("mode", cfg.get("mode", "both"))).lower()
        active_slugs = ("g4",) if eff_mode == "g4" else (("a100",) if eff_mode == "a100" else ("g4", "a100"))
    cb_limit = int(active_policy.get("circuitBreaker", cfg.get("circuitBreaker", 20)))

    merged_status = dict(status_by_slug or {})
    merged_status.setdefault("g4", g4_status or "")
    merged_status.setdefault("a100", a100_status or "")
    metrics_by_slug = {s: (acquire_metrics.get(s) or {}) for s in active_slugs}
    max_streak = max((int(m.get("fail_streak") or 0) for m in metrics_by_slug.values()), default=0)

    sl = status_line or ""
    normal_stop_reasons = ("手动收盘", "到结束时刻", "达到累计使用时长上限", "收到停止信号")
    is_normal_stop = sl.startswith("STOPPED") and any(r in sl for r in normal_stop_reasons)

    explicit_circuit_stop = "连续抢卡失败触发熔断" in sl
    all_active_files_open = bool(active_slugs) and all(
        (merged_status.get(s) or "").startswith("CIRCUIT_OPEN") for s in active_slugs
    )
    circuit_open = (
        not pid
        and not has_existing_machine
        and (explicit_circuit_stop or (not is_normal_stop and all_active_files_open))
    )

    if circuit_open:
        reason = next(
            (metrics_by_slug[s].get("circuit_reason") for s in active_slugs if metrics_by_slug[s].get("circuit_reason")),
            "",
        ) or "连续抢卡失败达到阈值，已停止盲目重试"
        reason = reason.rstrip("。；;")
        if "连通性自检" in reason:
            alert_msg = f"{reason}。"
        else:
            alert_msg = f"{reason}。建议先点击「连通性自检」确认账号与通道是否正常，或切换机型/错峰再试。"
        return {
            "level": "danger",
            "circuit_open": True,
            "fail_streak": max_streak,
            "threshold": cb_limit,
            "title": f"连续失败已自动熔断停止{f'（连败 {max_streak} 次）' if max_streak else ''}",
            "msg": alert_msg,
        }

    warn_threshold = max(5, min(10, cb_limit // 2)) if cb_limit > 0 else 10
    if pid and not has_existing_machine and max_streak >= warn_threshold:
        tail = f"；达到 {cb_limit} 次将自动熔断停止" if cb_limit > 0 else ""
        return {
            "level": "warn",
            "circuit_open": False,
            "fail_streak": max_streak,
            "threshold": cb_limit,
            "title": f"目标机型持续分配失败（已连败 {max_streak} 次）",
            "msg": f"系统已自动拉长退避间隔以降低限流风险{tail}。如需区分“单机型无货”还是“账号/网络受限”，可停止后执行「连通性自检」。",
        }

    return {
        "level": "none",
        "circuit_open": False,
        "fail_streak": max_streak,
        "threshold": cb_limit,
        "title": "",
        "msg": "",
    }


def resolve_assign_backend():
    """判断当前抢卡通道（默认优先官方 Colab API v1beta 异步分配）。"""
    env_mode = (os.environ.get("COLAB_ASSIGN_BACKEND") or "api").strip().lower()
    api_script = ROOT / "scripts" / "ninfer" / "colab_api_assign.py"
    if env_mode != "cli" and api_script.is_file():
        return "colab-api-v1beta", api_script
    return "colab-cli-tunnel", None


def run_connectivity_diag(target="cpu"):
    """单次轻量连通性自检（CPU/T4/G4/A100）：优先走官方 Colab API，建完立即释放并复查零残留。"""
    target = str(target or "cpu").strip().lower()
    if target not in ("cpu", "t4", "g4", "a100"):
        return {"ok": False, "msg": "仅支持 cpu、t4、g4 或 a100 连通性自检"}

    if not DIAG_LOCK.acquire(blocking=False):
        busy_msg = (
            "调度正在启动中，请稍后再执行连通性自检"
            if ACTIVE_OP_STATE.get("kind") == "start"
            else "已有连通性自检正在执行，请等待本次完成"
        )
        return {"ok": False, "msg": busy_msg}

    ACTIVE_OP_STATE["kind"] = "diag"
    try:
        pid, _ = get_running_process()
        if pid or is_stopping():
            return {"ok": False, "msg": "调度窗口正在运行或停止中，请先停止调度后再执行连通性自检"}

        before = get_cloud_sessions(force=True)
        if before.get("known") and before.get("items"):
            names = "、".join(item["name"] for item in before["items"])
            return {"ok": False, "msg": f"检测到云端已有活跃机器（{names}），账号通道本身已在线，无需再做自检"}

        sess_name = f"diag-probe-{target}"
        backend_name, api_script = resolve_assign_backend()
        if api_script is not None:
            cmd = ["python3", str(api_script), "-s", sess_name, "--timeout", "95"]
            if target != "cpu":
                cmd += ["--gpu", target.upper()]
            run_timeout = 105
        else:
            cmd = ["colab", "new", "-s", sess_name]
            if target != "cpu":
                cmd += ["--gpu", target.upper()]
            run_timeout = 55
        env = os.environ.copy()
        env["COLAB_CLI_ASSIGN_RETRIES"] = "0"
        env["COLAB_CLI_REQUEST_TIMEOUT"] = "45"

        t0 = time.monotonic()
        passed = False
        raw_out = ""
        rc = -1
        released = False
        stop_note = ""
        try:
            proc = subprocess.run(
                cmd,
                stdin=subprocess.DEVNULL,
                text=True,
                capture_output=True,
                timeout=run_timeout,
                env=env,
            )
            rc = proc.returncode
            raw_out = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
            passed = (rc == 0) or ("Session READY" in raw_out)
        except subprocess.TimeoutExpired:
            raw_out = f"单次申请超时（超过 {run_timeout} 秒未返回）"
        except (OSError, subprocess.SubprocessError) as exc:
            raw_out = f"调用分配命令失败（{type(exc).__name__}）"
        duration_s = round(time.monotonic() - t0, 1)

        # 只要成功或超时不确定，一律强制尝试释放，确保零残留
        attempted_stop = passed or (rc == -1)
        if attempted_stop:
            try:
                stop_proc = subprocess.run(
                    ["colab", "stop", "-s", sess_name],
                    stdin=subprocess.DEVNULL,
                    text=True,
                    capture_output=True,
                    timeout=30,
                )
                stop_out = ((stop_proc.stdout or "") + " " + (stop_proc.stderr or "")).strip()
                released = (stop_proc.returncode == 0) or ("not found" in stop_out.lower())
                stop_note = "已立即释放" if released else f"释放返回码 {stop_proc.returncode}"
            except (OSError, subprocess.SubprocessError) as exc:
                stop_note = f"释放异常（{type(exc).__name__}）"

        after = get_cloud_sessions(force=True)
        remaining_count = len(after.get("items") or []) if after.get("known") else -1
        actual_released = (released and remaining_count == 0) if attempted_stop else (remaining_count == 0)
        clean_out = re.sub(r"\s+", " ", raw_out).strip()[:400]

        residual_warning = ""
        if remaining_count > 0:
            residual_warning = (
                f" ⚠️ 警告：复查发现云端仍有 {remaining_count} 台活跃会话"
                f"{f'（{stop_note}）' if stop_note else ''}，请立即点击「停止并释放」或核对 colab usage！"
            )
        elif attempted_stop and (not released or remaining_count < 0):
            residual_warning = (
                f" ⚠️ 警告：释放或云端复查未完全确认（{stop_note or '会话列表未知'}），请点「刷新探针」确认无残留。"
            )

        target_labels = {
            "cpu": "纯 CPU（零 GPU 扣费）",
            "t4": "T4 GPU（秒停）",
            "g4": "G4 GPU（官方 API 异步分配·秒停）",
            "a100": "A100 GPU（官方 API 异步分配·秒停）",
        }
        target_label = target_labels[target]
        if passed:
            diagnosis = (
                f"通过 {backend_name} 通道，{target_label}在 {duration_s} 秒内分配成功并{stop_note or '已释放'}。"
                "说明你的账号、授权、官方 API 通道与出口网络完全正常，可直接通过控制台全自动抢卡与部署。"
                + residual_warning
            )
            summary_line = (
                f"连通性自检通过（{target.upper()}/{backend_name}，耗时 {duration_s}s，云端残留 "
                f"{remaining_count if remaining_count >= 0 else '未知'} 台）"
            )
        else:
            if "no_runtimes" in clean_out.lower():
                diagnosis = (
                    f"{target_label}收到官方 Colab API 明确回执 NO_RUNTIMES（耗时 {duration_s}s）："
                    "说明 API 通道与账号完全正常，只是该机型当前机房暂时无空闲卡。"
                    + residual_warning
                )
            elif "503" in clean_out:
                diagnosis = (
                    f"{target_label}返回 HTTP 503（耗时 {duration_s}s）。"
                    "若走老 CLI 通道可能撞 30s 网关超时，请确认已启用官方 Colab API 通道。"
                    + residual_warning
                )
            elif any(k in clean_out.lower() for k in ("401", "403", "auth", "token", "login", "credential", "permission_denied")):
                diagnosis = f"{target_label}鉴权或项目权限未通过，请重新执行 colab auth 或检查 GCP 项目。" + residual_warning
            else:
                diagnosis = f"{target_label}申请未通过（耗时 {duration_s}s）：{clean_out or '无详细输出'}" + residual_warning
            summary_line = f"连通性自检未通过（{target.upper()}/{backend_name}，耗时 {duration_s}s）：{clean_out[:180]}"

        try:
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            with open(LOG_DIR / "daily-window.log", "a", encoding="utf-8") as lf:
                lf.write(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} {summary_line}\n")
        except OSError:
            pass

        return {
            "ok": True,
            "passed": passed,
            "target": target,
            "target_label": target_label,
            "backend": backend_name,
            "duration_s": duration_s,
            "released": actual_released,
            "remaining_count": remaining_count,
            "diagnosis": diagnosis,
            "detail": clean_out,
            "msg": summary_line,
        }
    finally:
        ACTIVE_OP_STATE["kind"] = ""
        DIAG_LOCK.release()


def evaluate_preflight_gate(cfg, auth_health, usage, drive_scan, vps_tunnel, model_match, endpoint_info):
    """智能严格前置门禁：开抢前自动校验 Colab、按需校验 Drive、校验模型显卡匹配与对话入口通道。"""
    checks = []
    blockers = []

    # 1. Colab 授权与算力余额（必检）
    usage_known = bool((usage or {}).get("known"))
    try:
        balance = float((usage or {}).get("balance") or 0.0)
    except (TypeError, ValueError):
        balance = 0.0
    if not (auth_health or {}).get("ok", True):
        colab_ok = False
        colab_detail = (auth_health or {}).get("msg") or "Colab 登录授权异常"
    elif not usage_known:
        colab_ok = False
        colab_detail = (usage or {}).get("error") or "尚未读到 Colab 算力余额，请先点刷新检测"
    elif balance <= 0:
        colab_ok = False
        colab_detail = "Colab 算力余额为 0 CU，无法申请 GPU"
    else:
        colab_ok = True
        colab_detail = f"账号已连接，余额 {balance:.1f} CU"
    checks.append({
        "id": "colab",
        "label": "Colab 账号与余额",
        "required": True,
        "ok": colab_ok,
        "level": "ok" if colab_ok else "err",
        "detail": colab_detail,
    })
    if not colab_ok:
        blockers.append(f"Colab 未就绪：{colab_detail}")

    # 2. Google Drive 云盘（智能按需必检：选云盘/内置模型或开启自动回传时必检；纯 HF 且关回传放行）
    model_obj = (model_match or {}).get("model") or (cfg or {}).get("selectedModel") or {}
    model_source = str(model_obj.get("source") or "").lower()
    model_is_builtin = bool(model_obj.get("builtin"))
    model_drive_hit = str(model_obj.get("drive_status") or "") == "hit"
    auto_cache = bool((cfg or {}).get("autoCacheDrive", True))
    is_pure_hf = (model_source == "hf") and not model_is_builtin and not model_drive_hit
    need_drive = auto_cache or not is_pure_hf

    drive_avail = bool((drive_scan or {}).get("available"))
    drive_stale = bool((drive_scan or {}).get("stale"))
    drive_err = str((drive_scan or {}).get("error") or "").strip()
    drive_quota = (drive_scan or {}).get("quota") or {"known": False}
    drive_files_map = {f["name"]: f for f in ((drive_scan or {}).get("files") or []) if isinstance(f, dict) and f.get("name")}
    storage_fit = model_catalog.evaluate_drive_storage_fit(model_obj, drive_files_map, drive_quota, auto_cache_drive=auto_cache)

    if not need_drive:
        drive_ok = True
        drive_level = "ok" if (drive_avail and not drive_stale) else "skip"
        drive_detail = (
            f"云盘在线（剩 {drive_quota.get('free_text')}，当前纯 HF 模式可选）"
            if (drive_avail and not drive_stale and drive_quota.get("known"))
            else ("云盘在线（可选）" if (drive_avail and not drive_stale) else "纯 HF 模型且已关闭云盘回传，免云盘放行")
        )
    elif drive_avail and not drive_stale:
        if storage_fit["needed"] and not storage_fit["sufficient"]:
            drive_ok = False
            drive_level = "err"
            drive_detail = storage_fit["reason"]
        else:
            drive_ok = True
            drive_level = "ok"
            w_cnt = sum(1 for f in ((drive_scan or {}).get("files") or []) if f.get("kind") == "weight")
            free_suffix = f" · 剩 {drive_quota.get('free_text')}" if drive_quota.get("known") else ""
            drive_detail = f"云盘实时已连接（{w_cnt} 个权重{free_suffix}）"
    elif drive_avail and drive_stale:
        drive_ok = False
        drive_level = "warn"
        drive_detail = f"云盘实时扫描失败（暂用快照：{drive_err or '限流/超时'}），请先点击 Drive 卡片刷新，或改选 HF 模型并关闭自动回传"
    else:
        drive_ok = False
        drive_level = "err"
        drive_detail = f"云盘未连接（{drive_err or '缺少 rclone.conf'}），请先修复云盘或切换 HF 模型并关闭自动回传"

    checks.append({
        "id": "drive",
        "label": "Google Drive 云盘",
        "required": need_drive,
        "ok": drive_ok,
        "level": drive_level,
        "detail": drive_detail,
    })
    if not drive_ok:
        blockers.append(f"云盘未通过：{drive_detail}")

    # 3. 模型与显卡严格匹配（必检）
    match_valid = bool((model_match or {}).get("valid"))
    pool = (model_match or {}).get("gpu_pool") or []
    match_ok = match_valid and len(pool) > 0
    if match_ok:
        match_detail = f"已匹配 {len(pool)} 张兼容显卡（严格不降级）"
    else:
        errs = (model_match or {}).get("errors") or ["模型与所选显卡不兼容"]
        match_detail = "；".join(errs)
    checks.append({
        "id": "model_gpu",
        "label": "模型与显卡匹配",
        "required": True,
        "ok": match_ok,
        "level": "ok" if match_ok else "err",
        "detail": match_detail,
    })
    if not match_ok:
        blockers.append(f"模型/显卡未通过：{match_detail}")

    # 4. 对话入口通道（VPS 公网模式检 7000 端口；无 VPS 本机转发模式自动放行）
    access_mode = (endpoint_info or {}).get("access_mode") or "local_forward"
    if access_mode == "vps_frp":
        vps_ok = bool((vps_tunnel or {}).get("known") and (vps_tunnel or {}).get("ok"))
        if vps_ok:
            lat = (vps_tunnel or {}).get("latency_ms")
            access_detail = f"VPS 隧道通畅（7000 · {lat}ms → {endpoint_info.get('base_url')}）"
        else:
            access_detail = (vps_tunnel or {}).get("error") or "VPS 7000 穿透端口不可达，请检查 VPS 或移除 VPS 配置改走本机直连"
    else:
        vps_ok = True
        access_detail = f"免 VPS 本机转发模式就绪（{endpoint_info.get('base_url')}/v1）"
    checks.append({
        "id": "access",
        "label": "对话入口通道",
        "required": True,
        "ok": vps_ok,
        "level": "ok" if vps_ok else "err",
        "detail": access_detail,
    })
    if not vps_ok:
        blockers.append(f"通道未通：{access_detail}")

    ready = all(c["ok"] for c in checks if c["required"])
    summary = "全部前置自检通过，可立即开始抢卡" if ready else blockers[0]
    return {
        "ready": ready,
        "summary": summary,
        "blockers": blockers,
        "checks": checks,
    }


def run_inference_selftest():
    """在后端使用本机凭据执行真实 /v1/models 与极短对话验收（自动适配 VPS 公网与本机转发）。"""
    kv = read_env_kv(PRIVATE_DIR / "credentials" / "ninfer.env")
    ep = resolve_endpoint_info()
    base_url = ep["base_url"]
    token = (kv.get("API_TOKEN") or "").strip() or resolve_local_api_token()
    active_plan = load_active_deploy_plan()
    cfg = load_config()
    model_id = (
        ((active_plan or {}).get("selectedModel") or {}).get("model_id")
        or (cfg.get("selectedModel") or {}).get("model_id")
        or kv.get("MODEL_ID")
        or "qwen4-35b-a3b-uncensored"
    )
    if not token:
        return {"ok": False, "msg": "缺少 API_TOKEN（请先上线模型或在 ninfer.env 中配置），无法发起带鉴权的推理验收"}

    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
        "User-Agent": f"colab-gpu-console/{APP_VERSION} (inference selftest)",
    }

    models_result = {"ok": False, "code": None, "models": [], "error": ""}
    t0 = time.monotonic()
    try:
        req = urllib.request.Request(f"{base_url}/v1/models", headers=headers)
        with urllib.request.urlopen(req, timeout=10) as resp:
            body = json.loads(resp.read().decode("utf-8", errors="ignore"))
            ids = [m.get("id") for m in body.get("data", []) if isinstance(m, dict) and m.get("id")]
            models_result = {
                "ok": resp.status == 200,
                "code": resp.status,
                "models": ids,
                "latency_ms": round((time.monotonic() - t0) * 1000),
                "error": "",
            }
            if ids and model_id not in ids:
                model_id = ids[0]
    except urllib.error.HTTPError as exc:
        models_result["code"] = exc.code
        models_result["error"] = f"HTTP {exc.code}"
        return {
            "ok": False,
            "msg": f"/v1/models 校验失败（HTTP {exc.code}），后端可能尚未就绪或密钥不匹配",
            "endpoint": base_url,
            "models_check": models_result,
        }
    except Exception as exc:
        models_result["error"] = type(exc).__name__
        return {
            "ok": False,
            "msg": f"无法连接 {base_url}/v1/models（{type(exc).__name__}）",
            "endpoint": base_url,
            "models_check": models_result,
        }

    chat_payload = json.dumps({
        "model": model_id,
        "messages": [{"role": "user", "content": "请只回复：OK"}],
        "max_tokens": 16,
        "temperature": 0,
    }).encode("utf-8")
    t1 = time.monotonic()
    try:
        req = urllib.request.Request(
            f"{base_url}/v1/chat/completions",
            data=chat_payload,
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=25) as resp:
            body = json.loads(resp.read().decode("utf-8", errors="ignore"))
            choice = (body.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            reply = (msg.get("content") or msg.get("reasoning_content") or "").strip()
            latency = round((time.monotonic() - t1) * 1000)
            return {
                "ok": True,
                "msg": f"真实推理验收通过（模型 {model_id}，耗时 {latency} ms）",
                "endpoint": base_url,
                "model": model_id,
                "latency_ms": latency,
                "reply": reply[:200] or "(空回复)",
                "models_check": models_result,
            }
    except urllib.error.HTTPError as exc:
        return {
            "ok": False,
            "msg": f"对话推理请求失败（HTTP {exc.code}）",
            "endpoint": base_url,
            "model": model_id,
            "models_check": models_result,
        }
    except Exception as exc:
        return {
            "ok": False,
            "msg": f"对话推理请求异常（{type(exc).__name__}）",
            "endpoint": base_url,
            "model": model_id,
            "models_check": models_result,
        }


def fetch_remote_logs(session_name, kind):
    """按需只读拉取 Colab 远端日志或 GPU 显存信息，绝不拼接任意用户输入。"""
    if not session_name or not SESSION_NAME_RE.match(session_name):
        return False, "", "无效的会话名称"
    cmd_map = {
        "deploy": "tail -n 80 /content/logs/deploy-unified.log /content/logs/deploy-g4.log /content/logs/deploy-a100.log 2>/dev/null || echo '暂无远端部署日志'",
        "serve": "tail -n 80 /content/logs/serve.log 2>/dev/null || echo '暂无推理引擎日志'",
        "frpc": "tail -n 80 /content/logs/frpc.log 2>/dev/null || echo '暂无隧道客户端日志'",
        "gpu": "nvidia-smi 2>/dev/null || echo '未检测到 GPU'; echo '--- PROCESSES ---'; pgrep -af 'ninfer-serve|llama-server|frpc|supervise|rclone' 2>/dev/null || echo '无守护进程'",
    }
    remote_cmd = cmd_map.get(kind)
    if not remote_cmd:
        return False, "", f"不支持的远端日志类型：{kind}"
    try:
        proc = subprocess.run(
            ["colab", "ssh", "-s", session_name, "--", "bash", "-lc", remote_cmd],
            stdin=subprocess.DEVNULL,
            text=True,
            capture_output=True,
            timeout=18,
        )
        output = redact_secrets((proc.stdout or "").strip())
        if proc.returncode != 0 and not output:
            err = (proc.stderr or "").strip().splitlines()
            return False, "", f"远端读取失败（rc={proc.returncode}）：{redact_secrets(err[-1][:120]) if err else '请稍后重试'}"
        return True, output or "(空)", ""
    except subprocess.TimeoutExpired:
        return False, "", "远端 SSH 读取超时（Colab 侧可能正被部署连接占用）"
    except (OSError, subprocess.SubprocessError) as exc:
        return False, "", f"远端读取不可用（{type(exc).__name__}）"


def start_window_with_config(cfg):
    """使用规范化配置拉起 daily-window.sh，启动前严格校验模型与机型兼容并冻结部署方案。"""
    try:
        frozen_plan = save_active_deploy_plan(cfg)
    except ValueError as exc:
        return False, f"模型与机型校验未通过：{exc}"

    stop_mode = cfg.get("stopMode", "at")
    max_usage_seconds = 0
    if stop_mode == "at":
        sh = str(cfg.get("stopHour", "20")).zfill(2)
        sm = str(cfg.get("stopMinute", "00")).zfill(2)
        close_time = f"{sh}:{sm}"
        end_day = "tomorrow" if cfg.get("stopDay") == "tomorrow" else "today"
        now_dt = datetime.now()
        try:
            target_dt = now_dt.replace(hour=int(sh), minute=int(sm), second=0, microsecond=0)
        except ValueError:
            target_dt = None
        if end_day == "today" and (target_dt is None or target_dt <= now_dt):
            end_day = "tomorrow"
    elif stop_mode == "duration":
        # 排队和部署等待不计入使用时长；采用 forever 窗口 + MAX_USAGE_SECONDS 精准计费收盘，彻底避免跨零点拒启
        mins = clamp_int(cfg.get("stopDuration", 120), 10, 1440, 120)
        max_usage_seconds = mins * 60
        close_time = "forever"
        end_day = "today"
    else:
        close_time = "forever"
        end_day = "today"

    gpu_pool = list(frozen_plan.get("gpuPool") or cfg.get("gpuPool") or ["g4", "a100"])
    mode_map = {"both": "auto", "g4": "g4", "a100": "a100"}
    mode = mode_map.get(cfg.get("mode", "both"), "pool")
    target_machines = clamp_int(cfg.get("targetMachines", 1), 1, 3, 1)

    env = os.environ.copy()
    env["GPU_POOL"] = ",".join(gpu_pool)
    env["TARGET_MACHINES"] = str(target_machines)
    env["ACQUIRE_INTERVAL"] = str(cfg.get("retryWait", 90))
    env["ACQUIRE_MAX_INTERVAL"] = str(cfg.get("maxRetryWait", 600))
    env["ACQUIRE_CIRCUIT_BREAKER"] = str(cfg.get("circuitBreaker", 20))
    env["KEEPALIVE_INTERVAL"] = str(cfg.get("interval", 120))
    env["KEEPALIVE_MODE"] = str(cfg.get("keepaliveMode", "dual"))
    env["KEEPALIVE_TORCH_ENABLED"] = "true" if cfg.get("keepaliveTorchEnabled", True) else "false"
    env["KEEPALIVE_TORCH_INTERVAL"] = str(cfg.get("keepaliveTorchInterval", 300))
    env["REAPPLY_ON_RECYCLE"] = "true" if cfg.get("reapply", True) else "false"
    env["REAPPLY_ON_DEPLOY_RECYCLE"] = "true" if cfg.get("reapplyOnDeployRecycle", True) else "false"
    env["MAX_USAGE_SECONDS"] = str(max_usage_seconds)

    cmd = ["bash", str(ROOT / "scripts" / "ninfer" / "daily-window.sh"), "start", close_time, mode, end_day]
    with tempfile.TemporaryDirectory() as tmp_dir:
        out_path = os.path.join(tmp_dir, "start.out")
        with open(out_path, "wb") as out_file:
            p = subprocess.Popen(
                cmd,
                cwd=str(ROOT),
                env=env,
                start_new_session=True,
                stdout=out_file,
                stderr=subprocess.STDOUT,
            )
        resident_pid = None
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            resident_pid, _ = get_running_process()
            if resident_pid:
                break
            if p.poll() is not None:
                break
            time.sleep(0.3)
        if PAUSE_FILE.exists():
            PAUSE_FILE.unlink(missing_ok=True)
        if resident_pid:
            desc_end = (
                f"累计在线 {max_usage_seconds // 60} 分钟"
                if max_usage_seconds > 0
                else (f"{end_day} {close_time}" if close_time != "forever" else "不自动停止")
            )
            pool_desc = "+".join(g.upper() for g in gpu_pool)
            model_name = (frozen_plan.get("selectedModel") or {}).get("name") or ""
            return True, f"已启动自动化调度窗口 (PID: {resident_pid}, 机型: {pool_desc}, 模型: {model_name}, 停止策略: {desc_end})"
        reason = ""
        try:
            reason = Path(out_path).read_text(encoding="utf-8", errors="ignore").strip()
        except OSError:
            pass
        return False, f"调度窗口未能启动：{reason or '启动脚本已退出但未说明原因，请查看容器日志'}"


AUTO_START_LOCK = threading.Lock()
AUTO_START_STATE = {
    "last_checked": "",
    "last_status": "",
    "last_msg": "",
    "last_triggered": "",
}


def _auto_start_marker_path():
    return PRIVATE_DIR / "auto-start.last"


def _append_window_log(msg):
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        with open(LOG_DIR / "daily-window.log", "a", encoding="utf-8") as f:
            f.write(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} {msg}\n")
    except OSError:
        pass


def get_auto_start_status(cfg):
    marker = read_status_file(_auto_start_marker_path())
    h = str(cfg.get("autoStartHour", "09")).zfill(2)
    m = str(cfg.get("autoStartMinute", "00")).zfill(2)
    return {
        "enabled": bool(cfg.get("autoStartEnabled", False)),
        "hour": h,
        "minute": m,
        "time_text": f"{h}:{m}",
        "last_triggered": marker or AUTO_START_STATE.get("last_triggered", ""),
        "last_status": AUTO_START_STATE.get("last_status", ""),
        "last_msg": AUTO_START_STATE.get("last_msg", ""),
    }


def maybe_trigger_auto_start(now_dt=None):
    """检查每日定时自动启动策略：到点且满足前置门禁时自动拉起抢卡，同日同时刻防重。"""
    with AUTO_START_LOCK:
        now = now_dt or datetime.now()
        AUTO_START_STATE["last_checked"] = now.strftime("%H:%M:%S")
        cfg = load_config()
        if not cfg.get("autoStartEnabled", False):
            AUTO_START_STATE["last_status"] = "disabled"
            AUTO_START_STATE["last_msg"] = ""
            return {"status": "disabled"}

        sh = clamp_int(cfg.get("autoStartHour", 9), 0, 23, 9)
        sm = clamp_int(cfg.get("autoStartMinute", 0), 0, 59, 0)
        target_dt = now.replace(hour=sh, minute=sm, second=0, microsecond=0)
        delta_sec = (now - target_dt).total_seconds()
        # 仅在设定时刻后的 5 分钟窗口内触发，防止容器晚起跨时段误触
        if delta_sec < 0 or delta_sec >= 300:
            return {"status": "waiting"}

        trigger_key = f"{now.strftime('%Y-%m-%d')} {str(sh).zfill(2)}:{str(sm).zfill(2)}"
        marker_path = _auto_start_marker_path()
        if read_status_file(marker_path) == trigger_key:
            AUTO_START_STATE["last_triggered"] = trigger_key
            return {"status": "already_triggered", "key": trigger_key}

        pid, _ = get_running_process()
        ext = get_external_runtime()
        if pid or is_stopping() or (ext.get("available") and ext.get("active")):
            PRIVATE_DIR.mkdir(parents=True, exist_ok=True)
            marker_path.write_text(trigger_key + "\n", encoding="utf-8")
            AUTO_START_STATE["last_triggered"] = trigger_key
            AUTO_START_STATE["last_status"] = "skipped_busy"
            AUTO_START_STATE["last_msg"] = f"定时启动 {trigger_key} 已略过（已有运行中调度）"
            return {"status": "skipped_busy", "key": trigger_key}

        if not DIAG_LOCK.acquire(blocking=False):
            return {"status": "busy_lock"}

        ACTIVE_OP_STATE["kind"] = "auto_start"
        try:
            probes = fetch_status_probes()
            cloud = probes["cloud"]
            if cloud.get("known") and cloud.get("items"):
                PRIVATE_DIR.mkdir(parents=True, exist_ok=True)
                marker_path.write_text(trigger_key + "\n", encoding="utf-8")
                AUTO_START_STATE["last_triggered"] = trigger_key
                AUTO_START_STATE["last_status"] = "skipped_has_machine"
                AUTO_START_STATE["last_msg"] = f"定时启动 {trigger_key} 已略过（云端已有在线显卡）"
                return {"status": "skipped_has_machine", "key": trigger_key}

            drive_scan = model_catalog.scan_drive_files(PRIVATE_DIR, force=False)
            drive_map = {f["name"]: f for f in (drive_scan.get("files") or [])}
            model_match = model_catalog.evaluate_strict_match(
                cfg.get("selectedModel"), cfg.get("gpuPool"), drive_files_by_name=drive_map
            )
            auth_health = get_auth_health(cloud, probes["usage"])
            endpoint_info = resolve_endpoint_info()
            preflight = evaluate_preflight_gate(
                cfg, auth_health, probes["usage"], drive_scan, probes["vps_tunnel"], model_match, endpoint_info
            )
            PRIVATE_DIR.mkdir(parents=True, exist_ok=True)
            marker_path.write_text(trigger_key + "\n", encoding="utf-8")
            AUTO_START_STATE["last_triggered"] = trigger_key

            if not preflight.get("ready"):
                reason = "；".join(preflight.get("blockers") or ["前置检测未通过"])
                AUTO_START_STATE["last_status"] = "blocked"
                AUTO_START_STATE["last_msg"] = f"定时启动 {trigger_key} 未通过前置门禁：{reason}"
                _append_window_log(AUTO_START_STATE["last_msg"])
                return {"status": "blocked", "msg": reason}

            ok, msg = start_window_with_config(cfg)
            AUTO_START_STATE["last_status"] = "triggered" if ok else "failed"
            AUTO_START_STATE["last_msg"] = f"定时启动 {trigger_key}：{'成功' if ok else '失败'}（{msg}）"
            _append_window_log(AUTO_START_STATE["last_msg"])
            return {"status": "triggered" if ok else "failed", "msg": msg, "key": trigger_key}
        finally:
            ACTIVE_OP_STATE["kind"] = ""
            DIAG_LOCK.release()


def _auto_start_daemon():
    while True:
        try:
            maybe_trigger_auto_start()
        except Exception:
            pass
        time.sleep(15)


def adopt_orphan_session(endpoint, start_deploy=False):
    """认领云端未登记的孤儿会话 [?] 到本地 StateStore，带并发锁、Endpoint 去重与规格精确映射。"""
    ep = str(endpoint or "").strip()
    if not ep or not ENDPOINT_ID_RE.fullmatch(ep):
        return {"ok": False, "msg": "无效的云端实例 Endpoint ID"}

    with OP_LOCK:
        try:
            from colab_cli.common import state as cli_state
            from colab_cli.state import SessionState
        except Exception as exc:
            return {"ok": False, "msg": f"无法加载 colab_cli 组件：{type(exc).__name__}"}

        try:
            assignments = cli_state.client.list_assignments()
        except Exception as exc:
            return {"ok": False, "msg": f"查询云端分配列表失败：{type(exc).__name__}"}

        target = next((a for a in assignments if getattr(a, "endpoint", "") == ep), None)
        if not target:
            get_cloud_sessions(force=True)
            return {"ok": False, "msg": f"云端未找到实例 {ep}（可能已释放或被回收）"}

        raw_acc = getattr(target.accelerator, "value", target.accelerator)
        acc = str(raw_acc or "G4").upper()
        if "." in acc:
            acc = acc.split(".")[-1]
        # google-colab-cli ListedAssignment 真实字段名为 machine_shape（兼容回退 shape）
        raw_shape = getattr(target, "machine_shape", None)
        if raw_shape is None:
            raw_shape = getattr(target, "shape", None)
        shape_name = str(getattr(raw_shape, "name", raw_shape or "STANDARD")).upper()
        is_high = "HIGH" in shape_name
        shape_str = "HIGH_RAM" if is_high else "STANDARD"
        if acc == "A100":
            slug = "a100" if is_high else "a100_std"
        elif acc in ("G4", "H100", "L4", "T4"):
            slug = acc.lower()
        else:
            slug = "g4"

        existing = cli_state.store.list() or {}
        # 若该 endpoint 已登记过，直接复用原会话名，绝不重复写入多个本地条目
        already_named = next(
            (name for name, obj in existing.items() if getattr(obj, "endpoint", "") == ep),
            "",
        )
        if already_named:
            sess_name = already_named
        else:
            candidates = [f"{slug}-ninfer"] + [f"{slug}-ninfer-{idx}" for idx in range(2, 16)]
            sess_name = next((c for c in candidates if c not in existing), "")
            if not sess_name:
                return {"ok": False, "msg": f"本地 {slug} 会话槽位已满，请先清理无用会话后重试"}

        rpi = target.runtime_proxy_info
        v_val = getattr(target.variant, "value", target.variant)
        variant_str = {0: "DEFAULT", 1: "GPU", 2: "TPU"}.get(v_val, "GPU")
        st = SessionState(
            name=sess_name,
            token=rpi.token,
            url=rpi.url,
            endpoint=ep,
            token_expires_at=rpi.expires_at(),
            variant=variant_str,
            accelerator=acc,
            machine_shape=shape_str,
        )
        cli_state.store.add(st)
        get_cloud_sessions(force=True)
        _append_window_log(f"已认领云端孤儿实例 {ep}（{acc}/{shape_str}）为受控会话「{sess_name}」")

    deploy_msg = ""
    if start_deploy:
        pid, _ = get_running_process()
        ext = get_external_runtime()
        if pid or is_stopping() or (ext.get("available") and ext.get("active")):
            deploy_msg = "；当前已有调度运行或停止中，已跳过自动启动窗口"
        else:
            cfg = load_config()
            if slug not in (cfg.get("gpuPool") or []):
                deploy_msg = f"；该实例机型（{slug.upper()}）不在当前所选机型池内，请在面板切换兼容模型后点「重新部署」"
            elif not DIAG_LOCK.acquire(blocking=False):
                deploy_msg = "；当前存在并发自检/启动任务，请稍后手动点击「重新部署」"
            else:
                try:
                    ok_s, msg_s = start_window_with_config(cfg)
                    deploy_msg = f"；{msg_s}" if ok_s else f"；认领成功但启动部署未通过：{msg_s}"
                finally:
                    DIAG_LOCK.release()

    return {
        "ok": True,
        "session": sess_name,
        "endpoint": ep,
        "hardware": acc,
        "slug": slug,
        "msg": f"已成功认领孤儿实例为「{sess_name}」{deploy_msg}",
    }


def stop_orphan_session(endpoint):
    """按 Endpoint ID 通过 `colab stop -s <endpoint>` 强制释放云端孤儿会话 [?]，立即停止扣费。"""
    ep = str(endpoint or "").strip()
    if not ep or not ENDPOINT_ID_RE.fullmatch(ep):
        return {"ok": False, "msg": "无效的云端实例 Endpoint ID"}
    current = get_cloud_sessions(force=True)
    if current.get("known"):
        matched = [it for it in (current.get("items") or []) if it.get("endpoint") == ep]
        if matched and not matched[0].get("orphaned"):
            return {"ok": False, "msg": f"实例 {ep} 已是受控会话「{matched[0].get('name')}」，请使用常规停止释放按钮"}
    try:
        proc = subprocess.run(
            ["colab", "stop", "-s", ep],
            stdin=subprocess.DEVNULL,
            text=True,
            capture_output=True,
            timeout=35,
        )
        out = ((proc.stdout or "") + " " + (proc.stderr or "")).strip()
        ok = (proc.returncode == 0) or ("not found" in out.lower())
    except (OSError, subprocess.SubprocessError) as exc:
        return {"ok": False, "msg": f"释放孤儿实例失败（{type(exc).__name__}）"}
    after = get_cloud_sessions(force=True)
    still_there = any(it.get("endpoint") == ep for it in (after.get("items") or []))
    if ok and not still_there:
        _append_window_log(f"已按 Endpoint 强制释放孤儿实例 {ep}")
        return {"ok": True, "msg": f"已释放云端孤儿实例 {ep}，计费已停止"}
    return {"ok": False, "msg": f"释放指令已发送但复查仍未确认（{out[:120] or '请刷新检查'}）"}


def read_cluster_slots(pid, cfg, runtime_meta, machine_items, public_health, keepalive_info, phase_raw="", pos=0, deploy_substage=""):
    """构建统一的多机集群槽位视图（targetMachines >= 2 读取 cluster-slots.json，单机自动合成 1 槽视图）。"""
    target_n = int(
        (runtime_meta or {}).get("target_machines")
        or ((runtime_meta or {}).get("active_policy") or {}).get("targetMachines")
        or cfg.get("targetMachines", 1)
    )
    target_n = max(1, min(3, target_n))
    slots_path = PRIVATE_DIR / "cluster-slots.json"
    if slots_path.is_file() and (pid or target_n > 1):
        try:
            raw = json.loads(slots_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("slots"), list) and raw["slots"]:
                slots = []
                for s in raw["slots"]:
                    item = dict(s)
                    sn = str(item.get("session") or "")
                    if sn and sn != "?":
                        item["keepalive"] = parse_keepalive_info(sn, pid, cfg)
                        dlog = item.get("deploy_log")
                        if item.get("state") == "deploying" and dlog:
                            item["deploy_substage"] = detect_deploy_substage(
                                sn,
                                min_mtime=item.get("acquired_at") or 0,
                                allow_completed=False,
                                log_override=dlog,
                            )
                    else:
                        item["keepalive"] = None
                    slots.append(item)
                return {
                    "target_machines": int(raw.get("target_machines") or target_n),
                    "online_count": sum(1 for x in slots if x.get("state") == "online"),
                    "deploying_count": sum(1 for x in slots if x.get("state") == "deploying"),
                    "acquiring_count": sum(1 for x in slots if x.get("state") == "acquiring"),
                    "quota_cap_count": sum(1 for x in slots if x.get("state") == "quota_cap"),
                    "slots": slots,
                }
        except Exception:
            pass

    # 单机模式或未落盘 cluster-slots.json 时合成统一槽位对象
    non_orphan = [m for m in (machine_items or []) if not m.get("orphaned")]
    first_m = non_orphan[0] if non_orphan else None
    acq_started = int((runtime_meta or {}).get("acquire_started_at") or (runtime_meta or {}).get("run_started_at") or 0)
    if first_m and (pos >= 5 or public_health.get("ok")):
        st = "online"
    elif first_m and pid:
        st = "deploying"
    elif first_m:
        st = "online" if public_health.get("ok") else "idle"
    elif pid:
        st = "acquiring"
    else:
        st = "stopped"
    slot_one = {
        "slot_id": 1,
        "state": st,
        "session": first_m["name"] if first_m else "",
        "gpu": (first_m.get("hardware") or "").lower() if first_m else ((cfg.get("gpuPool") or ["g4"])[0]),
        "round": int((runtime_meta or {}).get("round") or 1),
        "acquire_started_at": acq_started,
        "deploy_substage": deploy_substage if st == "deploying" else "",
        "keepalive": keepalive_info if first_m else None,
        "quota_cap": False,
        "last_error": "",
    }
    return {
        "target_machines": target_n,
        "online_count": 1 if st == "online" else 0,
        "deploying_count": 1 if st == "deploying" else 0,
        "acquiring_count": 1 if st == "acquiring" else 0,
        "quota_cap_count": 0,
        "slots": [slot_one],
    }


def _graceful_shutdown_in_flight_acquirers():
    """容器收到 SIGTERM 时优雅取消在途抢卡进程（防止半途分配泄漏成孤儿机），但不关停已在线机器。"""
    for pat in ("colab_api_assign.py", "acquire-gpu.sh"):
        try:
            subprocess.run(["pkill", "-TERM", "-f", pat], stdin=subprocess.DEVNULL, capture_output=True, timeout=3)
        except Exception:
            pass


def wake_paused_process(pid):
    """在停止前唤醒可能被 SIGSTOP 挂起的进程组，防止 SIGTERM 无响应卡死。"""
    if not pid:
        return
    try:
        groups = subprocess.run(
            ["ps", "-o", "pgid=", "-p", str(pid)],
            text=True,
            capture_output=True,
            timeout=1,
        ).stdout.split()
        if groups:
            os.killpg(int(groups[0]), signal.SIGCONT)
    except Exception:
        pass
    try:
        os.kill(pid, signal.SIGCONT)
    except Exception:
        pass


class ConsoleHandler(http.server.BaseHTTPRequestHandler):
    """严格白名单路由处理器：绝不向 HTTP 暴露磁盘静态目录。"""

    server_version = f"ColabGpuConsole/{APP_VERSION}"

    def log_message(self, format, *args):
        # 减少高频 /api/status 轮询刷屏，只记录错误与写操作
        if args and isinstance(args[0], str) and ("POST " in args[0] or "403" in str(args[1:]) or "401" in str(args[1:])):
            super().log_message(format, *args)

    def send_security_headers(self):
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "same-origin")

    def send_json(self, data, status=200):
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_security_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def check_console_auth(self):
        """可选控制台访问令牌校验（仅当设置 COLAB_CONSOLE_AUTH_TOKEN 时启用）。"""
        expected = (os.environ.get("COLAB_CONSOLE_AUTH_TOKEN") or CONSOLE_AUTH_TOKEN or "").strip()
        if not expected:
            return True
        auth_hdr = (self.headers.get("Authorization") or "").strip()
        candidate = ""
        if auth_hdr.lower().startswith("bearer "):
            candidate = auth_hdr[7:].strip()
        if not candidate:
            candidate = (self.headers.get("X-Console-Token") or "").strip()
        if not candidate:
            cookie_hdr = self.headers.get("Cookie") or ""
            for part in cookie_hdr.split(";"):
                k, _, v = part.strip().partition("=")
                if k == "colab_console_token" and v:
                    candidate = urllib.parse.unquote(v.strip())
                    break
        if candidate and hmac.compare_digest(candidate.encode("utf-8"), expected.encode("utf-8")):
            return True
        self.send_json({"ok": False, "msg": "未授权：请提供有效的控制台访问令牌（COLAB_CONSOLE_AUTH_TOKEN）"}, status=401)
        return False

    def validate_write_request(self):
        """写接口鉴权、CSRF 与内容类型防护。"""
        if not self.check_console_auth():
            return False
        ctype = (self.headers.get("Content-Type") or "").lower()
        if not ctype.startswith("application/json"):
            self.send_json({"ok": False, "msg": "写请求必须使用 application/json"}, status=415)
            return False

        host_header = (self.headers.get("Host") or "").split(":")[0].strip().lower()
        allowed_hosts = {"127.0.0.1", "localhost", "::1", "[::1]"}
        if host_header:
            allowed_hosts.add(host_header)

        for hdr_name in ("Origin", "Referer"):
            val = (self.headers.get(hdr_name) or "").strip()
            if not val:
                continue
            parsed = urllib.parse.urlparse(val)
            origin_host = (parsed.hostname or "").lower()
            if origin_host not in allowed_hosts:
                self.send_json({"ok": False, "msg": f"拒绝跨站写请求（{hdr_name} 校验未通过）"}, status=403)
                return False
        return True

    def do_GET(self):
        url = urllib.parse.urlparse(self.path)
        path = url.path

        if path in ("/", "/index.html", "/console"):
            target_html = ROOT / "web" / "index.html"
            if not target_html.exists():
                self.send_json({"ok": False, "msg": "找不到前端页面 web/index.html"}, status=500)
                return
            body = target_html.read_bytes()
            self.send_response(200)
            self.send_security_headers()
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/healthz":
            self.send_json({"ok": True, "service": "colab-gpu-console", "version": APP_VERSION})
            return

        if path.startswith("/api/") and not self.check_console_auth():
            return

        if path == "/api/status":
            self.handle_api_status()
            return

        if path == "/api/logs":
            self.handle_api_logs(url.query)
            return

        if path == "/api/config":
            self.send_json({"ok": True, "config": load_config()})
            return

        if path == "/api/catalog":
            self.handle_api_catalog(url.query)
            return

        if path == "/api/drive-models":
            self.handle_api_drive_models(url.query)
            return

        if path == "/api/hf/search":
            self.handle_api_hf_search(url.query)
            return

        if path == "/api/hf/files":
            self.handle_api_hf_files(url.query)
            return

        if path == "/api/remote-logs":
            self.handle_api_remote_logs(url.query)
            return

        # 严格 404，绝不回落到静态目录读取 private/credentials/* 等敏感文件
        self.send_json({"ok": False, "msg": "Not Found"}, status=404)

    def do_POST(self):
        if not self.validate_write_request():
            return

        url = urllib.parse.urlparse(self.path)
        try:
            length = int(self.headers.get("Content-Length", 0))
        except ValueError:
            self.send_json({"ok": False, "msg": "无效的 Content-Length"}, status=400)
            return
        if length < 0 or length > MAX_POST_BYTES:
            self.send_json({"ok": False, "msg": "请求体超出大小限制"}, status=413)
            return

        body = self.rfile.read(length).decode("utf-8", errors="ignore") if length else "{}"
        try:
            data = json.loads(body) if body.strip() else {}
            if not isinstance(data, dict):
                raise ValueError("body must be JSON object")
        except Exception:
            self.send_json({"ok": False, "msg": "请求体不是合法 JSON 对象"}, status=400)
            return

        if url.path == "/api/config":
            cfg = load_config()
            patch = data.get("config") if isinstance(data.get("config"), dict) else data
            if "mode" in patch and "gpuPool" not in patch:
                cfg.pop("gpuPool", None)
                if "selectedModel" not in patch:
                    cfg.pop("selectedModel", None)
            has_custom_model = "selectedModel" in patch
            cfg.update(patch)
            try:
                candidate = normalize_config(cfg)
                drive_files = model_catalog.scan_drive_files(PRIVATE_DIR, force=False).get("files") or []
                drive_map = {f["name"]: f for f in drive_files}
                raw_selected = patch.get("selectedModel") if has_custom_model else candidate.get("selectedModel")
                match = model_catalog.evaluate_strict_match(
                    raw_selected,
                    candidate.get("gpuPool"),
                    drive_files_by_name=drive_map,
                    strict=True,
                    verify_remote_hf=has_custom_model,
                )
            except ValueError as exc:
                self.send_json({"ok": False, "msg": str(exc)}, status=400)
                return
            if not match["valid"]:
                self.send_json({
                    "ok": False,
                    "msg": "；".join(match["errors"]),
                    "match": match,
                }, status=400)
                return
            candidate["selectedModel"] = match["model"]
            saved = save_config(candidate)
            self.send_json({"ok": True, "msg": "策略配置已成功持久化", "config": saved, "match": match})
            return

        if url.path == "/api/match-preview":
            self.handle_api_match_preview(data)
            return

        if url.path == "/api/action":
            self.handle_api_action(data)
            return

        self.send_json({"ok": False, "msg": "Not Found"}, status=404)

    def handle_api_action(self, data):
        action = data.get("action")
        pid, _ = get_running_process()

        if action == "start":
            if not DIAG_LOCK.acquire(blocking=False):
                busy_msg = (
                    "连通性自检正在执行中，请等待自检完成后再启动调度"
                    if ACTIVE_OP_STATE.get("kind") == "diag"
                    else "调度启动正在进行中，请勿重复点击"
                )
                self.send_json({"ok": False, "msg": busy_msg})
                return
            ACTIVE_OP_STATE["kind"] = "start"
            try:
                pid, _ = get_running_process()
                if pid:
                    self.send_json({"ok": False, "msg": f"调度进程已在运行 (PID: {pid})"})
                    return
                if is_stopping():
                    self.send_json({"ok": False, "msg": "上一轮停止仍在收尾，请等待确认完成后再启动"})
                    return
                external = get_external_runtime()
                if external["available"] and external["active"]:
                    self.send_json({
                        "ok": False,
                        "msg": (
                            f"宿主机调度窗口正在运行（{external['status_line'] or '进行中'}），"
                            "网页启动已锁定，避免双入口并行抢卡；请沿用宿主机窗口，"
                            "或先在宿主机执行 bash colab.sh stop 再改用网页入口"
                        ),
                    })
                    return
                session_info = get_cloud_sessions(force=True)
                if session_info["known"] and session_info["items"]:
                    names = "、".join(item["name"] for item in session_info["items"])
                    self.send_json({
                        "ok": False,
                        "msg": f"检测到已有活跃机器（{names}），可直接点击「重新部署」或先停止释放后再启动调度",
                    })
                    return
                cfg = load_config()
                drive_scan = model_catalog.scan_drive_files(PRIVATE_DIR, force=False)
                drive_files = drive_scan.get("files") or []
                drive_map = {f["name"]: f for f in drive_files}
                if isinstance(data.get("config"), dict):
                    patch = data["config"]
                    if "mode" in patch and "gpuPool" not in patch:
                        cfg.pop("gpuPool", None)
                        if "selectedModel" not in patch:
                            cfg.pop("selectedModel", None)
                    has_custom_model = "selectedModel" in patch
                    cfg.update(patch)
                    try:
                        candidate = normalize_config(cfg)
                        match = model_catalog.evaluate_strict_match(
                            patch.get("selectedModel") if has_custom_model else candidate.get("selectedModel"),
                            candidate.get("gpuPool"),
                            drive_files_by_name=drive_map,
                            strict=True,
                            verify_remote_hf=has_custom_model,
                        )
                    except ValueError as exc:
                        self.send_json({"ok": False, "msg": str(exc)}, status=400)
                        return
                    if not match["valid"]:
                        self.send_json({"ok": False, "msg": "；".join(match["errors"]), "match": match}, status=400)
                        return
                    candidate["selectedModel"] = match["model"]
                    cfg = save_config(candidate)
                else:
                    match = model_catalog.evaluate_strict_match(
                        cfg.get("selectedModel"),
                        cfg.get("gpuPool"),
                        drive_files_by_name=drive_map,
                        strict=False,
                    )
                # 开抢前置环境门禁强校验（Colab 账号余额 + 按需云盘 + 模型显卡 + 对话通道）
                usage_now = get_colab_usage(force=False)
                vps_now = get_vps_tunnel_status(force=False)
                auth_now = get_auth_health(session_info, usage_now)
                preflight = evaluate_preflight_gate(
                    cfg, auth_now, usage_now, drive_scan, vps_now, match, resolve_endpoint_info()
                )
                if not preflight["ready"]:
                    self.send_json(
                        {
                            "ok": False,
                            "msg": f"开抢前置检测未通过：{preflight['summary']}",
                            "preflight": preflight,
                        },
                        status=400,
                    )
                    return
                ok, msg = start_window_with_config(cfg)
                self.send_json({"ok": ok, "msg": msg, "config": cfg})
                return
            finally:
                ACTIVE_OP_STATE["kind"] = ""
                DIAG_LOCK.release()

        if action == "save_and_restart":
            if not DIAG_LOCK.acquire(blocking=False):
                busy_msg = (
                    "连通性自检正在执行中，请等待自检完成后再保存并重启"
                    if ACTIVE_OP_STATE.get("kind") == "diag"
                    else "调度启动正在进行中，请稍后再试"
                )
                self.send_json({"ok": False, "msg": busy_msg})
                return
            ACTIVE_OP_STATE["kind"] = "start"
            try:
                if is_stopping():
                    self.send_json({"ok": False, "msg": "上一轮停止仍在收尾，请等待确认完成后再保存并重启"})
                    return
                external = get_external_runtime()
                if external["available"] and external["active"]:
                    self.send_json({
                        "ok": False,
                        "msg": (
                            f"宿主机调度窗口正在运行（{external['status_line'] or '进行中'}），"
                            "为防止双入口并行扣费已拦截重启；请先在宿主机执行 bash colab.sh stop"
                        ),
                    })
                    return
                cfg = load_config()
                has_custom_model = False
                patch = {}
                if isinstance(data.get("config"), dict):
                    patch = data["config"]
                    if "mode" in patch and "gpuPool" not in patch:
                        cfg.pop("gpuPool", None)
                        if "selectedModel" not in patch:
                            cfg.pop("selectedModel", None)
                    has_custom_model = "selectedModel" in patch
                    cfg.update(patch)
                try:
                    candidate = normalize_config(cfg)
                    drive_scan = model_catalog.scan_drive_files(PRIVATE_DIR, force=False)
                    drive_files = drive_scan.get("files") or []
                    match = model_catalog.evaluate_strict_match(
                        patch.get("selectedModel") if has_custom_model else candidate.get("selectedModel"),
                        candidate.get("gpuPool"),
                        drive_files_by_name={f["name"]: f for f in drive_files},
                        strict=True,
                        verify_remote_hf=has_custom_model,
                    )
                except ValueError as exc:
                    self.send_json({"ok": False, "msg": str(exc)}, status=400)
                    return
                if not match["valid"]:
                    self.send_json({"ok": False, "msg": "；".join(match["errors"]), "match": match}, status=400)
                    return
                candidate["selectedModel"] = match["model"]
                cfg = save_config(candidate)
                cloud_now = get_cloud_sessions(force=False)
                usage_now = get_colab_usage(force=False)
                vps_now = get_vps_tunnel_status(force=False)
                auth_now = get_auth_health(cloud_now, usage_now)
                preflight = evaluate_preflight_gate(
                    cfg, auth_now, usage_now, drive_scan, vps_now, match, resolve_endpoint_info()
                )
                if not preflight["ready"]:
                    self.send_json(
                        {
                            "ok": False,
                            "msg": f"配置已保存，但开抢前置检测未通过：{preflight['summary']}",
                            "config": cfg,
                            "preflight": preflight,
                        },
                        status=400,
                    )
                    return
                pid, _ = get_running_process()
                if pid:
                    wake_paused_process(pid)
                    if PAUSE_FILE.exists():
                        PAUSE_FILE.unlink(missing_ok=True)
                    stop_res = subprocess.run(
                        ["bash", str(ROOT / "scripts" / "ninfer" / "daily-window.sh"), "stop"],
                        cwd=str(ROOT),
                        capture_output=True,
                        text=True,
                        timeout=90,
                    )
                    if stop_res.returncode != 0:
                        tail = (stop_res.stdout or stop_res.stderr or "").strip().splitlines()
                        hint = tail[-1][:140] if tail else f"退出码 {stop_res.returncode}"
                        self.send_json({
                            "ok": False,
                            "msg": f"配置已保存，但停止旧调度未确认（{hint}），已中止重启避免双机并发",
                            "config": cfg,
                        })
                        return
                else:
                    session_info = get_cloud_sessions(force=True)
                    if session_info["known"] and session_info["items"]:
                        names = "、".join(item["name"] for item in session_info["items"])
                        self.send_json({
                            "ok": False,
                            "msg": f"配置已保存，但云端仍有活跃机器（{names}）；请先点「停止并释放」或「重新部署」",
                            "config": cfg,
                        })
                        return
                ok, msg = start_window_with_config(cfg)
                self.send_json({"ok": ok, "msg": f"配置已保存。{msg}", "config": cfg})
                return
            finally:
                ACTIVE_OP_STATE["kind"] = ""
                DIAG_LOCK.release()

        if action == "stop":
            with STOP_LOCK:
                if is_stopping():
                    self.send_json({
                        "ok": True,
                        "stopping": True,
                        "msg": "停止和释放流程正在执行，无需重复点击",
                    })
                    return
                session_info = get_cloud_sessions(force=pid is None)
                status_line = read_status_line()
                has_machine = session_info["known"] and bool(session_info["items"])
                needs_release = (
                    pid is not None
                    or WINNER_FILE.exists()
                    or has_machine
                    or status_line.startswith("STOP_PENDING")
                )
                if not needs_release:
                    if PAUSE_FILE.exists():
                        PAUSE_FILE.unlink(missing_ok=True)
                    self.send_json({
                        "ok": True,
                        "stopping": False,
                        "msg": "当前没有运行中的调度或活跃机器",
                    })
                    return
                # 若此前处于暂停状态，先 SIGCONT 唤醒进程组，确保 daily-window.sh stop 立刻生效
                wake_paused_process(pid)
                STOPPING_FILE.write_text(
                    f"{datetime.now().isoformat(timespec='seconds')} pid={pid or '-'}",
                    encoding="utf-8",
                )
                stop_script = str(ROOT / "scripts" / "ninfer" / "daily-window.sh")
                proc = subprocess.Popen(
                    ["bash", stop_script, "stop"],
                    cwd=str(ROOT),
                    start_new_session=True,
                )
                threading.Thread(target=watch_stop_process, args=(proc,), daemon=True).start()
            if PAUSE_FILE.exists():
                PAUSE_FILE.unlink(missing_ok=True)
            self.send_json({
                "ok": True,
                "stopping": True,
                "msg": "已提交停止与释放请求，正在等待后台确认",
            })
            return

        if action == "pause":
            if not pid:
                self.send_json({"ok": False, "msg": "无正在运行的调度进程"})
                return
            PAUSE_FILE.write_text(f"PAUSED at {datetime.now().isoformat(timespec='seconds')}", encoding="utf-8")
            try:
                groups = subprocess.run(
                    ["ps", "-o", "pgid=", "-p", str(pid)],
                    text=True,
                    capture_output=True,
                    timeout=1,
                ).stdout.split()
                if groups:
                    os.killpg(int(groups[0]), signal.SIGSTOP)
            except Exception:
                try:
                    os.kill(pid, signal.SIGSTOP)
                except Exception:
                    pass
            self.send_json({"ok": True, "msg": f"已挂起调度推进 (PID: {pid})；独立保活进程不受影响"})
            return

        if action == "resume":
            if not pid:
                self.send_json({"ok": False, "msg": "无正在运行的调度进程"})
                return
            if PAUSE_FILE.exists():
                PAUSE_FILE.unlink(missing_ok=True)
            wake_paused_process(pid)
            self.send_json({"ok": True, "msg": f"已恢复调度推进 (PID: {pid})"})
            return

        if action == "redeploy":
            with OP_LOCK:
                session_info = get_cloud_sessions(force=True)
                managed_list = [it for it in (session_info.get("items") or []) if not it.get("orphaned")]
                if not session_info["known"] or not managed_list:
                    self.send_json({"ok": False, "msg": "未检测到受控在线机器（若存在未登记孤儿机请先点「一键认领并部署」）"})
                    return
                target = managed_list[0]
                sess_name = target["name"]
                if not SESSION_NAME_RE.match(sess_name):
                    self.send_json({"ok": False, "msg": "在线会话名称格式异常"}, status=400)
                    return
                hw = target["hardware"].lower()
                sess_low = sess_name.lower()
                slug = re.sub(r"-ninfer(?:-\d+)?$", "", sess_low)
                if slug not in model_catalog.GPU_BY_ID:
                    if "h100" in hw:
                        slug = "h100"
                    elif "a100" in hw:
                        slug = "a100_std" if "std" in sess_low else "a100"
                    elif "l4" in hw:
                        slug = "l4"
                    elif "t4" in hw:
                        slug = "t4"
                    else:
                        slug = "g4"
                unified_script = ROOT / "scripts" / "ninfer" / "deploy-unified.sh"
                cfg = load_config()
                spec_path_env = ""
                # 防止并发触发多个 deploy-unified.sh 互相覆盖 /content/deploy-spec.json 或互相抢断 SSH
                redeploy_lock = PRIVATE_DIR / "redeploy.pid"
                if redeploy_lock.is_file():
                    try:
                        prev_pid = int(redeploy_lock.read_text(encoding="utf-8").strip() or "0")
                    except ValueError:
                        prev_pid = 0
                    prev_alive = False
                    if prev_pid > 1:
                        try:
                            waited, _ = os.waitpid(prev_pid, os.WNOHANG)
                            reaped = waited == prev_pid
                        except OSError:
                            reaped = False
                        if not reaped:
                            try:
                                os.kill(prev_pid, 0)
                                prev_alive = True
                            except PermissionError:
                                prev_alive = True
                            except OSError:
                                prev_alive = False
                    if prev_alive:
                        self.send_json({"ok": False, "msg": f"已有免释放部署正在执行中（PID {prev_pid}），请等待当前批次完成"}, status=409)
                        return
                try:
                    if unified_script.is_file():
                        try:
                            drive_files = model_catalog.scan_drive_files(PRIVATE_DIR, force=False).get("files") or []
                            spec = model_catalog.build_deploy_spec(
                                slug,
                                cfg,
                                drive_files_by_name={f["name"]: f for f in drive_files},
                            )
                        except ValueError as exc:
                            self.send_json({"ok": False, "msg": f"当前所选模型与在线机器 {sess_name} ({slug}) 不兼容：{exc}"}, status=400)
                            return
                        PRIVATE_DIR.mkdir(parents=True, exist_ok=True)
                        fd_spec, spec_tmp = tempfile.mkstemp(prefix="deploy-spec-", suffix=".json", dir=str(PRIVATE_DIR))
                        spec_path_env = spec_tmp
                        with os.fdopen(fd_spec, "w", encoding="utf-8") as sf:
                            sf.write(json.dumps(spec, ensure_ascii=False, indent=2))
                        script = unified_script
                    else:
                        script = ROOT / "scripts" / "ninfer" / f"deploy-{slug}.sh"
                        if not script.is_file():
                            self.send_json({"ok": False, "msg": f"缺少部署脚本 deploy-{slug}.sh"})
                            return
                    env = os.environ.copy()
                    env["NINFER_SESSION"] = sess_name
                    env["NINFER_GPU_ID"] = slug
                    if spec_path_env:
                        env["NINFER_DEPLOY_SPEC"] = spec_path_env
                    LOG_DIR.mkdir(parents=True, exist_ok=True)
                    with open(LOG_DIR / "daily-window.log", "a", encoding="utf-8") as log_file:
                        log_file.write(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} 网页触发免释放重新部署：{sess_name} ({slug})\n")
                        log_file.flush()
                        proc = subprocess.Popen(
                            ["bash", str(script)],
                            cwd=str(ROOT),
                            env=env,
                            stdout=log_file,
                            stderr=subprocess.STDOUT,
                            start_new_session=True,
                        )
                    PRIVATE_DIR.mkdir(parents=True, exist_ok=True)
                    redeploy_lock.write_text(str(proc.pid), encoding="utf-8")
                except Exception as exc:
                    if spec_path_env:
                        Path(spec_path_env).unlink(missing_ok=True)
                    self.send_json({"ok": False, "msg": f"启动重新部署进程失败：{exc}"}, status=500)
                    return
            self.send_json({"ok": True, "msg": f"已为在线实例 {sess_name} 触发免释放重新部署，请关注日志进度"})
            return

        if action == "restart_supervise":
            session_info = get_cloud_sessions(force=True)
            managed_list = [it for it in (session_info.get("items") or []) if not it.get("orphaned")]
            if not session_info["known"] or not managed_list:
                self.send_json({"ok": False, "msg": "未检测到受控在线机器，无法重启内核守护"})
                return
            sess_name = managed_list[0]["name"]
            if not SESSION_NAME_RE.match(sess_name):
                self.send_json({"ok": False, "msg": "会话名称格式异常"})
                return

            def _restart_worker():
                LOG_DIR.mkdir(parents=True, exist_ok=True)
                with open(LOG_DIR / "daily-window.log", "a", encoding="utf-8") as lf:
                    lf.write(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} 网页触发重启内核守护：{sess_name}\n")
                    lf.flush()
                    subprocess.run(["colab", "restart-kernel", "-s", sess_name], stdout=lf, stderr=lf, timeout=60)
                    subprocess.Popen(
                        ["colab", "exec", "-s", sess_name, "-f", str(ROOT / "scripts" / "ninfer" / "supervise.py"), "--timeout", "86400"],
                        stdout=lf,
                        stderr=lf,
                        start_new_session=True,
                    )

            threading.Thread(target=_restart_worker, daemon=True).start()
            self.send_json({"ok": True, "msg": f"已下发内核守护重启指令（{sess_name}），约 20~60 秒后恢复公网健康"})
            return

        if action == "adopt_orphan":
            ep = str(data.get("endpoint") or "").strip()
            start_deploy = bool(data.get("start_deploy", True))
            result = adopt_orphan_session(ep, start_deploy=start_deploy)
            self.send_json(result, status=200 if result.get("ok") else 400)
            return

        if action == "stop_orphan":
            ep = str(data.get("endpoint") or "").strip()
            result = stop_orphan_session(ep)
            self.send_json(result, status=200 if result.get("ok") else 400)
            return

        if action == "test_inference":
            result = run_inference_selftest()
            self.send_json(result)
            return

        if action == "diag_connectivity":
            target = str(data.get("target") or "cpu").lower()
            result = run_connectivity_diag(target=target)
            self.send_json(result)
            return

        if action == "refresh_probes":
            fetch_status_probes(force=True)
            self.send_json({"ok": True, "msg": "已强制刷新会话、余额、VPS 隧道与公网健康探针"})
            return

        if action == "test_webhook":
            cfg = load_config()
            url_override = str(data.get("webhookUrl") or cfg.get("webhookUrl") or "").strip()
            ok_wh, wh_err = validate_webhook_url(url_override, resolve_dns=True)
            if not ok_wh:
                self.send_json({"ok": False, "msg": wh_err})
                return
            send_webhook_async(url_override, "测试通知", "这是一条来自 Colab 自动化控制台的连通性测试消息。")
            self.send_json({"ok": True, "msg": "已发送测试通知，请在目标端查收"})
            return

        self.send_json({"ok": False, "msg": f"未知操作: {action}"})

    def handle_api_catalog(self, query):
        parsed = urllib.parse.parse_qs(query)
        force = (parsed.get("force", ["0"])[0] or "0") == "1"
        drive = model_catalog.build_drive_models_catalog(PRIVATE_DIR, force=force)
        cfg = load_config()
        match = model_catalog.evaluate_strict_match(
            cfg.get("selectedModel"),
            cfg.get("gpuPool"),
            drive_files_by_name=drive["files_by_name"],
        )
        recommended_models = model_catalog.recommend_models_for_gpus(
            cfg.get("gpuPool"),
            drive["models"],
        )
        self.send_json({
            "ok": True,
            "gpus": model_catalog.GPU_CATALOG,
            "drive": {
                "available": drive["available"],
                "stale": bool(drive.get("stale")),
                "checked_at": drive["checked_at"],
                "error": drive["error"],
                "quota": drive.get("quota") or {"known": False},
                "files": drive["files"],
                "runtimes": drive["runtimes"],
                "models": drive["models"],
            },
            "current_match": match,
            "recommended_models": recommended_models,
        })

    def handle_api_drive_models(self, query):
        parsed = urllib.parse.parse_qs(query)
        force = (parsed.get("force", ["0"])[0] or "0") == "1"
        drive = model_catalog.build_drive_models_catalog(PRIVATE_DIR, force=force)
        self.send_json({
            "ok": True,
            "available": drive["available"],
            "stale": bool(drive.get("stale")),
            "checked_at": drive["checked_at"],
            "error": drive["error"],
            "quota": drive.get("quota") or {"known": False},
            "files": drive["files"],
            "runtimes": drive["runtimes"],
            "models": drive["models"],
        })

    def handle_api_hf_search(self, query):
        parsed = urllib.parse.parse_qs(query)
        q = (parsed.get("q", [""])[0] or "").strip()
        fmt = (parsed.get("format", ["all"])[0] or "all").lower()
        limit = clamp_int((parsed.get("limit") or [15])[0], 1, 30, 15)
        drive_files = model_catalog.scan_drive_files(PRIVATE_DIR, force=False).get("files") or []
        drive_map = {f["name"]: f for f in drive_files}
        res = model_catalog.search_hf_models(q, fmt=fmt, limit=limit, drive_files_by_name=drive_map)
        self.send_json(res)

    def handle_api_hf_files(self, query):
        parsed = urllib.parse.parse_qs(query)
        repo = (parsed.get("repo", [""])[0] or "").strip()
        drive_files = model_catalog.scan_drive_files(PRIVATE_DIR, force=False).get("files") or []
        drive_map = {f["name"]: f for f in drive_files}
        res = model_catalog.list_hf_model_files(repo, drive_files_by_name=drive_map)
        self.send_json(res)

    def handle_api_match_preview(self, data):
        cfg = load_config()
        drive = model_catalog.build_drive_models_catalog(PRIVATE_DIR, force=False)
        selected_model = data.get("selectedModel") if isinstance(data.get("selectedModel"), dict) else cfg.get("selectedModel")
        gpu_pool = data.get("gpuPool") if isinstance(data.get("gpuPool"), list) else cfg.get("gpuPool")
        try:
            match = model_catalog.evaluate_strict_match(
                selected_model,
                gpu_pool,
                drive_files_by_name=drive["files_by_name"],
                strict=True,
            )
        except ValueError as exc:
            self.send_json({"ok": False, "msg": str(exc)}, status=400)
            return
        recommended_models = model_catalog.recommend_models_for_gpus(
            match["gpu_pool"],
            drive["models"],
        )
        self.send_json({
            "ok": True,
            "match": match,
            "recommended_models": recommended_models,
        })

    def handle_api_remote_logs(self, query):
        parsed = urllib.parse.parse_qs(query)
        kind = (parsed.get("kind", ["deploy"])[0] or "deploy").lower()
        session_name = (parsed.get("session", [""])[0] or "").strip()
        if not session_name:
            cloud = get_cloud_sessions()
            managed_list = [it for it in (cloud.get("items") or []) if not it.get("orphaned")]
            if cloud["known"] and managed_list:
                session_name = managed_list[0]["name"]
        if not session_name:
            self.send_json({"ok": False, "msg": "当前无在线 Colab 实例，暂无远端日志"})
            return
        ok, content, err = fetch_remote_logs(session_name, kind)
        self.send_json({
            "ok": ok,
            "session": session_name,
            "kind": kind,
            "content": content,
            "msg": err if not ok else "已拉取远端日志",
            "fetched_at": datetime.now().strftime("%H:%M:%S"),
        })

    def handle_api_status(self):
        pid, is_paused = get_running_process()
        cfg = load_config()
        status_line = read_status_line()
        status_head = status_line.split(None, 1)[0] if status_line else ""
        stopped_at_ts = parse_status_timestamp(status_line) if not pid else 0
        runtime_meta = read_runtime_meta(running=bool(pid), stopped_at_ts=stopped_at_ts)
        stopping = is_stopping()

        if stopping and not pid and status_head == "STOPPED":
            STOPPING_FILE.unlink(missing_ok=True)
            stopping = False

        probes = fetch_status_probes()
        cloud = probes["cloud"]
        cloud_known = cloud["known"]
        cloud_items = cloud["items"]
        winner = ""
        if WINNER_FILE.exists():
            winner = WINNER_FILE.read_text(encoding="utf-8", errors="ignore").strip()
            if winner not in model_catalog.GPU_BY_ID:
                winner = ""
        winner_session = model_catalog.GPU_BY_ID[winner]["session"] if winner else ""

        # 刚抢到卡写入 winner 后，若 15s 云端列表缓存仍为空，立刻穿透刷新避免 10~15s 失明期
        if pid and not stopping and winner_session and cloud_known and not cloud_items:
            refreshed_cloud = get_cloud_sessions(force=True)
            if refreshed_cloud.get("known"):
                cloud = refreshed_cloud
                cloud_known = True
                cloud_items = cloud["items"]

        if cloud_known:
            machine_items = [dict(item) for item in cloud_items]
            if not machine_items and pid and not stopping and winner_session:
                # 云端列表偶发秒级最终一致性延迟：调度仍在跑且 winner 已落盘，先按刚抢到会话透出，确保秒级提醒与防误杀生效
                machine_items = [{
                    "name": winner_session,
                    "hardware": model_catalog.GPU_BY_ID[winner]["api_gpu"],
                    "pending_sync": True,
                }]
            has_existing_machine = bool(machine_items)
        else:
            machine_items = (
                [{"name": winner_session, "hardware": model_catalog.GPU_BY_ID[winner]["api_gpu"]}]
                if winner_session
                else []
            )
            has_existing_machine = bool(machine_items)
        orphan_items = [item for item in machine_items if item.get("orphaned")]
        managed_items = [item for item in machine_items if not item.get("orphaned")]
        has_orphan_machine = bool(orphan_items)
        machine_names = [item["name"] for item in machine_items]
        managed_names = [item["name"] for item in managed_items]
        if has_existing_machine and cloud_known:
            machine_state = "online"
        elif cloud_known:
            machine_state = "none"
        else:
            machine_state = "unknown"

        session = (winner_session or (managed_names[0] if managed_names else "")) if has_existing_machine else ""

        phase_raw = status_line
        stale_state = (not pid and not stopping and status_head in ("PHASE", "RUNNING"))
        phase = "调度进程已退出，旧阶段状态已忽略" if stale_state else phase_raw

        active_sess = ""
        if managed_names:
            active_sess = next(
                (name for name in managed_names if (PRIVATE_DIR / f"keepalive-{name}.status").exists()),
                managed_names[0],
            )
        keepalive_info = parse_keepalive_info(active_sess, pid, cfg)

        acquire_status_map = {}
        for slug in GPU_SLUGS:
            st_line = read_status_file(PRIVATE_DIR / f"acquire-{slug}.status")
            if not pid and st_line.startswith("ATTEMPT"):
                st_line = ""
            acquire_status_map[slug] = st_line
        g4_status = acquire_status_map.get("g4", "")
        a100_status = acquire_status_map.get("a100", "")

        since_epoch = (
            runtime_meta.get("acquire_started_at") or runtime_meta.get("run_started_at")
            if isinstance(runtime_meta, dict)
            else 0
        ) or 0
        retry_default = (
            runtime_meta["active_policy"]["retryWait"]
            if (pid and runtime_meta)
            else cfg.get("retryWait", 90)
        )
        acquire_metrics = parse_acquire_log_metrics(
            LOG_DIR / "acquire-gpu.log",
            slugs=GPU_SLUGS,
            since_epoch=since_epoch,
            default_interval=retry_default,
        )
        for slug in GPU_SLUGS:
            acquire_metrics[slug]["status_line"] = acquire_status_map.get(slug, "")

        external = get_external_runtime()
        usage = probes["usage"]
        public_health = probes["public_health"]
        vps_tunnel = probes["vps_tunnel"]
        drive_cache = get_drive_cache_status()
        auth_health = get_auth_health(cloud, usage)
        endpoint_info = resolve_endpoint_info()
        # 仅当存在受控在线机器且确实正在部署或公网已就绪时才解析部署子阶段，严防回退排队(无机器)或孤儿态串显旧部署日志
        is_only_orphan = has_orphan_machine and not managed_items
        deploy_min_mtime = (
            runtime_meta.get("acquire_started_at") or runtime_meta.get("run_started_at") or 0
            if (pid and isinstance(runtime_meta, dict))
            else 0
        )
        if is_only_orphan or not managed_items:
            deploy_substage = ""
        elif pid or public_health.get("ok"):
            deploy_substage = detect_deploy_substage(
                session,
                min_mtime=deploy_min_mtime,
                allow_completed=bool(public_health.get("ok")),
            )
        else:
            deploy_substage = ""

        probe_info = ""
        for pb_name in ("probe-a100.status", "probe-deploy-g4.status"):
            pb_file = PRIVATE_DIR / pb_name
            if pb_file.exists():
                probe_info = pb_file.read_text(encoding="utf-8", errors="ignore").strip()
                break

        # 映射时间轴 7 大阶段索引 (0 ~ 6)
        pos = 0
        if stopping:
            pos = 6
        elif not pid:
            if status_head in ("STOPPED", "STOP_PENDING") or "已停止" in status_line:
                pos = 6
            elif has_existing_machine and public_health.get("ok"):
                pos = 5
            elif has_existing_machine:
                pos = 2
            else:
                pos = 0
        else:
            if ("服务正常" in phase_raw or "健康" in phase_raw) or (has_existing_machine and public_health.get("ok")):
                pos = 5
            elif ("回退重抢" in phase_raw or "抢卡" in phase_raw) and not has_existing_machine:
                pos = 1
            elif "守护" in phase_raw or "supervise" in phase_raw or "重启内核" in phase_raw:
                pos = 4
            elif "部署" in phase_raw or "恢复" in phase_raw or "Drive" in phase_raw:
                pos = 3
            elif "已抢到" in phase_raw or session:
                pos = 2
            else:
                pos = 1

        acquiring = bool(
            pid
            and not is_paused
            and not has_existing_machine
            and (
                "抢卡" in phase_raw
                or "排队" in phase_raw
                or has_child_process(pid, "acquire-gpu.sh")
            )
        )
        if stopping:
            scheduler_status = "stopping"
        elif pid and is_paused:
            scheduler_status = "paused"
        elif pid:
            scheduler_status = "running"
        elif status_head == "STOP_PENDING":
            scheduler_status = "stop_pending"
        else:
            scheduler_status = "stopped"

        if has_existing_machine:
            display_names = [item.get("display_name") or item["name"] for item in machine_items]
            session_text = "、".join(display_names) or session
        elif cloud_known:
            session_text = "无活跃实例"
        else:
            session_text = "会话状态未知"

        cluster_info = read_cluster_slots(
            pid, cfg, runtime_meta, machine_items, public_health, keepalive_info,
            phase_raw=phase_raw, pos=pos, deploy_substage=deploy_substage,
        )

        acquire_alert = build_acquire_alert(
            pid,
            status_line,
            g4_status,
            a100_status,
            acquire_metrics,
            cfg,
            runtime_meta=runtime_meta,
            has_existing_machine=has_existing_machine,
            status_by_slug=acquire_status_map,
        )

        # 使用缓存中的 Drive 索引（绝不阻塞 2.5s 轮询）计算当前严格匹配快照
        with model_catalog.DRIVE_INDEX_LOCK:
            cached_drive_files = list(model_catalog.DRIVE_INDEX_CACHE.get("files") or [])
        cached_drive_map = {f["name"]: f for f in cached_drive_files}
        model_match = model_catalog.evaluate_strict_match(
            cfg.get("selectedModel"),
            cfg.get("gpuPool"),
            drive_files_by_name=cached_drive_map,
        )
        active_plan = runtime_meta.get("active_plan") if (pid and isinstance(runtime_meta, dict)) else None
        effective_model = (
            (active_plan or {}).get("selectedModel")
            or model_match["model"]
        )
        effective_model_id = (effective_model or {}).get("model_id") or endpoint_info["model_id"]

        maybe_dispatch_notifications(
            cfg,
            has_existing_machine,
            session_text,
            bool(public_health.get("ok")),
            circuit_open=bool(acquire_alert.get("circuit_open")),
            circuit_msg=acquire_alert.get("msg", ""),
        )

        drive_scan_now = model_catalog.scan_drive_files(PRIVATE_DIR, force=False)
        preflight = evaluate_preflight_gate(
            cfg, auth_health, usage, drive_scan_now, vps_tunnel, model_match, endpoint_info
        )

        self.send_json({
            "running": bool(pid),
            "pid": pid,
            "is_paused": is_paused,
            "session": session_text,
            "phase": phase,
            "phase_raw": phase_raw,
            "deploy_substage": deploy_substage,
            "pos": pos,
            "scheduler_status": scheduler_status,
            "acquiring": acquiring,
            "stopping": stopping,
            "stale_state": stale_state,
            "has_existing_machine": has_existing_machine,
            "has_orphan_machine": has_orphan_machine,
            "orphan_items": orphan_items,
            "cluster": cluster_info,
            "machines": {
                "state": machine_state,
                "known": cloud_known,
                "items": machine_items,
                "names": machine_names,
                "managed_names": managed_names,
                "checked_at": cloud["checked_at"],
                "error": cloud["error"],
            },
            "keepalive": keepalive_info,
            "auto_start": get_auto_start_status(cfg),
            "acquire": acquire_status_map,
            "acquire_metrics": acquire_metrics,
            "acquire_alert": acquire_alert,
            "assign_backend": resolve_assign_backend()[0],
            "probe": probe_info,
            "external": external,
            "usage": usage,
            "public_health": public_health,
            "vps_tunnel": vps_tunnel,
            "drive_cache": drive_cache,
            "drive_quota": drive_scan_now.get("quota") or {"known": False},
            "auth_health": auth_health,
            "preflight": preflight,
            "gpu_catalog": model_catalog.GPU_CATALOG,
            "model_match": model_match,
            "active_plan": active_plan,
            "endpoint": {
                "base_url": endpoint_info["base_url"],
                "model_id": effective_model_id,
                "env_ready": endpoint_info["env_ready"],
                "access_mode": endpoint_info["access_mode"],
                "access_label": endpoint_info["access_label"],
                "access_hint": endpoint_info["access_hint"],
                "local_port": endpoint_info["local_port"],
            },
            "runtime_meta": runtime_meta,
            "config_dirty": is_policy_dirty(cfg, runtime_meta) if pid else False,
            "config": cfg,
            "timestamp": datetime.now().strftime("%H:%M:%S"),
        })

    def _collect_log_specs(self):
        """动态发现容器与宿主机日志目录中的全部调度、抢卡、部署与保活日志，拒绝符号链接越界并按真实路径去重。"""
        specs = []
        seen_paths = set()
        max_glob_per_kind = 32

        def add_spec(src_name, lf, base_resolved, origin="local", session_tag=""):
            try:
                if lf.is_symlink() or not lf.is_file():
                    return
                resolved = lf.resolve()
                if not resolved.is_relative_to(base_resolved):
                    return
                key = str(resolved)
            except OSError:
                return
            if key in seen_paths:
                return
            seen_paths.add(key)
            specs.append((src_name, lf, origin, session_tag))

        def safe_recent_glob(base_dir, pattern):
            try:
                items = [p for p in base_dir.glob(pattern) if not p.is_symlink() and p.is_file()]
                items.sort(key=lambda p: (p.stat().st_mtime, p.name), reverse=True)
                return sorted(items[:max_glob_per_kind], key=lambda p: p.name)
            except OSError:
                return []

        def scan_dir(base_dir, origin):
            if not base_dir.is_dir():
                return
            try:
                base_resolved = base_dir.resolve()
            except OSError:
                return
            add_spec("window", base_dir / "daily-window.log", base_resolved, origin, "")
            add_spec("acquire", base_dir / "acquire-gpu.log", base_resolved, origin, "")
            for lf in safe_recent_glob(base_dir, "deploy-*.log"):
                tag = lf.stem[len("deploy-"):] if lf.stem.startswith("deploy-") else ""
                if tag == "unified":
                    tag = ""
                add_spec("deploy", lf, base_resolved, origin, tag)
            for lf in safe_recent_glob(base_dir, "keepalive-*.log"):
                sess = lf.stem[len("keepalive-"):] if lf.stem.startswith("keepalive-") else ""
                add_spec("keepalive", lf, base_resolved, origin, sess)

        scan_dir(LOG_DIR, "local")
        if HOST_RUNTIME_DIR.is_dir():
            scan_dir(HOST_RUNTIME_DIR / "logs", "host")
        return specs

    def handle_api_logs(self, query):
        parsed = urllib.parse.parse_qs(query)
        has_limit_param = "limit" in parsed and bool(parsed.get("limit") and parsed["limit"][0] != "")
        raw_limit_str = parsed["limit"][0] if has_limit_param else ""
        full_mode = (parsed.get("full", ["0"])[0] or "0") == "1" or raw_limit_str == "0"
        download = (parsed.get("download", ["0"])[0] or "0") == "1"
        if full_mode or download:
            limit = clamp_int(raw_limit_str, 50, 5000, 5000) if (has_limit_param and raw_limit_str != "0") else 5000
        else:
            limit = clamp_int(raw_limit_str, 10, 5000, 200) if has_limit_param else 200
        source_filter = (parsed.get("source", ["all"])[0] or "all").lower()
        level_filter = (parsed.get("level", ["all"])[0] or "all").lower()
        session_filter = (parsed.get("session", [""])[0] or "").strip()
        raw_mode = (parsed.get("raw", ["0"])[0] or "0") == "1"

        log_specs = self._collect_log_specs()
        per_file_bytes = 2 * 1024 * 1024 if (full_mode or download) else max(262144, min(2 * 1024 * 1024, limit * 512))
        per_file_lines = 5000 if (full_mode or download) else max(limit, 500)

        raw_entries = []
        matched_files = []
        any_truncated = False
        ts_re = re.compile(r"^(\d{4}-\d{2}-\d{2})\s+(\d{2}:\d{2}:\d{2})\s*(.*)$")

        for file_idx, (src_name, lf, origin, session_tag) in enumerate(log_specs):
            if source_filter != "all":
                if source_filter == "host":
                    if origin != "host":
                        continue
                elif src_name != source_filter:
                    continue
            if session_filter and session_tag != session_filter:
                continue
            try:
                try:
                    mtime = datetime.fromtimestamp(lf.stat().st_mtime)
                    mtime_full = mtime.strftime("%Y-%m-%d %H:%M:%S")
                    mtime_short = mtime.strftime("%H:%M:%S")
                except OSError:
                    mtime_full = "1970-01-01 00:00:00"
                    mtime_short = "00:00:00"
                tail_text, byte_trunc = read_tail_with_meta(lf, max_bytes=per_file_bytes)
                all_lines = tail_text.splitlines()
                if byte_trunc or len(all_lines) > per_file_lines:
                    any_truncated = True
                selected_lines = all_lines[-per_file_lines:]
                matched_files.append(f"host/{lf.name}" if origin == "host" else lf.name)

                # 先向前探测第一条带时间戳的日志，防止顶部无时间戳续行误用文件末尾 mtime 倒排到最后
                first_ts_full = mtime_full
                first_ts_short = mtime_short
                for probe_line in selected_lines:
                    pm = ts_re.match(probe_line.strip())
                    if pm:
                        first_ts_full = f"{pm.group(1)} {pm.group(2)}"
                        first_ts_short = pm.group(2)
                        break

                last_full = first_ts_full
                last_short = first_ts_short
                display_src = "host" if (origin == "host" and source_filter == "host") else src_name
                for seq, line in enumerate(selected_lines):
                    line = line.strip()
                    if not line:
                        continue
                    m = ts_re.match(line)
                    if m:
                        last_full = f"{m.group(1)} {m.group(2)}"
                        last_short = m.group(2)
                        rest = m.group(3)
                        tag = self.detect_tag(rest)
                    else:
                        rest = line
                        tag = self.detect_tag(rest)
                    rendered_text = rest if raw_mode else humanize_log_text(rest)
                    if not rendered_text:
                        continue
                    if level_filter == "error" and tag not in ("RETRY", "ERROR", "STOP", "WARN"):
                        continue
                    raw_entries.append((last_full, file_idx, seq, last_short, tag, display_src, rendered_text, line, session_tag, lf.name, origin))
            except Exception:
                pass

        # 按 (归一化时间戳, 文件序号, 文件内行号) 排序，避免跨文件同秒多行栈被拉链式撕裂
        raw_entries.sort(key=lambda x: (x[0], x[1], x[2]))
        total_matched = len(raw_entries)
        if total_matched > limit:
            any_truncated = True
        sliced = raw_entries[-limit:]

        if download:
            text_out = "\n".join(
                f"[{e[0]}] [{SOURCE_ZH.get(e[5], e[5])}{(':' + e[8]) if e[8] else ''}/{TAG_ZH.get(e[4], e[4])}] {redact_secrets(e[6])}"
                for e in sliced
            ) + "\n"
            body = text_out.encode("utf-8")
            self.send_response(200)
            self.send_security_headers()
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Disposition", f'attachment; filename="colab-gpu-console-logs-{datetime.now().strftime("%Y%m%d-%H%M%S")}.log"')
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        items = [
            {
                "time": short_ts,
                "full_time": full_ts,
                "tag": tag,
                "tag_zh": TAG_ZH.get(tag, tag),
                "source": src_name,
                "source_zh": SOURCE_ZH.get(src_name, src_name),
                "session": session_tag,
                "file": fname,
                "origin": origin,
                "text": redact_secrets(rendered_text),
                "raw": redact_secrets(raw),
            }
            for full_ts, _, _, short_ts, tag, src_name, rendered_text, raw, session_tag, fname, origin in sliced
        ]
        self.send_json({
            "ok": True,
            "total": len(items),
            "total_matched": total_matched,
            "truncated": any_truncated,
            "limit": limit,
            "files": matched_files,
            "logs": items,
        })

    def detect_tag(self, text):
        t = text.upper()
        if "自检未通过" in t or "CIRCUIT_OPEN" in t or "熔断" in t:
            return "ERROR"
        if "自检通过" in t:
            return "HEALTHY"
        if "DEPLOY_FAILED" in t or "ERROR" in t or "失败" in t or "异常" in t or "TRACEBACK" in t:
            if "503" in t or "RETRY" in t or ("FAIL" in t and any(f"[{s.upper()}]" in t for s in GPU_SLUGS)):
                return "RETRY"
            return "ERROR"
        if "START" in t or "启动" in t:
            return "START"
        if "CONFIG" in t or "设置" in t or "策略" in t:
            return "CONFIG"
        if "抢卡" in t or "ACQUIRE" in t or "READY" in t or "WINNER" in t or "分配" in t or "抢到" in t:
            return "ACQUIRE"
        if "ALIVE" in t or "保活" in t or "心跳" in t or "KEEPALIVE" in t:
            return "KEEPALIVE"
        if "CACHE" in t or "DRIVE" in t or "解压" in t or "恢复" in t or "权重" in t:
            return "CACHE"
        if "HEALTHY" in t or "健康" in t or "200" in t or "就绪" in t:
            return "HEALTHY"
        if "PAUSE" in t or "挂起" in t or "暂停" in t:
            return "PAUSE"
        if "RESUME" in t or "恢复调度" in t:
            return "RESUME"
        if "STOP" in t or "收盘" in t or "停止" in t or "RELEASE" in t:
            return "STOP"
        if "FAIL" in t or "RETRY" in t or "重试" in t or "503" in t:
            return "RETRY"
        if "WARN" in t or "未知" in t or "未确认" in t:
            return "WARN"
        return "INFO"


class ReusableThreadingTCPServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def ensure_ssh_keypair():
    """确保当前用户存在 ~/.ssh/id_ed25519 密钥对，避免容器内 colab ssh 部署报错。"""
    ssh_dir = Path.home() / ".ssh"
    if any((ssh_dir / name).is_file() for name in ("id_ed25519.pub", "id_rsa.pub", "id_ecdsa.pub")):
        return
    try:
        ssh_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(ssh_dir, 0o700)
        key_path = ssh_dir / "id_ed25519"
        if not key_path.exists():
            subprocess.run(
                ["ssh-keygen", "-t", "ed25519", "-N", "", "-q", "-f", str(key_path)],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=10,
                check=False,
            )
    except OSError:
        pass


if __name__ == "__main__":
    ensure_ssh_keypair()
    with ReusableThreadingTCPServer((HOST, PORT), ConsoleHandler) as httpd:
        def _on_sigterm(_signum, _frame):
            _graceful_shutdown_in_flight_acquirers()
            threading.Thread(target=httpd.shutdown, daemon=True).start()

        signal.signal(signal.SIGTERM, _on_sigterm)
        threading.Thread(target=fetch_status_probes, daemon=True).start()
        threading.Thread(target=model_catalog.scan_drive_files, args=(PRIVATE_DIR, True), daemon=True).start()
        threading.Thread(target=_auto_start_daemon, daemon=True).start()
        print(f"Colab GPU Console v{APP_VERSION} 已启动: http://{HOST}:{PORT}", flush=True)
        if HOST not in ("127.0.0.1", "localhost", "::1") and not (os.environ.get("COLAB_CONSOLE_AUTH_TOKEN") or CONSOLE_AUTH_TOKEN):
            print("[安全提示] 当前监听非回环地址且未设置 COLAB_CONSOLE_AUTH_TOKEN，请确保仅通过宿主机 127.0.0.1 端口映射或带认证的反向代理访问。", flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\n控制台已退出")
