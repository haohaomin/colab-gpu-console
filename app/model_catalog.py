#!/usr/bin/env python3
"""Colab 控制台 v5.0 模型目录、Google Drive 实时索引、Hugging Face 公开搜索与严格显存匹配引擎。

仅依赖 Python 标准库，无第三方包依赖。
设计约束（按已确认方案）：
1. 支持 .ninfer（NInfer / NInfer-all）与 .gguf（预编译 llama-server）双引擎；
2. 仅支持公开免登录 Hugging Face 模型，遇到 gated / 401 / 403 明确提示不支持；
3. 严格只跑用户选定的首选模型，绝不降级换小模型；选定模型后自动匹配兼容 GPU 机型，
   显存不足或引擎不兼容的机型明确标注原因并禁止勾选/启动；
4. 非内置模型的字节大小由后端 Drive 索引或 HF 文件树权威元数据核验，严防伪造小体积绕过显存门槛。
"""

import json
import math
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

GIB = 1024 ** 3
HF_API_BASE = "https://huggingface.co"
HF_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
SAFE_BASENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]{0,254}\.(gguf|ninfer)$", re.I)
SAFE_PATH_SEGMENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]{0,254}$")
SHARDED_GGUF_RE = re.compile(r"-\d{5}-of-\d{5}\.gguf$", re.I)

# 6 种官方 Colab API v1beta 实测可用 GPU 机型目录
# 注意：A100 High-RAM 80GB 保留 id="a100"（会话名 a100-ninfer），100% 兼容历史配置与状态文件
GPU_CATALOG = [
    {
        "id": "g4",
        "label": "G4 (RTX PRO 6000)",
        "short": "G4 96G",
        "vram_gb": 96,
        "api_gpu": "G4",
        "high_mem": False,
        "session": "g4-ninfer",
        "engines": ["ninfer", "ninfer-all", "llama.cpp"],
        "note": "96GB Blackwell · 大模型首选",
    },
    {
        "id": "h100",
        "label": "H100 (80GB)",
        "short": "H100 80G",
        "vram_gb": 80,
        "api_gpu": "H100",
        "high_mem": False,
        "session": "h100-ninfer",
        "engines": ["ninfer-all", "llama.cpp"],
        "note": "80GB Hopper · 高吞吐推理",
    },
    {
        "id": "a100",
        "label": "A100 High-RAM (80GB)",
        "short": "A100 80G",
        "vram_gb": 80,
        "api_gpu": "A100",
        "high_mem": True,
        "session": "a100-ninfer",
        "engines": ["ninfer-all", "llama.cpp"],
        "note": "80GB High-RAM · 稳定兜底",
    },
    {
        "id": "a100_std",
        "label": "A100 Standard (40GB)",
        "short": "A100 40G",
        "vram_gb": 40,
        "api_gpu": "A100",
        "high_mem": False,
        "session": "a100_std-ninfer",
        "engines": ["ninfer-all", "llama.cpp"],
        "note": "40GB 标准内存 · 中大型模型",
    },
    {
        "id": "l4",
        "label": "L4 (24GB)",
        "short": "L4 24G",
        "vram_gb": 24,
        "api_gpu": "L4",
        "high_mem": False,
        "session": "l4-ninfer",
        "engines": ["llama.cpp"],
        "note": "24GB Ada · 14B~32B 量化 GGUF",
    },
    {
        "id": "t4",
        "label": "T4 (16GB)",
        "short": "T4 16G",
        "vram_gb": 16,
        "api_gpu": "T4",
        "high_mem": False,
        "session": "t4-ninfer",
        "engines": ["llama.cpp"],
        "note": "16GB Turing · 7B~14B 量化 GGUF",
    },
]

GPU_BY_ID = {item["id"]: item for item in GPU_CATALOG}
VALID_GPU_IDS = tuple(item["id"] for item in GPU_CATALOG)

# 已知内置模型组合（保留原 Qwen4 G4 与 A100 精确 SHA256 与多文件元数据）
BUILTIN_MODELS = [
    {
        "id": "qwen4-35b-a3b-allowa4",
        "name": "Qwen4-35B-A3B Uncensored (allowA4 · NInfer)",
        "model_id": "qwen4-35b-a3b-uncensored",
        "format": "ninfer",
        "engine": "ninfer",
        "repo": "tuolaku/qwen4_35b_a3b_uncensored_allowA4.ninfer",
        "file": "qwen4_35b_a3b_uncensored_allowA4.ninfer",
        "size_bytes": 34205650948,
        "min_vram_gb": 44,
        "max_context": 524288,
        "assets": [
            {
                "role": "model",
                "name": "qwen4_35b_a3b_uncensored_allowA4.ninfer",
                "remote_path": "qwen4_35b_a3b_uncensored_allowA4.ninfer",
                "size": 34205650948,
                "sha256": "c5b3cd1dabd7f2e57b185aa5a918f9b3c6e1f3b35b175df7161ccc26915e6b5c",
                "repo": "tuolaku/qwen4_35b_a3b_uncensored_allowA4.ninfer",
            }
        ],
        "builtin": True,
        "note": "原 G4 专用满血 NInfer 版本（FP8 KV + 视觉，约 31.9 GiB）",
    },
    {
        "id": "qwen4-35b-a3b-iq3-xxs-v3",
        "name": "Qwen4-35B-A3B IQ3_XXS + N-gram (NInfer-all)",
        "model_id": "qwen4-35b-a3b-uncensored",
        "format": "ninfer",
        "engine": "ninfer-all",
        "repo": "WaveCut/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-Uncensored-NInfer-v3",
        "file": "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-Uncensored-ninfer-v3.ninfer",
        "size_bytes": 17282912512 + 40960921600,
        "min_vram_gb": 68,
        "max_context": 262144,
        "assets": [
            {
                "role": "model",
                "name": "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-Uncensored-ninfer-v3.ninfer",
                "remote_path": "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-Uncensored-ninfer-v3.ninfer",
                "size": 17282912512,
                "sha256": "bbcb5eb33261278e528545b193057efe8d8e542eda5c921015bea70895c9176a",
                "repo": "WaveCut/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-Uncensored-NInfer-v3",
            },
            {
                "role": "ngram",
                "name": "Qwen4-35B-A3B-ngram-table-BF16-ninfer-v3.ninfer",
                "remote_path": "Qwen4-35B-A3B-ngram-table-BF16-ninfer-v3.ninfer",
                "size": 40960921600,
                "sha256": "2dae82829102881527d4f8401146638d121c784cdbd622dd7661d9a6ae3d5c7b",
                "repo": "WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-v3",
            },
        ],
        "builtin": True,
        "note": "NInfer-all 双文件版（主权重 + BF16 N-gram 表，共 54.2 GiB，兼容 A100/H100/G4）",
    },
]

BUILTIN_BY_ID = {m["id"]: m for m in BUILTIN_MODELS}
BUILTIN_ASSET_NAMES = {
    asset["name"]
    for m in BUILTIN_MODELS
    for asset in m["assets"]
}

DRIVE_INDEX_TTL = 300.0
DRIVE_INDEX_STALE_TTL = 45.0
DRIVE_STORAGE_BUFFER_BYTES = 512 * 1024 * 1024  # 回传安全余量 512 MiB
DRIVE_INDEX_LOCK = threading.Lock()
DRIVE_SCAN_RUN_LOCK = threading.Lock()
_DRIVE_REFRESH_STATE = {
    "refreshing": False,
    "conf_path": "",
    "event": None,
    "generation": 0,
}
DRIVE_INDEX_CACHE = {
    "checked_monotonic": 0.0,
    "checked_at": "",
    "available": False,
    "stale": False,
    "files": [],
    "quota": {"known": False},
    "error": "",
    "rclone_bin": "",
    "conf_path": "",
    "generation": 0,
}


def _clone_model_dict(model):
    """轻量复制模型字典与资产列表，替代高频 json.loads(json.dumps(...)) 开销。"""
    cloned = dict(model)
    assets = model.get("assets")
    if isinstance(assets, list):
        cloned["assets"] = [dict(a) if isinstance(a, dict) else a for a in assets]
    compat = model.get("compatible_gpus")
    if isinstance(compat, list):
        cloned["compatible_gpus"] = list(compat)
    return cloned


def _snapshot_drive_cache(refreshing=False):
    snap = {}
    for k, v in DRIVE_INDEX_CACHE.items():
        if k in ("checked_monotonic", "generation"):
            continue
        if isinstance(v, list):
            snap[k] = [dict(x) if isinstance(x, dict) else x for x in v]
        elif isinstance(v, dict):
            snap[k] = dict(v)
        else:
            snap[k] = v
    snap["refreshing"] = bool(refreshing)
    return snap


def _read_drive_disk_snapshot(conf_path, snap_path, drive_dir="LLM_Models"):
    """从磁盘快照快速加载上次成功索引，仅在存在 rclone.conf 且目录名一致时启用。"""
    if not conf_path.is_file() or not snap_path.is_file():
        return None
    try:
        snap = json.loads(snap_path.read_text(encoding="utf-8"))
        if not isinstance(snap, dict):
            return None
        snap_dir = snap.get("drive_dir")
        # 兼容老快照（无 drive_dir 字段仅允许匹配默认 LLM_Models）；新快照严格按目录隔离防串显
        if snap_dir is None:
            if drive_dir != "LLM_Models":
                return None
        elif str(snap_dir) != str(drive_dir):
            return None
        snap_files = snap.get("files")
        if isinstance(snap_files, list) and snap_files:
            quota = snap.get("quota") if isinstance(snap.get("quota"), dict) else {"known": False}
            return {
                "checked_at": str(snap.get("checked_at") or ""),
                "files": snap_files,
                "quota": quota,
                "drive_dir": str(drive_dir),
            }
    except Exception:
        pass
    return None


def format_storage_size(size_bytes):
    """格式化存储空间，自动按 GiB / TiB 展示。"""
    try:
        n = max(0, int(size_bytes or 0))
    except (TypeError, ValueError):
        return "0 GiB"
    gib = n / (1024 ** 3)
    if gib >= 1024:
        return f"{gib / 1024:.2f} TiB"
    if gib >= 100:
        return f"{gib:.1f} GiB"
    return f"{gib:.2f} GiB"


def probe_drive_quota(rclone_bin, conf_path):
    """通过 rclone about gdrive: --json 探测云盘总容量与剩余可用空间。"""
    empty = {"known": False, "total": 0, "used": 0, "free": 0, "trashed": 0, "total_text": "", "used_text": "", "free_text": "", "free_gb": 0.0, "used_pct": 0.0}
    if not rclone_bin or not Path(conf_path).is_file():
        return empty
    try:
        proc = subprocess.run(
            [rclone_bin, "about", "gdrive:", "--config", str(conf_path), "--json"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=15,
        )
        if proc.returncode != 0:
            return empty
        data = json.loads(proc.stdout or "{}")
        if not isinstance(data, dict):
            return empty
        total = int(data.get("total") or 0)
        used = int(data.get("used") or 0)
        trashed = int(data.get("trashed") or 0)
        free = int(data.get("free") if data.get("free") is not None else max(0, total - used))
        if total <= 0 and free <= 0:
            return empty
        used_pct = round((used / total) * 100, 1) if total > 0 else 0.0
        return {
            "known": True,
            "total": total,
            "used": used,
            "free": free,
            "trashed": trashed,
            "total_text": format_storage_size(total),
            "used_text": format_storage_size(used),
            "free_text": format_storage_size(free),
            "free_gb": format_size_gb(free),
            "used_pct": used_pct,
        }
    except Exception:
        return empty


def evaluate_drive_storage_fit(model_obj, drive_files_by_name, quota, auto_cache_drive=True):
    """校验云盘剩余空间是否足以存下当前模型尚未缓存的缺件。"""
    drive_map = drive_files_by_name or {}
    assets = (model_obj or {}).get("assets") or []
    missing_bytes = 0
    for a in assets:
        if not isinstance(a, dict):
            continue
        st, _ = check_asset_drive_status(a, drive_map)
        if st != "hit":
            missing_bytes += max(0, int(a.get("size") or 0))
    if not assets and str((model_obj or {}).get("drive_status") or "") != "hit":
        missing_bytes = max(0, int((model_obj or {}).get("size_bytes") or 0))

    if not auto_cache_drive or missing_bytes <= 0:
        return {
            "checked": True,
            "needed": False,
            "sufficient": True,
            "missing_bytes": missing_bytes,
            "missing_text": format_storage_size(missing_bytes),
            "free_bytes": int((quota or {}).get("free") or 0),
            "free_text": str((quota or {}).get("free_text") or ""),
            "reason": "",
        }
    if not (quota or {}).get("known"):
        return {
            "checked": False,
            "needed": True,
            "sufficient": True,
            "missing_bytes": missing_bytes,
            "missing_text": format_storage_size(missing_bytes),
            "free_bytes": 0,
            "free_text": "",
            "reason": "云盘剩余容量暂未获取（回传前将在远端复检）",
        }

    free_bytes = int(quota.get("free") or 0)
    required_bytes = missing_bytes + DRIVE_STORAGE_BUFFER_BYTES
    sufficient = free_bytes >= required_bytes
    reason = ""
    if not sufficient:
        reason = (
            f"云盘剩余 {format_storage_size(free_bytes)}，不足以存下待回传模型 "
            f"{format_storage_size(missing_bytes)}（含 0.5 GiB 安全余量）；"
            "请清理云盘空间，或关闭「顺手存一份到云盘」开关后即可正常开抢"
        )
    return {
        "checked": True,
        "needed": True,
        "sufficient": sufficient,
        "missing_bytes": missing_bytes,
        "missing_text": format_storage_size(missing_bytes),
        "free_bytes": free_bytes,
        "free_text": format_storage_size(free_bytes),
        "reason": reason,
    }

# HF 文件元数据短期权威缓存：(repo, remote_path) -> {size, sha256, ts}
HF_META_TTL = 600.0
HF_META_LOCK = threading.Lock()
HF_META_CACHE = {}


def format_size_gb(size_bytes):
    if not size_bytes or size_bytes <= 0:
        return 0.0
    return round(float(size_bytes) / GIB, 2)


def detect_model_format(filename):
    low = (filename or "").lower()
    if low.endswith(".gguf"):
        return "gguf"
    if low.endswith(".ninfer"):
        return "ninfer"
    return ""


def is_sharded_gguf(filename):
    return bool(SHARDED_GGUF_RE.search(filename or ""))


def validate_safe_basename(filename):
    """严格校验模型文件名：禁止路径、隐藏名、前导连字符及非 .gguf/.ninfer 扩展名。"""
    name = str(filename or "").strip()
    if not name or "/" in name or "\\" in name or ".." in name or "\r" in name or "\n" in name:
        return ""
    if not SAFE_BASENAME_RE.fullmatch(name):
        return ""
    return name


def validate_safe_remote_path(remote_path):
    """逐段校验 HF 仓库内相对路径：防路径遍历、绝对路径及前导 `-` 参数注入。"""
    raw = str(remote_path or "").strip().lstrip("/")
    if not raw or "\\" in raw or "\r" in raw or "\n" in raw:
        return ""
    parts = raw.split("/")
    if len(parts) > 8:
        return ""
    for seg in parts[:-1]:
        if not seg or seg in (".", "..") or not SAFE_PATH_SEGMENT_RE.fullmatch(seg):
            return ""
    if not validate_safe_basename(parts[-1]):
        return ""
    return "/".join(parts)


def _safe_int(value, default=0):
    if value is None or value == "":
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        raise ValueError(f"无效的整数参数：{value!r}")


def infer_engine(fmt, filename="", explicit_engine=""):
    if explicit_engine in ("ninfer", "ninfer-all", "llama.cpp"):
        if fmt == "gguf" and explicit_engine != "llama.cpp":
            return "llama.cpp"
        if fmt == "ninfer" and explicit_engine == "llama.cpp":
            return "ninfer-all"
        return explicit_engine
    if fmt == "gguf":
        return "llama.cpp"
    if fmt == "ninfer":
        low = (filename or "").lower()
        if "allowa4" in low or "rtx5090" in low:
            return "ninfer"
        return "ninfer-all"
    return ""


def estimate_min_vram_gb(size_bytes, fmt="gguf", explicit_min=None):
    if explicit_min is not None and int(explicit_min) > 0:
        return int(explicit_min)
    gb = max(0.5, float(size_bytes or 0) / GIB)
    kv_reserve = 2.0 if gb <= 12.0 else 4.0
    overhead = 1.18 if fmt == "gguf" else 1.20
    return max(4, int(math.ceil(gb * overhead + kv_reserve)))


def slugify_model_id(name_or_repo, filename=""):
    base = Path(filename or name_or_repo or "custom-model").stem
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "-", base).strip("-._").lower()
    return (cleaned or "custom-model")[:64]


def get_compatible_gpus(engine, min_vram_gb):
    """按引擎与显存硬门槛返回兼容的 GPU ID 列表（按 GPU_CATALOG 顺序）。"""
    out = []
    for gpu in GPU_CATALOG:
        if engine in gpu["engines"] and gpu["vram_gb"] >= min_vram_gb:
            out.append(gpu["id"])
    return out


def _get_cached_hf_asset_meta(repo, remote_path):
    now = time.monotonic()
    with HF_META_LOCK:
        entry = HF_META_CACHE.get((repo, remote_path))
        if entry and (now - entry["ts"]) < HF_META_TTL:
            return dict(entry)
    return None


def _put_cached_hf_asset_meta(repo, remote_path, size, sha256):
    if not repo or not remote_path or not size or size <= 0:
        return
    with HF_META_LOCK:
        if len(HF_META_CACHE) > 2000:
            HF_META_CACHE.clear()
        HF_META_CACHE[(repo, remote_path)] = {
            "size": int(size),
            "sha256": str(sha256 or ""),
            "ts": time.monotonic(),
        }


def normalize_selected_model(raw, drive_files_by_name=None, strict=False, verify_remote_hf=False):
    """规范化已选模型结构。

    strict=True 时对空模型、非法文件名、分片 GGUF、空资产、缺失有效体积直接抛出 ValueError，
    防止通过伪造客户端字段绕过显存门槛或触发路径/参数注入；
    strict=False 且未选模型时返回 None（保持干净初始态，不再强制预选内置模型）。
    """
    drive_map = drive_files_by_name or {}
    if not isinstance(raw, dict) or not raw:
        if strict:
            raise ValueError("请先在左侧选择目标模型（selectedModel）")
        return None

    mid = str(raw.get("id") or "").strip()
    if mid in BUILTIN_BY_ID and not raw.get("custom"):
        base = _clone_model_dict(BUILTIN_BY_ID[mid])
        if raw.get("model_id"):
            base["model_id"] = slugify_model_id(str(raw.get("model_id")))
        return enrich_model_with_drive(base, drive_map)

    raw_file = str(raw.get("file") or "").strip()
    raw_repo = str(raw.get("repo") or "").strip()
    if raw_repo and not HF_REPO_RE.match(raw_repo):
        if strict:
            raise ValueError(f"非法的 Hugging Face 仓库名：{raw_repo}")
        raw_repo = ""

    assets_in = raw.get("assets")
    clean_assets = []
    if isinstance(assets_in, list) and assets_in:
        for a in assets_in[:8]:
            if not isinstance(a, dict):
                if strict:
                    raise ValueError("模型 assets 条目格式无效")
                continue
            aname = validate_safe_basename(a.get("name"))
            if not aname:
                if strict:
                    raise ValueError(f"非法模型文件名（仅支持安全命名的 .gguf/.ninfer）：{a.get('name')!r}")
                continue
            if is_sharded_gguf(aname):
                if strict:
                    raise ValueError(f"暂不支持多文件分片 GGUF（{aname}），请选择单文件量化权重")
                continue
            arepo = str(a.get("repo") or raw_repo).strip()
            if arepo and not HF_REPO_RE.match(arepo):
                if strict:
                    raise ValueError(f"非法的资产仓库名：{arepo}")
                arepo = ""
            raw_rpath = str(a.get("remote_path") or aname).strip()
            remote_path = validate_safe_remote_path(raw_rpath)
            if not remote_path:
                if strict:
                    raise ValueError(f"非法的模型远端路径：{raw_rpath!r}")
                remote_path = aname
            asize = max(0, _safe_int(a.get("size"), 0))
            asha = str(a.get("sha256") or "").strip().lower()
            if asha and not re.fullmatch(r"[0-9a-f]{64}", asha):
                if strict:
                    raise ValueError("模型 sha256 格式无效")
                asha = ""
            clean_assets.append({
                "role": "ngram" if a.get("role") == "ngram" else "model",
                "name": aname,
                "remote_path": remote_path,
                "size": asize,
                "sha256": asha,
                "repo": arepo,
            })

    if not clean_assets and raw_file:
        remote_path = validate_safe_remote_path(raw_file)
        fname = validate_safe_basename(Path(remote_path).name if remote_path else raw_file)
        if not fname or not remote_path:
            if strict:
                raise ValueError(f"非法模型文件路径：{raw_file!r}")
        elif is_sharded_gguf(fname):
            if strict:
                raise ValueError(f"暂不支持多文件分片 GGUF（{fname}），请选择单文件量化权重")
        else:
            asha = str(raw.get("sha256") or "").strip().lower()
            if asha and not re.fullmatch(r"[0-9a-f]{64}", asha):
                asha = ""
            clean_assets.append({
                "role": "model",
                "name": fname,
                "remote_path": remote_path,
                "size": max(0, _safe_int(raw.get("size_bytes"), 0)),
                "sha256": asha,
                "repo": raw_repo,
            })

    if not clean_assets:
        if strict:
            raise ValueError("缺少有效的 .gguf 或 .ninfer 模型资产文件")
        return None

    # 权威体积校正：优先使用 HF 短期缓存（或按需查 HF）与 Drive 真实大小，防止客户端伪造 size 绕过显存校验
    for asset in clean_assets:
        arepo = asset.get("repo") or ""
        rpath = asset.get("remote_path") or asset["name"]
        if arepo:
            cached_hf = _get_cached_hf_asset_meta(arepo, rpath)
            if not cached_hf and verify_remote_hf:
                listed = list_hf_model_files(arepo, drive_files_by_name=drive_map)
                if listed.get("gated"):
                    raise ValueError(listed.get("msg") or "受限/门控模型，首期暂不支持")
                if listed.get("ok"):
                    cached_hf = _get_cached_hf_asset_meta(arepo, rpath)
                    if not cached_hf and strict:
                        raise ValueError(f"仓库 {arepo} 中未找到有效文件 {rpath}")
            if cached_hf:
                asset["size"] = cached_hf["size"]
                if cached_hf.get("sha256"):
                    asset["sha256"] = cached_hf["sha256"]
        else:
            d_entry = drive_map.get(asset["name"])
            if d_entry and int(d_entry.get("size") or 0) > 0:
                asset["size"] = int(d_entry["size"])

        if strict and int(asset.get("size") or 0) <= 0:
            raise ValueError(f"模型资产 {asset['name']} 缺少精确字节大小，无法执行严格显存匹配")

    primary_asset = clean_assets[0]
    fmt = detect_model_format(primary_asset["name"])
    if fmt not in ("ninfer", "gguf"):
        if strict:
            raise ValueError(f"不支持的模型格式：{primary_asset['name']}（仅支持 .ninfer 与 .gguf）")
        fmt = "gguf"
    engine = infer_engine(fmt, primary_asset["name"], str(raw.get("engine") or ""))
    total_size = sum(int(a["size"] or 0) for a in clean_assets)
    if strict and total_size <= 0:
        raise ValueError("模型体积必须大于 0 字节")

    min_vram = estimate_min_vram_gb(total_size, fmt)
    raw_ctx = _safe_int(raw.get("max_context"), 32768 if fmt == "gguf" else 262144)
    max_context = max(2048, min(524288, raw_ctx))

    model_obj = {
        "id": mid or slugify_model_id(raw_repo or primary_asset["name"], primary_asset["name"]),
        "name": re.sub(r"[\r\n]+", " ", str(raw.get("name") or primary_asset["name"]))[:140],
        "model_id": slugify_model_id(str(raw.get("model_id") or primary_asset["name"])),
        "source": "hf" if raw_repo else "drive",
        "format": fmt,
        "engine": engine,
        "repo": raw_repo,
        "file": primary_asset["name"],
        "size_bytes": total_size,
        "min_vram_gb": min_vram,
        "max_context": max_context,
        "assets": clean_assets,
        "builtin": False,
        "note": re.sub(r"[\r\n]+", " ", str(raw.get("note") or ""))[:200],
    }
    return enrich_model_with_drive(model_obj, drive_map)


def check_asset_drive_status(asset, drive_files_by_name):
    """按文件名 + 精确字节大小判定单个资产在 Google Drive 的复用状态。"""
    name = asset.get("name") or ""
    d_entry = drive_files_by_name.get(name)
    if not d_entry:
        return "miss", None
    d_size = int(d_entry.get("size") or 0)
    expected = int(asset.get("size") or 0)
    if expected > 0 and d_size > 0 and d_size != expected:
        return "size_mismatch", d_entry
    return "hit", d_entry


def enrich_model_with_drive(model, drive_files_by_name):
    """补充体积 GB、兼容机型、每个资产及整体的 Drive 命中状态。"""
    m = _clone_model_dict(model)
    drive_map = drive_files_by_name or {}
    statuses = []
    total_size = 0
    for asset in m.get("assets") or []:
        st, d_entry = check_asset_drive_status(asset, drive_map)
        if not asset.get("size") and d_entry:
            asset["size"] = int(d_entry.get("size") or 0)
        total_size += int(asset.get("size") or 0)
        asset["drive_status"] = st
        asset["drive_size"] = int(d_entry.get("size") or 0) if d_entry else 0
        statuses.append(st)

    if total_size > 0:
        m["size_bytes"] = total_size
    m["size_gb"] = format_size_gb(m.get("size_bytes", 0))
    m["min_vram_gb"] = estimate_min_vram_gb(
        m.get("size_bytes", 0),
        m.get("format", "gguf"),
        m.get("min_vram_gb") if m.get("builtin") else None,
    )
    m["compatible_gpus"] = get_compatible_gpus(m["engine"], m["min_vram_gb"])

    if statuses and all(s == "hit" for s in statuses):
        m["drive_status"] = "hit"
        m["drive_label"] = "Drive 已缓存 · 秒级复用"
    elif any(s == "size_mismatch" for s in statuses):
        m["drive_status"] = "size_mismatch"
        m["drive_label"] = "Drive 同名文件大小不一致 · 将重下修复"
    elif any(s == "hit" for s in statuses):
        m["drive_status"] = "partial"
        m["drive_label"] = "Drive 部分缓存 · 缺件从 HF 补齐"
    else:
        m["drive_status"] = "miss"
        m["drive_label"] = "Drive 未缓存 · 首次从 HF 下载"
    return m


def _drive_snapshot_file(private_dir):
    return Path(private_dir) / "drive-index-cache.json"


def sanitize_drive_models_dir(raw_dir):
    raw = str(raw_dir or "").strip()
    if (
        not raw
        or raw in (".", "..")
        or any(ch in raw for ch in ("/", "\\", ":", "\r", "\n"))
        or ".." in raw
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in raw)
        or len(raw) > 80
    ):
        return ""
    return raw


def _drive_models_dir(private_dir=None):
    if private_dir is not None:
        cfg_path = Path(private_dir) / "console_config.json"
        if cfg_path.is_file():
            try:
                cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
                if isinstance(cfg_data, dict):
                    custom = sanitize_drive_models_dir(cfg_data.get("driveModelsDir"))
                    if custom:
                        return custom
            except Exception:
                pass
    env_dir = sanitize_drive_models_dir(os.environ.get("DRIVE_MODELS_DIR"))
    return env_dir or "LLM_Models"


def _execute_drive_scan_sync(private_dir, force=False, expected_gen=None):
    """实际执行 Google Drive 扫描（带健康态 lsjson/about 并发、代际防竞态与磁盘快照降级）。"""
    drive_dir = _drive_models_dir(private_dir)
    conf_path = Path(private_dir) / "credentials" / "rclone.conf"
    snap_path = _drive_snapshot_file(private_dir)
    conf_str = f"{conf_path}::{drive_dir}"
    with DRIVE_SCAN_RUN_LOCK:
        now = time.monotonic()
        with DRIVE_INDEX_LOCK:
            if expected_gen is not None and _DRIVE_REFRESH_STATE.get("generation", 0) != expected_gen:
                return _snapshot_drive_cache(refreshing=_DRIVE_REFRESH_STATE["refreshing"])
            cache_ttl = DRIVE_INDEX_STALE_TTL if (DRIVE_INDEX_CACHE.get("stale") or not DRIVE_INDEX_CACHE.get("available")) else DRIVE_INDEX_TTL
            was_healthy = bool(
                DRIVE_INDEX_CACHE.get("checked_monotonic", 0.0) > 0
                and DRIVE_INDEX_CACHE.get("conf_path") == conf_str
                and DRIVE_INDEX_CACHE.get("available")
                and not DRIVE_INDEX_CACHE.get("stale")
            )
            if (
                not force
                and DRIVE_INDEX_CACHE["checked_monotonic"] > 0
                and DRIVE_INDEX_CACHE["conf_path"] == conf_str
                and (now - DRIVE_INDEX_CACHE["checked_monotonic"]) < cache_ttl
            ):
                return _snapshot_drive_cache(refreshing=False)

        rclone_bin = shutil.which("rclone") or ""
        checked_at = datetime.now().strftime("%H:%M:%S")
        result = {
            "checked_at": checked_at,
            "available": False,
            "stale": False,
            "files": [],
            "quota": {"known": False},
            "error": "",
            "rclone_bin": rclone_bin,
            "conf_path": conf_str,
        }

        if not rclone_bin:
            result["error"] = "当前环境未安装 rclone，无法扫描 Google Drive 目录"
        elif not conf_path.is_file():
            result["error"] = "未找到 private/credentials/rclone.conf"
        else:
            conf_text = ""
            try:
                conf_text = conf_path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                pass
            if "[gdrive]" not in conf_text:
                result["error"] = "rclone.conf 中未配置 [gdrive] 远端"
            else:
                # 若上次扫描已知健康，并发拉取 lsjson 与 about 缩短 30%~40% 耗时；
                # 首次或上次失败时先跑 lsjson，避免限流/断网时向 Google 发双倍请求
                quota_future = None
                quota_pool = None
                try:
                    if was_healthy:
                        quota_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="drive-quota")
                        quota_future = quota_pool.submit(probe_drive_quota, rclone_bin, conf_path)
                    proc = subprocess.run(
                        [
                            rclone_bin,
                            "--config", str(conf_path),
                            "lsjson",
                            "--no-mimetype",
                            "--no-modtime",
                            "--files-only",
                            f"gdrive:{drive_dir}",
                        ],
                        stdin=subprocess.DEVNULL,
                        text=True,
                        capture_output=True,
                        timeout=45,
                    )
                    if proc.returncode != 0:
                        err_lines = (proc.stderr or proc.stdout or "").strip().splitlines()
                        tail = err_lines[-1][:140] if err_lines else f"退出码 {proc.returncode}"
                        result["error"] = f"rclone 扫描失败：{tail}"
                    else:
                        raw_list = json.loads(proc.stdout or "[]")
                        files = []
                        for item in raw_list:
                            if not isinstance(item, dict) or item.get("IsDir"):
                                continue
                            name = str(item.get("Name") or "").strip()
                            if not name or name.startswith("."):
                                continue
                            size = int(item.get("Size") or 0)
                            low = name.lower()
                            kind = "weight" if low.endswith((".ninfer", ".gguf")) else (
                                "runtime" if low.endswith((".tar.zst", ".tar.gz", ".tgz")) else "other"
                            )
                            files.append({
                                "name": name,
                                "size": size,
                                "size_gb": format_size_gb(size),
                                "mod_time": str(item.get("ModTime") or ""),
                                "kind": kind,
                                "format": detect_model_format(name),
                            })
                        files.sort(key=lambda x: (0 if x["kind"] == "weight" else 1, -x["size"], x["name"]))
                        if quota_future is not None:
                            try:
                                quota = quota_future.result(timeout=16)
                            except Exception:
                                quota = {"known": False}
                        else:
                            quota = probe_drive_quota(rclone_bin, conf_path)
                        result["available"] = True
                        result["files"] = files
                        result["quota"] = quota
                        try:
                            snap_path.parent.mkdir(parents=True, exist_ok=True)
                            tmp_snap = snap_path.with_suffix(".json.tmp")
                            tmp_snap.write_text(json.dumps({
                                "checked_at": checked_at,
                                "drive_dir": drive_dir,
                                "files": files,
                                "quota": quota,
                            }, ensure_ascii=False), encoding="utf-8")
                            tmp_snap.replace(snap_path)
                        except OSError:
                            pass
                except subprocess.TimeoutExpired:
                    result["error"] = f"扫描 gdrive:{drive_dir} 超时（>45s）"
                except Exception as exc:
                    result["error"] = f"扫描 Drive 异常（{type(exc).__name__}）"
                finally:
                    if quota_pool is not None:
                        quota_pool.shutdown(wait=False)

        # 若本次实时扫描因 Google 公共限流偶发失败，但磁盘存在同目录最近成功快照，则优雅复用并显式标记 stale
        if not result["available"]:
            snap = _read_drive_disk_snapshot(conf_path, snap_path, drive_dir)
            if snap:
                result["available"] = True
                result["stale"] = True
                result["files"] = snap["files"]
                result["quota"] = snap["quota"]
                result["checked_at"] = f"{snap['checked_at']} (快照)".strip()

        with DRIVE_INDEX_LOCK:
            cur_gen = _DRIVE_REFRESH_STATE.get("generation", 0)
            if expected_gen is not None and cur_gen != expected_gen:
                return _snapshot_drive_cache(refreshing=_DRIVE_REFRESH_STATE["refreshing"])
            if DRIVE_INDEX_CACHE.get("conf_path") and DRIVE_INDEX_CACHE.get("conf_path") != conf_str and expected_gen is not None:
                return _snapshot_drive_cache(refreshing=_DRIVE_REFRESH_STATE["refreshing"])
            DRIVE_INDEX_CACHE.update(result)
            DRIVE_INDEX_CACHE["checked_monotonic"] = time.monotonic()
            DRIVE_INDEX_CACHE["generation"] = cur_gen
            return _snapshot_drive_cache(refreshing=False)


def _drive_refresh_worker(private_dir, force, ev, gen):
    try:
        _execute_drive_scan_sync(private_dir, force=force, expected_gen=gen)
    finally:
        with DRIVE_INDEX_LOCK:
            if _DRIVE_REFRESH_STATE.get("event") is ev:
                _DRIVE_REFRESH_STATE["refreshing"] = False
                _DRIVE_REFRESH_STATE["event"] = None
        ev.set()


def scan_drive_files(private_dir, force=False, nonblocking=False):
    """扫描 Google Drive 模型目录（300s 内存缓存 + 磁盘快照兜底 + Singleflight 单飞）。

    - nonblocking=True 且 force=False 时：绝不等待 rclone 或 DRIVE_SCAN_RUN_LOCK，
      始终毫秒级返回当前内存/磁盘快照，并在缓存缺失或过期时派单飞后台线程刷新；
    - nonblocking=False 时：命中有效缓存直接返回；否则单飞合并并发扫描请求并同步等待完成。
    """
    drive_dir = _drive_models_dir(private_dir)
    conf_path = Path(private_dir) / "credentials" / "rclone.conf"
    snap_path = _drive_snapshot_file(private_dir)
    conf_str = f"{conf_path}::{drive_dir}"
    now = time.monotonic()

    if nonblocking and not force:
        with DRIVE_INDEX_LOCK:
            has_cache = DRIVE_INDEX_CACHE["checked_monotonic"] > 0 and DRIVE_INDEX_CACHE["conf_path"] == conf_str
            cache_ttl = DRIVE_INDEX_STALE_TTL if (DRIVE_INDEX_CACHE.get("stale") or not DRIVE_INDEX_CACHE.get("available")) else DRIVE_INDEX_TTL
            is_fresh = has_cache and ((now - DRIVE_INDEX_CACHE["checked_monotonic"]) < cache_ttl)
            if is_fresh:
                return _snapshot_drive_cache(refreshing=_DRIVE_REFRESH_STATE["refreshing"])

            in_flight_same_conf = bool(
                _DRIVE_REFRESH_STATE["refreshing"]
                and _DRIVE_REFRESH_STATE.get("conf_path") == conf_str
            )
            if not has_cache:
                # 首次冷启动或切换 conf_path/drive_dir：仅当无同配置在途扫描时递增代际号，
                # 防止 /api/status 后台轮询把正在执行的 setup_drive_save(force=True) 同步扫描顶废
                if DRIVE_INDEX_CACHE["conf_path"] != conf_str and not in_flight_same_conf:
                    _DRIVE_REFRESH_STATE["generation"] = _DRIVE_REFRESH_STATE.get("generation", 0) + 1
                snap = _read_drive_disk_snapshot(conf_path, snap_path, drive_dir)
                if snap:
                    DRIVE_INDEX_CACHE.update({
                        "checked_monotonic": 0.0,
                        "checked_at": f"{snap['checked_at']} (快照)".strip(),
                        "available": True,
                        "stale": False,
                        "files": snap["files"],
                        "quota": snap["quota"],
                        "error": "",
                        "conf_path": conf_str,
                        "generation": _DRIVE_REFRESH_STATE.get("generation", 0),
                    })
                elif DRIVE_INDEX_CACHE["conf_path"] != conf_str and not in_flight_same_conf:
                    DRIVE_INDEX_CACHE.update({
                        "checked_monotonic": 0.0,
                        "checked_at": "",
                        "available": False,
                        "stale": False,
                        "files": [],
                        "quota": {"known": False},
                        "error": "",
                        "conf_path": conf_str,
                        "generation": _DRIVE_REFRESH_STATE.get("generation", 0),
                    })

            need_spawn = (not _DRIVE_REFRESH_STATE["refreshing"]) or (_DRIVE_REFRESH_STATE.get("conf_path") != conf_str)
            if need_spawn:
                gen = _DRIVE_REFRESH_STATE.get("generation", 0) + 1
                ev = threading.Event()
                _DRIVE_REFRESH_STATE["refreshing"] = True
                _DRIVE_REFRESH_STATE["conf_path"] = conf_str
                _DRIVE_REFRESH_STATE["event"] = ev
                _DRIVE_REFRESH_STATE["generation"] = gen
                try:
                    threading.Thread(
                        target=_drive_refresh_worker,
                        args=(private_dir, True, ev, gen),
                        daemon=True,
                        name="drive-scan-async",
                    ).start()
                except Exception:
                    if _DRIVE_REFRESH_STATE.get("event") is ev:
                        _DRIVE_REFRESH_STATE["refreshing"] = False
                        _DRIVE_REFRESH_STATE["event"] = None
                    ev.set()
                    return _snapshot_drive_cache(refreshing=False)
            return _snapshot_drive_cache(refreshing=True)

    # 同步路径：先无重锁检查内存缓存（避免缓存命中还要在 DRIVE_SCAN_RUN_LOCK 排队）
    wait_event = None
    own_event = None
    own_gen = None
    with DRIVE_INDEX_LOCK:
        has_cache = DRIVE_INDEX_CACHE["checked_monotonic"] > 0 and DRIVE_INDEX_CACHE["conf_path"] == conf_str
        cache_ttl = DRIVE_INDEX_STALE_TTL if (DRIVE_INDEX_CACHE.get("stale") or not DRIVE_INDEX_CACHE.get("available")) else DRIVE_INDEX_TTL
        if not force and has_cache and (now - DRIVE_INDEX_CACHE["checked_monotonic"]) < cache_ttl:
            return _snapshot_drive_cache(refreshing=_DRIVE_REFRESH_STATE["refreshing"])
        # Singleflight：若已有同配置的扫描正在执行，复用本次扫描结果，避免多个 rclone 并发撞限流
        if _DRIVE_REFRESH_STATE["refreshing"] and _DRIVE_REFRESH_STATE["conf_path"] == conf_str and _DRIVE_REFRESH_STATE["event"] is not None:
            wait_event = _DRIVE_REFRESH_STATE["event"]
        else:
            own_gen = _DRIVE_REFRESH_STATE.get("generation", 0) + 1
            own_event = threading.Event()
            _DRIVE_REFRESH_STATE["refreshing"] = True
            _DRIVE_REFRESH_STATE["conf_path"] = conf_str
            _DRIVE_REFRESH_STATE["event"] = own_event
            _DRIVE_REFRESH_STATE["generation"] = own_gen

    if wait_event is not None:
        wait_event.wait(timeout=65.0)
        with DRIVE_INDEX_LOCK:
            return _snapshot_drive_cache(refreshing=_DRIVE_REFRESH_STATE["refreshing"])

    try:
        return _execute_drive_scan_sync(private_dir, force=force, expected_gen=own_gen)
    finally:
        with DRIVE_INDEX_LOCK:
            if _DRIVE_REFRESH_STATE.get("event") is own_event:
                _DRIVE_REFRESH_STATE["refreshing"] = False
                _DRIVE_REFRESH_STATE["event"] = None
        if own_event is not None:
            own_event.set()


def build_drive_models_catalog(private_dir, force=False, nonblocking=False):
    """返回 Drive 实时文件索引 + 仅基于云盘真实存在文件生成的模型列表（云盘未连或空目录绝不硬塞内置模型）。"""
    drive_dir = _drive_models_dir(private_dir)
    if nonblocking:
        try:
            scan = scan_drive_files(private_dir, force=force, nonblocking=True)
        except TypeError:
            scan = scan_drive_files(private_dir, force=force)
    else:
        scan = scan_drive_files(private_dir, force=force)
    files_by_name = {f["name"]: f for f in (scan.get("files") or [])}

    models = []
    # 仅当用户云盘确实存有对应权重文件时，才按内置双文件元数据组装展示；未配云盘或无文件时保持绝对干净
    if scan.get("available") and files_by_name:
        for bm in BUILTIN_MODELS:
            if any(asset["name"] in files_by_name for asset in bm["assets"]):
                models.append(enrich_model_with_drive(bm, files_by_name))

    for f in (scan.get("files") or []):
        if f["kind"] != "weight" or f["name"] in BUILTIN_ASSET_NAMES:
            continue
        if "mmproj" in f["name"].lower() or is_sharded_gguf(f["name"]):
            continue
        if not validate_safe_basename(f["name"]) or int(f["size"] or 0) <= 0:
            continue
        fmt = f["format"]
        engine = infer_engine(fmt, f["name"])
        custom_model = {
            "id": "drive-" + slugify_model_id(f["name"]),
            "name": f["name"],
            "model_id": slugify_model_id(f["name"]),
            "format": fmt,
            "engine": engine,
            "repo": "",
            "file": f["name"],
            "size_bytes": f["size"],
            "max_context": 32768 if fmt == "gguf" else 262144,
            "assets": [
                {
                    "role": "model",
                    "name": f["name"],
                    "remote_path": f["name"],
                    "size": f["size"],
                    "sha256": "",
                    "repo": "",
                }
            ],
            "builtin": False,
            "note": f"来自 Google Drive（gdrive:{drive_dir}，{f['size_gb']} GiB）",
        }
        models.append(enrich_model_with_drive(custom_model, files_by_name))

    runtimes = [f for f in (scan.get("files") or []) if f["kind"] == "runtime"]
    return {
        "available": bool(scan.get("available")),
        "stale": bool(scan.get("stale")),
        "refreshing": bool(scan.get("refreshing")),
        "drive_dir": drive_dir,
        "checked_at": scan.get("checked_at", ""),
        "error": scan.get("error", ""),
        "quota": scan.get("quota") or {"known": False},
        "files": scan.get("files") or [],
        "files_by_name": files_by_name,
        "runtimes": runtimes,
        "models": models,
    }


def _hf_get_json(url, timeout=12):
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "colab-console/5.0 (public-catalog)",
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="ignore"))


def search_hf_models(query, fmt="all", limit=15, drive_files_by_name=None):
    """公开搜索 Hugging Face 仓库，仅暴露 .ninfer/.gguf，门控模型明确提示不支持。"""
    q = (query or "").strip()
    if not q:
        return {"ok": True, "query": "", "items": [], "msg": "请输入模型关键词（如 Qwen、DeepSeek、ninfer、GGUF）"}
    fmt = (fmt or "all").lower()
    if fmt not in ("all", "ninfer", "gguf"):
        fmt = "all"
    limit = max(1, min(30, int(limit or 15)))
    drive_map = drive_files_by_name or {}

    fetch_limit = min(40, max(limit * 2, 20))
    params = urllib.parse.urlencode({
        "search": q,
        "limit": str(fetch_limit),
        "sort": "downloads",
        "direction": "-1",
        "full": "true",
    })
    url = f"{HF_API_BASE}/api/models?{params}"
    try:
        raw_items = _hf_get_json(url, timeout=14)
    except urllib.error.HTTPError as exc:
        return {"ok": False, "query": q, "items": [], "msg": f"Hugging Face 搜索接口返回 HTTP {exc.code}"}
    except Exception as exc:
        return {"ok": False, "query": q, "items": [], "msg": f"连接 Hugging Face 失败（{type(exc).__name__}）"}

    if not isinstance(raw_items, list):
        return {"ok": False, "query": q, "items": [], "msg": "Hugging Face 返回格式异常"}

    usable_results = []
    unusable_results = []
    for repo in raw_items:
        if not isinstance(repo, dict):
            continue
        repo_id = str(repo.get("id") or repo.get("modelId") or "").strip()
        if not repo_id or not HF_REPO_RE.match(repo_id):
            continue
        is_gated = bool(repo.get("gated"))
        is_private = bool(repo.get("private"))
        siblings = repo.get("siblings") or []
        weight_files = []
        single_weight_files = []
        for s in siblings:
            if not isinstance(s, dict):
                continue
            rname = str(s.get("rfilename") or "").strip()
            f_fmt = detect_model_format(rname)
            if not f_fmt:
                continue
            if fmt != "all" and f_fmt != fmt:
                continue
            if "mmproj" in rname.lower():
                continue
            weight_files.append((rname, f_fmt))
            if not is_sharded_gguf(Path(rname).name):
                single_weight_files.append((rname, f_fmt))

        formats = sorted({f_fmt for _, f_fmt in weight_files})
        drive_hits = sum(1 for rname, _ in weight_files if Path(rname).name in drive_map)

        if is_gated or is_private:
            blocked = True
            usable = False
            reason = "受限/门控模型，暂不支持（需登录或同意协议）"
        elif not weight_files:
            blocked = True
            usable = False
            reason = "无 .gguf/.ninfer 权重（暂不支持原始 safetensors）"
        elif not single_weight_files:
            blocked = True
            usable = False
            reason = "仅含多分片权重，暂不支持单机直接加载"
        else:
            blocked = False
            usable = True
            reason = ""

        item = {
            "repo": repo_id,
            "downloads": int(repo.get("downloads") or 0),
            "likes": int(repo.get("likes") or 0),
            "gated": is_gated,
            "private": is_private,
            "usable": usable,
            "blocked": blocked,
            "blocked_reason": reason,
            "unusable_reason": reason,
            "formats": formats,
            "file_count": len(weight_files),
            "usable_file_count": len(single_weight_files),
            "drive_hits": drive_hits,
        }
        if usable:
            usable_results.append(item)
        else:
            unusable_results.append(item)

    usable_results.sort(key=lambda x: (0 if x["drive_hits"] > 0 else 1, -x["downloads"]))
    unusable_results.sort(key=lambda x: (0 if x["repo"].lower() == q.lower() else 1, -x["downloads"]))
    # 可用仓库优先排在前面，并保留适量不可用仓库（置灰标明不可用原因）方便用户明确辨识
    max_unusable = min(5, max(0, limit - len(usable_results))) if usable_results else min(limit, len(unusable_results))
    if usable_results and len(usable_results) >= limit and unusable_results:
        # 即使可用数已满，若存在精确匹配或热门不可用仓库也保留最多 2 个放末尾对照
        results = usable_results[: max(1, limit - 2)] + unusable_results[:2]
    else:
        results = usable_results[:limit] + unusable_results[:max_unusable]

    usable_cnt = sum(1 for r in results if r["usable"])
    unusable_cnt = len(results) - usable_cnt
    if usable_cnt and unusable_cnt:
        msg = f"找到 {usable_cnt} 个可用仓库，{unusable_cnt} 个不可用仓库已置灰禁选"
    elif usable_cnt:
        msg = f"找到 {usable_cnt} 个可用公开仓库"
    elif unusable_cnt:
        msg = f"找到 {unusable_cnt} 个仓库但均不可用（已置灰标明原因，建议加 GGUF 关键词重试）"
    else:
        msg = "未找到匹配的 Hugging Face 模型仓库"
    return {"ok": True, "query": q, "items": results, "msg": msg}


def list_hf_model_files(repo_id, drive_files_by_name=None):
    """展开指定 HF 仓库的 .ninfer / .gguf 文件，计算精确体积、所需显存、兼容机型与 Drive 复用态。"""
    repo = (repo_id or "").strip()
    if not HF_REPO_RE.match(repo):
        return {"ok": False, "repo": repo, "files": [], "msg": "仓库名格式无效（应为 owner/repo）"}

    drive_map = drive_files_by_name or {}
    try:
        meta = _hf_get_json(f"{HF_API_BASE}/api/models/{repo}", timeout=12)
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            return {"ok": False, "repo": repo, "gated": True, "files": [], "msg": "受限/门控或私有仓库，首期仅支持公开免登录模型"}
        if exc.code == 404:
            return {"ok": False, "repo": repo, "files": [], "msg": f"未找到 Hugging Face 仓库：{repo}"}
        return {"ok": False, "repo": repo, "files": [], "msg": f"读取仓库信息失败（HTTP {exc.code}）"}
    except Exception as exc:
        return {"ok": False, "repo": repo, "files": [], "msg": f"连接 Hugging Face 失败（{type(exc).__name__}）"}

    if bool(meta.get("gated")) or bool(meta.get("private")):
        return {
            "ok": False,
            "repo": repo,
            "gated": True,
            "files": [],
            "msg": "该仓库为受限/门控模型（需同意协议或登录），首期暂不支持",
        }

    try:
        tree = _hf_get_json(f"{HF_API_BASE}/api/models/{repo}/tree/main?recursive=true", timeout=15)
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            return {"ok": False, "repo": repo, "gated": True, "files": [], "msg": "该仓库受访问限制，首期仅支持公开免登录模型"}
        return {"ok": False, "repo": repo, "files": [], "msg": f"读取仓库文件列表失败（HTTP {exc.code}）"}
    except Exception as exc:
        return {"ok": False, "repo": repo, "files": [], "msg": f"读取仓库文件列表失败（{type(exc).__name__}）"}

    if not isinstance(tree, list):
        return {"ok": False, "repo": repo, "files": [], "msg": "仓库文件树返回格式异常"}

    entries = []
    for node in tree:
        if not isinstance(node, dict) or node.get("type") != "file":
            continue
        rpath = validate_safe_remote_path(node.get("path"))
        if not rpath:
            continue
        fname = Path(rpath).name
        fmt = detect_model_format(fname)
        if not fmt or "mmproj" in fname.lower():
            continue
        lfs = node.get("lfs") if isinstance(node.get("lfs"), dict) else {}
        size = int(lfs.get("size") or node.get("size") or 0)
        if size <= 0:
            continue
        sha256 = str(lfs.get("oid") or "").strip().lower()
        if not re.fullmatch(r"[0-9a-f]{64}", sha256):
            sha256 = ""

        _put_cached_hf_asset_meta(repo, rpath, size, sha256)

        is_sharded = is_sharded_gguf(fname)
        engine = infer_engine(fmt, fname)
        min_vram = estimate_min_vram_gb(size, fmt)
        compat = get_compatible_gpus(engine, min_vram)
        asset = {
            "role": "model",
            "name": fname,
            "remote_path": rpath,
            "size": size,
            "sha256": sha256,
            "repo": repo,
        }
        d_status, d_entry = check_asset_drive_status(asset, drive_map)
        drive_label = {
            "hit": "Drive 已缓存 · 秒级复用",
            "size_mismatch": "Drive 同名文件大小不一致 · 将重下修复",
            "miss": "Drive 未缓存 · 首次从 HF 下载",
        }[d_status]

        if is_sharded:
            usable = False
            unusable_reason = "多分片权重，暂不支持单机直接加载"
        elif not compat:
            usable = False
            unusable_reason = f"需 ≥{min_vram}G 显存，超出最大显卡 96G"
        else:
            usable = True
            unusable_reason = ""

        entries.append({
            "id": f"hf-{slugify_model_id(repo)}-{slugify_model_id(fname)}",
            "name": f"{repo.split('/')[-1]} / {fname}",
            "model_id": slugify_model_id(fname),
            "source": "hf",
            "repo": repo,
            "file": fname,
            "remote_path": rpath,
            "format": fmt,
            "engine": engine,
            "size_bytes": size,
            "size_gb": format_size_gb(size),
            "min_vram_gb": min_vram,
            "compatible_gpus": compat,
            "usable": usable,
            "unusable_reason": unusable_reason,
            "drive_status": d_status,
            "drive_label": drive_label,
            "drive_size": int(d_entry.get("size") or 0) if d_entry else 0,
            "sharded": is_sharded,
            "assets": [asset],
            "max_context": 32768 if fmt == "gguf" else 262144,
        })

    entries.sort(key=lambda x: (0 if x["usable"] else 1, 0 if x["drive_status"] == "hit" else 1, x["size_bytes"]))
    usable_f = sum(1 for x in entries if x["usable"])
    unusable_f = len(entries) - usable_f
    msg = (
        f"共 {usable_f} 个可用权重" + (f"（另有 {unusable_f} 个不可用已置灰）" if unusable_f else "")
        if entries
        else "该仓库未包含 .ninfer 或 .gguf 文件（暂不支持原始 safetensors）"
    )
    return {"ok": True, "repo": repo, "gated": False, "files": entries, "msg": msg}


def evaluate_strict_match(selected_model, gpu_pool, drive_files_by_name=None, strict=False, verify_remote_hf=False):
    """严格不降级匹配引擎：校验当前首选模型与已勾选机型池的逐项兼容性。"""
    model = normalize_selected_model(
        selected_model,
        drive_files_by_name,
        strict=strict,
        verify_remote_hf=verify_remote_hf,
    )
    pool = [g for g in (gpu_pool or []) if g in GPU_BY_ID]
    seen = set()
    ordered_pool = []
    for g in pool:
        if g not in seen:
            seen.add(g)
            ordered_pool.append(g)

    if model is None:
        matrix = [
            {
                "id": gpu["id"],
                "label": gpu["label"],
                "short": gpu["short"],
                "vram_gb": gpu["vram_gb"],
                "api_gpu": gpu["api_gpu"],
                "high_mem": gpu["high_mem"],
                "session": gpu["session"],
                "note": gpu["note"],
                "compatible": True,
                "selected": gpu["id"] in seen,
                "headroom_gb": gpu["vram_gb"],
                "engine": "",
                "reason": "请先在左侧选择模型，系统将自动校验显存与引擎兼容性",
            }
            for gpu in GPU_CATALOG
        ]
        return {
            "valid": False,
            "unselected": True,
            "errors": ["请先在左侧选择想运行的模型（连接 Google Drive 云盘或搜索 Hugging Face）"],
            "model": None,
            "gpu_pool": ordered_pool,
            "recommended_gpus": [],
            "gpu_matrix": matrix,
            "rate_limit_note": "",
        }

    engine = model["engine"]
    min_vram = int(model["min_vram_gb"])
    matrix = []
    compatible_ids = []
    incompatible_selected = []

    for gpu in GPU_CATALOG:
        gid = gpu["id"]
        vram = gpu["vram_gb"]
        is_selected = gid in seen
        engine_ok = engine in gpu["engines"]
        vram_ok = vram >= min_vram
        compat = engine_ok and vram_ok
        headroom = vram - min_vram

        if not engine_ok:
            if engine == "ninfer":
                reason = "引擎不兼容：该权重为 G4 专用 NInfer，仅支持 G4"
            else:
                reason = f"引擎不兼容：{gpu['short']} 仅支持 .gguf（llama.cpp），不支持 .{model['format']}"
        elif not vram_ok:
            reason = f"显存不足：模型需 ≥ {min_vram} GB，{gpu['short']} 仅 {vram} GB（严格模式不降级）"
        else:
            reason = f"兼容 · 预计显存余量约 {headroom} GB · {engine}"

        if compat:
            compatible_ids.append(gid)
        if is_selected and not compat:
            incompatible_selected.append(f"{gpu['label']}（{reason}）")

        matrix.append({
            "id": gid,
            "label": gpu["label"],
            "short": gpu["short"],
            "vram_gb": vram,
            "api_gpu": gpu["api_gpu"],
            "high_mem": gpu["high_mem"],
            "session": gpu["session"],
            "note": gpu["note"],
            "compatible": compat,
            "selected": is_selected,
            "headroom_gb": headroom if compat else 0,
            "engine": engine if compat else "",
            "reason": reason,
        })

    errors = []
    if int(model.get("size_bytes") or 0) <= 0:
        errors.append("模型缺少精确字节大小，无法进行严格显存校验")
    if any(is_sharded_gguf(a.get("name")) for a in (model.get("assets") or [])):
        errors.append("暂不支持多文件分片 GGUF，请选择单文件量化权重")
    if not compatible_ids:
        errors.append(f"当前模型需要 {min_vram} GB 显存（引擎 {engine}），超出所有可用 Colab GPU 规格")
    if not ordered_pool:
        errors.append("请至少勾选 1 种兼容的目标 GPU 机型")
    if incompatible_selected:
        errors.append("已勾选不兼容机型（严格不降级）：" + "；".join(incompatible_selected))

    rate_limit_note = ""
    if len(ordered_pool) >= 3:
        rate_limit_note = (
            f"已选 {len(ordered_pool)} 种机型：将按优先级每批最多 2 路错峰轮转，"
            "严格贴合 Colab API 每分钟 2 次创建配额避免 429 限流。"
        )

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "model": model,
        "gpu_pool": ordered_pool,
        "recommended_gpus": compatible_ids,
        "gpu_matrix": matrix,
        "rate_limit_note": rate_limit_note,
    }


def recommend_models_for_gpus(gpu_pool, available_models):
    """给定当前机型池，筛选能够严格满足全部已选机型的可用模型（Drive 已缓存优先）。"""
    pool = [g for g in (gpu_pool or []) if g in GPU_BY_ID]
    if not pool:
        return list(available_models or [])
    matched = []
    for m in (available_models or []):
        compat = set(m.get("compatible_gpus") or [])
        if all(g in compat for g in pool):
            matched.append(m)
    matched.sort(key=lambda x: (0 if x.get("drive_status") == "hit" else 1, -int(x.get("size_bytes") or 0)))
    return matched


def build_deploy_spec(gpu_id, cfg, drive_files_by_name=None):
    """为即将部署的指定 GPU 实例生成标准化 deploy-spec.json 内容。"""
    gpu = GPU_BY_ID.get(gpu_id)
    if not gpu:
        raise ValueError(f"未知机型：{gpu_id}")
    model = normalize_selected_model((cfg or {}).get("selectedModel"), drive_files_by_name, strict=True)
    match = evaluate_strict_match(model, [gpu_id], drive_files_by_name, strict=True)
    if not match["valid"]:
        raise ValueError("；".join(match["errors"]))
    drive_dir = sanitize_drive_models_dir((cfg or {}).get("driveModelsDir")) or _drive_models_dir()
    return {
        "schema_version": 1,
        "gpu_id": gpu_id,
        "gpu_label": gpu["label"],
        "vram_gb": gpu["vram_gb"],
        "session": gpu["session"],
        "engine": model["engine"],
        "format": model["format"],
        "model_id": model["model_id"],
        "model_name": model["name"],
        "repo": model.get("repo") or "",
        "max_context": int(model.get("max_context") or 32768),
        "auto_cache_drive": bool((cfg or {}).get("autoCacheDrive", True)),
        "drive_models_dir": drive_dir,
        "assets": model["assets"],
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }
