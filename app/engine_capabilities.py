#!/usr/bin/env python3
"""引擎能力契约索引、零下载 HTTP Range 文件头探针与三态可用性分级（纯 Python 标准库）。

核心职责：
1. 读取 app/engine_capabilities.json（由 scripts/sync_engine_capabilities.py 从上游同步），
   为 vLLM-Omni（Diffusers Pipeline _class_name）与 sd.cpp（官方 Recipe 必选槽位与默认值）提供权威查询。
2. 提供零整包下载的 HTTP Range 64KB 文件头探针：
   - probe_safetensors_header：仅读 8 字节长度 + 前 64KB JSON Header，精准识别完整 Checkpoint / 裸 DiT / LoRA / VAE / Text Encoder；
   - probe_gguf_header：仅读前 64KB GGUF 二进制头，提取 general.architecture 与 general.type。
3. 提供统一三态可用性分级（ready / needs_action / unsupported）与结构化原因码，供后端搜索、文件展开、
   严格校验、前端三态分组展示共享同一事实源。
"""

import ipaddress
import json
import os
import re
import socket
import struct
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
CAPABILITIES_PATH = APP_DIR / "engine_capabilities.json"
HF_RESOLVE_BASE = os.environ.get("COLAB_HF_API_BASE", "https://huggingface.co").rstrip("/")

HEADER_PROBE_TTL_SEC = 600.0
HEADER_PROBE_MAX_CACHE = 512
MAX_SAFETENSORS_HEADER_BYTES = 4 * 1024 * 1024
FULL_SAFETENSORS_HEADER_MAX_BYTES = 512 * 1024
RANGE_READ_WINDOW_BYTES = 65536
_HF_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,100}/[A-Za-z0-9][A-Za-z0-9._-]{0,100}$")

_CAP_LOCK = threading.Lock()
_CAP_CACHE = None

_PROBE_LOCK = threading.Lock()
_PROBE_CACHE = {}

# 标准三态可用性定义：
# - ready: 🟢 可一键部署（协议匹配 + 组件齐全 + 有兼容显卡）
# - needs_action: 🟡 需补条件（缺 HF_TOKEN / 缺伴生组件 / 旧配置待升级 / 显存超出当前已选显卡）
# - unsupported: 🔴 不可部署（LoRA/插件 / 引擎暂不支持的 Pipeline / 原始未量化 LLM / 多分片 / 超 96G）
REASON_META = {
    "READY": {
        "availability": "ready",
        "category": "可一键部署",
        "action_hint": "点击即可选用并自动匹配兼容显卡",
    },
    "GATED_NO_TOKEN": {
        "availability": "needs_action",
        "category": "需 HF_TOKEN",
        "action_hint": "在「账号与云盘」填写 HF_TOKEN 并在 Hugging Face 同意协议后即可解锁",
    },
    "MISSING_COMPANION_IN_REPO": {
        "availability": "needs_action",
        "category": "缺伴生组件",
        "action_hint": "请搜索带全套组件的 Comfy-Org 仓库，或选用含 model_index.json 的官方 Diffusers 仓库",
    },
    "LEGACY_CONFIG_NEEDS_UPGRADE": {
        "availability": "needs_action",
        "category": "旧配置待升级",
        "action_hint": "请重新选择带「全套组件」的新条目，或点击「一键自动升级为全套组件」补齐缺失组件",
    },
    "VRAM_NEED_HIGHER_GPU": {
        "availability": "needs_action",
        "category": "需更高显存机型",
        "action_hint": "请勾选上方标注的兼容高显存显卡（如 A100 80G / H100 / G4）",
    },
    "LORA_OR_ADAPTER": {
        "availability": "unsupported",
        "category": "LoRA / 插件权重",
        "action_hint": "补丁或辅助插件不能独立启动推理服务，请搜索对应的基础模型仓库",
    },
    "UNSUPPORTED_PIPELINE": {
        "availability": "unsupported",
        "category": "Pipeline 暂不支持",
        "action_hint": "当前锁定版 vLLM-Omni 暂未支持该 Diffusers Pipeline，建议换主流 Diffusers 仓或 sd.cpp 仓",
    },
    "RAW_TRANSFORMERS_WEIGHTS": {
        "availability": "unsupported",
        "category": "未量化原始权重",
        "action_hint": "文本/视觉对话模型需量化权重，请加关键词 GGUF 或 NInfer 搜索对应量化仓库",
    },
    "SHARDED_WEIGHTS": {
        "availability": "unsupported",
        "category": "多分片权重",
        "action_hint": "当前单机引擎暂不支持直接加载多分片权重，请选用单文件量化或官方 Diffusers 仓",
    },
    "EXCEEDS_MAX_VRAM": {
        "availability": "unsupported",
        "category": "超出最大显卡 96G",
        "action_hint": "模型体积超出 Colab 单卡最大显存（96G），请选择更低比特量化版本",
    },
    "NO_DEPLOYABLE_WEIGHTS": {
        "availability": "unsupported",
        "category": "无可部署权重",
        "action_hint": "仓库中未发现受支持的 .gguf / .ninfer / Diffusers / sd.cpp 权重文件",
    },
}

# 常见 Diffusers 通用基础别名（即使上游 registry 命名略有后缀差异也能无损映射）
_PIPELINE_COMPAT_ALIASES = {
    "DiffusionPipeline": "",  # 过于泛化，不视作明确支持，需看具体子类或组件
    "WanImageToVideoPipeline": "WanImageToVideoPipeline",
    "WanPipeline": "WanPipeline",
    "Wan22Pipeline": "WanPipeline",
    "FluxPipeline": "FluxPipeline",
    "FluxKontextPipeline": "FluxKontextPipeline",
    "StableDiffusionXLPipeline": "StableDiffusionXLPipeline",
    "StableDiffusion3Pipeline": "StableDiffusion3Pipeline",
    "LTXPipeline": "LTX2Pipeline",
}

_GGUF_SCALAR_SIZES = {
    0: 1,   # UINT8
    1: 1,   # INT8
    2: 2,   # UINT16
    3: 2,   # INT16
    4: 4,   # UINT32
    5: 4,   # INT32
    6: 4,   # FLOAT32
    7: 1,   # BOOL
    10: 8,  # UINT64
    11: 8,  # INT64
    12: 8,  # FLOAT64
}


def build_availability_meta(reason_code: str, custom_reason: str = "", custom_hint: str = "") -> dict:
    """构造标准三态可用性字段，供仓库搜索、文件展开与严格校验统一复用。"""
    code = reason_code if reason_code in REASON_META else "NO_DEPLOYABLE_WEIGHTS"
    base = REASON_META[code]
    return {
        "availability": base["availability"],
        "reason_code": code,
        "reason_category": base["category"],
        "action_hint": custom_hint or base["action_hint"],
        "reason_detail": custom_reason or base["category"],
    }


def load_capabilities(path: Path = None) -> dict:
    """加载引擎能力清单（带进程内只读缓存，缺失时安全回退空结构）。"""
    global _CAP_CACHE
    target = Path(path) if path is not None else CAPABILITIES_PATH
    if path is None:
        with _CAP_LOCK:
            if _CAP_CACHE is not None:
                return _CAP_CACHE
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raw = {}
    except (OSError, json.JSONDecodeError, ValueError):
        raw = {}

    omni = raw.get("vllm_omni") if isinstance(raw.get("vllm_omni"), dict) else {}
    sd = raw.get("sd_cpp") if isinstance(raw.get("sd_cpp"), dict) else {}
    pipelines = {str(p).strip() for p in (omni.get("supported_pipelines") or []) if str(p).strip()}
    pipelines_lower = {p.lower(): p for p in pipelines}
    architectures = {str(a).strip() for a in (omni.get("supported_architectures") or []) if str(a).strip()}
    recipes = [r for r in (sd.get("recipes") or []) if isinstance(r, dict) and r.get("id")]

    parsed = {
        "synced_at": str(raw.get("synced_at") or ""),
        "vllm_omni_pipelines": pipelines,
        "vllm_omni_pipelines_lower": pipelines_lower,
        "vllm_omni_architectures": architectures,
        "sd_recipes": recipes,
    }
    if path is None:
        with _CAP_LOCK:
            _CAP_CACHE = parsed
    return parsed


def clear_header_probe_cache():
    with _PROBE_LOCK:
        _PROBE_CACHE.clear()


def is_vllm_omni_pipeline_supported(pipeline_class_name: str, capabilities: dict = None):
    """核验 Diffusers Pipeline `_class_name` 是否在当前 vLLM-Omni 官方支持列表中。"""
    name = str(pipeline_class_name or "").strip()
    if not name:
        return False, ""
    if name in _PIPELINE_COMPAT_ALIASES and not _PIPELINE_COMPAT_ALIASES[name]:
        return False, ""
    caps = capabilities if capabilities is not None else load_capabilities()
    if name in caps["vllm_omni_pipelines"]:
        return True, name
    mapped = caps["vllm_omni_pipelines_lower"].get(name.lower())
    if mapped:
        return True, mapped
    alias = _PIPELINE_COMPAT_ALIASES.get(name)
    if alias and alias in caps["vllm_omni_pipelines"]:
        return True, alias
    return False, name


def extract_diffusers_pipeline_class(repo_meta: dict) -> str:
    """从 HF `/api/models/{repo}` 元数据中零额外请求提取 Diffusers `_class_name`。"""
    if not isinstance(repo_meta, dict):
        return ""
    cfg = repo_meta.get("config")
    if isinstance(cfg, dict):
        diff_cfg = cfg.get("diffusers")
        if isinstance(diff_cfg, dict):
            cls = str(diff_cfg.get("_class_name") or "").strip()
            if cls:
                return cls
    tags = repo_meta.get("tags")
    if isinstance(tags, (list, tuple)):
        for t in tags:
            s = str(t or "").strip()
            if s.lower().startswith("diffusers:") and len(s) > 10:
                return s.split(":", 1)[1].strip()
    return ""


_STOP_RECIPE_TOKENS = frozenset({
    "comfy", "org", "ai", "gguf", "fp8", "bf16", "fp16", "fp32", "int8", "int4",
    "w4a8", "pruned", "diffusers", "safetensors", "models", "model",
})
_GENERIC_RECIPE_TOKENS = frozenset({
    "image", "images", "video", "photo", "sd", "diffusion", "gen", "text",
    "base", "dev", "raw", "turbo", "lite", "pro", "ultra", "fast", "mini",
    "max", "large", "medium", "small", "edit", "checkpoint", "unet", "dit",
    "v1", "v2", "v3", "preview", "design", "flow", "hd", "lens", "pid",
    "flash", "canny", "depth", "fill", "kontext", "inpainting", "controlnet",
    "layered", "radiance", "klein", "4b", "9b", "14b", "7b", "3b", "5b",
})
# 当前模型编排器能够采集并映射到 sd-server 参数的核心资产槽位集合
_TRACKED_SD_SLOTS = frozenset({
    "model", "diffusion_model", "clip_l", "clip_g", "t5xxl", "llm", "vae", "tae",
})


def _norm_tokens(text: str, keep_single: bool = False) -> list:
    raw = re.split(r"[^a-z0-9]+", str(text or "").lower())
    min_len = 1 if keep_single else 2
    return [t for t in raw if len(t) >= min_len and t not in _STOP_RECIPE_TOKENS]


def _compact_alnum(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(text or "").lower())


def _contains_phrase_boundary(haystack: str, phrase: str) -> bool:
    if not haystack or not phrase:
        return False
    parts = [p for p in re.split(r"[^a-z0-9]+", phrase.lower()) if p]
    if not parts:
        return False
    pat = r"(?<![a-z0-9])" + r"[^a-z0-9]*".join(re.escape(p) for p in parts) + r"(?![a-z0-9])"
    return bool(re.search(pat, haystack.lower()))


def match_sd_recipe(repo_id: str, filename: str = "", capabilities: dict = None):
    """按仓库与文件名精准匹配 stable-diffusion.cpp 官方 Recipe（杜绝单泛词误杀）。"""
    caps = capabilities if capabilities is not None else load_capabilities()
    recipes = caps.get("sd_recipes") or []
    if not recipes:
        return None
    repo_low = str(repo_id or "").strip().lower()
    repo_tail = repo_low.rsplit("/", 1)[-1] if repo_low else ""
    file_low = Path(str(filename or "")).stem.lower()
    combined_text = f"{repo_tail} {file_low}".strip()
    combined_tokens_all = set(_norm_tokens(repo_tail, keep_single=True) + _norm_tokens(file_low, keep_single=True))
    combined_compact = _compact_alnum(repo_tail) + " " + _compact_alnum(file_low)

    best = None
    best_score = 0
    for rec in recipes:
        score = 0
        rec_repo = str(rec.get("repo") or "").strip().lower()
        rec_repo_tail = rec_repo.rsplit("/", 1)[-1] if rec_repo else ""
        rid = str(rec.get("id") or "").strip().lower()

        # 1. 精确仓库匹配（最高置信度）
        if rec_repo and repo_low == rec_repo:
            score += 500
        elif rec_repo_tail and repo_tail and (
            rec_repo_tail == repo_tail
            or (_compact_alnum(rec_repo_tail) and _compact_alnum(rec_repo_tail) == _compact_alnum(repo_tail))
        ):
            score += 350

        # 2. Recipe ID 短语或复合词根匹配（严禁仅凭单个泛词如 image/lens/pid 命中）
        rid_parts = [t for t in _norm_tokens(rid, keep_single=True) if t not in ("checkpoint", "raw")]
        rid_distinctive = [t for t in rid_parts if t not in _GENERIC_RECIPE_TOKENS]
        rid_has_specific_phrase = (
            (len(rid_parts) >= 2 and any(len(t) >= 2 for t in rid_parts) and (bool(rid_distinctive) or len(rid_parts[0]) == 1))
            or (len(rid_parts) == 1 and len(rid_parts[0]) >= 5 and rid_parts[0] not in _GENERIC_RECIPE_TOKENS)
        )
        if rid_has_specific_phrase and _contains_phrase_boundary(combined_text, rid):
            score += 180 + len(rid_parts) * 20
        elif len(rid_parts) >= 2 and all(t in combined_tokens_all for t in rid_parts) and (
            len(rid_distinctive) >= 2
            or (len(rid_distinctive) == 1 and len(rid_distinctive[0]) >= 5)
            or (len(rid_parts[0]) == 1 and rid_parts[0].isalpha() and _contains_phrase_boundary(combined_text, f"{rid_parts[0]}-{rid_parts[1]}"))
        ):
            score += 140 + len(rid_parts) * 15
        elif rec_repo_tail:
            tail_parts = _norm_tokens(rec_repo_tail, keep_single=True)
            tail_distinctive = [t for t in tail_parts if t not in _GENERIC_RECIPE_TOKENS]
            if (
                len(tail_parts) >= 2
                and all(t in combined_tokens_all for t in tail_parts)
                and (len(tail_distinctive) >= 2 or (len(tail_distinctive) == 1 and len(tail_distinctive[0]) >= 5))
            ):
                score += 130 + len(tail_parts) * 15
            elif (
                len(tail_parts) == 1
                and len(tail_parts[0]) >= 6
                and tail_parts[0] not in _GENERIC_RECIPE_TOKENS
                and tail_parts[0] in combined_tokens_all
            ):
                score += 130

        # 避免 flux1-dev 仅靠 compact 失配：例如 flux1 -> flux.1
        if score == 0 and rid_parts and len(rid_parts) >= 2 and rid_distinctive:
            rid_compact = _compact_alnum(rid)
            if len(rid_compact) >= 7 and rid_compact in combined_compact:
                score += 160

        # 避免普通文本生成误匹配 -edit / -canny / -depth / -fill / -kontext / -inpainting / -controlnet 特化 Recipe
        for suffix in ("-edit", "-canny", "-depth", "-fill", "-kontext", "-inpainting", "-controlnet"):
            word = suffix.strip("-")
            if suffix in rid and word not in file_low and word not in repo_tail:
                score -= 100

        if score > best_score:
            best_score = score
            best = rec

    return best if best_score >= 130 else None


def check_sd_recipe_slots(recipe: dict, present_roles: set) -> list:
    """核验当前已备资产角色是否满足 sd.cpp Recipe 声明的核心必选槽位，返回缺失槽位列表。"""
    if not isinstance(recipe, dict):
        return []
    roles = {str(r or "").strip().lower() for r in (present_roles or ()) if str(r or "").strip()}
    # 角色兼容别名（如 clip -> clip_l, t5 -> t5xxl, diffusion_model -> model）
    if "clip" in roles:
        roles.add("clip_l")
    if "t5" in roles:
        roles.add("t5xxl")
    if "diffusion_model" in roles:
        roles.add("model")

    missing = []
    for req in (recipe.get("required_slots") or []):
        req_low = str(req or "").strip().lower()
        if req_low not in _TRACKED_SD_SLOTS:
            continue
        if req_low not in roles:
            missing.append(req_low)
    for any_group in (recipe.get("required_any") or []):
        tracked_opts = [str(opt or "").strip().lower() for opt in (any_group or []) if str(opt or "").strip().lower() in _TRACKED_SD_SLOTS]
        if tracked_opts and not any(opt in roles for opt in tracked_opts):
            missing.append("/".join(tracked_opts))
    return missing


def classify_safetensors_keys(keys, metadata=None, truncated: bool = False) -> str:
    """根据 safetensors 头部张量名列表与 __metadata__ 精准判断权重类型（零整文件下载）。"""
    key_list = [str(k) for k in (keys or ()) if k and k != "__metadata__"]
    meta = metadata if isinstance(metadata, dict) else {}
    low_keys = [k.lower() for k in key_list]

    # 1. LoRA / LyCORIS 补丁识别
    lora_hits = sum(
        1 for k in low_keys
        if ("lora_up" in k or "lora_down" in k or ".lora_a." in k or ".lora_b." in k or "lokr_" in k or "hada_" in k or "lora_te" in k)
    )
    if lora_hits >= 2 and lora_hits >= max(2, len(low_keys) // 4):
        return "lora"

    # 2. 完整传统 SD1.5 / SD2.1 / SDXL Checkpoint（UNet + VAE + Text Encoder 同文件打包）
    has_unet = any(
        k.startswith(("model.diffusion_model.", "unet.")) or ".diffusion_model." in k
        for k in low_keys
    )
    has_vae = any(
        k.startswith(("first_stage_model.", "vae."))
        for k in low_keys
    )
    has_cond = any(
        k.startswith(("cond_stage_model.", "conditioner.", "text_encoder"))
        for k in low_keys
    )
    if has_unet and has_vae and has_cond:
        return "standalone_checkpoint"

    # 若 Header 被截断，且已见到传统单文件 Checkpoint 常见的 UNet/VAE/Conditioner 前缀，
    # 绝不能因未扫到后半段键而误判为裸 DiT 或纯文本编码器（会导致大型 SDXL 被置灰或隐藏）
    if truncated and (has_unet or has_cond or has_vae):
        arch_hint = str(meta.get("modelspec.architecture") or meta.get("ss_base_model_version") or "").lower()
        if any(k in arch_hint for k in ("stable-diffusion-xl", "stable-diffusion-v1", "stable-diffusion-v2")):
            return "standalone_checkpoint"
        return "unknown"

    # 3. 拆分 DiT / UNet 主干（仅含扩散主干块，无内置 VAE 与 Text Encoder）
    has_dit = has_unet or any(
        k.startswith((
            "double_blocks.",
            "single_blocks.",
            "transformer_blocks.",
            "joint_blocks.",
            "model.double_blocks.",
            "model.transformer_blocks.",
            "blocks.",
            "layers.",
        ))
        or "img_in." in k
        or "txt_in." in k
        or "time_in." in k
        or "patch_embed" in k
        or "adaln" in k
        for k in low_keys
    )
    if has_dit and not (has_vae and has_cond):
        # 区分纯 LLM / Text Encoder（有 embed_tokens/lm_head/self_attn 但无 img_in/time_in/diffusion_model）
        looks_llm_only = (
            not has_unet
            and any(("embed_tokens" in k or "text_model." in k or "encoder.block." in k or "lm_head" in k) for k in low_keys)
            and not any(("img_in" in k or "time_in" in k or "double_blocks" in k or "patch_embed" in k or "adaln" in k) for k in low_keys)
        )
        if looks_llm_only:
            return "unknown" if truncated else "text_encoder"
        return "dit_backbone"

    # 4. 独立 VAE
    if has_vae or (
        any(("decoder." in k or "encoder.down_blocks" in k or "post_quant_conv" in k or "quant_conv" in k) for k in low_keys)
        and not has_cond
    ):
        return "unknown" if truncated else "vae"

    # 5. 独立文本编码器 / LLM
    if has_cond or any(("embed_tokens" in k or "text_model." in k or "encoder.block." in k or "model.layers." in k) for k in low_keys):
        return "unknown" if truncated else "text_encoder"

    # 兜底检查 __metadata__ 里的 modelspec.architecture
    arch = str(meta.get("modelspec.architecture") or meta.get("ss_base_model_version") or "").lower()
    if "lora" in arch:
        return "lora"
    if any(k in arch for k in ("stable-diffusion-xl", "stable-diffusion-v1", "stable-diffusion-v2")):
        return "standalone_checkpoint"
    return "unknown"


def _extract_keys_from_partial_header(raw_bytes: bytes):
    """解析 safetensors JSON 头；完整 JSON 直接解析，截断时安全提取顶层张量键名。"""
    text = raw_bytes.decode("utf-8", errors="ignore")
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            meta = parsed.get("__metadata__") if isinstance(parsed.get("__metadata__"), dict) else {}
            return [k for k in parsed.keys() if k != "__metadata__"], meta, False
    except (json.JSONDecodeError, ValueError):
        pass
    keys = re.findall(r'"([^"\\]{2,160})"\s*:\s*\{\s*"dtype"\s*:', text)
    return keys, {}, True


def _is_public_host(hostname: str) -> bool:
    """校验目标主机名解析出的所有 IP 均为公网单播地址，阻止重定向 SSRF 访问内网/回环/元数据。"""
    host = str(hostname or "").strip().strip("[]").lower()
    if not host or host == "localhost" or host.endswith(".localhost"):
        return False
    try:
        ip = ipaddress.ip_address(host)
        return not (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved or ip.is_unspecified)
    except ValueError:
        pass
    try:
        infos = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    except OSError:
        return False
    if not infos:
        return False
    for _fam, _type, _proto, _cname, sockaddr in infos:
        try:
            ip = ipaddress.ip_address(sockaddr[0])
        except ValueError:
            return False
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved or ip.is_unspecified:
            return False
    return True


class _SafeHfRedirectHandler(urllib.request.HTTPRedirectHandler):
    """安全处理 HF 3xx 重定向：禁止跨主机私网 SSRF，并在跨主机跳转时强制剥离 Authorization 头。"""

    def __init__(self, origin_url: str):
        super().__init__()
        parsed = urllib.parse.urlparse(str(origin_url or ""))
        self._origin_scheme = (parsed.scheme or "").lower()
        self._origin_host = (parsed.hostname or "").lower()
        try:
            self._origin_port = parsed.port
        except ValueError:
            self._origin_port = None

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        resolved_url = urllib.parse.urljoin(req.full_url, str(newurl or "").strip())
        parsed = urllib.parse.urlparse(resolved_url)
        host = (parsed.hostname or "").lower()
        scheme = (parsed.scheme or "").lower()
        try:
            port = parsed.port
        except ValueError:
            port = -1

        same_origin = (
            scheme == self._origin_scheme
            and host == self._origin_host
            and port == self._origin_port
        )
        if parsed.username is not None or parsed.password is not None:
            raise urllib.error.HTTPError(req.full_url, code, "Blocked redirect with credentials", headers, fp)
        if not same_origin:
            if scheme != "https" or port not in (None, 443) or not _is_public_host(host):
                raise urllib.error.HTTPError(
                    req.full_url,
                    code,
                    f"Blocked untrusted redirect target: {host or 'unknown'}",
                    headers,
                    fp,
                )

        new_req = super().redirect_request(req, fp, code, msg, headers, resolved_url)
        if new_req is not None:
            old_host = (urllib.parse.urlparse(req.full_url).hostname or "").lower()
            if old_host != host:
                for hdr_key in list(new_req.headers.keys()):
                    if hdr_key.lower() == "authorization":
                        del new_req.headers[hdr_key]
                for hdr_key in list(new_req.unredirected_hdrs.keys()):
                    if hdr_key.lower() == "authorization":
                        del new_req.unredirected_hdrs[hdr_key]
        return new_req


def _is_valid_hf_repo_id(repo_id: str) -> bool:
    s = str(repo_id or "").strip()
    if not _HF_REPO_RE.match(s):
        return False
    owner, name = s.split("/", 1)
    return owner not in (".", "..") and name not in (".", "..") and ".." not in s


def _http_range_get(url: str, start: int, end: int, hf_token: str = "", timeout: float = 6.0):
    headers = {
        "User-Agent": "colab-gpu-console/6.5",
        "Range": f"bytes={int(start)}-{int(end)}",
        "Accept-Encoding": "identity",
    }
    tok = str(hf_token or "").strip()
    if tok and "\r" not in tok and "\n" not in tok:
        headers["Authorization"] = f"Bearer {tok}"
    req = urllib.request.Request(url, headers=headers)
    opener = urllib.request.build_opener(_SafeHfRedirectHandler(url))
    with opener.open(req, timeout=timeout) as resp:
        status = int(getattr(resp, "status", 200) or 200)
        data = resp.read(max(0, int(end) - int(start) + 1))
        return status, data


def probe_safetensors_header(repo_id: str, remote_path: str, hf_token: str = "", timeout: float = 6.0) -> dict:
    """使用 HTTP Range 零整包下载探测 HF 上 safetensors 文件的真实权重身份（<=512KB 完整读头）。"""
    repo_clean = str(repo_id or "").strip()
    if not _is_valid_hf_repo_id(repo_clean):
        return {"ok": False, "kind": "unknown", "key_count": 0}
    cache_key = ("st", repo_clean, str(remote_path or ""), bool(str(hf_token or "").strip()))
    now = time.monotonic()
    with _PROBE_LOCK:
        cached = _PROBE_CACHE.get(cache_key)
        if cached and (now - cached["ts"]) < HEADER_PROBE_TTL_SEC:
            return dict(cached["val"])

    safe_path = "/".join(urllib.parse.quote(seg, safe="") for seg in str(remote_path or "").strip("/").split("/") if seg)
    if not safe_path:
        return {"ok": False, "kind": "unknown", "key_count": 0}
    url = f"{HF_RESOLVE_BASE}/{repo_clean}/resolve/main/{safe_path}"
    result = {"ok": False, "kind": "unknown", "key_count": 0}
    try:
        # 单次读取前 8B 长度 + 64KB 头；同时兼容 206 Partial Content 与忽略 Range 的 200 响应
        first_end = 8 + RANGE_READ_WINDOW_BYTES - 1
        status, initial = _http_range_get(url, 0, first_end, hf_token=hf_token, timeout=timeout)
        if len(initial) >= 8:
            header_len = struct.unpack("<Q", initial[:8])[0]
            if 2 <= header_len <= MAX_SAFETENSORS_HEADER_BYTES:
                header_bytes = initial[8:8 + min(header_len, len(initial) - 8)]
                # 对大型单文件 SDXL Checkpoint（Header 通常 130~260KB），补读剩余 Header 字节避免截断误杀
                if (
                    status == 206
                    and len(header_bytes) < header_len
                    and header_len <= FULL_SAFETENSORS_HEADER_MAX_BYTES
                ):
                    rem_start = 8 + len(header_bytes)
                    rem_end = 8 + header_len - 1
                    st2, extra = _http_range_get(url, rem_start, rem_end, hf_token=hf_token, timeout=timeout)
                    if st2 == 206 and extra:
                        header_bytes = header_bytes + extra[:header_len - len(header_bytes)]
                keys, meta, parse_truncated = _extract_keys_from_partial_header(header_bytes)
                truncated = bool(parse_truncated or len(header_bytes) < header_len)
                kind = classify_safetensors_keys(keys, meta, truncated=truncated)
                result = {"ok": True, "kind": kind, "key_count": len(keys)}
    except (urllib.error.URLError, OSError, TimeoutError, ValueError, struct.error):
        pass

    with _PROBE_LOCK:
        if len(_PROBE_CACHE) >= HEADER_PROBE_MAX_CACHE:
            _PROBE_CACHE.clear()
        _PROBE_CACHE[cache_key] = {"ts": now, "val": result}
    return dict(result)


def parse_gguf_header_metadata(raw: bytes) -> dict:
    """从 GGUF 文件前 64KB 字节流中安全解析 general.architecture / general.type / general.name。"""
    if not raw or len(raw) < 24 or raw[:4] != b"GGUF":
        return {}
    try:
        version = struct.unpack_from("<I", raw, 4)[0]
        if version not in (2, 3):
            return {}
        _tensor_cnt, kv_cnt = struct.unpack_from("<QQ", raw, 8)
    except struct.error:
        return {}

    offset = 24
    out = {}
    want = {"general.architecture", "general.type", "general.name", "general.file_type"}

    def read_str(pos):
        if pos + 8 > len(raw):
            return None, pos
        slen = struct.unpack_from("<Q", raw, pos)[0]
        pos += 8
        if slen > 65536 or pos + slen > len(raw):
            return None, len(raw) + 1
        return raw[pos:pos + slen].decode("utf-8", errors="replace"), pos + slen

    def skip_val(vtype, pos):
        if vtype in _GGUF_SCALAR_SIZES:
            return pos + _GGUF_SCALAR_SIZES[vtype]
        if vtype == 8:  # STRING
            _, npos = read_str(pos)
            return npos
        if vtype == 9:  # ARRAY
            if pos + 12 > len(raw):
                return len(raw) + 1
            elem_type = struct.unpack_from("<I", raw, pos)[0]
            arr_len = struct.unpack_from("<Q", raw, pos + 4)[0]
            pos += 12
            if elem_type in _GGUF_SCALAR_SIZES:
                return pos + arr_len * _GGUF_SCALAR_SIZES[elem_type]
            if arr_len > 100000:
                return len(raw) + 1
            for _ in range(arr_len):
                pos = skip_val(elem_type, pos)
                if pos > len(raw):
                    return pos
            return pos
        return len(raw) + 1

    for _ in range(min(int(kv_cnt), 256)):
        key, offset = read_str(offset)
        if key is None or offset + 4 > len(raw):
            break
        vtype = struct.unpack_from("<I", raw, offset)[0]
        offset += 4
        if key in want:
            if vtype == 8:
                val, offset = read_str(offset)
                if val is not None:
                    out[key] = val
            elif vtype in (4, 5) and offset + 4 <= len(raw):
                out[key] = struct.unpack_from("<I" if vtype == 4 else "<i", raw, offset)[0]
                offset += 4
            else:
                offset = skip_val(vtype, offset)
            if "general.architecture" in out and "general.type" in out:
                break
        else:
            offset = skip_val(vtype, offset)
        if offset > len(raw):
            break
    return out


def probe_gguf_header(repo_id: str, remote_path: str, hf_token: str = "", timeout: float = 6.0) -> dict:
    """使用 HTTP Range（前 64KB）零下载探测 HF 上 GGUF 文件的 general.architecture / general.type。"""
    repo_clean = str(repo_id or "").strip()
    if not _is_valid_hf_repo_id(repo_clean):
        return {"ok": False, "architecture": "", "type": ""}
    cache_key = ("gguf", repo_clean, str(remote_path or ""), bool(str(hf_token or "").strip()))
    now = time.monotonic()
    with _PROBE_LOCK:
        cached = _PROBE_CACHE.get(cache_key)
        if cached and (now - cached["ts"]) < HEADER_PROBE_TTL_SEC:
            return dict(cached["val"])

    safe_path = "/".join(urllib.parse.quote(seg, safe="") for seg in str(remote_path or "").strip("/").split("/") if seg)
    if not safe_path:
        return {"ok": False, "architecture": "", "type": ""}
    url = f"{HF_RESOLVE_BASE}/{repo_clean}/resolve/main/{safe_path}"
    result = {"ok": False, "architecture": "", "type": ""}
    try:
        _status, chunk = _http_range_get(url, 0, RANGE_READ_WINDOW_BYTES - 1, hf_token=hf_token, timeout=timeout)
        meta = parse_gguf_header_metadata(chunk)
        if meta:
            result = {
                "ok": True,
                "architecture": str(meta.get("general.architecture") or "").strip().lower(),
                "type": str(meta.get("general.type") or "").strip().lower(),
            }
    except (urllib.error.URLError, OSError, TimeoutError, ValueError, struct.error):
        pass

    with _PROBE_LOCK:
        if len(_PROBE_CACHE) >= HEADER_PROBE_MAX_CACHE:
            _PROBE_CACHE.clear()
        _PROBE_CACHE[cache_key] = {"ts": now, "val": result}
    return dict(result)
