#!/usr/bin/env python3
"""Colab 侧 LLM 兼容代理（仅 Python 标准库）。

职责：
1. 监听 127.0.0.1:18080，转发至本机推理引擎（默认 127.0.0.1:18081）。
2. GET /health 实时穿透探测上游 /health，上游不可用时返回 503，绝不假报 200。
3. GET /v1/models 透传上游并从 deploy-spec.json 注入真实上下文与引擎元数据。
4. POST /v1/messages* 执行无损协议清洗（剥离 model 尾部 [1m]/[256k]、清理 tools[].defer_loading、
   移除服务端 tool_search_tool_* 并保护 tool_choice / cache_control、按需降级 tool_reference 及服务端搜索历史块、
   解决 output_config.effort 与 thinking/enable_thinking 冲突），常规请求绝不修改 messages 以保护 prefix_reuse。
5. 将非标准上下文超限 / 视觉预算超限 400 错误归一化为 Anthropic / OpenAI 标准错误信封；
   对 /v1/messages* 在启用兜底重试时执行最多 1 次安全降载重试（剥离早期图片或早期 thinking）。
6. 支持 Transfer-Encoding: chunked 流式安全解码（超上限立即 413）与 SSE 零缓冲分块透传。
7. 严格透传 Authorization / x-api-key，日志与报错全量脱敏，绝不回显凭据或 base64 图片原文。
"""

import argparse
import copy
import http.client
import http.server
import json
import os
import re
import socket
import socketserver
import sys
import threading
import urllib.parse
from pathlib import Path

DEFAULT_LISTEN_HOST = "127.0.0.1"
DEFAULT_LISTEN_PORT = 18080
DEFAULT_UPSTREAM_HOST = "127.0.0.1"
DEFAULT_UPSTREAM_PORT = 18081
DEFAULT_SPEC_PATH = "/content/deploy-spec.json"
DEFAULT_TIMEOUT_SEC = 600.0
DEFAULT_CLIENT_READ_TIMEOUT_SEC = 30.0
DEFAULT_MAX_CONCURRENT_REQUESTS = 64
DEFAULT_MAX_BODY_BYTES = 32 * 1024 * 1024
DEFAULT_MEDIA_MAX_BODY_BYTES = 64 * 1024 * 1024
MAX_UPSTREAM_JSON_BYTES = 4 * 1024 * 1024
MAX_CHUNK_LINE_BYTES = 8192
MAX_TRAILER_LINES = 64
_HEX_CHUNK_SIZE_RE = re.compile(rb"^[0-9a-fA-F]{1,16}$")

IMAGE_OMITTED_TEXT = "[早期历史截图已自动省略以适配引擎视觉预算]"
THINKING_OMITTED_TEXT = "[早期思考过程已省略]"

_MODEL_CTX_SUFFIX_RE = re.compile(r"\[[0-9]+[kKmM]\]$")
_MAX_CTX_ENGINE_RE = re.compile(r"prepared\s+prompt\s+exceeds\s+engine\s+max_context\s+(\d+)", re.I)
_MAX_CTX_GENERIC_RE = re.compile(
    r"(?:maximum\s+context\s+length\s*(?:is|of)?\s*(\d+))|(?:context_length_exceeded)|(?:maximum\s+context\s+length)",
    re.I,
)
_VISION_BUDGET_RE = re.compile(r"vision\s+raw\s+patches\s+exceed\s+processor\s+budget", re.I)

_BEARER_RE = re.compile(r"\b(Bearer)\s+[^\s\"',}]+", re.I)
_HF_TOKEN_RE = re.compile(r"hf_[A-Za-z0-9]{10,}")
_SECRET_RE = re.compile(
    r"([\"']?(?:x-api-key|api[_-]?key|token|authorization|secret|password)[\"']?(?:\s*[:=]\s*|\s+)[\"']?)[^\s\"',}]+",
    re.I,
)
_DATA_URI_B64_RE = re.compile(r"(data:image/[a-zA-Z0-9.+-]+;base64,)[A-Za-z0-9+/=\s]{24,}", re.I)
_LONG_B64_RE = re.compile(r"[A-Za-z0-9+/]{128,}={0,2}")

_HOP_BY_HOP_HEADERS = frozenset({
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
})


class PayloadTooLargeError(Exception):
    """请求体超过最大允许字节数（应立即返回 413）。"""


class BadRequestBodyError(Exception):
    """请求体或分块编码格式非法（应返回 400）。"""


class RequestReadTimeoutError(Exception):
    """读取客户端请求体超时（应返回 408）。"""


def redact_sensitive(text: str, max_chars: int = 240) -> str:
    """对日志与上游错误摘要中的令牌、密钥与 base64 图片原文（含多行折行 base64）进行脱敏并压缩长度。"""
    if not text:
        return ""
    s = str(text)
    s = _DATA_URI_B64_RE.sub(r"\1[REDACTED_BASE64]", s)
    # 折叠多行折行 base64（如 76 列 MIME base64），防止换行打断匹配
    s = re.sub(r"([A-Za-z0-9+/]{40,})\r?\n(?=[A-Za-z0-9+/=]{20,})", r"\1", s)
    s = _BEARER_RE.sub(r"\1 ***", s)
    s = _HF_TOKEN_RE.sub("hf_***", s)
    s = _SECRET_RE.sub(r"\1***", s)
    s = _LONG_B64_RE.sub("[REDACTED_BASE64]", s)
    s = re.sub(r"\s+", " ", s).strip()
    if max_chars > 0 and len(s) > max_chars:
        return s[:max_chars] + "..."
    return s


def get_timeout_sec(env=None) -> float:
    source = os.environ if env is None else env
    raw = str(source.get("COLAB_COMPAT_PROXY_TIMEOUT_SEC", "")).strip()
    if not raw:
        return DEFAULT_TIMEOUT_SEC
    try:
        val = float(raw)
        return val if val > 0 else DEFAULT_TIMEOUT_SEC
    except ValueError:
        return DEFAULT_TIMEOUT_SEC


def get_max_body_bytes(env=None, spec=None) -> int:
    source = os.environ if env is None else env
    raw = str(source.get("COLAB_COMPAT_PROXY_MAX_BODY_BYTES", "")).strip()
    if raw:
        try:
            val = int(raw)
            if val > 0:
                return val
        except ValueError:
            pass
    if isinstance(spec, dict) and str(spec.get("engine") or "").strip() == "sd.cpp":
        return DEFAULT_MEDIA_MAX_BODY_BYTES
    return DEFAULT_MAX_BODY_BYTES


def read_sd_api_key(spec_path: str = DEFAULT_SPEC_PATH) -> str:
    """读取本机回环 sd-server 的 API Key（仅用于内部 /health 探活，严禁写入日志或外泄）。"""
    root = Path(spec_path).parent if spec_path else Path("/content")
    key_file = root / ".sd-api-key"
    try:
        if key_file.is_file() and not key_file.is_symlink():
            for line in key_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                tok = line.strip()
                if tok and "\r" not in tok and "\n" not in tok and "\x00" not in tok:
                    return tok
    except OSError:
        pass
    cfg_file = root / "sd-server.json"
    try:
        if cfg_file.is_file() and not cfg_file.is_symlink():
            cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            if isinstance(cfg, dict):
                tok = str(cfg.get("api_key") or "").strip()
                if tok and "\r" not in tok and "\n" not in tok and "\x00" not in tok:
                    return tok
    except (OSError, json.JSONDecodeError, ValueError, TypeError):
        pass
    return ""


def is_fallback_retry_enabled(env=None) -> bool:
    source = os.environ if env is None else env
    raw = str(source.get("COLAB_COMPAT_FALLBACK_RETRY", "1")).strip().lower()
    return raw not in ("0", "false", "off", "no")


def strip_model_context_suffix(model):
    """剥离模型名尾部的上下文修饰符，例如 [1m] / [256k]。"""
    if not isinstance(model, str):
        return model
    return _MODEL_CTX_SUFFIX_RE.sub("", model)


def read_chunked_body(rfile, max_bytes: int = DEFAULT_MAX_BODY_BYTES) -> bytes:
    """流式安全解码 HTTP/1.1 Transfer-Encoding: chunked 请求体，超 max_bytes 时立即抛出 PayloadTooLargeError。"""
    if max_bytes <= 0:
        raise ValueError("max_bytes must be positive")
    buf = bytearray()
    total = 0

    while True:
        size_line = rfile.readline(MAX_CHUNK_LINE_BYTES + 1)
        if not size_line:
            raise BadRequestBodyError("chunked body unexpected EOF while reading chunk size")
        if len(size_line) > MAX_CHUNK_LINE_BYTES and not size_line.endswith(b"\n"):
            raise BadRequestBodyError("chunk size line too long")
        line_str = size_line.split(b";", 1)[0].strip()
        if not line_str or not _HEX_CHUNK_SIZE_RE.fullmatch(line_str):
            raise BadRequestBodyError(f"invalid chunk size: {line_str!r}")
        chunk_size = int(line_str, 16)

        if chunk_size == 0:
            # 消费可选 trailer 直到空行，超出上限直接拒收
            ended = False
            for _ in range(MAX_TRAILER_LINES + 1):
                trailer = rfile.readline(MAX_CHUNK_LINE_BYTES + 1)
                if not trailer or trailer in (b"\r\n", b"\n"):
                    ended = True
                    break
                if len(trailer) > MAX_CHUNK_LINE_BYTES and not trailer.endswith(b"\n"):
                    raise BadRequestBodyError("chunk trailer line too long")
            if not ended:
                raise BadRequestBodyError("too many chunk trailer lines")
            return bytes(buf)

        if total + chunk_size > max_bytes:
            raise PayloadTooLargeError(f"chunked request body exceeds limit of {max_bytes} bytes")

        remaining = chunk_size
        while remaining > 0:
            piece = rfile.read(min(remaining, 65536))
            if not piece:
                raise BadRequestBodyError("chunked body unexpected EOF inside chunk data")
            buf.extend(piece)
            total += len(piece)
            remaining -= len(piece)
            if total > max_bytes:
                raise PayloadTooLargeError(f"chunked request body exceeds limit of {max_bytes} bytes")

        crlf = rfile.readline(MAX_CHUNK_LINE_BYTES + 1)
        if crlf not in (b"\r\n", b"\n"):
            raise BadRequestBodyError("missing CRLF after chunk payload")


def _is_server_tool_search_definition(tool_obj) -> bool:
    if not isinstance(tool_obj, dict):
        return False
    t_type = tool_obj.get("type")
    if not isinstance(t_type, str):
        return False
    return t_type.strip().lower().startswith("tool_search_tool")


def _infer_server_tool_search_names(tool_obj) -> set:
    names = set()
    t_name = tool_obj.get("name")
    if isinstance(t_name, str) and t_name.strip():
        names.add(t_name.strip().lower())
    t_type = str(tool_obj.get("type") or "").strip().lower()
    if t_type.startswith("tool_search_tool_regex"):
        names.add("tool_search_tool_regex")
    elif t_type.startswith("tool_search_tool_bm25"):
        names.add("tool_search_tool_bm25")
    return names


def _copy_cache_control(val):
    return copy.deepcopy(val) if isinstance(val, (dict, list)) else val


def _is_server_tool_search_use_block(block) -> bool:
    if not isinstance(block, dict) or block.get("type") != "server_tool_use":
        return False
    name = block.get("name")
    return isinstance(name, str) and name.strip().lower().startswith("tool_search_tool")


def _convert_tool_reference_block(block: dict) -> dict:
    tool_name = str(block.get("tool_name") or block.get("name") or "").strip()
    converted = {
        "type": "text",
        "text": f"Tool available: {tool_name}" if tool_name else "Tool available",
    }
    if block.get("cache_control") is not None:
        converted["cache_control"] = _copy_cache_control(block["cache_control"])
    return converted


def _convert_server_tool_search_use_block(block: dict) -> dict:
    inp = block.get("input")
    query = ""
    if isinstance(inp, dict) and isinstance(inp.get("query"), str):
        query = inp["query"].strip()
    converted = {
        "type": "text",
        "text": f"Tool search query: {query}" if query else "Tool search executed",
    }
    if block.get("cache_control") is not None:
        converted["cache_control"] = _copy_cache_control(block["cache_control"])
    return converted


def _convert_tool_search_tool_result_block(block: dict) -> dict:
    content = block.get("content")
    text = "Tool search completed"
    refs = None
    if isinstance(content, dict):
        if isinstance(content.get("tool_references"), list):
            refs = content["tool_references"]
        elif content.get("type") == "tool_search_tool_result_error":
            err_code = str(content.get("error_code") or "").strip()
            text = f"Tool search error: {err_code}" if err_code else "Tool search error"
    elif isinstance(content, list):
        refs = content
    if isinstance(refs, list):
        names = []
        for ref in refs:
            if isinstance(ref, dict):
                tname = str(ref.get("tool_name") or ref.get("name") or "").strip()
                if tname:
                    names.append(tname)
        if names:
            text = f"Tools available: {', '.join(names)}"
    converted = {"type": "text", "text": text}
    if block.get("cache_control") is not None:
        converted["cache_control"] = _copy_cache_control(block["cache_control"])
    return converted


def _sanitize_deferred_tool_blocks_in_messages(messages):
    """仅当 messages 出现延迟工具搜索历史块时按需浅复制降级为 text，常规请求返回原对象零改动。"""
    if not isinstance(messages, list):
        return messages, False

    out_messages = None
    for m_idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            if out_messages is not None:
                out_messages.append(msg)
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            if out_messages is not None:
                out_messages.append(msg)
            continue

        new_content = None
        for b_idx, block in enumerate(content):
            if not isinstance(block, dict):
                if new_content is not None:
                    new_content.append(block)
                continue
            btype = block.get("type")
            replacement = None
            if btype == "tool_reference":
                replacement = _convert_tool_reference_block(block)
            elif _is_server_tool_search_use_block(block):
                replacement = _convert_server_tool_search_use_block(block)
            elif btype == "tool_search_tool_result":
                replacement = _convert_tool_search_tool_result_block(block)
            elif btype == "tool_result" and isinstance(block.get("content"), list):
                sub_list = block["content"]
                new_sub = None
                for s_idx, sub in enumerate(sub_list):
                    if isinstance(sub, dict) and sub.get("type") == "tool_reference":
                        if new_sub is None:
                            new_sub = list(sub_list[:s_idx])
                        new_sub.append(_convert_tool_reference_block(sub))
                    elif new_sub is not None:
                        new_sub.append(sub)
                if new_sub is not None:
                    replacement = dict(block)
                    replacement["content"] = new_sub

            if replacement is not None:
                if new_content is None:
                    new_content = list(content[:b_idx])
                new_content.append(replacement)
            elif new_content is not None:
                new_content.append(block)

        if new_content is not None:
            if out_messages is None:
                out_messages = list(messages[:m_idx])
            new_msg = dict(msg)
            new_msg["content"] = new_content
            out_messages.append(new_msg)
        elif out_messages is not None:
            out_messages.append(msg)

    if out_messages is None:
        return messages, False
    return out_messages, True


def sanitize_messages_payload(payload: dict) -> dict:
    """对 POST /v1/messages* 进行无损协议清洗。

    硬约束：绝不修改常规请求的 messages 数组内容，100% 保护 prefix_reuse；
    仅当消息中存在 NInfer 必然 400 拒绝的延迟工具搜索块（tool_reference /
    server_tool_use(tool_search_tool*) / tool_search_tool_result）时才按需降级转换。
    """
    if not isinstance(payload, dict):
        return payload

    cleaned = dict(payload)

    if isinstance(cleaned.get("model"), str):
        cleaned["model"] = strip_model_context_suffix(cleaned["model"])

    tools = cleaned.get("tools")
    if isinstance(tools, list):
        new_tools = []
        tools_changed = False
        removed_server_tool = False
        removed_tool_names = set()
        dropped_cache_control = None
        for item in tools:
            if not isinstance(item, dict):
                new_tools.append(item)
                continue
            if _is_server_tool_search_definition(item):
                removed_server_tool = True
                removed_tool_names.update(_infer_server_tool_search_names(item))
                if item.get("cache_control") is not None:
                    dropped_cache_control = item["cache_control"]
                tools_changed = True
                continue
            if "defer_loading" in item:
                new_item = {k: v for k, v in item.items() if k != "defer_loading"}
                new_tools.append(new_item)
                tools_changed = True
            else:
                new_tools.append(item)

        if (
            dropped_cache_control is not None
            and new_tools
            and isinstance(new_tools[-1], dict)
            and new_tools[-1].get("cache_control") is None
        ):
            last_tool = dict(new_tools[-1])
            last_tool["cache_control"] = _copy_cache_control(dropped_cache_control)
            new_tools[-1] = last_tool

        if tools_changed:
            cleaned["tools"] = new_tools

        if removed_server_tool and isinstance(cleaned.get("tool_choice"), dict):
            tc = dict(cleaned["tool_choice"])
            tc_type = tc.get("type")
            if not new_tools:
                if tc_type in ("tool", "any", "auto"):
                    cleaned.pop("tool_choice", None)
            elif tc_type == "tool":
                tc_name_low = str(tc.get("name") or "").strip().lower()
                kept_names_low = {
                    str(t.get("name") or "").strip().lower()
                    for t in new_tools
                    if isinstance(t, dict) and isinstance(t.get("name"), str)
                }
                if tc_name_low in removed_tool_names or (
                    tc_name_low.startswith("tool_search_tool") and tc_name_low not in kept_names_low
                ):
                    tc["type"] = "auto"
                    tc.pop("name", None)
                    cleaned["tool_choice"] = tc

    sanitized_msgs, msgs_changed = _sanitize_deferred_tool_blocks_in_messages(cleaned.get("messages"))
    if msgs_changed:
        cleaned["messages"] = sanitized_msgs

    has_thinking = (
        ("thinking" in cleaned and cleaned["thinking"] is not None)
        or ("enable_thinking" in cleaned and cleaned["enable_thinking"] is not None)
    )
    output_cfg = cleaned.get("output_config")
    if has_thinking and isinstance(output_cfg, dict) and "effort" in output_cfg:
        new_cfg = {k: v for k, v in output_cfg.items() if k != "effort"}
        if new_cfg:
            cleaned["output_config"] = new_cfg
        else:
            cleaned.pop("output_config", None)

    return cleaned


def sanitize_openai_payload(payload: dict) -> dict:
    """对 /v1/chat/completions 与 /v1/responses 剥离 model 尾部上下文后缀。"""
    if not isinstance(payload, dict):
        return payload
    if not isinstance(payload.get("model"), str):
        return payload
    new_model = strip_model_context_suffix(payload["model"])
    if new_model == payload["model"]:
        return payload
    cleaned = dict(payload)
    cleaned["model"] = new_model
    return cleaned


def classify_upstream_error(status: int, body_text: str):
    """识别上游 400 中的上下文超限或视觉预算超限错误；普通 400 或非 400 返回 None。"""
    if status != 400 or not body_text:
        return None
    text = str(body_text)
    if _VISION_BUDGET_RE.search(text):
        return {
            "kind": "vision_budget_exceeded",
            "max_context": None,
            "raw_excerpt": redact_sensitive(text, 220),
        }

    m_engine = _MAX_CTX_ENGINE_RE.search(text)
    if m_engine:
        return {
            "kind": "context_length_exceeded",
            "max_context": int(m_engine.group(1)),
            "raw_excerpt": redact_sensitive(text, 220),
        }

    m_generic = _MAX_CTX_GENERIC_RE.search(text)
    if m_generic:
        ctx_num = int(m_generic.group(1)) if m_generic.group(1) else None
        return {
            "kind": "context_length_exceeded",
            "max_context": ctx_num,
            "raw_excerpt": redact_sensitive(text, 220),
        }

    return None


def is_anthropic_path(path: str) -> bool:
    clean = urllib.parse.urlsplit(path or "").path
    return clean == "/v1/messages" or clean.startswith("/v1/messages/")


def is_openai_llm_path(path: str) -> bool:
    clean = urllib.parse.urlsplit(path or "").path
    return (
        clean == "/v1/chat/completions"
        or clean.startswith("/v1/chat/completions/")
        or clean == "/v1/responses"
        or clean.startswith("/v1/responses/")
    )


def normalize_error_payload(path: str, error_info: dict, spec_max_context=None) -> dict:
    """按目标端点协议构造标准 Anthropic 或 OpenAI 400 错误信封。"""
    kind = (error_info or {}).get("kind") or "context_length_exceeded"
    raw_ctx = (error_info or {}).get("max_context")
    if raw_ctx is None and isinstance(spec_max_context, int) and spec_max_context > 0:
        raw_ctx = spec_max_context
    excerpt = redact_sensitive((error_info or {}).get("raw_excerpt") or "", 200)
    anthropic = is_anthropic_path(path)

    if kind == "vision_budget_exceeded":
        if anthropic:
            msg = (
                "prompt is too long: vision raw patches exceed processor budget; "
                f"please reduce image count or resolution (upstream: {excerpt})"
            )
            return {
                "type": "error",
                "error": {
                    "type": "invalid_request_error",
                    "message": msg,
                },
            }
        msg = (
            "Input images exceed vision processor budget; "
            f"please reduce image count or resolution. (upstream: {excerpt})"
        )
        return {
            "error": {
                "type": "invalid_request_error",
                "code": "invalid_request_error",
                "message": msg,
            }
        }

    # context_length_exceeded
    if anthropic:
        if raw_ctx:
            msg = (
                f"prompt is too long: input exceeds maximum context length of {raw_ctx} tokens "
                f"(upstream: {excerpt})"
            )
        else:
            msg = f"prompt is too long: input exceeds maximum context length (upstream: {excerpt})"
        return {
            "type": "error",
            "error": {
                "type": "invalid_request_error",
                "message": msg,
            },
        }

    if raw_ctx:
        msg = f"This model's maximum context length is {raw_ctx} tokens. (upstream: {excerpt})"
    else:
        msg = f"This model's maximum context length was exceeded. (upstream: {excerpt})"
    return {
        "error": {
            "type": "invalid_request_error",
            "code": "context_length_exceeded",
            "message": msg,
        }
    }


def _message_has_image(msg) -> bool:
    if not isinstance(msg, dict):
        return False
    content = msg.get("content")
    if not isinstance(content, list):
        return False
    for block in content:
        if not isinstance(block, dict):
            continue
        btype = block.get("type")
        if btype == "image":
            return True
        if btype == "tool_result" and isinstance(block.get("content"), list):
            for sub in block["content"]:
                if isinstance(sub, dict) and sub.get("type") == "image":
                    return True
    return False


def _replace_images_in_message(msg: dict) -> bool:
    content = msg.get("content")
    if not isinstance(content, list):
        return False
    replaced = False
    new_content = []
    for block in content:
        if isinstance(block, dict) and block.get("type") == "image":
            new_content.append({"type": "text", "text": IMAGE_OMITTED_TEXT})
            replaced = True
        elif isinstance(block, dict) and block.get("type") == "tool_result" and isinstance(block.get("content"), list):
            sub_changed = False
            new_sub = []
            for sub in block["content"]:
                if isinstance(sub, dict) and sub.get("type") == "image":
                    new_sub.append({"type": "text", "text": IMAGE_OMITTED_TEXT})
                    sub_changed = True
                else:
                    new_sub.append(sub)
            if sub_changed:
                new_block = dict(block)
                new_block["content"] = new_sub
                new_content.append(new_block)
                replaced = True
            else:
                new_content.append(block)
        else:
            new_content.append(block)
    if replaced:
        msg["content"] = new_content
    return replaced


def strip_old_images_for_fallback(payload: dict):
    """视觉超限兜底降载：优先仅替换早于最后一条含图消息的历史图片块；若全部图片均在最后一条含图消息则替换全部图片块。

    返回 (new_payload, changed)。
    """
    if not isinstance(payload, dict) or not isinstance(payload.get("messages"), list):
        return payload, False

    messages = payload["messages"]
    img_indices = [idx for idx, msg in enumerate(messages) if _message_has_image(msg)]
    if not img_indices:
        return payload, False

    cloned = copy.deepcopy(payload)
    cloned_msgs = cloned["messages"]
    last_img_idx = img_indices[-1]
    target_indices = [idx for idx in img_indices if idx < last_img_idx]
    if not target_indices:
        target_indices = [last_img_idx]

    changed = False
    for idx in target_indices:
        if _replace_images_in_message(cloned_msgs[idx]):
            changed = True
    return (cloned, True) if changed else (payload, False)


def strip_old_thinking_for_fallback(payload: dict):
    """上下文超限兜底降载：移除除最后 1 条 assistant 消息外的所有早期 thinking / redacted_thinking 块。

    返回 (new_payload, changed)。
    """
    if not isinstance(payload, dict) or not isinstance(payload.get("messages"), list):
        return payload, False

    messages = payload["messages"]
    asst_indices = [
        idx for idx, msg in enumerate(messages)
        if isinstance(msg, dict) and msg.get("role") == "assistant"
    ]
    if len(asst_indices) <= 1:
        return payload, False

    last_asst_idx = asst_indices[-1]
    cloned = copy.deepcopy(payload)
    cloned_msgs = cloned["messages"]
    changed = False

    for idx in asst_indices:
        if idx >= last_asst_idx:
            continue
        msg = cloned_msgs[idx]
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        kept = [
            block for block in content
            if not (isinstance(block, dict) and block.get("type") in ("thinking", "redacted_thinking"))
        ]
        if len(kept) < len(content):
            changed = True
            msg["content"] = kept if kept else [{"type": "text", "text": THINKING_OMITTED_TEXT}]

    return (cloned, True) if changed else (payload, False)


def load_deploy_spec(spec_path: str) -> dict:
    if not spec_path:
        return {}
    path = Path(spec_path)
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def get_effective_max_context(spec: dict):
    if not isinstance(spec, dict):
        return None
    engine = str(spec.get("engine") or "").strip()
    engine_args = spec.get("engine_args") if isinstance(spec.get("engine_args"), dict) else {}
    raw = None
    if engine == "llama.cpp" and engine_args.get("ctx_size") is not None:
        raw = engine_args.get("ctx_size")
    else:
        raw = spec.get("max_context")
    try:
        val = int(raw)
        return val if val > 0 else None
    except (TypeError, ValueError):
        return None


def enrich_models_payload(payload: dict, spec: dict) -> dict:
    """向 GET /v1/models 的 data[] 条目注入真实上下文与引擎元数据。"""
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        return payload
    if not isinstance(spec, dict) or not spec:
        return payload

    engine = str(spec.get("engine") or "").strip()
    modality = str(spec.get("modality") or "").strip()
    spec_model_id = str(spec.get("model_id") or "").strip()
    engine_args = spec.get("engine_args") if isinstance(spec.get("engine_args"), dict) else {}
    max_ctx = get_effective_max_context(spec)
    vision_budget = str(
        engine_args.get("vision_memory_budget") or spec.get("vision_memory_budget") or ""
    ).strip()
    raw_aliases = spec.get("aliases")
    aliases = [str(a).strip() for a in raw_aliases if isinstance(a, str) and str(a).strip()] if isinstance(raw_aliases, list) else []

    out = dict(payload)
    new_data = []
    for entry in payload["data"]:
        if isinstance(entry, dict):
            item = dict(entry)
            if engine == "sd.cpp" and spec_model_id:
                orig_id = str(item.get("id") or "").strip()
                if not orig_id or orig_id == "sd-cpp-local":
                    item["id"] = spec_model_id
                    if orig_id and orig_id != spec_model_id:
                        item["x_upstream_model_id"] = orig_id
            if max_ctx is not None and engine != "sd.cpp":
                item["context_length"] = max_ctx
                item["max_context"] = max_ctx
                item["max_model_len"] = max_ctx
            if engine:
                item["x_engine"] = engine
            if modality:
                item["x_modality"] = modality
            if vision_budget:
                item["x_vision_budget"] = vision_budget
            if aliases:
                item["x_aliases"] = list(aliases)
            new_data.append(item)
        else:
            new_data.append(entry)
    out["data"] = new_data
    return out


def _map_model_alias(payload: dict, spec: dict) -> dict:
    """若请求模型命中 deploy-spec.json 声明的 aliases，透明映射为上游引擎实际注册的 model_id。"""
    if not isinstance(payload, dict) or not isinstance(spec, dict):
        return payload
    req_model = payload.get("model")
    target_model = str(spec.get("model_id") or "").strip()
    raw_aliases = spec.get("aliases")
    if not isinstance(req_model, str) or not target_model or not isinstance(raw_aliases, list):
        return payload
    if req_model in raw_aliases and req_model != target_model:
        mapped = dict(payload)
        mapped["model"] = target_model
        return mapped
    return payload


def _build_bad_gateway_payload(path: str, detail: str) -> dict:
    safe_detail = redact_sensitive(detail, 180) or "upstream unavailable"
    if is_anthropic_path(path):
        return {
            "type": "error",
            "error": {
                "type": "api_error",
                "message": f"upstream bad gateway: {safe_detail}",
            },
        }
    return {
        "error": {
            "type": "api_error",
            "code": "bad_gateway",
            "message": f"upstream bad gateway: {safe_detail}",
        }
    }


def _build_client_error_payload(path: str, code: str, message: str) -> dict:
    safe_msg = redact_sensitive(message, 200)
    if is_anthropic_path(path):
        return {
            "type": "error",
            "error": {
                "type": "invalid_request_error",
                "message": safe_msg,
            },
        }
    return {
        "error": {
            "type": "invalid_request_error",
            "code": code,
            "message": safe_msg,
        }
    }


def _read_bounded(resp: http.client.HTTPResponse, limit: int) -> bytes:
    chunks = []
    total = 0
    while total < limit:
        data = resp.read(min(65536, limit - total))
        if not data:
            break
        chunks.append(data)
        total += len(data)
    return b"".join(chunks)


def _looks_like_json_bytes(raw: bytes, content_type: str) -> bool:
    if "json" in (content_type or "").lower():
        try:
            json.loads(raw.decode("utf-8"))
            return True
        except Exception:
            return False
    stripped = raw.lstrip()
    if stripped.startswith((b"{", b"[")):
        try:
            json.loads(stripped.decode("utf-8"))
            return True
        except Exception:
            return False
    return False


class CompatProxyServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address,
        upstream_host: str = DEFAULT_UPSTREAM_HOST,
        upstream_port: int = DEFAULT_UPSTREAM_PORT,
        spec_path: str = DEFAULT_SPEC_PATH,
        timeout_sec=None,
        max_body_bytes=None,
        fallback_retry=None,
        client_read_timeout_sec=None,
        max_concurrent_requests: int = DEFAULT_MAX_CONCURRENT_REQUESTS,
    ):
        self.upstream_host = upstream_host
        self.upstream_port = int(upstream_port)
        self.spec_path = spec_path
        self.timeout_sec = timeout_sec
        self.max_body_bytes = max_body_bytes
        self.fallback_retry = fallback_retry
        self.client_read_timeout_sec = (
            float(client_read_timeout_sec)
            if client_read_timeout_sec is not None and float(client_read_timeout_sec) > 0
            else DEFAULT_CLIENT_READ_TIMEOUT_SEC
        )
        self.concurrency_sem = threading.BoundedSemaphore(max(4, int(max_concurrent_requests or DEFAULT_MAX_CONCURRENT_REQUESTS)))
        super().__init__(server_address, CompatProxyHandler)

    def effective_timeout(self) -> float:
        return float(self.timeout_sec) if self.timeout_sec is not None else get_timeout_sec()

    def effective_max_body_bytes(self) -> int:
        if self.max_body_bytes is not None:
            return int(self.max_body_bytes)
        spec = load_deploy_spec(self.spec_path)
        return get_max_body_bytes(spec=spec)

    def effective_fallback_retry(self) -> bool:
        return bool(self.fallback_retry) if self.fallback_retry is not None else is_fallback_retry_enabled()


class CompatProxyHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = DEFAULT_CLIENT_READ_TIMEOUT_SEC

    def setup(self):
        super().setup()
        try:
            read_timeout = getattr(self.server, "client_read_timeout_sec", DEFAULT_CLIENT_READ_TIMEOUT_SEC)
            self.connection.settimeout(read_timeout)
        except OSError:
            pass

    def log_message(self, format, *args):
        # 仅输出脱敏后的精简访问日志，严禁回显密钥或敏感体
        try:
            msg = format % args
        except Exception:
            msg = str(format)
        sys.stderr.write(f"[compat_proxy] {self.address_string()} {redact_sensitive(msg, 200)}\n")
        sys.stderr.flush()

    def _send_json(self, status: int, obj: dict):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)
            self.wfile.flush()
        self.close_connection = True

    def _send_raw(self, status: int, content_type: str, body: bytes, extra_headers=None):
        self.send_response(status)
        if content_type:
            self.send_header("Content-Type", content_type)
        if extra_headers:
            for k, v in extra_headers:
                self.send_header(k, v)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        if self.command != "HEAD" and body:
            self.wfile.write(body)
            self.wfile.flush()
        self.close_connection = True

    def _collect_upstream_headers(self, force_identity: bool = False) -> dict:
        out = {}
        for k, v in self.headers.items():
            kl = k.lower()
            if kl in _HOP_BY_HOP_HEADERS:
                continue
            if force_identity and kl == "accept-encoding":
                continue
            out[k] = v
        if force_identity:
            out["Accept-Encoding"] = "identity"
        out["Host"] = f"{self.server.upstream_host}:{self.server.upstream_port}"
        return out

    def _read_request_body(self) -> bytes:
        max_bytes = self.server.effective_max_body_bytes()
        te = (self.headers.get("Transfer-Encoding") or "").lower()
        if "chunked" in te:
            try:
                return read_chunked_body(self.rfile, max_bytes=max_bytes)
            except (socket.timeout, TimeoutError) as exc:
                raise RequestReadTimeoutError("timed out reading chunked request body") from exc

        cl_raw = self.headers.get("Content-Length")
        if cl_raw is None or str(cl_raw).strip() == "":
            return b""
        try:
            content_length = int(str(cl_raw).strip())
        except ValueError as exc:
            raise BadRequestBodyError("invalid Content-Length header") from exc
        if content_length < 0:
            raise BadRequestBodyError("negative Content-Length header")
        if content_length > max_bytes:
            raise PayloadTooLargeError(f"request body {content_length} exceeds limit of {max_bytes} bytes")
        if content_length == 0:
            return b""

        buf = bytearray()
        remaining = content_length
        try:
            while remaining > 0:
                chunk = self.rfile.read(min(remaining, 65536))
                if not chunk:
                    raise BadRequestBodyError("unexpected EOF before reading full Content-Length body")
                buf.extend(chunk)
                remaining -= len(chunk)
        except (socket.timeout, TimeoutError) as exc:
            raise RequestReadTimeoutError("timed out reading request body") from exc
        return bytes(buf)

    def _open_upstream(self, method: str, path: str, headers: dict, body: bytes, timeout: float):
        conn = http.client.HTTPConnection(
            self.server.upstream_host,
            self.server.upstream_port,
            timeout=timeout,
        )
        try:
            req_headers = dict(headers)
            if body or method in ("POST", "PUT", "PATCH"):
                req_headers["Content-Length"] = str(len(body))
            conn.request(method, path, body=body if body else None, headers=req_headers)
            resp = conn.getresponse()
            return conn, resp
        except Exception:
            try:
                conn.close()
            except Exception:
                pass
            raise

    def _stream_upstream_response(self, conn: http.client.HTTPConnection, resp: http.client.HTTPResponse):
        """零缓冲流式透传上游响应（兼容 SSE、分块与定长响应；204/304/1xx 严格无体）。"""
        try:
            content_type = resp.getheader("Content-Type") or ""
            is_sse = "text/event-stream" in content_type.lower()
            raw_cl = resp.getheader("Content-Length")
            no_body_status = resp.status in (204, 304) or (100 <= resp.status < 200)
            use_chunked_out = (
                (not no_body_status)
                and self.request_version >= "HTTP/1.1"
                and self.command != "HEAD"
                and (is_sse or resp.chunked or raw_cl is None)
            )

            self.send_response(resp.status)
            for k, v in resp.getheaders():
                kl = k.lower()
                if kl in _HOP_BY_HOP_HEADERS:
                    continue
                self.send_header(k, v)

            if use_chunked_out:
                self.send_header("Transfer-Encoding", "chunked")
            elif raw_cl is not None and not no_body_status:
                self.send_header("Content-Length", raw_cl)
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            if self.command == "HEAD" or no_body_status:
                return

            read_size = 4096 if (is_sse or resp.chunked) else 65536
            while True:
                chunk = resp.read1(read_size) if hasattr(resp, "read1") else resp.read(read_size)
                if not chunk:
                    break
                if use_chunked_out:
                    self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii"))
                    self.wfile.write(chunk)
                    self.wfile.write(b"\r\n")
                else:
                    self.wfile.write(chunk)
                self.wfile.flush()

            if use_chunked_out:
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, http.client.IncompleteRead, OSError):
            # 流式传输中途客户端断开或上游 EOF 断流时安全退出，不打印堆栈泄漏上下文
            self.close_connection = True
        finally:
            try:
                conn.close()
            except Exception:
                pass

    def _handle_health(self):
        spec = load_deploy_spec(self.server.spec_path)
        engine = str(spec.get("engine") or "").strip()
        headers = self._collect_upstream_headers(force_identity=True)
        probe_path = self.path
        if engine == "sd.cpp":
            # sd-server 未实现 /health 且对所有 API 路径强制验 API Key，
            # 内部使用本机 0600 密钥实时探测 /v1/models，仅返回健康态，绝不泄露凭据或绕过业务鉴权。
            probe_path = "/v1/models"
            has_auth = any(
                k.lower() in ("authorization", "x-api-key") and str(v or "").strip()
                for k, v in headers.items()
            )
            if not has_auth:
                sd_key = read_sd_api_key(self.server.spec_path)
                if sd_key:
                    headers["Authorization"] = f"Bearer {sd_key}"
        conn = None
        try:
            conn, resp = self._open_upstream("GET", probe_path, headers, b"", timeout=3.0)
            body = _read_bounded(resp, 65536)
            status = resp.status
            ctype = resp.getheader("Content-Type") or "application/json; charset=utf-8"
            if 200 <= status < 300:
                if engine == "sd.cpp":
                    try:
                        parsed = json.loads(body.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
                        parsed = None
                    models_list = parsed.get("data") if isinstance(parsed, dict) else None
                    if isinstance(models_list, list) and len(models_list) > 0:
                        self._send_json(200, {"status": "ok", "engine": "sd.cpp"})
                        return
                    self._send_json(
                        503,
                        {
                            "status": "unhealthy",
                            "error": "sd-server has no loaded model",
                            "upstream_status": status,
                        },
                    )
                    return
                self._send_raw(status, ctype, body)
                return
            self._send_json(
                503,
                {
                    "status": "unhealthy",
                    "error": "upstream health check failed",
                    "upstream_status": status,
                },
            )
        except Exception as exc:
            self._send_json(
                503,
                {
                    "status": "unhealthy",
                    "error": f"upstream unavailable: {redact_sensitive(str(exc), 120)}",
                },
            )
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    def _handle_models(self):
        headers = self._collect_upstream_headers(force_identity=True)
        conn = None
        try:
            conn, resp = self._open_upstream(
                "GET", self.path, headers, b"", timeout=min(30.0, self.server.effective_timeout())
            )
            status = resp.status
            ctype = resp.getheader("Content-Type") or "application/json; charset=utf-8"
            body = _read_bounded(resp, MAX_UPSTREAM_JSON_BYTES)
            if 200 <= status < 300:
                try:
                    parsed = json.loads(body.decode("utf-8"))
                except Exception:
                    self._send_raw(status, ctype, body)
                    return
                spec = load_deploy_spec(self.server.spec_path)
                enriched = enrich_models_payload(parsed, spec)
                self._send_json(status, enriched)
                return
            if status == 502 and not _looks_like_json_bytes(body, ctype):
                self._send_json(502, _build_bad_gateway_payload(self.path, "upstream returned non-JSON 502"))
                return
            self._send_raw(status, ctype, body)
        except Exception as exc:
            self._send_json(502, _build_bad_gateway_payload(self.path, str(exc)))
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    def _handle_llm_post(self):
        try:
            raw_body = self._read_request_body()
        except PayloadTooLargeError as exc:
            self._send_json(413, _build_client_error_payload(self.path, "payload_too_large", str(exc)))
            return
        except RequestReadTimeoutError as exc:
            self._send_json(408, _build_client_error_payload(self.path, "request_timeout", str(exc)))
            return
        except BadRequestBodyError as exc:
            self._send_json(400, _build_client_error_payload(self.path, "invalid_request_error", str(exc)))
            return

        try:
            self.connection.settimeout(self.server.effective_timeout())
        except OSError:
            pass

        anthropic = is_anthropic_path(self.path)
        spec = load_deploy_spec(self.server.spec_path)
        spec_max_ctx = get_effective_max_context(spec)

        parsed_payload = None
        sanitized_payload = None
        send_body = raw_body

        if raw_body:
            try:
                candidate = json.loads(raw_body.decode("utf-8"))
            except Exception:
                candidate = None
            if isinstance(candidate, dict):
                parsed_payload = candidate
                if anthropic:
                    sanitized_payload = sanitize_messages_payload(candidate)
                else:
                    sanitized_payload = sanitize_openai_payload(candidate)
                sanitized_payload = _map_model_alias(sanitized_payload, spec)
                send_body = json.dumps(sanitized_payload, ensure_ascii=False).encode("utf-8")

        headers = self._collect_upstream_headers(force_identity=True)
        if parsed_payload is not None and not any(k.lower() == "content-type" for k in headers):
            headers["Content-Type"] = "application/json"

        timeout = self.server.effective_timeout()
        clean_req_path = urllib.parse.urlsplit(self.path or "").path.rstrip("/")
        # 仅对真正生成端点 /v1/messages 开启失败降载重试；/v1/messages/count_tokens 属于只读计数，绝不裁剪消息避免返回虚假偏小 token 数
        allow_retry = (
            clean_req_path == "/v1/messages"
            and self.server.effective_fallback_retry()
            and isinstance(sanitized_payload, dict)
        )

        for attempt in (0, 1):
            conn = None
            try:
                conn, resp = self._open_upstream("POST", self.path, headers, send_body, timeout=timeout)
            except Exception as exc:
                self._send_json(502, _build_bad_gateway_payload(self.path, str(exc)))
                return

            status = resp.status
            ctype = resp.getheader("Content-Type") or ""

            if status == 400:
                try:
                    err_body = _read_bounded(resp, MAX_UPSTREAM_JSON_BYTES)
                except Exception as exc:
                    try:
                        conn.close()
                    except Exception:
                        pass
                    self._send_json(502, _build_bad_gateway_payload(self.path, str(exc)))
                    return
                finally:
                    try:
                        conn.close()
                    except Exception:
                        pass

                err_text = err_body.decode("utf-8", errors="replace")
                err_info = classify_upstream_error(400, err_text)
                if err_info is None:
                    # 普通非超限 400 原样透传，绝不改写也不重试
                    self._send_raw(400, ctype or "application/json; charset=utf-8", err_body)
                    return

                if attempt == 0 and allow_retry:
                    if err_info["kind"] == "vision_budget_exceeded":
                        retry_payload, changed = strip_old_images_for_fallback(sanitized_payload)
                    else:
                        retry_payload, changed = strip_old_thinking_for_fallback(sanitized_payload)
                    if changed:
                        sys.stderr.write(
                            f"[compat_proxy] fallback retry (kind={err_info['kind']}) on {urllib.parse.urlsplit(self.path).path}\n"
                        )
                        sys.stderr.flush()
                        send_body = json.dumps(retry_payload, ensure_ascii=False).encode("utf-8")
                        continue

                normalized = normalize_error_payload(self.path, err_info, spec_max_context=spec_max_ctx)
                self._send_json(400, normalized)
                return

            if status == 502:
                try:
                    bad_body = _read_bounded(resp, 65536)
                except Exception:
                    bad_body = b""
                finally:
                    try:
                        conn.close()
                    except Exception:
                        pass
                if _looks_like_json_bytes(bad_body, ctype):
                    self._send_raw(502, ctype or "application/json; charset=utf-8", bad_body)
                else:
                    self._send_json(502, _build_bad_gateway_payload(self.path, "upstream returned non-JSON 502"))
                return

            # 2xx 及其他状态码：零缓冲流式透传（conn 交由 _stream_upstream_response 关闭）
            self._stream_upstream_response(conn, resp)
            return

    def _handle_passthrough(self):
        try:
            body = self._read_request_body()
        except PayloadTooLargeError as exc:
            self._send_json(413, _build_client_error_payload(self.path, "payload_too_large", str(exc)))
            return
        except RequestReadTimeoutError as exc:
            self._send_json(408, _build_client_error_payload(self.path, "request_timeout", str(exc)))
            return
        except BadRequestBodyError as exc:
            self._send_json(400, _build_client_error_payload(self.path, "invalid_request_error", str(exc)))
            return

        try:
            self.connection.settimeout(self.server.effective_timeout())
        except OSError:
            pass

        headers = self._collect_upstream_headers(force_identity=False)
        conn = None
        try:
            conn, resp = self._open_upstream(
                self.command, self.path, headers, body, timeout=self.server.effective_timeout()
            )
        except Exception as exc:
            self._send_json(502, _build_bad_gateway_payload(self.path, str(exc)))
            return

        if resp.status == 502:
            ctype = resp.getheader("Content-Type") or ""
            try:
                bad_body = _read_bounded(resp, 65536)
            except Exception:
                bad_body = b""
            finally:
                try:
                    conn.close()
                except Exception:
                    pass
            if _looks_like_json_bytes(bad_body, ctype):
                self._send_raw(502, ctype or "application/json; charset=utf-8", bad_body)
            else:
                self._send_json(502, _build_bad_gateway_payload(self.path, "upstream returned non-JSON 502"))
            return

        self._stream_upstream_response(conn, resp)

    def _dispatch(self):
        sem = getattr(self.server, "concurrency_sem", None)
        if sem is not None and not sem.acquire(blocking=False):
            self._send_json(503, _build_client_error_payload(self.path, "overloaded", "compat proxy concurrency limit reached"))
            return
        try:
            clean_path = urllib.parse.urlsplit(self.path or "").path
            if self.command in ("GET", "HEAD") and clean_path == "/health":
                self._handle_health()
                return
            if self.command == "GET" and clean_path == "/v1/models":
                self._handle_models()
                return
            if self.command == "POST" and (is_anthropic_path(clean_path) or is_openai_llm_path(clean_path)):
                self._handle_llm_post()
                return
            self._handle_passthrough()
        finally:
            if sem is not None:
                sem.release()

    def do_GET(self):
        self._dispatch()

    def do_HEAD(self):
        self._dispatch()

    def do_POST(self):
        self._dispatch()

    def do_PUT(self):
        self._dispatch()

    def do_DELETE(self):
        self._dispatch()

    def do_PATCH(self):
        self._dispatch()

    def do_OPTIONS(self):
        self._dispatch()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Colab LLM 上下文兼容代理")
    parser.add_argument("--listen-host", default=DEFAULT_LISTEN_HOST)
    parser.add_argument("--listen-port", type=int, default=DEFAULT_LISTEN_PORT)
    parser.add_argument("--upstream-host", default=DEFAULT_UPSTREAM_HOST)
    parser.add_argument("--upstream-port", type=int, default=DEFAULT_UPSTREAM_PORT)
    parser.add_argument("--spec", default=DEFAULT_SPEC_PATH)
    return parser


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    server = CompatProxyServer(
        (args.listen_host, args.listen_port),
        upstream_host=args.upstream_host,
        upstream_port=args.upstream_port,
        spec_path=args.spec,
    )
    sys.stderr.write(
        f"[compat_proxy] listening on {args.listen_host}:{args.listen_port} -> "
        f"{args.upstream_host}:{args.upstream_port} (spec={args.spec}, "
        f"timeout={server.effective_timeout()}s, max_body={server.effective_max_body_bytes()}, "
        f"fallback_retry={server.effective_fallback_retry()})\n"
    )
    sys.stderr.flush()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
