#!/usr/bin/env python3
"""统一模型路由网关（Unified Model Gateway）。

对外仅暴露 1 个 OpenAI 兼容入口端口（默认 :18080）：
- GET /health：探活已注册的内部回环槽位，任一槽位就绪即返回 200 及路由摘要；
- GET /v1/models：聚合所有在线槽位模型（去重合并，附带槽位、GPU、模态与引擎元数据）；
- POST /v1/*（如 /v1/chat/completions、/v1/images/generations、/v1/images/edits、/v1/videos）：
  解析 JSON 或 multipart/form-data 请求体中的 model 字段，精确/大小写无关匹配目标槽位，
  同名模型自动轮询负载均衡，并以零缓冲分块流式透传 SSE / JSON / 二进制响应；
- GET /v1/videos/{id}、GET /v1/videos/{id}/content、DELETE /v1/videos/{id}：
  基于有状态 TTL/LRU 映射表将视频进度查询、流式 MP4 下载与任务删除精确路由至原生成槽位。
"""

from collections import OrderedDict
from email.message import Message
import gzip
import http.client
import http.server
import hmac
import json
import os
import re
import socket
import socketserver
import threading
import time
import urllib.parse


def _parse_positive_float_env(name, default):
    raw = str(os.environ.get(name, "") or "").strip()
    if not raw:
        return float(default)
    try:
        val = float(raw)
        if val > 0:
            return val
    except ValueError:
        pass
    return float(default)


MAX_REQUEST_BODY_BYTES = 16 * 1024 * 1024  # 16 MiB 文本请求体上限防打爆内存
MAX_MEDIA_REQUEST_BODY_BYTES = 64 * 1024 * 1024  # 64 MiB 图片/视频媒体请求体上限
MAX_VIDEO_CREATE_RESPONSE_BYTES = 4 * 1024 * 1024  # 4 MiB 视频创建 JSON 响应解析上限
MAX_CONCURRENT_REQUESTS = 64
CLIENT_READ_TIMEOUT_SEC = 30.0
UPSTREAM_STREAM_TIMEOUT_SEC = 300.0
UPSTREAM_MEDIA_TIMEOUT_SEC = _parse_positive_float_env("COLAB_GATEWAY_MEDIA_TIMEOUT_SEC", 600.0)
MAX_VIDEO_TASK_ROUTES = 2000
VIDEO_TASK_TTL_SEC = 7200.0
HOP_BY_HOP_HEADERS = frozenset({
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
})
READY_ROUTE_STATES = frozenset({"online", "ready", ""})

_VIDEO_TASK_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_RESERVED_VIDEO_PATH_SEGMENTS = frozenset({"generations"})
_MAX_MULTIPART_HEADER_BYTES = 16 * 1024
_MAX_MULTIPART_MODEL_VALUE_BYTES = 4096


def _has_unsafe_path_chars(raw_path):
    if not isinstance(raw_path, str) or not raw_path:
        return True
    if any(ch in raw_path for ch in ("\r", "\n", "\x00", "\\")):
        return True
    parsed = urllib.parse.urlsplit(raw_path)
    p = parsed.path or ""
    if ".." in p.split("/"):
        return True
    unquoted = urllib.parse.unquote(p)
    unquoted2 = urllib.parse.unquote(unquoted)
    for candidate in (unquoted, unquoted2):
        if any(ch in candidate for ch in ("\r", "\n", "\x00", "\\")):
            return True
        if ".." in candidate.split("/"):
            return True
    return False


def _is_valid_video_task_id(task_id):
    if not isinstance(task_id, str):
        return False
    if not task_id or ".." in task_id:
        return False
    return bool(_VIDEO_TASK_ID_RE.match(task_id))


def is_media_v1_path(raw_path):
    """判断路径是否属于图片或视频媒体路由（/v1/images/* 或 /v1/videos*）。"""
    if _has_unsafe_path_chars(raw_path):
        return False
    p = urllib.parse.urlsplit(raw_path).path or ""
    return (
        p == "/v1/images"
        or p.startswith("/v1/images/")
        or p == "/v1/videos"
        or p.startswith("/v1/videos/")
    )


def extract_video_task_id(raw_path):
    """从 /v1/videos/{id} 或 /v1/videos/{id}/content 中提取合法视频任务 ID；非法或路径穿越返回 None。"""
    if _has_unsafe_path_chars(raw_path):
        return None
    p = urllib.parse.urlsplit(raw_path).path or ""
    # 拒绝在任务路径中混入百分号编码字符，彻底拦截 %2e%2e / %2f 等编码穿越
    if "%" in p:
        return None
    parts = p.split("/")
    if len(parts) == 4 and parts[0] == "" and parts[1] == "v1" and parts[2] == "videos":
        task_id = parts[3]
    elif len(parts) == 5 and parts[0] == "" and parts[1] == "v1" and parts[2] == "videos" and parts[4] == "content":
        task_id = parts[3]
    else:
        return None
    if task_id.lower() in _RESERVED_VIDEO_PATH_SEGMENTS:
        return None
    if not _is_valid_video_task_id(task_id):
        return None
    return task_id


def _is_video_content_path(raw_path):
    if _has_unsafe_path_chars(raw_path):
        return False
    p = urllib.parse.urlsplit(raw_path).path or ""
    parts = p.split("/")
    return len(parts) == 5 and parts[0] == "" and parts[1] == "v1" and parts[2] == "videos" and parts[4] == "content"


def _is_video_create_path(raw_path):
    if _has_unsafe_path_chars(raw_path):
        return False
    p = (urllib.parse.urlsplit(raw_path).path or "").rstrip("/")
    return p in ("/v1/videos", "/v1/videos/generations")


def _extract_multipart_boundary(content_type):
    if not content_type:
        return None
    msg = Message()
    msg["content-type"] = str(content_type)
    if msg.get_content_type().lower() != "multipart/form-data":
        return None
    boundary = msg.get_param("boundary")
    if isinstance(boundary, tuple):
        boundary = boundary[2]
    if not isinstance(boundary, str):
        return None
    boundary = boundary.strip()
    if not boundary or len(boundary) > 200 or "\r" in boundary or "\n" in boundary:
        return None
    try:
        return boundary.encode("latin-1")
    except UnicodeEncodeError:
        return None


def _find_next_boundary(body, delim, start):
    """在 body[start:] 中查找位于行首的下一个 --boundary 分隔符位置（返回换行符起始索引与分隔符后偏移）。"""
    dlen = len(delim)
    blen = len(body)
    search_pos = start
    while search_pos < blen:
        idx = body.find(delim, search_pos)
        if idx < 0:
            return -1, -1
        # 边界必须位于行首（紧跟 \r\n 或 \n）
        if idx >= 2 and body[idx - 2:idx] == b"\r\n":
            line_end = idx - 2
        elif idx >= 1 and body[idx - 1:idx] == b"\n":
            line_end = idx - 1
        else:
            search_pos = idx + 1
            continue
        after = idx + dlen
        # 边界后必须是 \r\n、\n、-- 或文件末尾
        if after == blen or body[after:after + 2] in (b"\r\n", b"--") or body[after:after + 1] == b"\n":
            return line_end, after
        search_pos = idx + 1
    return -1, -1


def extract_model_from_multipart(content_type, body):
    """使用纯标准库从 multipart/form-data 请求体中安全提取 name="model" 表单字段值。"""
    if not body or not isinstance(body, (bytes, bytearray)):
        return ""
    boundary = _extract_multipart_boundary(content_type)
    if not boundary:
        return ""
    delim = b"--" + boundary
    blen = len(body)

    # 定位首个 boundary（可能在偏移 0 或 preamble 之后的新行首）
    if body.startswith(delim):
        after = len(delim)
    else:
        _, after = _find_next_boundary(body, delim, 0)
        if after < 0:
            return ""

    while 0 <= after < blen:
        # 结束边界 --boundary--
        if body[after:after + 2] == b"--":
            return ""
        if body[after:after + 2] == b"\r\n":
            part_start = after + 2
        elif body[after:after + 1] == b"\n":
            part_start = after + 1
        else:
            return ""

        # 解析当前 part 的头部（限制头部扫描范围，同时比较 CRLF/LF 取最早分隔符避免 LF 请求跨 part 错位）
        hdr_search_limit = min(blen, part_start + _MAX_MULTIPART_HEADER_BYTES)
        crlf_idx = body.find(b"\r\n\r\n", part_start, hdr_search_limit)
        lf_idx = body.find(b"\n\n", part_start, hdr_search_limit)
        if crlf_idx >= 0 and (lf_idx < 0 or crlf_idx <= lf_idx):
            hdr_end, sep_len = crlf_idx, 4
        elif lf_idx >= 0:
            hdr_end, sep_len = lf_idx, 2
        else:
            return ""

        val_start = hdr_end + sep_len
        next_line_end, next_after = _find_next_boundary(body, delim, val_start)
        if next_line_end < 0:
            return ""

        header_raw = body[part_start:hdr_end].decode("latin-1", errors="replace")
        disp_val = ""
        for line in header_raw.splitlines():
            if ":" not in line:
                continue
            hk, hv = line.split(":", 1)
            if hk.strip().lower() == "content-disposition":
                disp_val = hv.strip()
                break

        if disp_val:
            disp_msg = Message()
            disp_msg["content-disposition"] = disp_val
            field_name = disp_msg.get_param("name", header="content-disposition")
            if isinstance(field_name, tuple):
                field_name = field_name[2]
            filename = disp_msg.get_param("filename", header="content-disposition")
            if str(field_name or "").strip() == "model" and filename is None:
                val_len = next_line_end - val_start
                if 0 < val_len <= _MAX_MULTIPART_MODEL_VALUE_BYTES:
                    return body[val_start:next_line_end].decode("utf-8", errors="replace").strip()
                return ""

        after = next_after

    return ""


def extract_requested_model(content_type, body):
    """兼容 JSON 与 multipart/form-data 提取请求体中的 model 字段。"""
    if not body:
        return ""
    ct_low = str(content_type or "").lower()
    if "multipart/form-data" in ct_low:
        return extract_model_from_multipart(content_type, body)
    try:
        payload = json.loads(body.decode("utf-8"))
        if isinstance(payload, dict):
            return str(payload.get("model") or "").strip()
    except Exception:
        pass
    return ""


class _GatewayTCPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 64


class UnifiedModelGateway:
    """线程安全的单端口多模型流式路由网关。"""

    def __init__(
        self,
        route_provider,
        bind_host="127.0.0.1",
        port=18080,
        api_token="",
        max_workers=MAX_CONCURRENT_REQUESTS,
        video_task_ttl_sec=VIDEO_TASK_TTL_SEC,
        max_video_task_routes=MAX_VIDEO_TASK_ROUTES,
    ):
        self._route_provider = route_provider
        self.bind_host = str(bind_host or "127.0.0.1")
        self.port = int(port)
        self.api_token = str(api_token or "").strip()
        self._concurrency_sem = threading.BoundedSemaphore(max(4, int(max_workers or MAX_CONCURRENT_REQUESTS)))
        self._lock = threading.Lock()
        self._rr_counters = {}
        self._video_task_routes = OrderedDict()
        self._video_task_ttl_sec = max(0.01, float(VIDEO_TASK_TTL_SEC if video_task_ttl_sec is None else video_task_ttl_sec))
        self._max_video_task_routes = max(1, int(MAX_VIDEO_TASK_ROUTES if max_video_task_routes is None else max_video_task_routes))
        self._server = None
        self._thread = None
        self._last_error = ""

    def _prune_expired_video_routes_locked(self, now):
        expired = [vid for vid, entry in self._video_task_routes.items() if entry.get("expires_at", 0.0) <= now]
        for vid in expired:
            self._video_task_routes.pop(vid, None)

    def register_video_task_route(self, video_id, route):
        """登记视频任务 ID 与目标槽位的有状态映射（带 TTL 与 LRU 容量上限）。"""
        vid = str(video_id or "").strip()
        if not _is_valid_video_task_id(vid) or not isinstance(route, dict):
            return False
        now = time.monotonic()
        entry = {
            "slot_id": int(route.get("slot_id") or 0),
            "host": str(route.get("host") or "127.0.0.1"),
            "port": int(route.get("port") or 0),
            "session": str(route.get("session") or ""),
            "model_id": str(route.get("model_id") or ""),
            "expires_at": now + self._video_task_ttl_sec,
        }
        with self._lock:
            self._prune_expired_video_routes_locked(now)
            self._video_task_routes[vid] = entry
            self._video_task_routes.move_to_end(vid)
            while len(self._video_task_routes) > self._max_video_task_routes:
                self._video_task_routes.popitem(last=False)
        return True

    def lookup_video_task_route(self, video_id):
        """按 video_id 查询未过期的槽位绑定并刷新 LRU 活跃度。"""
        vid = str(video_id or "").strip()
        if not _is_valid_video_task_id(vid):
            return None
        now = time.monotonic()
        with self._lock:
            entry = self._video_task_routes.get(vid)
            if entry is None:
                return None
            if entry.get("expires_at", 0.0) <= now:
                self._video_task_routes.pop(vid, None)
                return None
            self._video_task_routes.move_to_end(vid)
            return dict(entry)

    def remove_video_task_route(self, video_id):
        """删除视频任务映射条目（用于 DELETE 成功后同步清理）。"""
        vid = str(video_id or "").strip()
        with self._lock:
            return self._video_task_routes.pop(vid, None) is not None

    def resolve_video_task_route(self, video_id):
        """解析视频任务对应的在线槽位；返回 (route, '') | (None, 'not_found') | (None, 'slot_offline')。"""
        entry = self.lookup_video_task_route(video_id)
        if entry is None:
            return None, "not_found"
        ready_routes = self._ready_routes()
        for r in ready_routes:
            if (
                r.get("slot_id") == entry["slot_id"]
                and r.get("host") == entry["host"]
                and r.get("port") == entry["port"]
                and (not entry["session"] or r.get("session") == entry["session"])
            ):
                return r, ""
        return None, "slot_offline"

    def _check_auth(self, headers):
        """配置了 api_token 时要求 Authorization: Bearer <token> 校验；未配置时放行。"""
        if not self.api_token:
            return True
        auth = str(headers.get("Authorization") or "").strip()
        if not auth.lower().startswith("bearer "):
            return False
        token = auth[7:].strip()
        return hmac.compare_digest(token, self.api_token)

    def _build_upstream_auth(self, client_headers=None):
        if client_headers:
            auth = str(client_headers.get("Authorization") or "").strip()
            if auth:
                return auth
        if self.api_token:
            return f"Bearer {self.api_token}"
        return ""

    @property
    def is_running(self):
        with self._lock:
            return self._server is not None and self._thread is not None and self._thread.is_alive()

    @property
    def last_error(self):
        with self._lock:
            return self._last_error

    def get_routes(self):
        try:
            routes = self._route_provider() or []
        except Exception:
            return []
        clean = []
        for item in routes:
            if not isinstance(item, dict):
                continue
            port = int(item.get("internal_port") or item.get("port") or 0)
            if port <= 0 or port > 65535:
                continue
            model_id = str(item.get("model_id") or "").strip()
            model_name = str(item.get("model_name") or model_id).strip()
            modality = str(item.get("modality") or "text").strip() or "text"
            engine = str(item.get("engine") or "").strip()
            clean.append({
                "slot_id": int(item.get("slot_id") or 1),
                "label": str(item.get("label") or f"机器 #{item.get('slot_id') or 1}"),
                "session": str(item.get("session") or ""),
                "gpu": str(item.get("gpu") or ""),
                "model_id": model_id,
                "model_name": model_name,
                "modality": modality,
                "engine": engine,
                "aliases": [
                    str(a).strip() for a in (item.get("aliases") or []) if str(a).strip()
                ],
                "host": str(item.get("host") or "127.0.0.1"),
                "port": port,
                "state": str(item.get("state") or "online"),
            })
        return clean

    def _ready_routes(self):
        return [r for r in self.get_routes() if r.get("state") in READY_ROUTE_STATES]

    def _probe_backend_health(self, host, port, timeout=1.5):
        conn = None
        try:
            conn = http.client.HTTPConnection(host, int(port), timeout=timeout)
            conn.request("GET", "/health")
            resp = conn.getresponse()
            resp.read()
            return 200 <= resp.status < 300
        except Exception:
            return False
        finally:
            if conn:
                try:
                    conn.close()
                except Exception:
                    pass

    def _fetch_backend_models(self, route, timeout=2.0, auth_header=""):
        conn = None
        try:
            conn = http.client.HTTPConnection(route["host"], route["port"], timeout=timeout)
            req_headers = {}
            if auth_header:
                req_headers["Authorization"] = auth_header
            conn.request("GET", "/v1/models", headers=req_headers)
            resp = conn.getresponse()
            raw = resp.read()
            if 200 <= resp.status < 300:
                payload = json.loads(raw.decode("utf-8", errors="replace"))
                if isinstance(payload, dict) and isinstance(payload.get("data"), list):
                    return payload["data"]
        except Exception:
            pass
        finally:
            if conn:
                try:
                    conn.close()
                except Exception:
                    pass
        # 仅当后端本身确属在线就绪且探活通过时才回退合成模型条目，避免未就绪槽位伪造 200 模型
        if route.get("model_id") and route.get("state") in READY_ROUTE_STATES:
            if self._probe_backend_health(route["host"], route["port"], timeout=1.0):
                return [{
                    "id": route["model_id"],
                    "object": "model",
                    "owned_by": f"colab-slot-{route['slot_id']}",
                }]
        return []

    def select_route(self, requested_model):
        """按 model 字段匹配在线就绪槽位；同名模型自动轮询负载均衡。"""
        routes = self._ready_routes()
        if not routes:
            return None, []

        req = str(requested_model or "").strip()
        req_low = req.lower()

        def _keys_for(r):
            ks = set()
            for k in (r.get("model_id"), r.get("model_name"), *(r.get("aliases") or [])):
                s = str(k or "").strip().lower()
                if s:
                    ks.add(s)
                    # 同时兼容不带仓库前缀的短名（如 org/model -> model）
                    if "/" in s:
                        ks.add(s.rsplit("/", 1)[-1])
            return ks

        matched = []
        if req_low:
            # 1. 精确匹配 model_id / model_name / aliases
            for r in routes:
                if req_low in _keys_for(r):
                    matched.append(r)
            # 2. 次级模糊子串匹配（仅当请求名与候选键均 >= 3 字符，防止单字符误路由）
            if not matched and len(req_low) >= 3:
                for r in routes:
                    keys = _keys_for(r)
                    if any(req_low in k or k in req_low for k in keys if len(k) >= 3):
                        matched.append(r)
        elif len(routes) == 1:
            matched = list(routes)

        # 未指定模型且有多台时，允许轮询全部在线路由兜底
        if not req_low and not matched:
            matched = list(routes)

        if not matched:
            avail = []
            for r in routes:
                mid = r.get("model_id") or r.get("model_name")
                if mid and mid not in avail:
                    avail.append(mid)
            return None, avail

        rr_key = req_low or "__default__"
        with self._lock:
            idx = self._rr_counters.get(rr_key, 0)
            chosen = matched[idx % len(matched)]
            self._rr_counters[rr_key] = (idx + 1) % 1000000
        return chosen, []

    def snapshot_status(self, probe_health=False):
        routes = self.get_routes()
        enriched = []
        for r in routes:
            item = dict(r)
            if probe_health:
                item["healthy"] = self._probe_backend_health(r["host"], r["port"], timeout=1.0)
            enriched.append(item)
        return {
            "active": self.is_running,
            "bind_host": self.bind_host,
            "port": self.port,
            "error": self.last_error,
            "route_count": len(enriched),
            "routes": enriched,
        }

    def start(self):
        with self._lock:
            if self._server is not None and self._thread is not None and self._thread.is_alive():
                return True, ""
            gateway = self

            class _Handler(http.server.BaseHTTPRequestHandler):
                protocol_version = "HTTP/1.1"
                timeout = CLIENT_READ_TIMEOUT_SEC

                def setup(self):
                    super().setup()
                    try:
                        self.connection.settimeout(CLIENT_READ_TIMEOUT_SEC)
                    except OSError:
                        pass

                def log_message(self, fmt, *args):
                    return

                def _send_json(self, obj, status=200):
                    raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Length", str(len(raw)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(raw)

                def _send_auth_error(self):
                    self._send_json({
                        "error": {
                            "message": "缺少或无效的 API Token（Authorization: Bearer ...）",
                            "type": "authentication_error",
                        }
                    }, status=401)

                def _read_body(self, max_bytes=MAX_REQUEST_BODY_BYTES):
                    te = (self.headers.get("Transfer-Encoding") or "").lower()
                    if "chunked" in te:
                        return None, "暂不支持 chunked 编码请求体", 400
                    cl_raw = self.headers.get("Content-Length")
                    if not cl_raw:
                        return b"", "", 200
                    try:
                        cl = int(cl_raw)
                    except ValueError:
                        return None, "无效的 Content-Length", 400
                    if cl < 0:
                        return None, "无效的 Content-Length", 400
                    if cl > max_bytes:
                        self.close_connection = True
                        return None, f"请求体超出限制（最大 {max_bytes // (1024 * 1024)} MiB）", 413
                    try:
                        return (self.rfile.read(cl) if cl > 0 else b""), "", 200
                    except (socket.timeout, TimeoutError):
                        return None, "读取请求体超时", 400

                def _is_valid_v1_path(self, raw_path):
                    if _has_unsafe_path_chars(raw_path):
                        return False
                    parsed = urllib.parse.urlsplit(raw_path)
                    p = parsed.path or ""
                    if not p.startswith("/v1/") or len(p) <= 4:
                        return False
                    return True

                def _send_video_lookup_error(self, video_id, reason):
                    if reason == "slot_offline":
                        self._send_json({
                            "error": {
                                "message": f"创建视频任务「{video_id}」的推理槽位已离线，无法继续查询或下载该任务",
                                "type": "slot_offline",
                            }
                        }, status=503)
                    else:
                        self._send_json({
                            "error": {
                                "message": f"未找到视频任务「{video_id}」或该任务路由记录已过期",
                                "type": "video_not_found",
                            }
                        }, status=404)

                def _proxy_request(
                    self,
                    method,
                    route,
                    body=None,
                    timeout=UPSTREAM_STREAM_TIMEOUT_SEC,
                    capture_video_id=False,
                    delete_video_id=None,
                ):
                    fwd_headers = {}
                    for k, v in self.headers.items():
                        low = k.lower()
                        if low in HOP_BY_HOP_HEADERS or low == "content-length":
                            continue
                        if capture_video_id and low == "accept-encoding":
                            continue
                        fwd_headers[k] = v
                    if capture_video_id:
                        fwd_headers["Accept-Encoding"] = "identity"
                    fwd_headers["Host"] = f"{route['host']}:{route['port']}"
                    if body is not None:
                        fwd_headers["Content-Length"] = str(len(body))
                    fwd_headers["Connection"] = "close"

                    conn = None
                    headers_sent = False
                    try:
                        try:
                            self.connection.settimeout(timeout)
                        except OSError:
                            pass
                        conn = http.client.HTTPConnection(route["host"], route["port"], timeout=timeout)
                        conn.request(method, self.path, body=body, headers=fwd_headers)
                        up_resp = conn.getresponse()

                        if delete_video_id and 200 <= up_resp.status < 300:
                            gateway.remove_video_task_route(delete_video_id)

                        up_headers = up_resp.getheaders()
                        up_ct = ""
                        up_ce = ""
                        up_cl = None
                        for hk, hv in up_headers:
                            low = hk.lower()
                            if low == "content-type":
                                up_ct = hv.lower()
                            elif low == "content-encoding":
                                up_ce = hv.lower()
                            elif low == "content-length":
                                try:
                                    up_cl = int(hv)
                                except ValueError:
                                    up_cl = None

                        is_json_ct = ("application/json" in up_ct) or ("+json" in up_ct)
                        reader = getattr(up_resp, "read1", None) or up_resp.read

                        # 异步视频创建：安全读取 <= 4 MiB 的 JSON 响应提取任务 ID 并绑定原槽位（兼容上游 gzip 响应）
                        buffered_prefix = None
                        if (
                            capture_video_id
                            and 200 <= up_resp.status < 300
                            and is_json_ct
                            and (up_cl is None or 0 <= up_cl <= MAX_VIDEO_CREATE_RESPONSE_BYTES)
                        ):
                            buf = bytearray()
                            exceeded = False
                            while True:
                                chunk = reader(8192)
                                if not chunk:
                                    break
                                buf.extend(chunk)
                                if len(buf) > MAX_VIDEO_CREATE_RESPONSE_BYTES:
                                    exceeded = True
                                    break
                            if not exceeded:
                                raw_json = bytes(buf)
                                try:
                                    decode_bytes = raw_json
                                    if "gzip" in up_ce:
                                        decode_bytes = gzip.decompress(raw_json)
                                    parsed_obj = json.loads(decode_bytes.decode("utf-8"))
                                    if isinstance(parsed_obj, dict):
                                        vid = parsed_obj.get("id")
                                        if isinstance(vid, str) and _is_valid_video_task_id(vid.strip()):
                                            gateway.register_video_task_route(vid.strip(), route)
                                except Exception:
                                    pass
                                self.send_response(up_resp.status, up_resp.reason)
                                for hk, hv in up_headers:
                                    low = hk.lower()
                                    if low in HOP_BY_HOP_HEADERS or low == "content-length":
                                        continue
                                    self.send_header(hk, hv)
                                self.send_header("Content-Length", str(len(raw_json)))
                                self.send_header("X-Colab-Gateway-Slot", str(route["slot_id"]))
                                self.send_header("X-Colab-Gateway-Session", route["session"] or "")
                                self.send_header("Connection", "close")
                                self.end_headers()
                                headers_sent = True
                                if raw_json:
                                    self.wfile.write(raw_json)
                                    self.wfile.flush()
                                return
                            buffered_prefix = bytes(buf)

                        no_body_status = up_resp.status in (204, 304) or (100 <= up_resp.status < 200)
                        self.send_response(up_resp.status, up_resp.reason)
                        is_stream = False
                        has_content_len = False
                        for hk, hv in up_headers:
                            low = hk.lower()
                            if low in HOP_BY_HOP_HEADERS:
                                continue
                            if low == "content-type" and "text/event-stream" in hv.lower():
                                is_stream = True
                            if low == "content-length":
                                has_content_len = True
                            self.send_header(hk, hv)
                        use_chunked = (not has_content_len) and (not no_body_status)
                        if use_chunked:
                            self.send_header("Transfer-Encoding", "chunked")
                        if is_stream:
                            self.send_header("Cache-Control", "no-cache")
                        self.send_header("X-Colab-Gateway-Slot", str(route["slot_id"]))
                        self.send_header("X-Colab-Gateway-Session", route["session"] or "")
                        self.send_header("Connection", "close")
                        self.end_headers()
                        headers_sent = True

                        if no_body_status:
                            return

                        def _write_out(data):
                            if use_chunked:
                                self.wfile.write(f"{len(data):x}\r\n".encode("ascii"))
                                self.wfile.write(data)
                                self.wfile.write(b"\r\n")
                            else:
                                self.wfile.write(data)
                            self.wfile.flush()

                        if buffered_prefix:
                            _write_out(buffered_prefix)

                        is_media_binary = (
                            up_ct.startswith("video/")
                            or up_ct.startswith("image/")
                            or up_ct.startswith("application/octet-stream")
                        )
                        chunk_size = 1024 if is_stream else (65536 if is_media_binary else 8192)
                        while True:
                            chunk = reader(chunk_size)
                            if not chunk:
                                break
                            _write_out(chunk)
                        if use_chunked:
                            self.wfile.write(b"0\r\n\r\n")
                            self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        self.close_connection = True
                    except Exception as exc:
                        self.close_connection = True
                        if not headers_sent:
                            try:
                                self._send_json({
                                    "error": {
                                        "message": f"转发到槽位 #{route['slot_id']}（{route['session'] or route['model_id']}）失败：{exc}",
                                        "type": "upstream_error",
                                    }
                                }, status=502)
                            except Exception:
                                pass
                    finally:
                        if conn:
                            try:
                                conn.close()
                            except Exception:
                                pass

                def do_OPTIONS(self):
                    self.send_response(204)
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
                    self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
                    self.send_header("Content-Length", "0")
                    self.send_header("Connection", "close")
                    self.end_headers()

                def do_GET(self):
                    if not gateway._concurrency_sem.acquire(blocking=False):
                        self._send_json({"error": {"message": "网关并发请求已满，请稍后重试", "type": "overloaded"}}, status=503)
                        return
                    try:
                        parsed = urllib.parse.urlsplit(self.path)
                        raw_clean_path = parsed.path or "/"
                        path = raw_clean_path.rstrip("/") or "/"
                        if path == "/health":
                            routes = gateway._ready_routes()
                            healthy_routes = []
                            for r in routes:
                                ok = gateway._probe_backend_health(r["host"], r["port"], timeout=1.2)
                                if ok:
                                    healthy_routes.append({
                                        "slot_id": r["slot_id"],
                                        "session": r["session"],
                                        "gpu": r["gpu"],
                                        "model_id": r["model_id"],
                                        "model_name": r["model_name"],
                                        "modality": r["modality"],
                                        "engine": r["engine"],
                                    })
                            if healthy_routes:
                                body = {
                                    "ok": True,
                                    "mode": "unified_gateway",
                                    "online_count": len(healthy_routes),
                                }
                                if gateway._check_auth(self.headers):
                                    body["routes"] = healthy_routes
                                self._send_json(body, status=200)
                            else:
                                self._send_json({
                                    "ok": False,
                                    "mode": "unified_gateway",
                                    "online_count": 0,
                                    "msg": "暂无在线推理后端",
                                }, status=503)
                            return

                        if path == "/v1/models":
                            if not gateway._check_auth(self.headers):
                                self._send_auth_error()
                                return
                            routes = gateway._ready_routes()
                            auth_header = gateway._build_upstream_auth(self.headers)
                            seen = set()
                            models = []
                            for r in routes:
                                items = gateway._fetch_backend_models(r, timeout=1.5, auth_header=auth_header)
                                for m in items:
                                    mid = str((m or {}).get("id") or r.get("model_id") or "").strip()
                                    if not mid or mid in seen:
                                        continue
                                    seen.add(mid)
                                    entry = dict(m) if isinstance(m, dict) else {"id": mid, "object": "model"}
                                    entry.setdefault("object", "model")
                                    entry["x_slot_id"] = r["slot_id"]
                                    entry["x_gpu"] = r["gpu"]
                                    entry["x_session"] = r["session"]
                                    entry["x_modality"] = r.get("modality") or "text"
                                    entry["x_engine"] = r.get("engine") or ""
                                    models.append(entry)
                            self._send_json({"object": "list", "data": models}, status=200)
                            return

                        if raw_clean_path == "/v1/videos" or raw_clean_path.startswith("/v1/videos/"):
                            if not gateway._check_auth(self.headers):
                                self._send_auth_error()
                                return
                            video_id = extract_video_task_id(self.path)
                            if not video_id:
                                self._send_json({
                                    "error": {
                                        "message": f"非法的视频任务路径：{self.path}",
                                        "type": "invalid_request_error",
                                    }
                                }, status=404)
                                return
                            route, reason = gateway.resolve_video_task_route(video_id)
                            if not route:
                                self._send_video_lookup_error(video_id, reason)
                                return
                            self._proxy_request("GET", route, body=None, timeout=UPSTREAM_MEDIA_TIMEOUT_SEC)
                            return

                        self._send_json({
                            "error": {
                                "message": f"统一模型网关仅提供 /health、/v1/models、/v1/videos/{{id}} 与 /v1/* 推理转发，未匹配路径：{path}",
                                "type": "invalid_request_error",
                            }
                        }, status=404)
                    finally:
                        gateway._concurrency_sem.release()

                def do_DELETE(self):
                    if not gateway._concurrency_sem.acquire(blocking=False):
                        self._send_json({"error": {"message": "网关并发请求已满，请稍后重试", "type": "overloaded"}}, status=503)
                        return
                    try:
                        if not gateway._check_auth(self.headers):
                            self._send_auth_error()
                            return

                        video_id = extract_video_task_id(self.path)
                        if not video_id or _is_video_content_path(self.path):
                            self._send_json({
                                "error": {
                                    "message": f"统一模型网关 DELETE 仅支持 /v1/videos/{{id}}，未匹配路径：{self.path}",
                                    "type": "invalid_request_error",
                                }
                            }, status=404)
                            return

                        route, reason = gateway.resolve_video_task_route(video_id)
                        if not route:
                            self._send_video_lookup_error(video_id, reason)
                            return

                        self._proxy_request(
                            "DELETE",
                            route,
                            body=None,
                            timeout=UPSTREAM_MEDIA_TIMEOUT_SEC,
                            delete_video_id=video_id,
                        )
                    finally:
                        gateway._concurrency_sem.release()

                def do_POST(self):
                    if not gateway._concurrency_sem.acquire(blocking=False):
                        self._send_json({"error": {"message": "网关并发请求已满，请稍后重试", "type": "overloaded"}}, status=503)
                        return
                    try:
                        if not self._is_valid_v1_path(self.path):
                            self._send_json({
                                "error": {
                                    "message": f"统一模型网关仅允许转发 /v1/* 路径，已拒绝：{self.path}",
                                    "type": "invalid_request_error",
                                }
                            }, status=404)
                            return

                        if not gateway._check_auth(self.headers):
                            self._send_auth_error()
                            return

                        is_media = is_media_v1_path(self.path)
                        max_body_bytes = MAX_MEDIA_REQUEST_BODY_BYTES if is_media else MAX_REQUEST_BODY_BYTES
                        upstream_timeout = UPSTREAM_MEDIA_TIMEOUT_SEC if is_media else UPSTREAM_STREAM_TIMEOUT_SEC

                        if is_media:
                            try:
                                self.connection.settimeout(max(120.0, upstream_timeout))
                            except OSError:
                                pass

                        body, err, err_status = self._read_body(max_bytes=max_body_bytes)
                        if err:
                            self._send_json({"error": {"message": err, "type": "invalid_request_error"}}, status=err_status)
                            return

                        requested_model = extract_requested_model(self.headers.get("Content-Type"), body)

                        route, available = gateway.select_route(requested_model)
                        if not route:
                            if available:
                                msg = f"未找到匹配模型「{requested_model}」的在线机器；当前可用模型：{', '.join(available)}"
                                status = 404
                            else:
                                msg = "当前没有在线的模型推理后端，请先在控制台启动对应机器"
                                status = 503
                            self._send_json({
                                "error": {
                                    "message": msg,
                                    "type": "model_not_found" if status == 404 else "service_unavailable",
                                    "available_models": available,
                                }
                            }, status=status)
                            return

                        self._proxy_request(
                            "POST",
                            route,
                            body=body,
                            timeout=upstream_timeout,
                            capture_video_id=_is_video_create_path(self.path),
                        )
                    finally:
                        gateway._concurrency_sem.release()

            try:
                srv = _GatewayTCPServer((self.bind_host, self.port), _Handler)
            except OSError as exc:
                self._last_error = f"端口 {self.port} 绑定失败：{exc}"
                return False, self._last_error

            t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.5}, daemon=True, name=f"model-gateway-{self.port}")
            t.start()
            self._server = srv
            self._thread = t
            self._last_error = ""
            return True, ""

    def stop(self):
        with self._lock:
            srv = self._server
            t = self._thread
            self._server = None
            self._thread = None
        if srv is not None:
            try:
                srv.shutdown()
            except Exception:
                pass
            try:
                srv.server_close()
            except Exception:
                pass
        if t is not None and t.is_alive():
            t.join(timeout=2.0)
