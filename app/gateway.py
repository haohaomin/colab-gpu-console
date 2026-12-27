#!/usr/bin/env python3
"""统一模型路由网关（Unified Model Gateway）。

对外仅暴露 1 个 OpenAI 兼容入口端口（默认 :18080）：
- GET /health：探活已注册的内部回环槽位，任一槽位就绪即返回 200 及路由摘要；
- GET /v1/models：聚合所有在线槽位模型（去重合并，附带槽位与 GPU 元数据）；
- POST /v1/*（如 /v1/chat/completions、/v1/completions、/v1/embeddings）：
  解析 JSON 请求体中的 model 字段，精确/大小写无关匹配目标槽位，同名模型自动轮询负载均衡，
  并以零缓冲分块流式透传 SSE / 普通 JSON 响应。
"""

import http.client
import http.server
import hmac
import json
import socket
import socketserver
import threading
import time
import urllib.parse

MAX_REQUEST_BODY_BYTES = 16 * 1024 * 1024  # 16 MiB 上限防大请求打爆内存
MAX_CONCURRENT_REQUESTS = 64
CLIENT_READ_TIMEOUT_SEC = 30.0
UPSTREAM_STREAM_TIMEOUT_SEC = 300.0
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


class _GatewayTCPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 64


class UnifiedModelGateway:
    """线程安全的单端口多模型流式路由网关。"""

    def __init__(self, route_provider, bind_host="127.0.0.1", port=18080, api_token="", max_workers=MAX_CONCURRENT_REQUESTS):
        self._route_provider = route_provider
        self.bind_host = str(bind_host or "127.0.0.1")
        self.port = int(port)
        self.api_token = str(api_token or "").strip()
        self._concurrency_sem = threading.BoundedSemaphore(max(4, int(max_workers or MAX_CONCURRENT_REQUESTS)))
        self._lock = threading.Lock()
        self._rr_counters = {}
        self._server = None
        self._thread = None
        self._last_error = ""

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
            clean.append({
                "slot_id": int(item.get("slot_id") or 1),
                "label": str(item.get("label") or f"机器 #{item.get('slot_id') or 1}"),
                "session": str(item.get("session") or ""),
                "gpu": str(item.get("gpu") or ""),
                "model_id": model_id,
                "model_name": model_name,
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

                def _read_body(self):
                    te = (self.headers.get("Transfer-Encoding") or "").lower()
                    if "chunked" in te:
                        return None, "暂不支持 chunked 编码请求体"
                    cl_raw = self.headers.get("Content-Length")
                    if not cl_raw:
                        return b"", ""
                    try:
                        cl = int(cl_raw)
                    except ValueError:
                        return None, "无效的 Content-Length"
                    if cl < 0 or cl > MAX_REQUEST_BODY_BYTES:
                        return None, f"请求体超出限制（最大 {MAX_REQUEST_BODY_BYTES // (1024 * 1024)} MiB）"
                    try:
                        return (self.rfile.read(cl) if cl > 0 else b""), ""
                    except (socket.timeout, TimeoutError):
                        return None, "读取请求体超时"

                def _is_valid_v1_path(self, raw_path):
                    if not raw_path or "\r" in raw_path or "\n" in raw_path:
                        return False
                    parsed = urllib.parse.urlsplit(raw_path)
                    p = parsed.path or ""
                    if not p.startswith("/v1/") or len(p) <= 4:
                        return False
                    if ".." in p.split("/"):
                        return False
                    return True

                def do_OPTIONS(self):
                    self.send_response(204)
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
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
                        path = parsed.path.rstrip("/") or "/"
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
                                self._send_json({
                                    "error": {
                                        "message": "缺少或无效的 API Token（Authorization: Bearer ...）",
                                        "type": "authentication_error",
                                    }
                                }, status=401)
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
                                    models.append(entry)
                            self._send_json({"object": "list", "data": models}, status=200)
                            return

                        self._send_json({
                            "error": {
                                "message": f"统一模型网关仅提供 /health、/v1/models 与 /v1/* 推理转发，未匹配路径：{path}",
                                "type": "invalid_request_error",
                            }
                        }, status=404)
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
                            self._send_json({
                                "error": {
                                    "message": "缺少或无效的 API Token（Authorization: Bearer ...）",
                                    "type": "authentication_error",
                                }
                            }, status=401)
                            return

                        body, err = self._read_body()
                        if err:
                            self._send_json({"error": {"message": err, "type": "invalid_request_error"}}, status=400)
                            return

                        requested_model = ""
                        if body:
                            try:
                                payload = json.loads(body.decode("utf-8"))
                                if isinstance(payload, dict):
                                    requested_model = str(payload.get("model") or "").strip()
                            except Exception:
                                pass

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

                        fwd_headers = {}
                        for k, v in self.headers.items():
                            if k.lower() in HOP_BY_HOP_HEADERS or k.lower() == "content-length":
                                continue
                            fwd_headers[k] = v
                        fwd_headers["Host"] = f"{route['host']}:{route['port']}"
                        fwd_headers["Content-Length"] = str(len(body))
                        fwd_headers["Connection"] = "close"

                        conn = None
                        headers_sent = False
                        try:
                            try:
                                self.connection.settimeout(UPSTREAM_STREAM_TIMEOUT_SEC)
                            except OSError:
                                pass
                            conn = http.client.HTTPConnection(route["host"], route["port"], timeout=UPSTREAM_STREAM_TIMEOUT_SEC)
                            conn.request("POST", self.path, body=body, headers=fwd_headers)
                            up_resp = conn.getresponse()
                            self.send_response(up_resp.status, up_resp.reason)
                            is_stream = False
                            has_content_len = False
                            for hk, hv in up_resp.getheaders():
                                low = hk.lower()
                                if low in HOP_BY_HOP_HEADERS:
                                    continue
                                if low == "content-type" and "text/event-stream" in hv.lower():
                                    is_stream = True
                                if low == "content-length":
                                    has_content_len = True
                                self.send_header(hk, hv)
                            use_chunked = not has_content_len
                            if use_chunked:
                                self.send_header("Transfer-Encoding", "chunked")
                            if is_stream:
                                self.send_header("Cache-Control", "no-cache")
                            self.send_header("X-Colab-Gateway-Slot", str(route["slot_id"]))
                            self.send_header("X-Colab-Gateway-Session", route["session"] or "")
                            self.send_header("Connection", "close")
                            self.end_headers()
                            headers_sent = True

                            chunk_size = 1024 if is_stream else 8192
                            reader = getattr(up_resp, "read1", None) or up_resp.read
                            while True:
                                chunk = reader(chunk_size)
                                if not chunk:
                                    break
                                if use_chunked:
                                    self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii"))
                                    self.wfile.write(chunk)
                                    self.wfile.write(b"\r\n")
                                else:
                                    self.wfile.write(chunk)
                                self.wfile.flush()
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
