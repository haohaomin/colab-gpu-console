#!/usr/bin/env python3
"""统一模型路由网关多模态与异步视频路由测试（覆盖 S12–S16）。

全部接缝测试均启动真实本地 Mock 上游 HTTP Server 与 UnifiedModelGateway，
通过真实 TCP/HTTP 请求验证 JSON/Multipart 路由、64 MiB/16 MiB 体量分级、
有状态视频任务绑定、流式大视频下载完整性、LRU/TTL/槽位离线兜底、
三模态 `/v1/models` 聚合与全端点 `API_TOKEN` 鉴权。
"""

import hashlib
import http.client
import http.server
import json
import os
import socket
import socketserver
import sys
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))

import gateway as gw_mod  # noqa: E402


def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _build_multipart(fields, boundary="----ColabMediaBoundary7MA4YWxkTrZu0gW"):
    """构造标准 multipart/form-data 请求体与 Content-Type 头。"""
    chunks = []
    for item in fields:
        name = item["name"]
        value = item["value"]
        filename = item.get("filename")
        ctype = item.get("content_type")
        chunks.append(f"--{boundary}\r\n".encode("ascii"))
        if filename is not None:
            chunks.append(
                f'Content-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'.encode("utf-8")
            )
            chunks.append(f"Content-Type: {ctype or 'application/octet-stream'}\r\n\r\n".encode("ascii"))
        else:
            chunks.append(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode("utf-8"))
        if isinstance(value, str):
            chunks.append(value.encode("utf-8"))
        else:
            chunks.append(bytes(value))
        chunks.append(b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode("ascii"))
    return f'multipart/form-data; boundary="{boundary}"', b"".join(chunks)


def _start_mock_server(handler_cls):
    class _ThreadedServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
        allow_reuse_address = True
        daemon_threads = True

    srv = _ThreadedServer(("127.0.0.1", 0), handler_cls)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    t.start()
    return srv, port


def _stop_server(srv):
    if srv is None:
        return
    try:
        srv.shutdown()
    except Exception:
        pass
    try:
        srv.server_close()
    except Exception:
        pass


def _http_req(port, method, path, body=None, headers=None, timeout=10.0):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        resp = conn.getresponse()
        raw = resp.read()
        hdrs = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, hdrs, raw
    finally:
        conn.close()


def _send_raw_oversized_header(port, path, declared_length, content_type="application/json", auth_token=""):
    """只发声明超大 Content-Length 的 HTTP 头，验证网关在不读取全量请求体的情况下立即返回 413。"""
    headers = [
        f"POST {path} HTTP/1.1",
        f"Host: 127.0.0.1:{port}",
        f"Content-Type: {content_type}",
        f"Content-Length: {declared_length}",
        "Connection: close",
    ]
    if auth_token:
        headers.append(f"Authorization: Bearer {auth_token}")
    req_bytes = ("\r\n".join(headers) + "\r\n\r\n").encode("ascii")

    with socket.create_connection(("127.0.0.1", port), timeout=5.0) as sock:
        sock.sendall(req_bytes)
        chunks = []
        while True:
            data = sock.recv(4096)
            if not data:
                break
            chunks.append(data)
    raw = b"".join(chunks)
    head, _, body = raw.partition(b"\r\n\r\n")
    status_line = head.split(b"\r\n", 1)[0].decode("ascii", errors="replace")
    status = int(status_line.split()[1])
    return status, json.loads(body.decode("utf-8"))


class TestMediaGatewayHelpers(unittest.TestCase):
    """纯工具函数、常量与安全边界单测。"""

    def test_constants_and_defaults(self):
        self.assertEqual(gw_mod.MAX_REQUEST_BODY_BYTES, 32 * 1024 * 1024)
        self.assertEqual(gw_mod.MAX_MEDIA_REQUEST_BODY_BYTES, 64 * 1024 * 1024)
        self.assertEqual(gw_mod.UPSTREAM_STREAM_TIMEOUT_SEC, 600.0)
        self.assertGreaterEqual(gw_mod.UPSTREAM_MEDIA_TIMEOUT_SEC, 1.0)
        self.assertEqual(gw_mod.MAX_VIDEO_TASK_ROUTES, 2000)
        self.assertEqual(gw_mod.VIDEO_TASK_TTL_SEC, 7200.0)
        # 环境变量解析校验（有效值与非法值回退）
        old = os.environ.get("COLAB_GATEWAY_MEDIA_TIMEOUT_SEC")
        try:
            os.environ["COLAB_GATEWAY_MEDIA_TIMEOUT_SEC"] = "900"
            self.assertEqual(gw_mod._parse_positive_float_env("COLAB_GATEWAY_MEDIA_TIMEOUT_SEC", 600.0), 900.0)
            os.environ["COLAB_GATEWAY_MEDIA_TIMEOUT_SEC"] = "not-a-number"
            self.assertEqual(gw_mod._parse_positive_float_env("COLAB_GATEWAY_MEDIA_TIMEOUT_SEC", 600.0), 600.0)
            os.environ["COLAB_GATEWAY_MEDIA_TIMEOUT_SEC"] = "-5"
            self.assertEqual(gw_mod._parse_positive_float_env("COLAB_GATEWAY_MEDIA_TIMEOUT_SEC", 600.0), 600.0)
        finally:
            if old is None:
                os.environ.pop("COLAB_GATEWAY_MEDIA_TIMEOUT_SEC", None)
            else:
                os.environ["COLAB_GATEWAY_MEDIA_TIMEOUT_SEC"] = old

    def test_is_media_v1_path(self):
        for p in (
            "/v1/images/generations",
            "/v1/images/edits",
            "/v1/images/variations",
            "/v1/videos",
            "/v1/videos/",
            "/v1/videos/generations",
            "/v1/videos/vid_123",
            "/v1/videos/vid_123/content",
            "/v1/videos/vid_123/content?download=1",
        ):
            self.assertTrue(gw_mod.is_media_v1_path(p), f"应识别为媒体路径: {p}")

        for p in (
            "",
            None,
            "/health",
            "/v1/models",
            "/v1/chat/completions",
            "/v1/completions",
            "/v1/embeddings",
            "/v1/images2/generations",
            "/v1/videos2/generations",
            "/v1/images/../chat/completions",
            "/v1/videos/%2e%2e/models",
            "/v1/videos/vid_1\r\nX-Inject: 1",
        ):
            self.assertFalse(gw_mod.is_media_v1_path(p), f"不应识别为媒体路径: {p!r}")

    def test_extract_video_task_id_strict_validation(self):
        self.assertEqual(gw_mod.extract_video_task_id("/v1/videos/vid_abc123"), "vid_abc123")
        self.assertEqual(gw_mod.extract_video_task_id("/v1/videos/video-01.v2/content"), "video-01.v2")
        self.assertEqual(gw_mod.extract_video_task_id("/v1/videos/task_999/content?variant=mp4"), "task_999")

        bad_paths = [
            "",
            None,
            "/v1/videos",
            "/v1/videos/",
            "/v1/videos/generations",
            "/v1/videos/generations/content",
            "/v1/videos/..",
            "/v1/videos/.",
            "/v1/videos/../models",
            "/v1/videos/vid..123",
            "/v1/videos/%2e%2e",
            "/v1/videos/vid%2f123",
            "/v1/videos/vid_1/other",
            "/v1/videos/vid_1/content/extra",
            "/v1/videos/vid 123",
            "/v1/videos/-badstart",
            "/v1/videos/vid_1\r\nfoo",
            "/v1/images/generations",
        ]
        for p in bad_paths:
            self.assertIsNone(gw_mod.extract_video_task_id(p), f"非法路径应返回 None: {p!r}")

    def test_extract_requested_model_json_and_multipart(self):
        # JSON
        self.assertEqual(
            gw_mod.extract_requested_model("application/json", b'{"model":"flux-schnell","prompt":"cat"}'),
            "flux-schnell",
        )
        # Multipart: model 在大二进制文件之后，且二进制中包含伪 boundary 噪声
        fake_png = b"\x89PNG\r\n\x1a\n" + b"noise--BoundaryXYZnot-at-bol" + b"\x00\xff" * 2048
        ct, body = _build_multipart(
            [
                {"name": "image", "filename": "src.png", "content_type": "image/png", "value": fake_png},
                {"name": "prompt", "value": "cyberpunk city"},
                {"name": "model", "value": "  FLUX.1-schnell-Q4  "},
            ],
            boundary="BoundaryXYZ",
        )
        self.assertEqual(gw_mod.extract_requested_model(ct, body), "FLUX.1-schnell-Q4")

        # 带 filename="model.bin" 且 name="model" 的文件字段不应被误当作文本 model 字段
        ct2, body2 = _build_multipart(
            [
                {"name": "model", "filename": "weights.bin", "value": b"binary-blob"},
                {"name": "model", "value": "sdxl-turbo"},
            ],
            boundary="B2",
        )
        self.assertEqual(gw_mod.extract_requested_model(ct2, body2), "sdxl-turbo")

        # 非法 JSON 与损坏 multipart 不抛异常
        self.assertEqual(gw_mod.extract_requested_model("application/json", b"{bad-json"), "")
        self.assertEqual(gw_mod.extract_requested_model("multipart/form-data", b"no-boundary"), "")

    def test_get_routes_default_modality_and_engine(self):
        gw = gw_mod.UnifiedModelGateway(
            lambda: [
                {"slot_id": 1, "model_id": "qwen3-8b", "internal_port": 19001},
                {"slot_id": 2, "model_id": "flux-schnell", "internal_port": 19002, "modality": "image", "engine": "sd.cpp"},
            ]
        )
        routes = gw.get_routes()
        self.assertEqual(len(routes), 2)
        self.assertEqual(routes[0]["modality"], "text")
        self.assertEqual(routes[0]["engine"], "")
        self.assertEqual(routes[1]["modality"], "image")
        self.assertEqual(routes[1]["engine"], "sd.cpp")


class TestMediaGatewayIntegration(unittest.TestCase):
    """真实本地 Mock 上游 + UnifiedModelGateway 端到端 HTTP 接缝测试（S12–S16）。"""

    def _make_text_backend(self, tag, model_id):
        hits = []

        class _TextHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_GET(self):
                if self.path == "/health":
                    raw = json.dumps({"ok": True, "backend": tag}).encode("utf-8")
                elif self.path == "/v1/models":
                    raw = json.dumps({"object": "list", "data": [{"id": model_id, "object": "model"}]}).encode("utf-8")
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_POST(self):
                cl = int(self.headers.get("Content-Length") or "0")
                payload = json.loads(self.rfile.read(cl).decode("utf-8")) if cl else {}
                hits.append((self.path, payload.get("model")))
                if payload.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    self.wfile.write(f'data: {{"backend":"{tag}","delta":"hi"}}\n\n'.encode("utf-8"))
                    self.wfile.flush()
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    return
                raw = json.dumps({"backend": tag, "model": payload.get("model"), "choices": []}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        srv, port = _start_mock_server(_TextHandler)
        return srv, port, hits

    def _make_image_backend(self, tag, model_id):
        hits = []

        class _ImageHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_GET(self):
                if self.path == "/health":
                    raw = json.dumps({"ok": True, "backend": tag}).encode("utf-8")
                elif self.path == "/v1/models":
                    raw = json.dumps({"object": "list", "data": [{"id": model_id, "object": "model"}]}).encode("utf-8")
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_POST(self):
                cl = int(self.headers.get("Content-Length") or "0")
                raw_in = self.rfile.read(cl) if cl else b""
                ct = self.headers.get("Content-Type") or ""
                hits.append({
                    "path": self.path,
                    "content_type": ct,
                    "body_len": len(raw_in),
                    "body_sha256": hashlib.sha256(raw_in).hexdigest(),
                })
                raw = json.dumps({
                    "created": int(time.time()),
                    "backend": tag,
                    "path": self.path,
                    "received_bytes": len(raw_in),
                    "data": [{"b64_json": "iVBORw0KGgo="}],
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        srv, port = _start_mock_server(_ImageHandler)
        return srv, port, hits

    def _make_video_backend(self, tag, model_id, delete_status=200, chunked_video=False, mp4_payload=None):
        state = {
            "counter": 0,
            "tasks": {},
            "hits": [],
            "lock": threading.Lock(),
            "mp4": mp4_payload if mp4_payload is not None else (b"\x00\x00\x00\x18ftypmp42" + os.urandom(300_000)),
        }

        class _VideoHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_GET(self):
                if self.path == "/health":
                    raw = json.dumps({"ok": True, "backend": tag}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return

                if self.path == "/v1/models":
                    raw = json.dumps({"object": "list", "data": [{"id": model_id, "object": "model"}]}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return

                vid = gw_mod.extract_video_task_id(self.path)
                if vid:
                    is_content = gw_mod._is_video_content_path(self.path)
                    with state["lock"]:
                        state["hits"].append(("GET", self.path, tag))
                        task = state["tasks"].get(vid)
                        if task is None:
                            self.send_response(404)
                            raw = json.dumps({"error": {"message": f"{tag} 无此任务 {vid}"}}).encode("utf-8")
                            self.send_header("Content-Type", "application/json")
                            self.send_header("Content-Length", str(len(raw)))
                            self.end_headers()
                            self.wfile.write(raw)
                            return
                        task["polls"] += 1
                        status_str = "completed" if task["polls"] >= 2 else "in_progress"
                    if is_content:
                        mp4 = state["mp4"]
                        self.send_response(200)
                        self.send_header("Content-Type", "video/mp4")
                        self.send_header("X-Video-Backend", tag)
                        if not chunked_video:
                            self.send_header("Content-Length", str(len(mp4)))
                        self.end_headers()
                        # 分块写出模拟真实流式下载
                        step = 32768
                        for i in range(0, len(mp4), step):
                            self.wfile.write(mp4[i:i + step])
                            self.wfile.flush()
                        return
                    raw = json.dumps({
                        "id": vid,
                        "object": "video",
                        "status": status_str,
                        "backend": tag,
                        "polls": task["polls"],
                    }).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return

                self.send_response(404)
                self.end_headers()

            def do_POST(self):
                cl = int(self.headers.get("Content-Length") or "0")
                _ = self.rfile.read(cl) if cl else b""
                with state["lock"]:
                    state["counter"] += 1
                    vid = f"vid_{tag}_{state['counter']}"
                    state["tasks"][vid] = {"polls": 0, "created_path": self.path}
                    state["hits"].append(("POST", self.path, tag))
                raw = json.dumps({
                    "id": vid,
                    "object": "video",
                    "status": "queued",
                    "backend": tag,
                    "model": model_id,
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_DELETE(self):
                vid = gw_mod.extract_video_task_id(self.path)
                with state["lock"]:
                    state["hits"].append(("DELETE", self.path, tag))
                    existed = state["tasks"].pop(vid, None) is not None
                if not existed:
                    raw = json.dumps({"error": {"message": "not found"}}).encode("utf-8")
                    self.send_response(404)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                if delete_status == 204:
                    self.send_response(204)
                    self.send_header("X-Video-Backend", tag)
                    self.end_headers()
                    return
                raw = json.dumps({"id": vid, "deleted": True, "backend": tag}).encode("utf-8")
                self.send_response(delete_status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        srv, port = _start_mock_server(_VideoHandler)
        return srv, port, state

    def test_s12_image_json_multipart_and_body_size_limits(self):
        """S12：JSON 生图 + multipart 带底图编辑精准路由 + 64 MiB 媒体上限与 16 MiB 文本上限保护。"""
        txt_srv, txt_port, txt_hits = self._make_text_backend("text-node", "qwen3-8b")
        img1_srv, img1_port, img1_hits = self._make_image_backend("sd-flux", "flux-1-schnell")
        img2_srv, img2_port, img2_hits = self._make_image_backend("sd-sdxl", "sdxl-turbo")
        gw_port = _free_port()
        routes = [
            {"slot_id": 1, "session": "s-text", "gpu": "t4", "model_id": "qwen3-8b", "modality": "text", "engine": "llama.cpp", "internal_port": txt_port, "state": "online"},
            {"slot_id": 2, "session": "s-flux", "gpu": "l4", "model_id": "flux-1-schnell", "modality": "image", "engine": "sd.cpp", "internal_port": img1_port, "state": "online"},
            {"slot_id": 3, "session": "s-sdxl", "gpu": "t4", "model_id": "sdxl-turbo", "modality": "image", "engine": "sd.cpp", "internal_port": img2_port, "state": "online"},
        ]
        gw = gw_mod.UnifiedModelGateway(lambda: routes, bind_host="127.0.0.1", port=gw_port)
        ok, err = gw.start()
        self.assertTrue(ok, err)
        try:
            # 1. JSON POST /v1/images/generations 精准路由至 slot 2
            st, hdrs, raw = _http_req(
                gw_port,
                "POST",
                "/v1/images/generations",
                body=json.dumps({"model": "flux-1-schnell", "prompt": "a red fox"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(st, 200)
            self.assertEqual(hdrs.get("x-colab-gateway-slot"), "2")
            self.assertEqual(json.loads(raw)["backend"], "sd-flux")

            # 2. Multipart POST /v1/images/edits（二进制图片在前、model 字段在后）精准路由至 slot 3 且字节零损
            png_bytes = b"\x89PNG\r\n\x1a\n" + os.urandom(64 * 1024)
            ct, mp_body = _build_multipart(
                [
                    {"name": "image", "filename": "input.png", "content_type": "image/png", "value": png_bytes},
                    {"name": "prompt", "value": "add sunglasses"},
                    {"name": "model", "value": "sdxl-turbo"},
                ]
            )
            st2, hdrs2, raw2 = _http_req(
                gw_port,
                "POST",
                "/v1/images/edits",
                body=mp_body,
                headers={"Content-Type": ct},
            )
            self.assertEqual(st2, 200)
            self.assertEqual(hdrs2.get("x-colab-gateway-slot"), "3")
            obj2 = json.loads(raw2)
            self.assertEqual(obj2["backend"], "sd-sdxl")
            self.assertEqual(obj2["received_bytes"], len(mp_body))
            self.assertEqual(img2_hits[-1]["body_sha256"], hashlib.sha256(mp_body).hexdigest())
            self.assertEqual(len(txt_hits), 0)

            # 3. 17 MiB 真实 multipart 请求：媒体路径（64 MiB 上限）放行成功
            big_img = b"\x00" * (17 * 1024 * 1024)
            ct_big, mp_big = _build_multipart(
                [
                    {"name": "model", "value": "flux-1-schnell"},
                    {"name": "image", "filename": "big.png", "content_type": "image/png", "value": big_img},
                ]
            )
            st3, hdrs3, raw3 = _http_req(
                gw_port,
                "POST",
                "/v1/images/edits",
                body=mp_big,
                headers={"Content-Type": ct_big},
                timeout=15.0,
            )
            self.assertEqual(st3, 200)
            self.assertEqual(hdrs3.get("x-colab-gateway-slot"), "2")
            self.assertEqual(json.loads(raw3)["received_bytes"], len(mp_big))

            # 4. 超过 64 MiB 的媒体请求立即拒收（413）且不耗尽内存
            st4, obj4 = _send_raw_oversized_header(
                gw_port,
                "/v1/images/edits",
                gw_mod.MAX_MEDIA_REQUEST_BODY_BYTES + 1,
                content_type="multipart/form-data; boundary=abc",
            )
            self.assertIn(st4, (400, 413))
            self.assertEqual(st4, 413)
            self.assertEqual(obj4["error"]["type"], "invalid_request_error")
            self.assertIn("64 MiB", obj4["error"]["message"])

            # 5. 文本路由保持 32 MiB 上限：超出即拒收（413）
            st5, obj5 = _send_raw_oversized_header(
                gw_port,
                "/v1/chat/completions",
                gw_mod.MAX_REQUEST_BODY_BYTES + 1,
                content_type="application/json",
            )
            self.assertEqual(st5, 413)
            self.assertEqual(obj5["error"]["type"], "invalid_request_error")
            self.assertIn("32 MiB", obj5["error"]["message"])
        finally:
            gw.stop()
            for s in (txt_srv, img1_srv, img2_srv):
                _stop_server(s)

    def test_s13_multi_video_nodes_stateful_lifecycle_and_streaming_mp4(self):
        """S13：多台视频机并发轮询创建 → 固定命中原槽位查询/流式下载 MP4/删除，字节完整零漂移。"""
        mp4_a = b"\x00\x00\x00\x18ftypmp42NODEA" + os.urandom(512 * 1024)
        mp4_b = b"\x00\x00\x00\x18ftypmp42NODEB" + os.urandom(512 * 1024)
        v1_srv, v1_port, v1_state = self._make_video_backend("vnode1", "Wan2.2-T2V-14B", delete_status=200, chunked_video=False, mp4_payload=mp4_a)
        v2_srv, v2_port, v2_state = self._make_video_backend("vnode2", "Wan2.2-T2V-14B", delete_status=204, chunked_video=True, mp4_payload=mp4_b)
        gw_port = _free_port()
        routes = [
            {"slot_id": 1, "session": "vid-slot-1", "gpu": "a100", "model_id": "Wan2.2-T2V-14B", "modality": "video", "engine": "vllm-omni", "internal_port": v1_port, "state": "online"},
            {"slot_id": 2, "session": "vid-slot-2", "gpu": "h100", "model_id": "Wan2.2-T2V-14B", "modality": "video", "engine": "vllm-omni", "internal_port": v2_port, "state": "online"},
        ]
        gw = gw_mod.UnifiedModelGateway(lambda: routes, bind_host="127.0.0.1", port=gw_port)
        ok, err = gw.start()
        self.assertTrue(ok, err)
        try:
            # 验证 OPTIONS 放行 DELETE
            st_opt, hdrs_opt, _ = _http_req(gw_port, "OPTIONS", "/v1/videos/vid_test")
            self.assertEqual(st_opt, 204)
            self.assertIn("DELETE", hdrs_opt.get("access-control-allow-methods", ""))

            # 1. 创建 3 个任务：分别测试 JSON /v1/videos、multipart /v1/videos（图生视频）与 /v1/videos/generations
            st1, h1, r1 = _http_req(
                gw_port, "POST", "/v1/videos",
                body=json.dumps({"model": "Wan2.2-T2V-14B", "prompt": "ocean waves"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(st1, 200)
            o1 = json.loads(r1)
            vid1, slot1 = o1["id"], h1["x-colab-gateway-slot"]

            ct_i2v, body_i2v = _build_multipart([
                {"name": "input_reference", "filename": "frame0.jpg", "content_type": "image/jpeg", "value": b"\xff\xd8\xff\xe0" + b"J" * 2048},
                {"name": "model", "value": "Wan2.2-T2V-14B"},
                {"name": "prompt", "value": "camera pan"},
            ])
            st2, h2, r2 = _http_req(gw_port, "POST", "/v1/videos", body=body_i2v, headers={"Content-Type": ct_i2v})
            self.assertEqual(st2, 200)
            o2 = json.loads(r2)
            vid2, slot2 = o2["id"], h2["x-colab-gateway-slot"]

            st3, h3, r3 = _http_req(
                gw_port, "POST", "/v1/videos/generations",
                body=json.dumps({"model": "Wan2.2-T2V-14B", "prompt": "sunset"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(st3, 200)
            o3 = json.loads(r3)
            vid3, slot3 = o3["id"], h3["x-colab-gateway-slot"]

            # 轮询分布应命中两台不同机器
            self.assertNotEqual(slot1, slot2)
            self.assertEqual(slot1, slot3)

            # 2. 并发/反复轮询 GET /v1/videos/{id} 与下载 /v1/videos/{id}/content，验证永不漂移且 MP4 字节 SHA-256 精确一致
            expected_by_vid = {
                vid1: (slot1, o1["backend"], mp4_a if o1["backend"] == "vnode1" else mp4_b),
                vid2: (slot2, o2["backend"], mp4_a if o2["backend"] == "vnode1" else mp4_b),
                vid3: (slot3, o3["backend"], mp4_a if o3["backend"] == "vnode1" else mp4_b),
            }
            errors = []

            def _poll_and_download(vid):
                exp_slot, exp_backend, exp_mp4 = expected_by_vid[vid]
                try:
                    for _ in range(3):
                        st_g, h_g, raw_g = _http_req(gw_port, "GET", f"/v1/videos/{vid}")
                        self.assertEqual(st_g, 200)
                        self.assertEqual(h_g.get("x-colab-gateway-slot"), exp_slot)
                        self.assertEqual(json.loads(raw_g)["backend"], exp_backend)
                    st_c, h_c, raw_c = _http_req(gw_port, "GET", f"/v1/videos/{vid}/content")
                    self.assertEqual(st_c, 200)
                    self.assertEqual(h_c.get("x-colab-gateway-slot"), exp_slot)
                    self.assertIn("video/mp4", h_c.get("content-type", ""))
                    self.assertEqual(h_c.get("x-video-backend"), exp_backend)
                    self.assertEqual(hashlib.sha256(raw_c).hexdigest(), hashlib.sha256(exp_mp4).hexdigest())
                except Exception as e:
                    errors.append(e)

            threads = [threading.Thread(target=_poll_and_download, args=(v,)) for v in (vid1, vid2, vid3)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=10.0)
            self.assertEqual(errors, [])

            # 3. DELETE /v1/videos/{id} 精准命中原槽位并同步清除本地映射（覆盖 200 与 204 两种上游响应）
            st_d1, h_d1, raw_d1 = _http_req(gw_port, "DELETE", f"/v1/videos/{vid1}")
            self.assertEqual(st_d1, 200)
            self.assertEqual(h_d1.get("x-colab-gateway-slot"), slot1)
            self.assertTrue(json.loads(raw_d1)["deleted"])

            st_d2, h_d2, raw_d2 = _http_req(gw_port, "DELETE", f"/v1/videos/{vid2}")
            self.assertEqual(st_d2, 204)
            self.assertEqual(h_d2.get("x-colab-gateway-slot"), slot2)
            self.assertEqual(raw_d2, b"")

            # 删除后再次查询返回 404 video_not_found
            for deleted_vid in (vid1, vid2):
                st_after, _, raw_after = _http_req(gw_port, "GET", f"/v1/videos/{deleted_vid}")
                self.assertEqual(st_after, 404)
                self.assertEqual(json.loads(raw_after)["error"]["type"], "video_not_found")

            # DELETE /v1/videos/{id}/content 不允许，返回 404 invalid_request_error
            st_bad_del, _, raw_bad_del = _http_req(gw_port, "DELETE", f"/v1/videos/{vid3}/content")
            self.assertEqual(st_bad_del, 404)
            self.assertEqual(json.loads(raw_bad_del)["error"]["type"], "invalid_request_error")
        finally:
            gw.stop()
            _stop_server(v1_srv)
            _stop_server(v2_srv)

    def test_s14_lru_eviction_ttl_expiry_and_slot_offline_fallback(self):
        """S14：LRU 淘汰上限、TTL 过期返回 404、槽位离线返回 503 且不漂移至其他机器。"""
        v1_srv, v1_port, _ = self._make_video_backend("vnode-a", "Wan2.2-T2V-14B")
        v2_srv, v2_port, v2_state = self._make_video_backend("vnode-b", "Wan2.2-T2V-14B")

        # --- 子测试 A：LRU 淘汰（容量上限 2）---
        gw_port_lru = _free_port()
        routes_lru = [
            {"slot_id": 1, "session": "s-a", "gpu": "a100", "model_id": "Wan2.2-T2V-14B", "modality": "video", "engine": "vllm-omni", "internal_port": v1_port, "state": "online"},
        ]
        gw_lru = gw_mod.UnifiedModelGateway(
            lambda: routes_lru,
            bind_host="127.0.0.1",
            port=gw_port_lru,
            max_video_task_routes=2,
        )
        ok, err = gw_lru.start()
        self.assertTrue(ok, err)
        try:
            body = json.dumps({"model": "Wan2.2-T2V-14B", "prompt": "p"}).encode("utf-8")
            hdrs = {"Content-Type": "application/json"}
            vid1 = json.loads(_http_req(gw_port_lru, "POST", "/v1/videos", body=body, headers=hdrs)[2])["id"]
            vid2 = json.loads(_http_req(gw_port_lru, "POST", "/v1/videos", body=body, headers=hdrs)[2])["id"]
            # 访问一次 vid1，使 vid2 成为最久未访问（LRU）
            self.assertEqual(_http_req(gw_port_lru, "GET", f"/v1/videos/{vid1}")[0], 200)
            # 插入第 3 条 vid3，应淘汰 vid2 而保留 vid1 与 vid3
            vid3 = json.loads(_http_req(gw_port_lru, "POST", "/v1/videos", body=body, headers=hdrs)[2])["id"]

            st_v2, _, raw_v2 = _http_req(gw_port_lru, "GET", f"/v1/videos/{vid2}")
            self.assertEqual(st_v2, 404)
            self.assertEqual(json.loads(raw_v2)["error"]["type"], "video_not_found")
            self.assertEqual(_http_req(gw_port_lru, "GET", f"/v1/videos/{vid1}")[0], 200)
            self.assertEqual(_http_req(gw_port_lru, "GET", f"/v1/videos/{vid3}")[0], 200)
        finally:
            gw_lru.stop()

        # --- 子测试 B：TTL 过期返回 404 ---
        gw_port_ttl = _free_port()
        gw_ttl = gw_mod.UnifiedModelGateway(
            lambda: routes_lru,
            bind_host="127.0.0.1",
            port=gw_port_ttl,
            video_task_ttl_sec=0.08,
        )
        ok, err = gw_ttl.start()
        self.assertTrue(ok, err)
        try:
            body = json.dumps({"model": "Wan2.2-T2V-14B", "prompt": "ttl"}).encode("utf-8")
            vid_ttl = json.loads(_http_req(gw_port_ttl, "POST", "/v1/videos", body=body, headers={"Content-Type": "application/json"})[2])["id"]
            self.assertEqual(_http_req(gw_port_ttl, "GET", f"/v1/videos/{vid_ttl}")[0], 200)
            time.sleep(0.14)
            for method, path in (
                ("GET", f"/v1/videos/{vid_ttl}"),
                ("GET", f"/v1/videos/{vid_ttl}/content"),
                ("DELETE", f"/v1/videos/{vid_ttl}"),
            ):
                st_exp, _, raw_exp = _http_req(gw_port_ttl, method, path)
                self.assertEqual(st_exp, 404)
                self.assertEqual(json.loads(raw_exp)["error"]["type"], "video_not_found")
        finally:
            gw_ttl.stop()

        # --- 子测试 C：原槽位下线返回 503 slot_offline，绝不误路由到其他在线视频槽位 ---
        gw_port_off = _free_port()
        live_routes = [
            {"slot_id": 1, "session": "s-a", "gpu": "a100", "model_id": "Wan2.2-T2V-14B", "modality": "video", "engine": "vllm-omni", "internal_port": v1_port, "state": "online"},
        ]
        gw_off = gw_mod.UnifiedModelGateway(lambda: list(live_routes), bind_host="127.0.0.1", port=gw_port_off)
        ok, err = gw_off.start()
        self.assertTrue(ok, err)
        try:
            body = json.dumps({"model": "Wan2.2-T2V-14B", "prompt": "offline"}).encode("utf-8")
            vid_off = json.loads(_http_req(gw_port_off, "POST", "/v1/videos", body=body, headers={"Content-Type": "application/json"})[2])["id"]
            self.assertEqual(_http_req(gw_port_off, "GET", f"/v1/videos/{vid_off}")[0], 200)

            # 将原槽位 slot 1 下线，同时上线另一台跑相同模型的槽位 slot 2（vnode-b）
            live_routes[:] = [
                {"slot_id": 1, "session": "s-a", "gpu": "a100", "model_id": "Wan2.2-T2V-14B", "modality": "video", "engine": "vllm-omni", "internal_port": v1_port, "state": "stopped"},
                {"slot_id": 2, "session": "s-b", "gpu": "h100", "model_id": "Wan2.2-T2V-14B", "modality": "video", "engine": "vllm-omni", "internal_port": v2_port, "state": "online"},
            ]
            v2_hits_before = len(v2_state["hits"])
            for method, path in (
                ("GET", f"/v1/videos/{vid_off}"),
                ("GET", f"/v1/videos/{vid_off}/content"),
                ("DELETE", f"/v1/videos/{vid_off}"),
            ):
                st_503, _, raw_503 = _http_req(gw_port_off, method, path)
                self.assertEqual(st_503, 503)
                self.assertEqual(json.loads(raw_503)["error"]["type"], "slot_offline")
            # vnode-b 不得收到任何关于 vid_off 的请求
            self.assertEqual(len(v2_state["hits"]), v2_hits_before)

            # 即使 slot_id=1 被新 session/新端口复用，也不得误路由
            live_routes[:] = [
                {"slot_id": 1, "session": "s-a-recreated", "gpu": "a100", "model_id": "Wan2.2-T2V-14B", "modality": "video", "engine": "vllm-omni", "internal_port": v2_port, "state": "online"},
            ]
            st_reused, _, raw_reused = _http_req(gw_port_off, "GET", f"/v1/videos/{vid_off}")
            self.assertEqual(st_reused, 503)
            self.assertEqual(json.loads(raw_reused)["error"]["type"], "slot_offline")
            self.assertEqual(len(v2_state["hits"]), v2_hits_before)
        finally:
            gw_off.stop()
            _stop_server(v1_srv)
            _stop_server(v2_srv)

    def test_s15_mixed_three_modalities_models_metadata_and_routing(self):
        """S15：文本 + 生图 + 生视频三模态混合在线，/v1/models 聚合含 x_modality/x_engine 且请求互不干扰。"""
        txt_srv, txt_port, _ = self._make_text_backend("llm-node", "Qwen3-32B-GGUF")
        img_srv, img_port, _ = self._make_image_backend("img-node", "FLUX.1-schnell")
        vid_srv, vid_port, _ = self._make_video_backend("vid-node", "Wan2.2-T2V-14B")
        gw_port = _free_port()
        routes = [
            {"slot_id": 1, "session": "s-llm", "gpu": "g4", "model_id": "Qwen3-32B-GGUF", "modality": "text", "engine": "llama.cpp", "internal_port": txt_port, "state": "online"},
            {"slot_id": 2, "session": "s-img", "gpu": "l4", "model_id": "FLUX.1-schnell", "modality": "image", "engine": "sd.cpp", "internal_port": img_port, "state": "online"},
            {"slot_id": 3, "session": "s-vid", "gpu": "a100", "model_id": "Wan2.2-T2V-14B", "modality": "video", "engine": "vllm-omni", "internal_port": vid_port, "state": "online"},
        ]
        gw = gw_mod.UnifiedModelGateway(lambda: routes, bind_host="127.0.0.1", port=gw_port)
        ok, err = gw.start()
        self.assertTrue(ok, err)
        try:
            # 1. /v1/models 聚合返回 3 个模型并附带 x_modality / x_engine
            st_m, _, raw_m = _http_req(gw_port, "GET", "/v1/models")
            self.assertEqual(st_m, 200)
            by_id = {m["id"]: m for m in json.loads(raw_m)["data"]}
            self.assertEqual(set(by_id.keys()), {"Qwen3-32B-GGUF", "FLUX.1-schnell", "Wan2.2-T2V-14B"})
            self.assertEqual(by_id["Qwen3-32B-GGUF"]["x_modality"], "text")
            self.assertEqual(by_id["Qwen3-32B-GGUF"]["x_engine"], "llama.cpp")
            self.assertEqual(by_id["FLUX.1-schnell"]["x_modality"], "image")
            self.assertEqual(by_id["FLUX.1-schnell"]["x_engine"], "sd.cpp")
            self.assertEqual(by_id["Wan2.2-T2V-14B"]["x_modality"], "video")
            self.assertEqual(by_id["Wan2.2-T2V-14B"]["x_engine"], "vllm-omni")

            # 2. 文本 SSE 流式对话（验证既有文本链路非回归）
            st_t, h_t, raw_t = _http_req(
                gw_port, "POST", "/v1/chat/completions",
                body=json.dumps({"model": "Qwen3-32B-GGUF", "stream": True, "messages": []}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(st_t, 200)
            self.assertEqual(h_t.get("x-colab-gateway-slot"), "1")
            self.assertIn("text/event-stream", h_t.get("content-type", ""))
            self.assertIn(b"data: [DONE]", raw_t)

            # 3. 生图请求命中 slot 2
            st_i, h_i, raw_i = _http_req(
                gw_port, "POST", "/v1/images/generations",
                body=json.dumps({"model": "FLUX.1-schnell", "prompt": "mountain"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(st_i, 200)
            self.assertEqual(h_i.get("x-colab-gateway-slot"), "2")
            self.assertEqual(json.loads(raw_i)["backend"], "img-node")

            # 4. 生视频请求命中 slot 3，后续状态查询与下载继续命中 slot 3
            st_v, h_v, raw_v = _http_req(
                gw_port, "POST", "/v1/videos",
                body=json.dumps({"model": "Wan2.2-T2V-14B", "prompt": "river"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(st_v, 200)
            self.assertEqual(h_v.get("x-colab-gateway-slot"), "3")
            vid = json.loads(raw_v)["id"]
            st_vq, h_vq, _ = _http_req(gw_port, "GET", f"/v1/videos/{vid}")
            self.assertEqual(st_vq, 200)
            self.assertEqual(h_vq.get("x-colab-gateway-slot"), "3")
        finally:
            gw.stop()
            for s in (txt_srv, img_srv, vid_srv):
                _stop_server(s)

    def test_s16_all_media_endpoints_enforce_api_token_auth(self):
        """S16：配置 API_TOKEN 后，所有新增图片与视频端点未带或错带 Token 一律返回 401。"""
        img_srv, img_port, _ = self._make_image_backend("img-auth", "flux-auth")
        vid_srv, vid_port, _ = self._make_video_backend("vid-auth", "wan-auth")
        gw_port = _free_port()
        secret = "sk-media-auth-secret-42"
        routes = [
            {"slot_id": 1, "session": "s-img", "gpu": "l4", "model_id": "flux-auth", "modality": "image", "engine": "sd.cpp", "internal_port": img_port, "state": "online"},
            {"slot_id": 2, "session": "s-vid", "gpu": "a100", "model_id": "wan-auth", "modality": "video", "engine": "vllm-omni", "internal_port": vid_port, "state": "online"},
        ]
        gw = gw_mod.UnifiedModelGateway(lambda: routes, bind_host="127.0.0.1", port=gw_port, api_token=secret)
        ok, err = gw.start()
        self.assertTrue(ok, err)
        try:
            good_auth = {"Authorization": f"Bearer {secret}"}
            # 先用合法 Token 创建一个真实视频任务，以便测试 GET/DELETE 已存在任务时的鉴权拦截
            st_c, _, raw_c = _http_req(
                gw_port, "POST", "/v1/videos",
                body=json.dumps({"model": "wan-auth", "prompt": "auth-test"}).encode("utf-8"),
                headers={**good_auth, "Content-Type": "application/json"},
            )
            self.assertEqual(st_c, 200)
            vid = json.loads(raw_c)["id"]

            ct_mp, body_mp = _build_multipart([{"name": "model", "value": "flux-auth"}])
            protected_cases = [
                ("GET", "/v1/models", None, {}),
                ("POST", "/v1/images/generations", b'{"model":"flux-auth"}', {"Content-Type": "application/json"}),
                ("POST", "/v1/images/edits", body_mp, {"Content-Type": ct_mp}),
                ("POST", "/v1/videos", b'{"model":"wan-auth"}', {"Content-Type": "application/json"}),
                ("POST", "/v1/videos/generations", b'{"model":"wan-auth"}', {"Content-Type": "application/json"}),
                ("GET", f"/v1/videos/{vid}", None, {}),
                ("GET", f"/v1/videos/{vid}/content", None, {}),
                ("GET", "/v1/videos/../etc/passwd", None, {}),
                ("DELETE", f"/v1/videos/{vid}", None, {}),
            ]

            for bad_hdrs in ({}, {"Authorization": "Bearer wrong-token"}, {"Authorization": "Basic dXNlcjpwYXNz"}):
                for method, path, body, extra_hdrs in protected_cases:
                    hdrs = dict(extra_hdrs)
                    hdrs.update(bad_hdrs)
                    st, _, raw = _http_req(gw_port, method, path, body=body, headers=hdrs)
                    self.assertEqual(st, 401, f"{method} {path} 使用 {bad_hdrs} 应返回 401，实际 {st}")
                    self.assertEqual(json.loads(raw)["error"]["type"], "authentication_error")

            # 正确 Token 全部正常通过
            self.assertEqual(_http_req(gw_port, "GET", "/v1/models", headers=good_auth)[0], 200)
            self.assertEqual(
                _http_req(gw_port, "POST", "/v1/images/generations", body=b'{"model":"flux-auth"}', headers={**good_auth, "Content-Type": "application/json"})[0],
                200,
            )
            self.assertEqual(
                _http_req(gw_port, "POST", "/v1/images/edits", body=body_mp, headers={**good_auth, "Content-Type": ct_mp})[0],
                200,
            )
            self.assertEqual(_http_req(gw_port, "GET", f"/v1/videos/{vid}", headers=good_auth)[0], 200)
            self.assertEqual(_http_req(gw_port, "GET", f"/v1/videos/{vid}/content", headers=good_auth)[0], 200)
            self.assertEqual(_http_req(gw_port, "DELETE", f"/v1/videos/{vid}", headers=good_auth)[0], 200)
        finally:
            gw.stop()
            _stop_server(img_srv)
            _stop_server(vid_srv)

    def test_s26_lf_multipart_with_crlf_in_payload_and_gzip_video_id_capture(self):
        # 1) LF 分隔的 multipart 请求，若前序正文含 \r\n\r\n，不得跨 part 错位丢失 model
        boundary = "----LfBoundaryTest"
        lf_body = (
            f"--{boundary}\n"
            f'Content-Disposition: form-data; name="prompt"\n'
            f"\n"
            f"line1\r\n\r\nline2\n"
            f"--{boundary}\n"
            f'Content-Disposition: form-data; name="model"\n'
            f"\n"
            f"flux-1-dev-fp8\n"
            f"--{boundary}--\n"
        ).encode("utf-8")
        got = gw_mod.extract_model_from_multipart(f"multipart/form-data; boundary={boundary}", lf_body)
        self.assertEqual(got, "flux-1-dev-fp8")

        # 2) 上游强制返回 gzip 压缩的 JSON 视频创建响应时，仍能正确解压并登记 video_id
        import gzip as _gzip

        class _GzipVideoHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or "0")
                _ = self.rfile.read(length) if length > 0 else b""
                raw = _gzip.compress(json.dumps({"id": "vid_gzip_001", "status": "queued"}).encode("utf-8"))
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Encoding", "gzip")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                if self.path == "/v1/videos/vid_gzip_001":
                    raw = json.dumps({"id": "vid_gzip_001", "status": "completed"}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                self.send_response(404)
                self.end_headers()

        gz_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _GzipVideoHandler)
        gz_port = gz_srv.server_address[1]
        threading.Thread(target=gz_srv.serve_forever, daemon=True).start()

        gw_port = _free_port()
        gw = gw_mod.UnifiedModelGateway(
            route_provider=lambda: [{
                "slot_id": 1,
                "host": "127.0.0.1",
                "port": gz_port,
                "session": "g4-ninfer",
                "model_id": "wan2-2-ti2v-5b-diffusers",
                "modality": "video",
                "engine": "vllm-omni",
                "state": "online",
            }],
            port=gw_port,
        )
        ok, err = gw.start()
        self.assertTrue(ok, err)
        try:
            st_c, _, raw_c = _http_req(
                gw_port,
                "POST",
                "/v1/videos",
                body=b'{"model":"wan2-2-ti2v-5b-diffusers","prompt":"gzip test"}',
                headers={"Content-Type": "application/json", "Accept-Encoding": "gzip"},
            )
            self.assertEqual(st_c, 200)
            self.assertEqual(json.loads(_gzip.decompress(raw_c))["id"], "vid_gzip_001")
            st_g, _, raw_g = _http_req(gw_port, "GET", "/v1/videos/vid_gzip_001")
            self.assertEqual(st_g, 200)
            self.assertEqual(json.loads(raw_g)["status"], "completed")
        finally:
            gw.stop()
            gz_srv.shutdown()
            gz_srv.server_close()

    def test_s27_vllm_omni_video_json_auto_converted_to_multipart_and_sync_reserved(self):
        """S27：vLLM-Omni /v1/videos* 收到 JSON 自动转为 multipart/form-data；原生 multipart 零损透传；非 vllm-omni 保持 JSON。"""
        # 保留路径段 sync 不得被误判为 video_id
        self.assertIsNone(gw_mod.extract_video_task_id("/v1/videos/sync"))
        self.assertIsNone(gw_mod.extract_video_task_id("/v1/videos/sync/content"))

        captured = []

        class _StrictVllmOmniHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_GET(self):
                if self.path == "/health":
                    self.send_response(200)
                    self.end_headers()
                    return
                if self.path == "/v1/videos/vid_omni_001":
                    raw = json.dumps({"id": "vid_omni_001", "status": "in_progress"}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self):
                cl = int(self.headers.get("Content-Length") or "0")
                raw_body = self.rfile.read(cl) if cl else b""
                ct = self.headers.get("Content-Type") or ""
                captured.append({"path": self.path, "ct": ct, "body": raw_body})
                if self.path in ("/v1/videos", "/v1/videos/sync"):
                    if "multipart/form-data" not in ct.lower():
                        err = json.dumps({
                            "error": {
                                "message": "1 validation error:\n  {'type': 'missing', 'loc': 'body.prompt', 'msg': 'Field required', 'input': 'None'}",
                                "type": "Bad Request",
                                "param": "body.prompt",
                                "code": 400,
                            }
                        }).encode("utf-8")
                        self.send_response(400)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(err)))
                        self.end_headers()
                        self.wfile.write(err)
                        return
                    if self.path == "/v1/videos/sync":
                        mp4 = b"\x00\x00\x00\x18ftypmp42SYNC"
                        self.send_response(200)
                        self.send_header("Content-Type", "video/mp4")
                        self.send_header("Content-Length", str(len(mp4)))
                        self.end_headers()
                        self.wfile.write(mp4)
                        return
                    resp = json.dumps({"id": "vid_omni_001", "status": "queued"}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(resp)))
                    self.end_headers()
                    self.wfile.write(resp)
                    return
                # /v1/images/generations 保持 JSON
                resp = json.dumps({"ok": True, "received_ct": ct}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

        omni_srv, omni_port = _start_mock_server(_StrictVllmOmniHandler)
        gw_port = _free_port()
        gw = gw_mod.UnifiedModelGateway(
            route_provider=lambda: [{
                "slot_id": 1,
                "host": "127.0.0.1",
                "port": omni_port,
                "session": "g4-omni",
                "model_id": "wan2-2-ti2v-5b-diffusers",
                "aliases": ["wan2-2-alias"],
                "modality": "video",
                "engine": "vllm-omni",
                "state": "online",
            }],
            port=gw_port,
        )
        ok, err = gw.start()
        self.assertTrue(ok, err)
        try:
            # 1) 客户端误发 application/json 给 /v1/videos（含别名重写与数值/布尔/空值字段）：网关自动转 multipart 并成功
            st1, _, raw1 = _http_req(
                gw_port,
                "POST",
                "/v1/videos",
                body=json.dumps({
                    "model": "wan2-2-alias",
                    "prompt": "a drone flight over neon cyberpunk city",
                    "width": 832,
                    "height": 480,
                    "num_frames": 33,
                    "fps": 16,
                    "extra_flag": True,
                    "ignored_none": None,
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(st1, 200, raw1)
            self.assertEqual(json.loads(raw1)["id"], "vid_omni_001")
            rec1 = captured[-1]
            self.assertIn("multipart/form-data; boundary=", rec1["ct"])
            self.assertIn(b'name="model"\r\n\r\nwan2-2-ti2v-5b-diffusers\r\n', rec1["body"])
            self.assertIn(b'name="prompt"\r\n\r\na drone flight over neon cyberpunk city\r\n', rec1["body"])
            self.assertIn(b'name="num_frames"\r\n\r\n33\r\n', rec1["body"])
            self.assertIn(b'name="extra_flag"\r\n\r\ntrue\r\n', rec1["body"])
            self.assertNotIn(b"ignored_none", rec1["body"])

            # 紧接验证 video_id 亲和路由仍完整生效
            st_poll, _, raw_poll = _http_req(gw_port, "GET", "/v1/videos/vid_omni_001")
            self.assertEqual(st_poll, 200)
            self.assertEqual(json.loads(raw_poll)["status"], "in_progress")

            # 2) 客户端发 JSON 给 /v1/videos/sync 也同样转为 multipart 并流式返回 MP4
            st_sync, h_sync, raw_sync = _http_req(
                gw_port,
                "POST",
                "/v1/videos/sync",
                body=json.dumps({"model": "wan2-2-ti2v-5b-diffusers", "prompt": "sync clip", "num_frames": 17}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(st_sync, 200)
            self.assertIn("video/mp4", h_sync.get("content-type", ""))
            self.assertEqual(raw_sync, b"\x00\x00\x00\x18ftypmp42SYNC")
            self.assertIn("multipart/form-data; boundary=", captured[-1]["ct"])

            # 3) 客户端原生 multipart（带二进制图片）零损透传，绝不二次改写
            bin_img = b"\x89PNG\r\n\x1a\n" + b"X" * 1024
            ct_mp, body_mp = _build_multipart([
                {"name": "model", "value": "wan2-2-ti2v-5b-diffusers"},
                {"name": "prompt", "value": "i2v test"},
                {"name": "input_reference", "filename": "ref.png", "content_type": "image/png", "value": bin_img},
            ])
            st_mp, _, _ = _http_req(gw_port, "POST", "/v1/videos", body=body_mp, headers={"Content-Type": ct_mp})
            self.assertEqual(st_mp, 200)
            self.assertEqual(captured[-1]["ct"], ct_mp)
            self.assertEqual(captured[-1]["body"], body_mp)

            # 4) 反例：非 /v1/videos* 路径（如 /v1/images/generations）或非 vllm-omni 引擎保持原 JSON 不改写
            st_img, _, raw_img = _http_req(
                gw_port,
                "POST",
                "/v1/images/generations",
                body=json.dumps({"model": "wan2-2-ti2v-5b-diffusers", "prompt": "still json"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(st_img, 200)
            self.assertIn("application/json", json.loads(raw_img)["received_ct"])
            # 单元测试：非 vllm-omni 引擎路由不转换；含非法字符键名（CRLF/引号/反斜杠）会被安全过滤
            raw_j = b'{"model":"other","prompt":"hi"}'
            out_b, out_ct = gw_mod.convert_video_json_to_multipart("application/json", raw_j, {"engine": "sd.cpp"})
            self.assertEqual(out_b, raw_j)
            self.assertIsNone(out_ct)
            safe_mp, safe_ct = gw_mod.encode_multipart_form_fields([
                ("bad\r\nkey", "v1"),
                ('bad"key', "v2"),
                ("bad\\key", "v3"),
                ("prompt", "clean"),
            ])
            self.assertIn("multipart/form-data; boundary=", safe_ct)
            self.assertIn(b'name="prompt"\r\n\r\nclean\r\n', safe_mp)
            self.assertNotIn(b"bad", safe_mp)
        finally:
            gw.stop()
            _stop_server(omni_srv)


if __name__ == "__main__":
    unittest.main(verbosity=2)
