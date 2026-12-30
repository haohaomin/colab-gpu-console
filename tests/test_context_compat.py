#!/usr/bin/env python3
"""OpenSpec ai-context-compression-guard 全量单元与真实本地 HTTP 接缝测试（覆盖 S1～S14）。"""

import http.client
import http.server
import json
import os
import socket
import socketserver
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "scripts" / "ninfer"))

import compat_proxy as cp_mod
import gateway as gw_mod
import model_catalog as mc_mod
import render_unified_config as ruc_mod
import supervise as sup_mod


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def _start_mock_upstream(handler_cls):
    port = _free_port()
    srv = _ThreadedHTTPServer(("127.0.0.1", port), handler_cls)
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


def _http_json(port, method, path, body=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        req_headers = dict(headers or {})
        raw_body = None
        if body is not None:
            raw_body = json.dumps(body, ensure_ascii=False).encode("utf-8") if isinstance(body, (dict, list)) else body
            req_headers.setdefault("Content-Type", "application/json")
        conn.request(method, path, body=raw_body, headers=req_headers)
        resp = conn.getresponse()
        data = resp.read()
        try:
            parsed = json.loads(data.decode("utf-8"))
        except Exception:
            parsed = data.decode("utf-8", errors="replace")
        return resp.status, dict(resp.getheaders()), parsed
    finally:
        conn.close()


def _send_chunked_raw(port, path, chunks, headers=None):
    hdrs = [
        f"POST {path} HTTP/1.1",
        f"Host: 127.0.0.1:{port}",
        "Content-Type: application/json",
        "Transfer-Encoding: chunked",
        "Connection: close",
    ]
    for k, v in (headers or {}).items():
        hdrs.append(f"{k}: {v}")
    wire = ("\r\n".join(hdrs) + "\r\n\r\n").encode("ascii")
    body_parts = []
    for c in chunks:
        b = c.encode("utf-8") if isinstance(c, str) else c
        body_parts.append(f"{len(b):x}\r\n".encode("ascii") + b + b"\r\n")
    body_parts.append(b"0\r\n\r\n")
    payload = wire + b"".join(body_parts)
    with socket.create_connection(("127.0.0.1", port), timeout=10) as sock:
        try:
            sock.sendall(payload)
        except OSError:
            pass
        out = bytearray()
        while True:
            try:
                buf = sock.recv(8192)
            except OSError:
                break
            if not buf:
                break
            out.extend(buf)
    head, _, body = bytes(out).partition(b"\r\n\r\n")
    status_line = head.split(b"\r\n", 1)[0].decode("ascii", errors="replace")
    status = int(status_line.split()[1])
    try:
        parsed = json.loads(body.decode("utf-8"))
    except Exception:
        parsed = body.decode("utf-8", errors="replace")
    return status, parsed


class TestCompatProxyEndToEnd(unittest.TestCase):
    """覆盖 S1、S2、S3、S4、S5、S8、S10、S12、S14：真实 HTTP 兼容代理接缝。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.spec_path = Path(self.tmp.name) / "deploy-spec.json"
        self.spec_path.write_text(
            json.dumps(
                {
                    "engine": "ninfer-all",
                    "model_id": "qwen4-35b-a3b-uncensored",
                    "max_context": 262144,
                    "aliases": ["qwen4-35b-a3b-uncensored-256k"],
                    "engine_args": {"vision_memory_budget": "2GiB"},
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    def tearDown(self):
        self.tmp.cleanup()

    def _start_proxy(self, up_port, **kwargs):
        port = _free_port()
        srv = cp_mod.CompatProxyServer(
            ("127.0.0.1", port),
            upstream_host="127.0.0.1",
            upstream_port=up_port,
            spec_path=str(self.spec_path),
            **kwargs,
        )
        t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        t.start()
        return srv, port

    def test_s1_s2_s3_s4_s5_s10_s12_s14_real_http_flows(self):
        state = {
            "health_ok": True,
            "calls": [],
            "mode": "ok",
            "attempt": 0,
            "required_token": "sec-token-123",
        }

        class MockNInfer(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):
                return

            def _send(self, status, obj, ct="application/json"):
                raw = obj if isinstance(obj, bytes) else json.dumps(obj, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", ct)
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)

            def _authed(self):
                auth = (self.headers.get("Authorization") or "").strip()
                xkey = (self.headers.get("x-api-key") or "").strip()
                return auth == f"Bearer {state['required_token']}" or xkey == state["required_token"]

            def do_GET(self):
                if self.path == "/health":
                    if state["health_ok"]:
                        self._send(200, {"ok": True})
                    else:
                        self._send(503, {"ok": False})
                    return
                if self.path == "/v1/models":
                    if not self._authed():
                        self._send(401, {"error": {"message": "unauthorized"}})
                        return
                    self._send(200, {"object": "list", "data": [{"id": "qwen4-35b-a3b-uncensored", "object": "model"}]})
                    return
                self._send(404, {"error": "not found"})

            def do_POST(self):
                if not self._authed():
                    self._send(401, {"error": {"type": "authentication_error", "message": "invalid token"}})
                    return
                cl = int(self.headers.get("Content-Length") or "0")
                raw = self.rfile.read(cl) if cl > 0 else b"{}"
                payload = json.loads(raw.decode("utf-8"))
                state["calls"].append((self.path, payload))
                state["attempt"] += 1
                mode = state["mode"]

                if mode == "ok":
                    self._send(200, {"id": "msg_ok", "model": payload.get("model"), "content": [{"type": "text", "text": "ok"}]})
                elif mode == "sse":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(b"event: message_start\ndata: {\"ok\":true}\n\n")
                    self.wfile.flush()
                    self.wfile.write(b"event: message_stop\ndata: {}\n\n")
                    self.wfile.flush()
                elif mode == "max_ctx_always":
                    self._send(
                        400,
                        {"error": {"type": "invalid_request_error", "message": "prepared prompt exceeds Engine max_context 262144 Bearer sec-token-123"}},
                    )
                elif mode == "vision_recover":
                    # 首次含多张图报视觉预算超限，剥离旧图重试后成功
                    img_cnt = json.dumps(payload).count('"type": "image"')
                    if img_cnt >= 2:
                        self._send(400, {"error": {"type": "invalid_request_error", "message": "messages: vision raw patches exceed processor budget"}})
                    else:
                        self._send(200, {"id": "msg_vision_ok", "remaining_images": img_cnt})
                elif mode == "thinking_recover":
                    th_cnt = json.dumps(payload).count('"type": "thinking"')
                    if th_cnt >= 2:
                        self._send(400, {"error": {"type": "invalid_request_error", "message": "prepared prompt exceeds Engine max_context 262144"}})
                    else:
                        self._send(200, {"id": "msg_think_ok", "remaining_thinking": th_cnt})
                elif mode == "plain_400":
                    self._send(400, {"error": {"type": "invalid_request_error", "message": "temperature must be between 0 and 2"}})
                elif mode == "html_502":
                    self._send(502, b"<html><body>502 Bad Gateway Cloudflare</body></html>", ct="text/html")

        up_srv, up_port = _start_mock_upstream(MockNInfer)
        proxy_srv, proxy_port = self._start_proxy(up_port, max_body_bytes=4096)
        auth_h = {"x-api-key": "sec-token-123"}
        try:
            # S5: /health 穿透 200 & 503
            st, _, obj = _http_json(proxy_port, "GET", "/health")
            self.assertEqual(st, 200)
            state["health_ok"] = False
            st, _, obj = _http_json(proxy_port, "GET", "/health")
            self.assertEqual(st, 503)
            state["health_ok"] = True

            # S10: 鉴权透传（无凭据返 401）
            st, _, _ = _http_json(proxy_port, "GET", "/v1/models")
            self.assertEqual(st, 401)

            # S6: /v1/models 注入真实容量元数据
            st, _, obj = _http_json(proxy_port, "GET", "/v1/models", headers=auth_h)
            self.assertEqual(st, 200)
            m0 = obj["data"][0]
            self.assertEqual(m0["context_length"], 262144)
            self.assertEqual(m0["max_context"], 262144)
            self.assertEqual(m0["max_model_len"], 262144)
            self.assertEqual(m0["x_engine"], "ninfer-all")
            self.assertEqual(m0["x_vision_budget"], "2GiB")

            # S2 + S14: 无损协议清洗 + [1m] 剥离 + messages 字节级零改动
            orig_messages = [
                {"role": "user", "content": [{"type": "text", "text": "hello"}, {"type": "image", "source": {"type": "base64", "data": "AAAA"}}]},
                {"role": "assistant", "content": [{"type": "thinking", "thinking": "chain1"}, {"type": "text", "text": "hi"}]},
                {"role": "user", "content": "next"},
            ]
            state["calls"].clear()
            state["mode"] = "ok"
            st, _, obj = _http_json(
                proxy_port,
                "POST",
                "/v1/messages",
                body={
                    "model": "qwen4-35b-a3b-uncensored[1m]",
                    "messages": orig_messages,
                    "tools": [{"name": "bash", "defer_loading": True}],
                    "thinking": {"type": "enabled", "budget_tokens": 1024},
                    "output_config": {"effort": "high"},
                },
                headers=auth_h,
            )
            self.assertEqual(st, 200)
            forwarded = state["calls"][-1][1]
            self.assertEqual(forwarded["model"], "qwen4-35b-a3b-uncensored")
            self.assertNotIn("defer_loading", forwarded["tools"][0])
            self.assertNotIn("output_config", forwarded)
            self.assertEqual(forwarded["messages"], orig_messages)

            # 别名自动映射回上游 model_id
            state["calls"].clear()
            st, _, _ = _http_json(
                proxy_port,
                "POST",
                "/v1/messages",
                body={"model": "qwen4-35b-a3b-uncensored-256k", "messages": [{"role": "user", "content": "hi"}]},
                headers=auth_h,
            )
            self.assertEqual(st, 200)
            self.assertEqual(state["calls"][-1][1]["model"], "qwen4-35b-a3b-uncensored")

            # S1 + S4 + S10: ninfer-all 超限报错归一化 + 单次重试封顶 + 脱敏不漏 Bearer 令牌
            state["calls"].clear()
            state["mode"] = "max_ctx_always"
            st, _, obj = _http_json(
                proxy_port,
                "POST",
                "/v1/messages",
                body={
                    "model": "qwen4-35b-a3b-uncensored",
                    "messages": [
                        {"role": "assistant", "content": [{"type": "thinking", "thinking": "old"}, {"type": "text", "text": "a"}]},
                        {"role": "assistant", "content": [{"type": "thinking", "thinking": "new"}, {"type": "text", "text": "b"}]},
                    ],
                },
                headers=auth_h,
            )
            self.assertEqual(st, 400)
            self.assertEqual(len(state["calls"]), 2)  # 首次 + 最多 1 次兜底重试
            self.assertEqual(obj["type"], "error")
            self.assertEqual(obj["error"]["type"], "invalid_request_error")
            self.assertIn("prompt is too long", obj["error"]["message"].lower())
            self.assertIn("maximum context length", obj["error"]["message"].lower())
            self.assertIn("262144", obj["error"]["message"])
            self.assertNotIn("sec-token-123", obj["error"]["message"])

            # S1b: OpenAI 路径映射为 context_length_exceeded
            state["calls"].clear()
            st, _, obj = _http_json(
                proxy_port,
                "POST",
                "/v1/chat/completions",
                body={"model": "qwen4-35b-a3b-uncensored[1m]", "messages": [{"role": "user", "content": "hi"}]},
                headers=auth_h,
            )
            self.assertEqual(st, 400)
            self.assertEqual(obj["error"]["code"], "context_length_exceeded")

            # S3: 视觉预算超限剥离早期图片后重试成功（保留最后一张）
            state["calls"].clear()
            state["mode"] = "vision_recover"
            st, _, obj = _http_json(
                proxy_port,
                "POST",
                "/v1/messages",
                body={
                    "model": "qwen4-35b-a3b-uncensored",
                    "messages": [
                        {"role": "user", "content": [{"type": "tool_result", "content": [{"type": "image", "source": {"type": "base64", "data": "OLDIMG"}}]}]},
                        {"role": "user", "content": [{"type": "image", "source": {"type": "base64", "data": "NEWIMG"}}]},
                    ],
                },
                headers=auth_h,
            )
            self.assertEqual(st, 200)
            self.assertEqual(len(state["calls"]), 2)
            self.assertEqual(obj["remaining_images"], 1)
            self.assertIn("早期历史截图已自动省略", json.dumps(state["calls"][1][1], ensure_ascii=False))

            # S3b: 上下文超限剥离早期 thinking 重试成功
            state["calls"].clear()
            state["mode"] = "thinking_recover"
            st, _, obj = _http_json(
                proxy_port,
                "POST",
                "/v1/messages",
                body={
                    "model": "qwen4-35b-a3b-uncensored",
                    "messages": [
                        {"role": "assistant", "content": [{"type": "thinking", "thinking": "old_chain"}, {"type": "text", "text": "r1"}]},
                        {"role": "user", "content": "q2"},
                        {"role": "assistant", "content": [{"type": "thinking", "thinking": "latest_chain"}, {"type": "text", "text": "r2"}]},
                    ],
                },
                headers=auth_h,
            )
            self.assertEqual(st, 200)
            self.assertEqual(len(state["calls"]), 2)
            self.assertEqual(obj["remaining_thinking"], 1)

            # S12: 普通非超限 400 原样透传、不重试
            state["calls"].clear()
            state["mode"] = "plain_400"
            st, _, obj = _http_json(
                proxy_port,
                "POST",
                "/v1/messages",
                body={"model": "qwen4-35b-a3b-uncensored", "messages": [{"role": "user", "content": "hi"}]},
                headers=auth_h,
            )
            self.assertEqual(st, 400)
            self.assertEqual(len(state["calls"]), 1)
            self.assertEqual(obj["error"]["message"], "temperature must be between 0 and 2")

            # S12b: 上游返回 HTML 502 不崩且安全返回 JSON 502
            state["mode"] = "html_502"
            st, _, obj = _http_json(
                proxy_port,
                "POST",
                "/v1/messages",
                body={"model": "qwen4-35b-a3b-uncensored", "messages": [{"role": "user", "content": "hi"}]},
                headers=auth_h,
            )
            self.assertEqual(st, 502)
            self.assertEqual(obj["type"], "error")

            # S8: chunked 合法请求与超上限 413 熔断 + SSE 透传
            state["mode"] = "ok"
            st, obj = _send_chunked_raw(
                proxy_port,
                "/v1/messages",
                ['{"model":"qwen4-35b-a3b-uncensored",', '"messages":[{"role":"user","content":"chunked"}]}'],
                headers=auth_h,
            )
            self.assertEqual(st, 200)
            self.assertEqual(obj["id"], "msg_ok")

            st, obj = _send_chunked_raw(
                proxy_port,
                "/v1/messages",
                ["A" * 3000, "B" * 3000],  # 6000 > max_body_bytes(4096)
                headers=auth_h,
            )
            self.assertEqual(st, 413)

            state["mode"] = "sse"
            st, hdrs, raw_text = _http_json(
                proxy_port,
                "POST",
                "/v1/messages",
                body={"model": "qwen4-35b-a3b-uncensored", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
                headers=auth_h,
            )
            self.assertEqual(st, 200)
            self.assertIn("message_start", raw_text)
            self.assertIn("message_stop", raw_text)
        finally:
            _stop_server(proxy_srv)
            _stop_server(up_srv)


class TestGatewayAffinityAndCapacity(unittest.TestCase):
    """覆盖 S6、S7、S8、S9、S10、S14：统一网关亲和、容量避坑、别名聚合与 chunked。"""

    def _make_node(self, node_name, model_id, max_ctx):
        hits = []

        class NodeHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):
                return

            def do_GET(self):
                if self.path == "/health":
                    raw = b'{"ok":true}'
                elif self.path == "/v1/models":
                    raw = json.dumps(
                        {"object": "list", "data": [{"id": model_id, "object": "model", "context_length": max_ctx}]}
                    ).encode("utf-8")
                else:
                    raw = b'{"error":"not found"}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)

            def do_POST(self):
                cl = int(self.headers.get("Content-Length") or "0")
                raw = self.rfile.read(cl) if cl > 0 else b"{}"
                hits.append(raw)
                out = json.dumps({"node": node_name, "bytes": len(raw)}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(out)

        srv, port = _start_mock_upstream(NodeHandler)
        return srv, port, hits

    def test_s6_s7_s8_s9_s10_s14_gateway_routing(self):
        srv_g4, port_g4, _ = self._make_node("g4-512k", "qwen4-35b-a3b-uncensored", 524288)
        srv_a100, port_a100, _ = self._make_node("a100-256k", "qwen4-35b-a3b-uncensored", 262144)
        routes_ref = [
            {
                "slot_id": 1,
                "session": "g4-ninfer",
                "gpu": "g4",
                "model_id": "qwen4-35b-a3b-uncensored",
                "model_name": "Qwen4 G4",
                "aliases": ["qwen4-35b-a3b-uncensored-512k"],
                "max_context": 524288,
                "engine": "ninfer",
                "internal_port": port_g4,
                "state": "online",
            },
            {
                "slot_id": 2,
                "session": "a100-ninfer",
                "gpu": "a100",
                "model_id": "qwen4-35b-a3b-uncensored",
                "model_name": "Qwen4 A100",
                "aliases": ["qwen4-35b-a3b-uncensored-256k"],
                "max_context": 262144,
                "engine": "ninfer-all",
                "internal_port": port_a100,
                "state": "online",
            },
        ]
        gw_port = _free_port()
        gw = gw_mod.UnifiedModelGateway(lambda: list(routes_ref), bind_host="127.0.0.1", port=gw_port, api_token="gw-tok")
        ok, err = gw.start()
        self.assertTrue(ok, err)
        try:
            # S10: 未鉴权 401，x-api-key 放行
            st, _, _ = _http_json(gw_port, "GET", "/v1/models")
            self.assertEqual(st, 401)
            st, _, models_resp = _http_json(gw_port, "GET", "/v1/models", headers={"x-api-key": "gw-tok"})
            self.assertEqual(st, 200)
            by_id = {m["id"]: m for m in models_resp["data"]}
            # S6: 主条目暴露安全最小公共值 + 独立别名暴露真实容量
            self.assertEqual(by_id["qwen4-35b-a3b-uncensored"]["context_length"], 262144)
            self.assertEqual(by_id["qwen4-35b-a3b-uncensored"]["x_min_context"], 262144)
            self.assertEqual(by_id["qwen4-35b-a3b-uncensored"]["x_max_context"], 524288)
            self.assertEqual(by_id["qwen4-35b-a3b-uncensored-512k"]["context_length"], 524288)
            self.assertEqual(by_id["qwen4-35b-a3b-uncensored-256k"]["context_length"], 262144)

            # S7: 同会话连续 10 次请求固定命中同一槽位（保 prefix_reuse）
            auth = {"Authorization": "Bearer gw-tok", "X-Session-Id": "sess-alpha"}
            seen_nodes = set()
            for i in range(10):
                st, _, resp = _http_json(
                    gw_port,
                    "POST",
                    "/v1/messages",
                    body={"model": "qwen4-35b-a3b-uncensored", "messages": [{"role": "user", "content": f"turn {i}"}]},
                    headers=auth,
                )
                self.assertEqual(st, 200)
                seen_nodes.add(resp["node"])
            self.assertEqual(len(seen_nodes), 1)

            # S7b: 估算 > 256K 的长请求自动避开 A100，精准命中 G4 (512K)
            big_text = "x" * (280000 * 3)  # ~280K tokens
            st, _, resp = _http_json(
                gw_port,
                "POST",
                "/v1/messages",
                body={"model": "qwen4-35b-a3b-uncensored", "messages": [{"role": "user", "content": big_text}]},
                headers={"Authorization": "Bearer gw-tok", "X-Session-Id": "sess-big"},
            )
            self.assertEqual(st, 200)
            self.assertEqual(resp["node"], "g4-512k")

            # S14: 带 [1m] 后缀的模型名可正常路由
            st, _, resp = _http_json(
                gw_port,
                "POST",
                "/v1/messages",
                body={"model": "qwen4-35b-a3b-uncensored[1m]", "messages": [{"role": "user", "content": "hi"}]},
                headers={"Authorization": "Bearer gw-tok"},
            )
            self.assertEqual(st, 200)

            # S8: 网关原生支持 Transfer-Encoding: chunked
            st, resp = _send_chunked_raw(
                gw_port,
                "/v1/messages",
                ['{"model":"qwen4-35b-a3b-uncensored-256k",', '"messages":[{"role":"user","content":"ok"}]}'],
                headers={"x-api-key": "gw-tok"},
            )
            self.assertEqual(st, 200)
            self.assertEqual(resp["node"], "a100-256k")

            # S9: 亲和槽位下线后平滑漂移至剩余在线槽位
            pinned = next(iter(seen_nodes))
            for r in routes_ref:
                if (pinned == "g4-512k" and r["slot_id"] == 1) or (pinned == "a100-256k" and r["slot_id"] == 2):
                    r["state"] = "deploying"
            st, _, resp = _http_json(
                gw_port,
                "POST",
                "/v1/messages",
                body={"model": "qwen4-35b-a3b-uncensored", "messages": [{"role": "user", "content": "after drop"}]},
                headers=auth,
            )
            self.assertEqual(st, 200)
            self.assertNotEqual(resp["node"], pinned)
        finally:
            gw.stop()
            _stop_server(srv_g4)
            _stop_server(srv_a100)


class TestCatalogRenderAndSupervise(unittest.TestCase):
    """覆盖 S5、S11、S13：模型目录白名单、引擎配置渲染与双进程守护。"""

    def test_s11_s13_builtin_overrides_and_render_compat(self):
        # 内置模型包含别名，且支持安全覆写 max_context 与 engine_args
        raw = {
            "id": "qwen4-35b-a3b-iq3-xxs-v3",
            "max_context": 393216,
            "engine_args": {
                "max_concurrency": 4,
                "kv_dtype": "INT8",
                "vision": False,
            },
        }
        norm = mc_mod.normalize_selected_model(raw, strict=True)
        self.assertEqual(norm["max_context"], 393216)
        self.assertIn("qwen4-35b-a3b-uncensored-256k", norm.get("aliases") or [])
        self.assertEqual(norm["engine_args"], {"max_concurrency": 4, "kv_dtype": "int8", "vision": False})

        # 非法值 Fail-Fast 拦截
        with self.assertRaises(ValueError):
            mc_mod.normalize_selected_model({"id": "qwen4-35b-a3b-allowa4", "engine_args": {"kv_dtype": "fp4\nmalicious"}}, strict=True)
        with self.assertRaises(ValueError):
            mc_mod.normalize_selected_model({"id": "qwen4-35b-a3b-allowa4", "engine_args": {"max_concurrency": True}}, strict=True)
        # ninfer-all 严禁误选 fp8（Ampere 等硬件不支持原生 fp8 KV，易引发乱码崩坏）；非严格模式自动丢弃，ninfer 仍允许 fp8
        with self.assertRaises(ValueError):
            mc_mod.normalize_selected_model({"id": "qwen4-35b-a3b-iq3-xxs-v3", "engine_args": {"kv_dtype": "fp8"}}, strict=True)
        norm_drop_fp8 = mc_mod.normalize_selected_model({"id": "qwen4-35b-a3b-iq3-xxs-v3", "engine_args": {"kv_dtype": "fp8"}}, strict=False)
        self.assertNotIn("kv_dtype", norm_drop_fp8.get("engine_args") or {})
        norm_ninfer_fp8 = mc_mod.normalize_selected_model({"id": "qwen4-35b-a3b-allowa4", "engine_args": {"kv_dtype": "fp8"}}, strict=True)
        self.assertEqual(norm_ninfer_fp8["engine_args"]["kv_dtype"], "fp8")

        spec = mc_mod.build_deploy_spec("a100", {"selectedModel": norm})
        self.assertEqual(spec["schema_version"], 1)
        self.assertEqual(spec["max_context"], 393216)
        self.assertEqual(spec["engine_args"]["kv_dtype"], "int8")
        self.assertIn("qwen4-35b-a3b-uncensored-256k", spec["aliases"])

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            # render_unified_config 同样拦截 ninfer-all 的 fp8（含 engine_args 与 KV_DTYPE 环境变量）
            with self.assertRaises(SystemExit):
                ruc_mod.render_config(dict(spec, engine_args={"kv_dtype": "fp8"}), out_dir, env={"API_TOKEN": "tok-1"})
            with self.assertRaises(SystemExit):
                ruc_mod.render_config(dict(spec, engine_args={}), out_dir, env={"API_TOKEN": "tok-1", "KV_DTYPE": "fp8"})
            # 未启 compat_proxy 时保持 18080；启用 compat_proxy 时切 18081 而 frpc 仍为 18080
            env = {"API_TOKEN": "tok-1", "VPS_HOST": "vps.example.com", "FRP_TOKEN": "frp-1", "FRP_LB_GROUP": "ninfer-256k"}
            ruc_mod.render_config(spec, out_dir, env=env)
            ini_default = (out_dir / "ninfer-a100.ini").read_text(encoding="utf-8")
            self.assertIn("port = 18080", ini_default)
            self.assertIn("max-context = 393216", ini_default)
            self.assertIn("max-concurrency = 4", ini_default)
            self.assertIn("kv-dtype = int8", ini_default)
            self.assertIn("vision = false", ini_default)
            frpc_txt = (out_dir / "frpc.toml").read_text(encoding="utf-8")
            self.assertIn('loadBalancer.group = "ninfer-256k"', frpc_txt)
            self.assertIn("localPort = 18080", frpc_txt)

            spec_proxy = dict(spec, compat_proxy=True, upstream_port=18081)
            ruc_mod.render_config(spec_proxy, out_dir, env=env)
            ini_proxy = (out_dir / "ninfer-a100.ini").read_text(encoding="utf-8")
            self.assertIn("port = 18081", ini_proxy)

            # S5: supervise.py 对 LLM 与 sd.cpp（compat_proxy=True）返回代理启动命令，vllm-omni 仍返回 None
            (out_dir / "compat_proxy.py").write_text("# stub\n", encoding="utf-8")
            (out_dir / "deploy-spec.json").write_text(json.dumps(spec_proxy), encoding="utf-8")
            proxy_cmd, _ = sup_mod.resolve_compat_proxy_command(str(out_dir))
            self.assertIsNotNone(proxy_cmd)
            self.assertIn("18081", proxy_cmd)

            (out_dir / "deploy-spec.json").write_text(json.dumps({"engine": "sd.cpp", "compat_proxy": True}), encoding="utf-8")
            sd_proxy_cmd, _ = sup_mod.resolve_compat_proxy_command(str(out_dir))
            self.assertIsNotNone(sd_proxy_cmd)
            self.assertIn("18081", sd_proxy_cmd)

            (out_dir / "deploy-spec.json").write_text(json.dumps({"engine": "vllm-omni", "compat_proxy": True}), encoding="utf-8")
            self.assertIsNone(sup_mod.resolve_compat_proxy_command(str(out_dir)))

            # P2 #1: 跨引擎 engine_args 提早在 normalize_selected_model(strict=True) 拦截
            with self.assertRaises(ValueError):
                mc_mod.normalize_selected_model(
                    {"id": "qwen4-35b-a3b-iq3-xxs-v3", "engine_args": {"vision_memory_budget": "4GiB"}},
                    strict=True,
                )

            # P2 #5: render_unified_config 对非法注入 Fail-Fast 退出
            bad_spec = dict(spec, engine_args={"kv_dtype": "bf16\nbad=1"})
            with self.assertRaises(SystemExit):
                ruc_mod.render_config(bad_spec, out_dir, env=env)


class TestSecurityTimeoutAndEdgeBoundaries(unittest.TestCase):
    """补齐 P1/P2 审查专项边界：客户端读超时 408、非法 chunk 400、多行 base64 脱敏、网关 chunked 413/400 与上游断流 502。"""

    def test_compat_proxy_timeout_bad_chunk_eof_and_multiline_base64_redact(self):
        # 多行折行 base64 与 x-api-key 脱敏
        multiline_b64 = ("A" * 76 + "\n") * 3 + "AAAA=="
        redacted = cp_mod.redact_sensitive(f"x-api-key: sk-secret-999 data={multiline_b64}")
        self.assertNotIn("sk-secret-999", redacted)
        self.assertNotIn("A" * 40, redacted)
        self.assertIn("[REDACTED_BASE64]", redacted)

        # 上游直接关闭连接模拟断流 EOF
        class DropHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_POST(self):
                self.connection.close()

        up_srv, up_port = _start_mock_upstream(DropHandler)
        proxy_port = _free_port()
        proxy_srv = cp_mod.CompatProxyServer(
            ("127.0.0.1", proxy_port),
            upstream_host="127.0.0.1",
            upstream_port=up_port,
            spec_path="",
            client_read_timeout_sec=0.35,
        )
        t = threading.Thread(target=proxy_srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        t.start()
        try:
            # 上游断流 EOF -> 安全返回 502
            st, _, obj = _http_json(
                proxy_port,
                "POST",
                "/v1/messages",
                body={"model": "demo", "messages": [{"role": "user", "content": "hi"}]},
            )
            self.assertEqual(st, 502)
            self.assertEqual(obj["type"], "error")

            # 非标十六进制 chunk size (0x10) -> 400
            with socket.create_connection(("127.0.0.1", proxy_port), timeout=5) as sock:
                sock.sendall(
                    b"POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n0x10\r\nabc\r\n0\r\n\r\n"
                )
                resp = sock.recv(4096).decode("utf-8", errors="replace")
            self.assertIn("400", resp.splitlines()[0])

            # 半开 chunked 超时 -> 408
            with socket.create_connection(("127.0.0.1", proxy_port), timeout=5) as sock:
                sock.sendall(
                    b"POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n10\r\npart"
                )
                resp = sock.recv(4096).decode("utf-8", errors="replace")
            self.assertIn("408", resp.splitlines()[0])

            # Content-Length 截断 EOF -> 400
            with socket.create_connection(("127.0.0.1", proxy_port), timeout=5) as sock:
                sock.sendall(
                    b"POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 100\r\nConnection: close\r\n\r\nshort"
                )
                sock.shutdown(socket.SHUT_WR)
                resp = sock.recv(4096).decode("utf-8", errors="replace")
            self.assertIn("400", resp.splitlines()[0])
        finally:
            _stop_server(proxy_srv)
            _stop_server(up_srv)

    def test_gateway_chunked_413_and_invalid_chunk_400(self):
        # 直接校验 gateway.read_chunked_body 严格 413 与非法 chunk 400
        import io

        body, err, status = gw_mod.read_chunked_body(io.BytesIO(b"10\r\n" + b"a" * 16 + b"\r\n0\r\n\r\n"), max_bytes=10)
        self.assertIsNone(body)
        self.assertEqual(status, 413)

        body2, err2, status2 = gw_mod.read_chunked_body(io.BytesIO(b"0x10\r\nabc\r\n0\r\n\r\n"), max_bytes=1024)
        self.assertIsNone(body2)
        self.assertEqual(status2, 400)

    def test_ocr_fixes_count_tokens_no_retry_and_204_no_chunked(self):
        """OCR #1 & #3 回归：/v1/messages/count_tokens 400 绝不裁剪重试；204 No Content 严禁加 chunked 头和 body。"""
        calls = []

        class UpstreamHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):
                return

            def do_POST(self):
                cl = int(self.headers.get("Content-Length") or "0")
                raw = self.rfile.read(cl) if cl > 0 else b"{}"
                calls.append((self.path, json.loads(raw.decode("utf-8"))))
                err = json.dumps({"error": {"message": "prepared prompt exceeds Engine max_context 262144"}}).encode("utf-8")
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(err)

            def do_DELETE(self):
                self.send_response(204)
                self.send_header("Connection", "close")
                self.end_headers()

        up_srv, up_port = _start_mock_upstream(UpstreamHandler)
        proxy_port = _free_port()
        proxy_srv = cp_mod.CompatProxyServer(
            ("127.0.0.1", proxy_port),
            upstream_host="127.0.0.1",
            upstream_port=up_port,
            spec_path="",
        )
        t = threading.Thread(target=proxy_srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        t.start()
        try:
            # #1: count_tokens 即使带历史 thinking 与图片，也只发 1 次绝不静默降载重试
            st, _, obj = _http_json(
                proxy_port,
                "POST",
                "/v1/messages/count_tokens",
                body={
                    "model": "qwen4-35b-a3b-uncensored[1m]",
                    "messages": [
                        {"role": "assistant", "content": [{"type": "thinking", "thinking": "old"}, {"type": "text", "text": "a"}]},
                        {"role": "assistant", "content": [{"type": "thinking", "thinking": "new"}, {"type": "text", "text": "b"}]},
                    ],
                },
            )
            self.assertEqual(st, 400)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0][1]["model"], "qwen4-35b-a3b-uncensored")
            self.assertIn("maximum context length", obj["error"]["message"].lower())

            # #3: DELETE 返回 204 无 Content-Length 时不得出现 Transfer-Encoding: chunked 或 0\r\n\r\n
            with socket.create_connection(("127.0.0.1", proxy_port), timeout=5) as sock:
                sock.sendall(b"DELETE /v1/videos/vid_1 HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
                raw_resp = b""
                while True:
                    chunk = sock.recv(4096)
                    if not chunk:
                        break
                    raw_resp += chunk
            head, _, body = raw_resp.partition(b"\r\n\r\n")
            self.assertIn(b"204", head.splitlines()[0])
            self.assertNotIn(b"transfer-encoding", head.lower())
            self.assertEqual(body, b"")
        finally:
            _stop_server(proxy_srv)
            _stop_server(up_srv)

    def test_ocr_fixes_gateway_model_rewrite_and_catalog_bool_and_deploy_early_stop(self):
        """OCR #2/#4/#5/#6 回归：网关转发改写 [1m]/别名、非内置 bool max_context 拒收、早停监控 compat_proxy、前端 GGUF 默认 32K。"""
        # #4: gateway.rewrite_json_model_for_route 仅改写顶层 model 不碰 messages
        route = {"model_id": "qwen4-35b-a3b-uncensored", "aliases": ["qwen4-35b-a3b-uncensored-512k"]}
        msgs = [{"role": "user", "content": "keep exact prefix"}]
        raw_1m = json.dumps({"model": "qwen4-35b-a3b-uncensored[1m]", "messages": msgs}).encode("utf-8")
        rewritten_1m = json.loads(
            gw_mod.rewrite_json_model_for_route("application/json", raw_1m, "qwen4-35b-a3b-uncensored[1m]", route).decode("utf-8")
        )
        self.assertEqual(rewritten_1m["model"], "qwen4-35b-a3b-uncensored")
        self.assertEqual(rewritten_1m["messages"], msgs)

        raw_alias = json.dumps({"model": "qwen4-35b-a3b-uncensored-512k", "messages": msgs}).encode("utf-8")
        rewritten_alias = json.loads(
            gw_mod.rewrite_json_model_for_route("application/json", raw_alias, "qwen4-35b-a3b-uncensored-512k", route).decode("utf-8")
        )
        self.assertEqual(rewritten_alias["model"], "qwen4-35b-a3b-uncensored")

        # #5: 非内置模型 max_context 传入 bool 严格报错
        with self.assertRaises(ValueError):
            mc_mod.normalize_selected_model(
                {
                    "name": "custom.gguf",
                    "file": "custom.gguf",
                    "max_context": True,
                    "assets": [{"role": "model", "name": "custom.gguf", "size": 1024 * 1024 * 1024}],
                },
                strict=True,
            )

        # #2: supervise.py 与 deploy-unified.sh 同步纳入 compat_proxy.restarts 早停
        with tempfile.TemporaryDirectory() as td:
            sup_mod.write_restart_count(5, logdir=td, filename="compat_proxy.restarts")
            self.assertEqual((Path(td) / "compat_proxy.restarts").read_text(encoding="utf-8").strip(), "5")
        deploy_txt = (ROOT / "scripts" / "ninfer" / "deploy-unified.sh").read_text(encoding="utf-8")
        self.assertIn("compat_proxy.restarts", deploy_txt)
        self.assertIn("compat_proxy False|compat_proxy exited rc=", deploy_txt)

        # #6: 前端 llama.cpp 默认上下文与后端对齐为 32768
        ui_txt = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
        self.assertIn('if (eng === "llama.cpp") return 32768;', ui_txt)

    def test_ocr_fixes_server_multi_machine_strict_validation_and_truncated_body_400(self):
        """OCR #5 & #7 回归：多机 POST /api/config 严格拒收跨引擎 engine_args(400)，同端口 /v1/* 截断 Content-Length 返 400。"""
        import server as srv_mod

        with tempfile.TemporaryDirectory() as td:
            priv = Path(td)
            (priv / "credentials").mkdir(parents=True, exist_ok=True)
            (priv / "logs").mkdir(parents=True, exist_ok=True)
            import account_pool
            ok_a, _, acct2 = account_pool.add_account(priv, label="测试2")
            self.assertTrue(ok_a)

            orig_priv = srv_mod.PRIVATE_DIR
            orig_cfg = srv_mod.CONFIG_FILE
            orig_tok = srv_mod.CONSOLE_AUTH_TOKEN
            srv_mod.PRIVATE_DIR = priv
            srv_mod.CONFIG_FILE = priv / "console_config.json"
            srv_mod.CONSOLE_AUTH_TOKEN = ""
            port = _free_port()
            httpd = _ThreadedHTTPServer(("127.0.0.1", port), srv_mod.ConsoleHandler)
            th = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
            th.start()
            try:
                # #5: 多机配置给 ninfer-all 误传 ninfer 专属 vision_memory_budget，必须返回 400 而非静默丢弃返回 200
                bad_cfg = {
                    "machines": [
                        {
                            "slot_id": 1,
                            "label": "机器 #1",
                            "accountId": "default",
                            "gpuPool": ["g4"],
                            "selectedModel": {"id": "qwen4-35b-a3b-allowa4"},
                            "keepaliveOnly": False,
                            "autoCacheDrive": False,
                        },
                        {
                            "slot_id": 2,
                            "label": "机器 #2",
                            "accountId": acct2["id"],
                            "gpuPool": ["a100"],
                            "selectedModel": {
                                "id": "qwen4-35b-a3b-iq3-xxs-v3",
                                "engine_args": {"vision_memory_budget": "4GiB"},
                            },
                            "keepaliveOnly": False,
                            "autoCacheDrive": False,
                        },
                    ]
                }
                st, _, obj = _http_json(
                    port,
                    "POST",
                    "/api/config",
                    body={"config": bad_cfg},
                    headers={"Origin": f"http://127.0.0.1:{port}"},
                )
                self.assertEqual(st, 400)
                self.assertIn("vision_memory_budget", obj.get("msg", ""))

                # #7: 同端口 /v1/chat/completions 声明 Content-Length: 200 但客户端提前断连只发 10 字节 -> 400
                (priv / "credentials" / "local-api.token").write_text("tok-eof\n", encoding="utf-8")
                with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
                    sock.sendall(
                        b"POST /v1/chat/completions HTTP/1.1\r\n"
                        b"Host: 127.0.0.1\r\n"
                        b"Authorization: Bearer tok-eof\r\n"
                        b"Content-Type: application/json\r\n"
                        b"Content-Length: 200\r\n"
                        b"Connection: close\r\n\r\n"
                        b'{"model":"'
                    )
                    sock.shutdown(socket.SHUT_WR)
                    resp = sock.recv(4096).decode("utf-8", errors="replace")
                self.assertIn("400", resp.splitlines()[0])
            finally:
                _stop_server(httpd)
                srv_mod.PRIVATE_DIR = orig_priv
                srv_mod.CONFIG_FILE = orig_cfg
                srv_mod.CONSOLE_AUTH_TOKEN = orig_tok

    def test_frontend_sync_adv_context_panel_real_vm_execution(self):
        """回归防呆：Node vm 真执行 web/index.html 的 syncAdvContextPanel()，覆盖 ninfer / ninfer-all(禁fp8) / llama.cpp。"""
        import subprocess

        html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
        start = html.index("const BUILTIN_DEFAULT_MAX_CONTEXT = {")
        end = html.index("function applyAdvContextFromControls(", start)
        snippet = html[start:end]

        node_driver = r"""
const vm = require("vm");
const snippet = process.env.SNIPPET;

function makeOption(val, text = "") {
  return { value: val, textContent: text, hidden: false, disabled: false, dataset: {}, remove() {} };
}
function makeSelect(opts) {
  return {
    value: "",
    disabled: false,
    options: opts,
    querySelector(sel) {
      const m = sel.match(/option\[value="([^"]*)"\]/);
      return m ? this.options.find(o => o.value === m[1]) || null : null;
    },
    querySelectorAll(sel) {
      if (sel.includes('data-adv-custom="1"')) return this.options.filter(o => o.dataset.advCustom === "1");
      return [];
    },
    appendChild(o) { this.options.push(o); },
  };
}
const fields = {};
const box = {
  hidden: false,
  open: false,
  querySelector(sel) {
    const m = sel.match(/data-adv-field="([^"]+)"/);
    if (!m) return null;
    if (!fields[m[1]]) fields[m[1]] = { hidden: false };
    return fields[m[1]];
  },
};
const els = {
  advContextBox: box,
  advMaxContext: makeSelect([makeOption(""), makeOption("262144"), makeOption("524288")]),
  advMaxConcurrency: makeSelect([makeOption(""), makeOption("8")]),
  advKvDtype: makeSelect([makeOption(""), makeOption("fp8"), makeOption("bf16"), makeOption("int8")]),
  advVisionEnabled: { checked: true },
  advVisionBudget: makeSelect([makeOption(""), makeOption("2GiB")]),
  advLlamaParallel: makeSelect([makeOption(""), makeOption("4")]),
  advLlamaCtxSize: makeSelect([makeOption(""), makeOption("32768")]),
  advCtxSummaryBadge: { textContent: "" },
  advClientCtxHint: { textContent: "" },
};

const ctx = {
  App: { activeMachineIdx: 0, draftMachines: [{ keepaliveOnly: false }], draftModel: null },
  document: {
    getElementById: (id) => els[id] || null,
    createElement: () => makeOption(""),
  },
  setTextIfChanged(el, txt) { if (el) el.textContent = txt; },
};
vm.createContext(ctx);
vm.runInContext(snippet, ctx);

// 1) ninfer: 允许 fp8
ctx.App.draftModel = { id: "qwen4-35b-a3b-allowa4", engine: "ninfer", max_context: 524288, engine_args: { kv_dtype: "fp8" } };
ctx.syncAdvContextPanel();
const fp8Opt = els.advKvDtype.querySelector('option[value="fp8"]');
if (fp8Opt.hidden !== false || fp8Opt.disabled !== false || els.advKvDtype.value !== "fp8") {
  throw new Error("ninfer should allow fp8: " + JSON.stringify({ fp8Opt, val: els.advKvDtype.value }));
}

// 2) ninfer-all: 必须禁用并隐藏 fp8，且将历史 fp8 回退为默认 ""
ctx.App.draftModel = { id: "qwen4-35b-a3b-iq3-xxs-v3", engine: "ninfer-all", max_context: 262144, engine_args: { kv_dtype: "fp8" } };
ctx.syncAdvContextPanel();
if (fp8Opt.hidden !== true || fp8Opt.disabled !== true || els.advKvDtype.value !== "") {
  throw new Error("ninfer-all must disable fp8 and reset value: " + JSON.stringify({ fp8Opt, val: els.advKvDtype.value }));
}

// 3) llama.cpp: 正常渲染且不抛错
ctx.App.draftModel = { id: "custom-gguf", engine: "llama.cpp", format: "gguf", max_context: 32768, engine_args: {} };
ctx.syncAdvContextPanel();
console.log("VM_ADV_CONTEXT_OK");
"""
        res = subprocess.run(
            ["node", "-e", node_driver],
            env={**os.environ, "SNIPPET": snippet},
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(res.returncode, 0, f"syncAdvContextPanel VM execution failed:\n{res.stderr}\n{res.stdout}")
        self.assertIn("VM_ADV_CONTEXT_OK", res.stdout)

    def test_compat_proxy_deferred_tool_search_and_history_blocks_end_to_end(self):
        """覆盖 NInfer 延迟工具全链路：defer_loading、服务端 tool_search_tool_*、tool_choice 联动、cache_control 迁移与历史块降级。"""
        import copy

        def _validate_like_ninfer(payload):
            tools = payload.get("tools")
            tool_names = set()
            if isinstance(tools, list):
                for item in tools:
                    if not isinstance(item, dict):
                        return 400, "tools entries must be objects"
                    t_type = item.get("type")
                    if t_type is not None and t_type != "custom":
                        return 400, f"Anthropic-provided tool type '{t_type}' requires server executor"
                    if item.get("defer_loading") is True:
                        return 400, "defer_loading=true requires a deferred tool loader that NInfer does not provide"
                    if isinstance(item.get("name"), str) and item["name"]:
                        tool_names.add(item["name"])
            tc = payload.get("tool_choice")
            if isinstance(tc, dict):
                if tc.get("type") == "tool" and tc.get("name") not in tool_names:
                    return 400, f"tool_choice references unknown tool: {tc.get('name')}"
                if tc.get("type") == "any" and not tool_names:
                    return 400, "tool_choice requires tools"
            for msg in payload.get("messages") or []:
                if not isinstance(msg, dict) or not isinstance(msg.get("content"), list):
                    continue
                for blk in msg["content"]:
                    if not isinstance(blk, dict):
                        continue
                    btype = blk.get("type")
                    if (
                        btype in ("server_tool_use", "tool_reference")
                        or (isinstance(btype, str) and btype.endswith("_tool_result") and btype != "tool_result")
                    ):
                        return 400, f"server tool block '{btype}' not supported"
                    if btype == "tool_result" and isinstance(blk.get("content"), list):
                        for sub in blk["content"]:
                            if isinstance(sub, dict) and sub.get("type") not in ("text", "image"):
                                return 400, f"unsupported tool_result content block: {sub.get('type')}"
            return 200, "ok"

        # 1. 纯函数边界：省略 name 的服务端工具 + 大写变体 + cache_control 迁移 + tool_choice 降级 + 原入参不被修改
        orig_payload = {
            "model": "qwen4-35b-a3b-uncensored[1m]",
            "tools": [
                {
                    "name": "ToolSearch",
                    "description": "Client custom ToolSearch",
                    "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}},
                },
                {
                    "name": "mcp__dbx__query",
                    "description": "Query DB",
                    "input_schema": {"type": "object", "properties": {"sql": {"type": "string"}}},
                    "defer_loading": True,
                },
                {
                    "type": "TOOL_SEARCH_TOOL_BM25_20251119",
                    "cache_control": {"type": "ephemeral", "ttl": "5m"},
                },
            ],
            "tool_choice": {
                "type": "tool",
                "name": " TOOL_SEARCH_TOOL_BM25 ",
                "disable_parallel_tool_use": True,
            },
            "messages": [
                {"role": "user", "content": "check db"},
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "server_tool_use",
                            "id": "srv_1",
                            "name": "TOOL_SEARCH_TOOL_BM25",
                            "input": {"query": "dbx"},
                            "cache_control": {"type": "ephemeral"},
                        },
                        {
                            "type": "tool_search_tool_result",
                            "tool_use_id": "srv_1",
                            "content": {
                                "type": "tool_search_tool_search_result",
                                "tool_references": [{"type": "tool_reference", "tool_name": "mcp__dbx__query"}],
                            },
                        },
                        {
                            "type": "tool_search_tool_result",
                            "tool_use_id": "srv_2",
                            "content": {"type": "tool_search_tool_result_error", "error_code": "rate_limited"},
                        },
                        {"type": "tool_use", "id": "tu_1", "name": "ToolSearch", "input": {"query": "dbx"}},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "tu_1",
                            "content": [
                                {
                                    "type": "tool_reference",
                                    "tool_name": "mcp__dbx__query",
                                    "cache_control": {"type": "ephemeral"},
                                }
                            ],
                        },
                        {"type": "tool_reference", "tool_name": "mcp__extra"},
                    ],
                },
            ],
        }
        snapshot_before = copy.deepcopy(orig_payload)
        cleaned = cp_mod.sanitize_messages_payload(orig_payload)
        # 绝不原地修改调用方入参
        self.assertEqual(orig_payload, snapshot_before)
        self.assertEqual([t["name"] for t in cleaned["tools"]], ["ToolSearch", "mcp__dbx__query"])
        self.assertNotIn("defer_loading", cleaned["tools"][1])
        self.assertEqual(cleaned["tools"][1]["cache_control"], {"type": "ephemeral", "ttl": "5m"})
        self.assertEqual(cleaned["tool_choice"], {"type": "auto", "disable_parallel_tool_use": True})
        self.assertEqual(
            cleaned["messages"][1]["content"][0],
            {"type": "text", "text": "Tool search query: dbx", "cache_control": {"type": "ephemeral"}},
        )
        self.assertEqual(
            cleaned["messages"][1]["content"][1],
            {"type": "text", "text": "Tools available: mcp__dbx__query"},
        )
        self.assertEqual(
            cleaned["messages"][1]["content"][2],
            {"type": "text", "text": "Tool search error: rate_limited"},
        )
        self.assertEqual(
            cleaned["messages"][2]["content"][0]["content"][0],
            {"type": "text", "text": "Tool available: mcp__dbx__query", "cache_control": {"type": "ephemeral"}},
        )
        self.assertEqual(
            cleaned["messages"][2]["content"][1],
            {"type": "text", "text": "Tool available: mcp__extra"},
        )
        st_valid, msg_valid = _validate_like_ninfer(cleaned)
        self.assertEqual(st_valid, 200, msg_valid)

        # 2. 移除服务端搜索工具后 tools 为空时，清理 tool/any/auto 并保留 none；含未来子类型变体兜底
        for tc_obj, expect_removed in (
            ({"type": "any"}, True),
            ({"type": "auto"}, True),
            ({"type": "tool", "name": "tool_search_tool_semantic"}, True),
            ({"type": "none"}, False),
        ):
            only_srv = {
                "model": "qwen4-35b-a3b-uncensored",
                "tools": [{"type": "tool_search_tool_semantic_20260101"}],
                "tool_choice": dict(tc_obj),
                "messages": [{"role": "user", "content": "hi"}],
            }
            c_only = cp_mod.sanitize_messages_payload(only_srv)
            self.assertEqual(c_only["tools"], [])
            if expect_removed:
                self.assertNotIn("tool_choice", c_only)
            else:
                self.assertEqual(c_only.get("tool_choice"), {"type": "none"})
            self.assertIs(c_only["messages"], only_srv["messages"])
            self.assertEqual(_validate_like_ninfer(c_only)[0], 200)

        # 未来子类型（省略 name）+ 保留工具 -> tool_choice 指向该子类型默认名应安全降级为 auto
        semantic_req = {
            "model": "qwen4-35b-a3b-uncensored",
            "tools": [
                {"type": "tool_search_tool_semantic_20260101"},
                {"name": "Bash", "input_schema": {"type": "object"}},
            ],
            "tool_choice": {"type": "tool", "name": "tool_search_tool_semantic"},
            "messages": [{"role": "user", "content": "hi"}],
        }
        c_sem = cp_mod.sanitize_messages_payload(semantic_req)
        self.assertEqual(c_sem["tool_choice"], {"type": "auto"})
        self.assertEqual(_validate_like_ninfer(c_sem)[0], 200)

        # 3. 常规不含延迟工具块的请求（含普通 tool_result[text/image] + defer_loading）：messages 零复制、保持原引用
        normal_req = {
            "model": "qwen4-35b-a3b-uncensored",
            "tools": [{"name": "Read", "input_schema": {"type": "object"}, "defer_loading": True}],
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "plain"}]},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "tu_normal",
                            "content": [
                                {"type": "text", "text": "ok"},
                                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA=="}},
                            ],
                        }
                    ],
                },
            ],
        }
        c_normal = cp_mod.sanitize_messages_payload(normal_req)
        self.assertIs(c_normal["messages"], normal_req["messages"])

        # 3.5. 延迟工具清洗与降载重试（strip_old_thinking / strip_old_images）联合回归无冲突
        mixed_retry = copy.deepcopy(cleaned)
        mixed_retry["messages"].insert(
            0,
            {"role": "assistant", "content": [{"type": "thinking", "thinking": "old thought"}, {"type": "text", "text": "a"}]},
        )
        mixed_retry["messages"].append(
            {"role": "assistant", "content": [{"type": "thinking", "thinking": "new thought"}, {"type": "text", "text": "b"}]},
        )
        stripped_th, th_changed = cp_mod.strip_old_thinking_for_fallback(mixed_retry)
        self.assertTrue(th_changed)
        self.assertEqual(_validate_like_ninfer(stripped_th)[0], 200)

        # 4. 真实 HTTP 接缝：先直连严格 NInfer Mock 确认 400 反例，再经 CompatProxyServer 返回 200 SSE 与 count_tokens
        received = []

        class StrictNInferMock(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):
                return

            def do_POST(self):
                cl = int(self.headers.get("Content-Length") or "0")
                payload = json.loads(self.rfile.read(cl).decode("utf-8")) if cl else {}
                received.append((self.path, payload))
                code, reason = _validate_like_ninfer(payload)
                if code != 200:
                    raw = json.dumps({"type": "error", "error": {"type": "invalid_request_error", "message": reason}}).encode("utf-8")
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                if self.path.startswith("/v1/messages/count_tokens"):
                    raw = json.dumps({"input_tokens": 321}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(b'event: message_start\ndata: {"type":"message_start"}\n\n')
                self.wfile.flush()
                self.wfile.write(b'event: message_stop\ndata: {"type":"message_stop"}\n\n')
                self.wfile.flush()

        up_srv, up_port = _start_mock_upstream(StrictNInferMock)
        with tempfile.TemporaryDirectory() as td:
            spec_p = Path(td) / "deploy-spec.json"
            spec_p.write_text(
                json.dumps({"engine": "ninfer-all", "model_id": "qwen4-35b-a3b-uncensored", "max_context": 262144}),
                encoding="utf-8",
            )
            proxy_port = _free_port()
            proxy_srv = cp_mod.CompatProxyServer(
                ("127.0.0.1", proxy_port),
                upstream_host="127.0.0.1",
                upstream_port=up_port,
                spec_path=str(spec_p),
            )
            proxy_th = threading.Thread(target=proxy_srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
            proxy_th.start()
            try:
                # 反例对照：直接发往严格 NInfer 上游必返 400
                raw_st, _, _ = _http_json(up_port, "POST", "/v1/messages?beta=true", body=orig_payload)
                self.assertEqual(raw_st, 400)
                received.clear()

                # 经 compat_proxy 转发 /v1/messages?beta=true -> 200 SSE
                st_msg, hdrs_msg, body_msg = _http_json(proxy_port, "POST", "/v1/messages?beta=true", body=orig_payload)
                self.assertEqual(st_msg, 200, body_msg)
                self.assertIn("text/event-stream", hdrs_msg.get("Content-Type", ""))
                self.assertIn("message_stop", str(body_msg))
                self.assertEqual(len(received), 1)
                self.assertEqual(received[0][1]["model"], "qwen4-35b-a3b-uncensored")

                # 经 compat_proxy 转发 /v1/messages/count_tokens -> 200
                st_ct, _, body_ct = _http_json(proxy_port, "POST", "/v1/messages/count_tokens", body=orig_payload)
                self.assertEqual(st_ct, 200, body_ct)
                self.assertEqual(body_ct, {"input_tokens": 321})
            finally:
                _stop_server(proxy_srv)
                _stop_server(up_srv)

    def test_sd_cpp_compat_proxy_health_models_and_auth_isolation(self):
        """验证 sd.cpp 接入 compat_proxy：匿名 /health 内部鉴权探 /v1/models 返 200，业务接口严守 API Key 鉴权并映射 model_id。"""
        expected_key = "sd-secret-key-9527"
        model_loaded = {"ready": True}

        class MockSdServerHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def _check_auth(self):
                auth = self.headers.get("Authorization") or ""
                if auth != f"Bearer {expected_key}":
                    raw = json.dumps({"error": {"code": 401, "message": "Invalid API Key"}}).encode("utf-8")
                    self.send_response(401)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return False
                return True

            def do_GET(self):
                if not self._check_auth():
                    return
                if self.path == "/health":
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if self.path == "/v1/models":
                    items = [{"id": "sd-cpp-local", "object": "model", "owned_by": "local"}] if model_loaded["ready"] else []
                    raw = json.dumps({"data": items}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_POST(self):
                cl = int(self.headers.get("Content-Length") or "0")
                if cl > 0:
                    self.rfile.read(cl)
                if not self._check_auth():
                    return
                raw = json.dumps({"created": 1, "data": [{"b64_json": "AAAA"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            spec_path = root / "deploy-spec.json"
            spec_path.write_text(
                json.dumps({
                    "engine": "sd.cpp",
                    "modality": "image",
                    "model_id": "minimax_h3_image_pruned_w4a8",
                    "compat_proxy": True,
                    "upstream_port": 18081,
                }),
                encoding="utf-8",
            )
            key_file = root / ".sd-api-key"
            key_file.write_text(expected_key + "\n", encoding="utf-8")

            up_srv, up_port = _start_mock_upstream(MockSdServerHandler)
            proxy_port = _free_port()
            proxy_srv = cp_mod.CompatProxyServer(
                ("127.0.0.1", proxy_port),
                upstream_host="127.0.0.1",
                upstream_port=up_port,
                spec_path=str(spec_path),
            )
            self.assertEqual(proxy_srv.effective_max_body_bytes(), 64 * 1024 * 1024)
            t = threading.Thread(target=proxy_srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
            t.start()
            try:
                # 1. 匿名 GET /health 必须返回 200（兼容 deploy-unified / frpc / keepalive / gateway）
                conn = http.client.HTTPConnection("127.0.0.1", proxy_port, timeout=5)
                conn.request("GET", "/health")
                r = conn.getresponse()
                body = json.loads(r.read().decode("utf-8"))
                conn.close()
                self.assertEqual(r.status, 200)
                self.assertEqual(body.get("status"), "ok")
                self.assertEqual(body.get("engine"), "sd.cpp")

                # 2. 匿名 GET /v1/models 绝不得绕过鉴权，仍返回 401
                conn = http.client.HTTPConnection("127.0.0.1", proxy_port, timeout=5)
                conn.request("GET", "/v1/models")
                r = conn.getresponse()
                r.read()
                conn.close()
                self.assertEqual(r.status, 401)

                # 3. 带正确 Key GET /v1/models 返 200 且把 sd-cpp-local 映射为真实 model_id
                conn = http.client.HTTPConnection("127.0.0.1", proxy_port, timeout=5)
                conn.request("GET", "/v1/models", headers={"Authorization": f"Bearer {expected_key}"})
                r = conn.getresponse()
                m_body = json.loads(r.read().decode("utf-8"))
                conn.close()
                self.assertEqual(r.status, 200)
                self.assertEqual(m_body["data"][0]["id"], "minimax_h3_image_pruned_w4a8")
                self.assertEqual(m_body["data"][0]["x_upstream_model_id"], "sd-cpp-local")
                self.assertEqual(m_body["data"][0]["x_engine"], "sd.cpp")
                self.assertEqual(m_body["data"][0]["x_modality"], "image")

                # 4. 生图接口鉴权隔离：无 Key 401，有 Key 200
                conn = http.client.HTTPConnection("127.0.0.1", proxy_port, timeout=5)
                conn.request("POST", "/v1/images/generations", body=b'{"prompt":"cat"}', headers={"Content-Type": "application/json"})
                r = conn.getresponse()
                r.read()
                conn.close()
                self.assertEqual(r.status, 401)

                conn = http.client.HTTPConnection("127.0.0.1", proxy_port, timeout=5)
                conn.request(
                    "POST",
                    "/v1/images/generations",
                    body=b'{"model":"minimax_h3_image_pruned_w4a8","prompt":"cat"}',
                    headers={"Content-Type": "application/json", "Authorization": f"Bearer {expected_key}"},
                )
                r = conn.getresponse()
                img_body = json.loads(r.read().decode("utf-8"))
                conn.close()
                self.assertEqual(r.status, 200)
                self.assertEqual(img_body["data"][0]["b64_json"], "AAAA")

                # 5. 反例：sd-server 已监听但未加载模型（/v1/models 返回 200 {"data": []}）时，/health 必须返 503 绝不假报 200
                model_loaded["ready"] = False
                conn = http.client.HTTPConnection("127.0.0.1", proxy_port, timeout=5)
                conn.request("GET", "/health")
                r = conn.getresponse()
                empty_h = json.loads(r.read().decode("utf-8"))
                conn.close()
                self.assertEqual(r.status, 503)
                self.assertIn("no loaded model", empty_h.get("error", ""))
                model_loaded["ready"] = True

                # 6. 反例：密钥错配时匿名 /health 必须诚实返 503，严禁假报 200
                key_file.write_text("wrong-key\n", encoding="utf-8")
                conn = http.client.HTTPConnection("127.0.0.1", proxy_port, timeout=5)
                conn.request("GET", "/health")
                r = conn.getresponse()
                bad_h = json.loads(r.read().decode("utf-8"))
                conn.close()
                self.assertEqual(r.status, 503)
                self.assertEqual(bad_h.get("upstream_status"), 401)
            finally:
                _stop_server(proxy_srv)
                _stop_server(up_srv)


if __name__ == "__main__":
    unittest.main()
