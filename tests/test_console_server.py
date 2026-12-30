#!/usr/bin/env python3
"""Colab 控制台服务端（v4.0）安全与核心契约回归测试。"""

import http.client
import importlib.util
import json
import os
import tempfile
import threading
import time
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

SERVER_PATH = Path(__file__).resolve().parent.parent / "app" / "server.py"
spec = importlib.util.spec_from_file_location("colab_console_server", SERVER_PATH)
server = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(server)


class ConsoleServerTestBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.private_dir = self.root / "private"
        self.log_dir = self.private_dir / "logs"
        self.cred_dir = self.private_dir / "credentials"
        self.host_dir = self.root / "host-runtime"
        self.web_dir = self.root / "web"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.cred_dir.mkdir(parents=True, exist_ok=True)
        self.host_dir.mkdir(parents=True, exist_ok=True)
        self.web_dir.mkdir(parents=True, exist_ok=True)

        # 放置测试用凭据（非真实凭据）和前端页
        (self.cred_dir / "ninfer.env").write_text(
            'VPS_HOST="127.0.0.1"\n'
            'LLM_SUBDOMAIN="llm.test.local"\n'
            'MODEL_ID="qwen4-35b-a3b-uncensored"\n'
            'API_TOKEN="dummy-token-do-not-leak"\n'
            'FRP_TOKEN="dummy-frp-do-not-leak"\n',
            encoding="utf-8",
        )
        (self.cred_dir / "rclone.conf").write_text(
            "[gdrive]\ntype = drive\ntoken = secret-not-exposed\n",
            encoding="utf-8",
        )
        (self.web_dir / "index.html").write_text(
            "<!doctype html><html><body>Colab Console Test</body></html>",
            encoding="utf-8",
        )

        self.patchers = [
            mock.patch.object(server, "ROOT", self.root),
            mock.patch.object(server, "PRIVATE_DIR", self.private_dir),
            mock.patch.object(server, "LOG_DIR", self.log_dir),
            mock.patch.object(server, "CONFIG_FILE", self.private_dir / "console_config.json"),
            mock.patch.object(server, "ACTIVE_PLAN_FILE", self.private_dir / "active-deploy-plan.json"),
            mock.patch.object(server, "PAUSE_FILE", self.private_dir / "daily-window.paused"),
            mock.patch.object(server, "PID_FILE", self.private_dir / "daily-window.pid"),
            mock.patch.object(server, "META_FILE", self.private_dir / "daily-window.meta"),
            mock.patch.object(server, "STATUS_FILE", self.private_dir / "daily-window.status"),
            mock.patch.object(server, "WINNER_FILE", self.private_dir / "acquire-gpu.winner"),
            mock.patch.object(server, "STOPPING_FILE", self.private_dir / "console.stop-requested"),
            mock.patch.object(server, "EXPLICIT_STOP_FILE", self.private_dir / ".explicit-stop-release"),
            mock.patch.object(server, "RESUME_FILE", self.private_dir / ".resume-on-boot"),
            mock.patch.object(server, "SLOTS_FILE", self.private_dir / "cluster-slots.json"),
            mock.patch.object(server, "HOST_RUNTIME_DIR", self.host_dir),
        ]
        for p in self.patchers:
            p.start()

        self.httpd = server.ReusableThreadingTCPServer(("127.0.0.1", 0), server.ConsoleHandler)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=3)
        for p in reversed(self.patchers):
            p.stop()
        self.tmp.cleanup()

    def request(self, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            conn.request(method, path, body=body, headers=headers or {})
            resp = conn.getresponse()
            raw = resp.read()
            return resp.status, dict(resp.getheaders()), raw
        finally:
            conn.close()


class TestSecurityBoundaries(ConsoleServerTestBase):
    """P0 安全接缝测试：禁止任意静态文件泄露 & 强制写请求 CSRF/Content-Type 校验。"""

    def test_private_credentials_and_source_return_404(self):
        sensitive_paths = [
            "/private/credentials/ninfer.env",
            "/private/credentials/rclone.conf",
            "/private/console_config.json",
            "/app/server.py",
            "/../private/credentials/ninfer.env",
            "/web/%E8%BF%9E%E7%BB%AD%E8%B0%83%E5%BA%A6.html",
        ]
        for path in sensitive_paths:
            status, headers, raw = self.request("GET", path)
            self.assertEqual(status, 404, f"敏感路径 {path} 必须返回 404，实际为 {status}")
            self.assertNotIn(b"dummy-token-do-not-leak", raw)
            self.assertNotIn(b"secret-not-exposed", raw)
            self.assertEqual(headers.get("X-Content-Type-Options"), "nosniff")
            self.assertEqual(headers.get("X-Frame-Options"), "DENY")

    def test_index_and_healthz_allowed(self):
        status, headers, raw = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn(b"Colab Console Test", raw)
        self.assertEqual(headers.get("X-Frame-Options"), "DENY")

        status, _, raw = self.request("GET", "/healthz")
        self.assertEqual(status, 200)
        payload = json.loads(raw.decode("utf-8"))
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["version"], server.APP_VERSION)

    def test_post_rejects_non_json_content_type(self):
        status, _, raw = self.request(
            "POST",
            "/api/config",
            body='{"mode":"g4"}',
            headers={"Content-Type": "text/plain"},
        )
        self.assertEqual(status, 415)
        self.assertFalse(json.loads(raw.decode("utf-8"))["ok"])

    def test_post_rejects_cross_origin_and_cross_referer(self):
        status, _, raw = self.request(
            "POST",
            "/api/config",
            body='{"mode":"g4"}',
            headers={
                "Content-Type": "application/json",
                "Origin": "https://evil.example",
            },
        )
        self.assertEqual(status, 403)
        self.assertFalse(json.loads(raw.decode("utf-8"))["ok"])

        status, _, _ = self.request(
            "POST",
            "/api/config",
            body='{"mode":"g4"}',
            headers={
                "Content-Type": "application/json",
                "Referer": "https://evil.example/csrf.html",
            },
        )
        self.assertEqual(status, 403)

    def test_post_accepts_same_origin_json(self):
        status, _, raw = self.request(
            "POST",
            "/api/config",
            body=json.dumps({"mode": "g4", "stopMode": "manual", "retryWait": 45}),
            headers={
                "Content-Type": "application/json",
                "Origin": f"http://127.0.0.1:{self.port}",
            },
        )
        self.assertEqual(status, 200)
        data = json.loads(raw.decode("utf-8"))
        self.assertTrue(data["ok"])
        self.assertEqual(data["config"]["mode"], "g4")
        # P1：兼容旧 manual，统一归一化为 forever
        self.assertEqual(data["config"]["stopMode"], "forever")
        self.assertEqual(data["config"]["retryWait"], 45)


class TestCoreLogicAndContracts(ConsoleServerTestBase):
    """P1/P2/P3 核心契约与解析函数回归测试。"""

    def test_normalize_config_sanitizes_values(self):
        cfg = server.normalize_config({
            "mode": "INVALID",
            "stopMode": "manual",
            "retryWait": 1,
            "interval": 99999,
            "stopDuration": 5,
            "webhookUrl": "javascript:alert(1)",
            "driveScenario": "rclone_ok",  # 废弃字段应被清除
        })
        self.assertEqual(cfg["mode"], "both")
        self.assertEqual(cfg["stopMode"], "forever")
        self.assertEqual(cfg["retryWait"], 5)
        self.assertEqual(cfg["interval"], 1800)
        self.assertEqual(cfg["stopDuration"], 10)
        self.assertEqual(cfg["webhookUrl"], "")
        self.assertNotIn("driveScenario", cfg)

    def test_duration_mode_passes_forever_and_max_usage_seconds(self):
        captured = {}

        class DummyPopen:
            def __init__(self, cmd, cwd=None, env=None, **kwargs):
                captured["cmd"] = cmd
                captured["env"] = env
                self._polled = False

            def poll(self):
                return 0

        with mock.patch.object(server.subprocess, "Popen", side_effect=DummyPopen), \
             mock.patch.object(server, "get_running_process", return_value=(43210, False)):
            ok, msg = server.start_window_with_config(server.normalize_config({
                "mode": "g4",
                "selectedModel": server.model_catalog.BUILTIN_BY_ID["qwen4-35b-a3b-iq3-xxs-v3"],
                "stopMode": "duration",
                "stopDuration": 90,
                "retryWait": 60,
                "interval": 120,
                "reapply": True,
            }))
        self.assertTrue(ok, msg)
        self.assertIn("累计在线 90 分钟", msg)
        self.assertEqual(captured["cmd"][-3:], ["forever", "g4", "today"])
        self.assertEqual(captured["env"]["MAX_USAGE_SECONDS"], "5400")
        self.assertEqual(captured["env"]["ACQUIRE_INTERVAL"], "60")
        self.assertEqual(captured["env"]["KEEPALIVE_INTERVAL"], "120")

    def test_parse_keepalive_supports_new_and_legacy_formats(self):
        # 新格式：直接带 “第 N 次”
        (self.private_dir / "keepalive-g4-ninfer.status").write_text(
            "ALIVE 2026-12-24 16:30:00 第 7 次只读巡检在线（会话仍在分配列表）\n",
            encoding="utf-8",
        )
        with mock.patch.object(server, "is_keepalive_running", return_value=True):
            info = server.parse_keepalive_info("g4-ninfer", 1234, {"interval": 120})
        self.assertEqual(info["status"], "ONLINE")
        self.assertEqual(info["count"], 7)
        self.assertEqual(info["last_beat"], "16:30:00")
        self.assertEqual(info["next_beat"], "16:32:00")

        # 旧格式：无次数文案，从 log 中最后一次 START 后统计 ALIVE 行数
        (self.private_dir / "keepalive-a100-ninfer.status").write_text(
            "ALIVE 2026-12-24 16:40:00 只读巡检在线\n",
            encoding="utf-8",
        )
        (self.log_dir / "keepalive-a100-ninfer.log").write_text(
            "2026-12-24 16:00:00 START old\n"
            "2026-12-24 16:05:00 ALIVE old\n"
            "2026-12-24 16:30:00 START new\n"
            "2026-12-24 16:32:00 ALIVE ok\n"
            "2026-12-24 16:34:00 ALIVE ok\n"
            "2026-12-24 16:36:00 ALIVE ok\n",
            encoding="utf-8",
        )
        with mock.patch.object(server, "is_keepalive_running", return_value=True):
            info_old = server.parse_keepalive_info("a100-ninfer", 1234, {"interval": 120})
        self.assertEqual(info_old["status"], "ONLINE")
        self.assertEqual(info_old["count"], 3)

    def test_acquire_metrics_counts_g4_and_a100(self):
        today = datetime.now().strftime("%Y-%m-%d")
        (self.log_dir / "acquire-gpu.log").write_text(
            f"{today} 16:00:00 [g4] FAIL HTTP 503\n"
            f"{today} 16:01:30 [g4] FAIL HTTP 503\n"
            f"{today} 16:03:00 [g4] FAIL HTTP 503\n"
            f"{today} 16:00:10 [a100] FAIL quota\n"
            f"{today} 16:01:40 [a100] READY session=a100-ninfer\n",
            encoding="utf-8",
        )
        metrics = server.parse_acquire_log_metrics(self.log_dir / "acquire-gpu.log")
        self.assertEqual(metrics["g4"]["attempts_today"], 3)
        self.assertEqual(metrics["g4"]["fail_streak"], 3)
        self.assertIn("503", metrics["g4"]["last_error"])
        self.assertEqual(metrics["g4"]["retry_interval"], 90)
        self.assertEqual(metrics["a100"]["attempts_today"], 2)
        self.assertEqual(metrics["a100"]["fail_streak"], 0)

    def test_drive_cache_status_reads_rclone_and_cache_log(self):
        (self.log_dir / "deploy-g4.log").write_text(
            "2026-12-24 16:10:00 CACHE stage=restore asset=weights result=hit_rclone seconds=48.5\n",
            encoding="utf-8",
        )
        dc = server.get_drive_cache_status()
        self.assertTrue(dc["env_ready"])
        self.assertTrue(dc["rclone_ready"])
        self.assertEqual(dc["channel_state"], "ready")
        self.assertIsNotNone(dc["last_cache"])
        self.assertEqual(dc["last_cache"]["result"], "hit_rclone")
        self.assertAlmostEqual(dc["last_cache"]["seconds"], 48.5)

    def test_auth_health_and_policy_dirty(self):
        bad = server.get_auth_health(
            {"known": False, "error": "OAuth token expired (401)", "consecutive_failures": 1},
            {"known": True, "error": "", "consecutive_failures": 0},
        )
        self.assertFalse(bad["ok"])
        self.assertEqual(bad["state"], "auth_error")

        now_ts = int(time.time())
        (self.private_dir / "daily-window.meta").write_text(
            f"RUN_STARTED_AT={now_ts - 600}\n"
            "MODE=g4\n"
            "END_SPEC=forever\n"
            "END_DAY=today\n"
            "MAX_USAGE_SECONDS=0\n"
            "RETRY_WAIT=90\n"
            "KEEPALIVE_INTERVAL=120\n"
            "REAPPLY_ON_RECYCLE=true\n"
            "ROUND=1\n"
            "ONLINE_SINCE=0\n"
            "ACCUMULATED_USAGE_SECONDS=0\n",
            encoding="utf-8",
        )
        meta = server.read_runtime_meta()
        same_cfg = server.normalize_config({
            "mode": "g4",
            "stopMode": "forever",
            "retryWait": 90,
            "interval": 120,
            "reapply": True,
        })
        self.assertFalse(server.is_policy_dirty(same_cfg, meta))
        changed_cfg = dict(same_cfg, retryWait=45)
        self.assertTrue(server.is_policy_dirty(changed_cfg, meta))

    def test_api_logs_filter_and_download(self):
        (self.log_dir / "acquire-gpu.log").write_text(
            "2026-12-24 16:00:00 [g4] FAIL [colab] Backend returned HTTP 503 while allocating G4.\n",
            encoding="utf-8",
        )
        (self.log_dir / "daily-window.log").write_text(
            "2026-12-24 16:00:05 窗口启动 pid=55 结束=today forever 机型=g4 时长上限=0s\n",
            encoding="utf-8",
        )
        status, _, raw = self.request("GET", "/api/logs?source=acquire&level=error")
        self.assertEqual(status, 200)
        data = json.loads(raw.decode("utf-8"))
        self.assertEqual(data["total"], 1)
        self.assertEqual(data["logs"][0]["source"], "acquire")
        self.assertEqual(data["logs"][0]["source_zh"], "抢卡")
        self.assertEqual(data["logs"][0]["tag"], "RETRY")
        self.assertEqual(data["logs"][0]["tag_zh"], "重试")
        self.assertIn("暂不可用", data["logs"][0]["text"])
        self.assertIn("HTTP 503", data["logs"][0]["text"])

        status, headers, raw = self.request("GET", "/api/logs?download=1")
        self.assertEqual(status, 200)
        self.assertIn("attachment; filename=", headers.get("Content-Disposition", ""))
        decoded = raw.decode("utf-8")
        self.assertIn("HTTP 503", decoded)
        self.assertIn("[抢卡/重试]", decoded)
        self.assertIn("调度窗口已启动", decoded)

    def test_humanize_log_text_covers_common_english_patterns(self):
        self.assertIn(
            "抢卡成功",
            server.humanize_log_text("[g4] READY session=g4-ninfer"),
        )
        self.assertIn(
            "停止并释放会话",
            server.humanize_log_text("[colab] Stopping session 'g4-ninfer'..."),
        )
        self.assertIn(
            "缓存解压",
            server.humanize_log_text("CACHE stage=unpack asset=runtime.tar.zst result=ok seconds=2.45"),
        )
        self.assertIn(
            "推理引擎在线，frp 隧道在线",
            server.humanize_log_text("12:00:03 serve True frpc True"),
        )
        self.assertIn(
            "网络波动",
            server.humanize_log_text("[g4] FAIL (_ssl.c:1032) connection without response"),
        )

    def test_remote_logs_rejects_invalid_session_name(self):
        ok, _, err = server.fetch_remote_logs("g4; rm -rf /", "deploy")
        self.assertFalse(ok)
        self.assertIn("无效", err)

    def test_stopped_runtime_meta_freezes_elapsed_seconds(self):
        (self.private_dir / "daily-window.meta").write_text(
            "RUN_STARTED_AT=1700000000\n"
            "MODE=g4\n"
            "END_SPEC=forever\n"
            "END_DAY=today\n"
            "MAX_USAGE_SECONDS=0\n"
            "RETRY_WAIT=90\n"
            "KEEPALIVE_INTERVAL=120\n"
            "REAPPLY_ON_RECYCLE=true\n"
            "ROUND=1\n"
            "ONLINE_SINCE=1700000100\n"
            "ACCUMULATED_USAGE_SECONDS=60\n",
            encoding="utf-8",
        )
        meta = server.read_runtime_meta(running=False, stopped_at_ts=1700000300)
        self.assertEqual(meta["elapsed_seconds"], 300)
        self.assertEqual(meta["used_seconds"], 260)

        (self.private_dir / "daily-window.meta").write_text(
            "RUN_STARTED_AT=1700000000\n"
            "RUN_STOPPED_AT=1700000250\n"
            "MODE=g4\n"
            "END_SPEC=forever\n"
            "END_DAY=today\n"
            "MAX_USAGE_SECONDS=0\n"
            "RETRY_WAIT=90\n"
            "KEEPALIVE_INTERVAL=120\n"
            "REAPPLY_ON_RECYCLE=true\n"
            "ROUND=1\n"
            "ONLINE_SINCE=1700000100\n"
            "ACCUMULATED_USAGE_SECONDS=60\n",
            encoding="utf-8",
        )
        meta_stopped = server.read_runtime_meta(running=False, stopped_at_ts=1700000300)
        self.assertEqual(meta_stopped["elapsed_seconds"], 250)
        self.assertEqual(meta_stopped["used_seconds"], 210)
        self.assertGreater(server.parse_status_timestamp("STOPPED 2026-12-24 17:09:37 手动收盘"), 0)

    def test_stale_cache_returns_immediately_and_refreshes_async(self):
        called = threading.Event()
        original = dict(server.SESSION_CACHE)

        def fake_refresh():
            called.set()
            with server.SESSION_CACHE_LOCK:
                server.SESSION_CACHE["refreshing"] = False
            return server._snapshot_session_cache()

        try:
            with server.SESSION_CACHE_LOCK:
                server.SESSION_CACHE.update({
                    "checked_monotonic": time.monotonic() - (server.SESSION_CACHE_TTL + 10),
                    "checked_at": "12:00:00",
                    "known": True,
                    "items": [{"name": "g4-ninfer", "hardware": "G4"}],
                    "error": "",
                    "consecutive_failures": 0,
                    "refreshing": False,
                })
            with mock.patch.object(server, "_refresh_cloud_sessions", side_effect=fake_refresh):
                snap = server.get_cloud_sessions(force=False)
            self.assertTrue(snap["known"])
            self.assertEqual(snap["items"][0]["name"], "g4-ninfer")
            self.assertTrue(called.wait(timeout=2.0))
        finally:
            with server.SESSION_CACHE_LOCK:
                server.SESSION_CACHE.clear()
                server.SESSION_CACHE.update(original)

    def test_api_status_hides_stale_attempt_when_stopped(self):
        (self.private_dir / "daily-window.status").write_text(
            "STOPPED 2026-12-24 17:09:37 手动收盘\n",
            encoding="utf-8",
        )
        (self.private_dir / "acquire-g4.status").write_text(
            "ATTEMPT 2026-12-24 17:09:00 第 2 次（G4）\n",
            encoding="utf-8",
        )
        fake_probes = {
            "cloud": {"known": True, "items": [], "checked_at": "12:00:00", "error": "", "consecutive_failures": 0},
            "usage": {"known": True, "balance": 100.0, "rate": 0.0, "assignments": 0, "checked_at": "12:00:00", "error": "", "consecutive_failures": 0},
            "public_health": {"known": True, "ok": False, "code": 502, "url": "https://llm.test.local/health", "checked_at": "12:00:00", "error": ""},
            "vps_tunnel": {"known": True, "ok": True, "host": "127.0.0.1", "port": 7000, "latency_ms": 1.0, "checked_at": "12:00:00", "error": ""},
        }
        with mock.patch.object(server, "get_running_process", return_value=(None, False)), \
             mock.patch.object(server, "fetch_status_probes", return_value=fake_probes):
            status, _, raw = self.request("GET", "/api/status")
        self.assertEqual(status, 200)
        data = json.loads(raw.decode("utf-8"))
        self.assertEqual(data["acquire"]["g4"], "")
        self.assertEqual(data["acquire_metrics"]["g4"]["status_line"], "")

    def test_backoff_and_circuit_breaker_config_and_alert(self):
        cfg = server.normalize_config({
            "mode": "g4",
            "selectedModel": server.model_catalog.BUILTIN_BY_ID["qwen4-35b-a3b-iq3-xxs-v3"],
            "retryWait": 120,
            "maxRetryWait": 60,  # 小于 retryWait 应被拉齐
            "circuitBreaker": 15,
        })
        self.assertEqual(cfg["retryWait"], 120)
        self.assertEqual(cfg["maxRetryWait"], 120)
        self.assertEqual(cfg["circuitBreaker"], 15)

        captured = {}

        class DummyPopen:
            def __init__(self, cmd, cwd=None, env=None, **kwargs):
                captured["env"] = env

            def poll(self):
                return 0

        with mock.patch.object(server.subprocess, "Popen", side_effect=DummyPopen), \
             mock.patch.object(server, "get_running_process", return_value=(12345, False)):
            ok, _ = server.start_window_with_config(cfg)
        self.assertTrue(ok)
        self.assertEqual(captured["env"]["ACQUIRE_MAX_INTERVAL"], "120")
        self.assertEqual(captured["env"]["ACQUIRE_CIRCUIT_BREAKER"], "15")

        # 完整日志不截断 + 熔断识别
        today = datetime.now().strftime("%Y-%m-%d")
        long_err = "[colab] Backend returned HTTP 503 while allocating G4. " + ("X" * 240) + " END_MARKER"
        (self.log_dir / "acquire-gpu.log").write_text(
            f"{today} 16:00:00 [g4] FAIL (连败 19 次，退避 90s) {long_err}\n"
            f"{today} 16:02:00 [g4] FAIL (连败 20 次，退避 180s) {long_err}\n"
            f"{today} 16:05:00 [g4] CIRCUIT_OPEN 连续失败 20 次（达到熔断阈值 20），已停止盲目重试；建议在控制台执行「连通性自检」\n",
            encoding="utf-8",
        )
        metrics = server.parse_acquire_log_metrics(self.log_dir / "acquire-gpu.log")
        self.assertIn("END_MARKER", metrics["g4"]["last_error"])
        self.assertTrue(metrics["g4"]["circuit_open"])
        self.assertEqual(metrics["g4"]["fail_streak"], 20)

        alert = server.build_acquire_alert(
            None,
            f"STOPPED {today} 16:05:01 连续抢卡失败触发熔断",
            f"CIRCUIT_OPEN {today} 16:05:00 连续失败 20 次（G4），已自动熔断",
            "",
            metrics,
            cfg,
        )
        self.assertEqual(alert["level"], "danger")
        self.assertTrue(alert["circuit_open"])
        self.assertIn("连败 20 次", alert["title"])
        self.assertEqual(alert["msg"].count("连通性自检"), 1)

    def test_diag_connectivity_passes_and_stops_immediately(self):
        calls = []

        def fake_run(cmd, **kwargs):
            calls.append(cmd)
            if cmd[:2] == ["colab", "new"]:
                return mock.Mock(returncode=0, stdout="[colab] Creating session...\n[colab] Session READY.\n", stderr="")
            if cmd[:2] == ["colab", "stop"]:
                return mock.Mock(returncode=0, stdout="[colab] Session terminated.\n", stderr="")
            return mock.Mock(returncode=0, stdout="[colab] No active sessions found on server.\n", stderr="")

        with mock.patch.object(server, "get_running_process", return_value=(None, False)), \
             mock.patch.object(server, "get_cloud_sessions", return_value={"known": True, "items": [], "checked_at": "12:00:00", "error": "", "consecutive_failures": 0}), \
             mock.patch.object(server.subprocess, "run", side_effect=fake_run):
            status, _, raw = self.request(
                "POST",
                "/api/action",
                body=json.dumps({"action": "diag_connectivity", "target": "cpu"}),
                headers={"Content-Type": "application/json", "Origin": f"http://127.0.0.1:{self.port}"},
            )
        self.assertEqual(status, 200)
        data = json.loads(raw.decode("utf-8"))
        self.assertTrue(data["ok"])
        self.assertTrue(data["passed"])
        self.assertTrue(data["released"])
        self.assertEqual(data["remaining_count"], 0)
        self.assertIn("完全正常", data["diagnosis"])
        self.assertEqual(calls[0], ["colab", "new", "-s", "diag-probe-cpu"])
        self.assertEqual(calls[1], ["colab", "stop", "-s", "diag-probe-cpu"])

    def test_diag_connectivity_refuses_while_scheduler_running(self):
        with mock.patch.object(server, "get_running_process", return_value=(9999, False)):
            status, _, raw = self.request(
                "POST",
                "/api/action",
                body=json.dumps({"action": "diag_connectivity", "target": "t4"}),
                headers={"Content-Type": "application/json", "Origin": f"http://127.0.0.1:{self.port}"},
            )
        self.assertEqual(status, 200)
        data = json.loads(raw.decode("utf-8"))
        self.assertFalse(data["ok"])
        self.assertIn("请先停止调度", data["msg"])

    def test_acquire_gpu_script_circuit_breaker_and_full_error(self):
        """真实执行 acquire-gpu.sh（使用隔离临时目录与桩 colab 命令），验证不截断日志与熔断退出码 3。"""
        import shutil
        import stat
        import subprocess as sp

        src_scripts = Path(__file__).resolve().parent.parent / "scripts" / "ninfer"
        dst_scripts = self.root / "scripts" / "ninfer"
        dst_scripts.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_scripts / "acquire-gpu.sh", dst_scripts / "acquire-gpu.sh")
        shutil.copy2(src_scripts / "colab_state.py", dst_scripts / "colab_state.py")

        fake_bin = self.root / "fakebin"
        fake_bin.mkdir()
        fake_colab = fake_bin / "colab"
        long_tail = "FULL_ERROR_TAIL_VERIFY_NO_160_CUTOFF"
        fake_colab.write_text(
            "#!/bin/sh\n"
            "case \"$1\" in\n"
            "  sessions) echo '[colab] No active sessions found on server.'; exit 0 ;;\n"
            "  usage) echo 'Current balance: 100.00 compute units'; echo 'Usage rate: 0.00/hr'; echo 'Active assignments: 0'; exit 0 ;;\n"
            f"  new) echo '[colab] Backend returned HTTP 503 while allocating G4. {'A'*200} {long_tail}' >&2; exit 1 ;;\n"
            "esac\n",
            encoding="utf-8",
        )
        fake_colab.chmod(fake_colab.stat().st_mode | stat.S_IEXEC)

        # 用短 sleep 桩替代系统 sleep（或直接用 ACQUIRE_INTERVAL=5，为提速我们在 fakebin 里放一个记录秒数但不真睡的 sleep）
        sleep_log = self.root / "sleep.calls"
        fake_sleep = fake_bin / "sleep"
        fake_sleep.write_text(
            f"#!/bin/sh\necho \"$1\" >> '{sleep_log}'\nexit 0\n",
            encoding="utf-8",
        )
        fake_sleep.chmod(fake_sleep.stat().st_mode | stat.S_IEXEC)

        env = os.environ.copy()
        env["PATH"] = f"{fake_bin}:{env.get('PATH', '')}"
        env["HOME"] = str(self.root)  # 让 acquire-gpu.sh 里 prepend 的 $HOME/.local/bin 也安全
        # 让 fakebin 优先于 acquire-gpu.sh 里的 PATH 重写：创建 $HOME/.local/bin 软链
        local_bin = self.root / ".local" / "bin"
        local_bin.mkdir(parents=True, exist_ok=True)
        (local_bin / "colab").symlink_to(fake_colab)
        (local_bin / "sleep").symlink_to(fake_sleep)
        env["ACQUIRE_INTERVAL"] = "10"
        env["ACQUIRE_MAX_INTERVAL"] = "40"
        env["ACQUIRE_CIRCUIT_BREAKER"] = "5"

        proc = sp.run(
            ["bash", str(dst_scripts / "acquire-gpu.sh"), "g4", "g4-ninfer", "G4"],
            env=env,
            text=True,
            capture_output=True,
            timeout=20,
        )
        self.assertEqual(proc.returncode, 3, f"应触发熔断返回码 3，实际 {proc.returncode}, stderr={proc.stderr}")

        status_txt = (self.private_dir / "acquire-g4.status").read_text(encoding="utf-8")
        log_txt = (self.log_dir / "acquire-gpu.log").read_text(encoding="utf-8")
        self.assertTrue(status_txt.startswith("CIRCUIT_OPEN "), status_txt)
        self.assertIn(long_tail, status_txt)
        self.assertIn(long_tail, log_txt)
        self.assertIn("CIRCUIT_OPEN 连续失败 5 次", log_txt)

        sleeps = [int(x.strip()) for x in sleep_log.read_text(encoding="utf-8").splitlines() if x.strip()]
        # 5 次失败中，前 4 次会 sleep，第 5 次直接熔断退出；第 4 次起退避翻倍（>=20s）且不超过上限 40s
        self.assertEqual(len(sleeps), 4, f"应睡 4 次后在第 5 次熔断，实际 {sleeps}")
        self.assertGreaterEqual(sleeps[3], 20, f"第 4 次连败应触发指数退避翻倍，实际 {sleeps}")
        self.assertTrue(all(s <= 40 for s in sleeps), f"退避含抖动不应超过上限 40s，实际 {sleeps}")

    def test_cross_mode_manual_stop_does_not_false_trigger_circuit_open(self):
        """回归 High #1：历史另一路熔断 + 切机型手动收盘或已有云端机器时，绝不误报熔断。"""
        today = datetime.now().strftime("%Y-%m-%d")
        metrics = {
            "g4": {"fail_streak": 2, "circuit_open": False, "circuit_reason": ""},
            "a100": {"fail_streak": 20, "circuit_open": True, "circuit_reason": "连续失败 20 次"},
        }
        cfg_g4 = server.normalize_config({"mode": "g4", "circuitBreaker": 20})
        meta_g4 = {"active_policy": dict(cfg_g4)}

        # 场景 A：仅跑 g4 并手动收盘，a100 有旧熔断文件/日志，不应误报
        alert_manual = server.build_acquire_alert(
            None,
            f"STOPPED {today} 22:30:00 手动收盘",
            "",
            f"CIRCUIT_OPEN {today} 20:00:00 连续失败 20 次（A100）",
            metrics,
            cfg_g4,
            runtime_meta=meta_g4,
            has_existing_machine=False,
        )
        self.assertEqual(alert_manual["level"], "none")
        self.assertFalse(alert_manual["circuit_open"])

        # 场景 B：云端已有活跃机器时（即使 pid=None），绝不误报熔断
        alert_online = server.build_acquire_alert(
            None,
            f"STOPPED {today} 22:30:00 连续抢卡失败触发熔断",
            f"CIRCUIT_OPEN {today} 22:29:00 连续失败 20 次（G4）",
            "",
            metrics,
            cfg_g4,
            runtime_meta=meta_g4,
            has_existing_machine=True,
        )
        self.assertEqual(alert_online["level"], "none")
        self.assertFalse(alert_online["circuit_open"])

    def test_parse_acquire_log_metrics_resets_streak_on_new_round(self):
        """回归 Medium #5：新一轮日志写明(连败 1 次)时应重置连败数与退避等待。"""
        today = datetime.now().strftime("%Y-%m-%d")
        (self.log_dir / "acquire-gpu.log").write_text(
            f"{today} 18:00:00 [g4] FAIL (连败 15 次，退避 360s) HTTP 503\n"
            f"{today} 19:00:00 [g4] FAIL (连败 1 次，退避 90s) HTTP 503\n",
            encoding="utf-8",
        )
        metrics = server.parse_acquire_log_metrics(self.log_dir / "acquire-gpu.log")
        self.assertEqual(metrics["g4"]["fail_streak"], 1)
        self.assertEqual(metrics["g4"]["retry_interval"], 90)

    def test_parse_acquire_log_metrics_clears_stale_receipt_on_start_and_since_epoch(self):
        """回归：新一轮 START 行应清空上轮残留回执、连败数与重试时间，且不影响今日计数与其他机型池。"""
        today = datetime.now().strftime("%Y-%m-%d")
        (self.log_dir / "acquire-gpu.log").write_text(
            f"{today} 10:16:16 [h100] FAIL (连败 1 次，退避 95s) Traceback (most recent call last): stale error [槽位1]\n"
            f"{today} 10:16:20 [l4] FAIL (连败 2 次，退避 90s) HTTP 503 other pool [槽位2]\n"
            f"{today} 10:24:40 [h100] START 开始探测并排队抢卡（机型池 h100,a100,g4，目标 Wan2.2） [槽位1]\n",
            encoding="utf-8",
        )
        metrics = server.parse_acquire_log_metrics(self.log_dir / "acquire-gpu.log")
        self.assertEqual(metrics["h100"]["attempts_today"], 1)
        self.assertEqual(metrics["h100"]["fail_streak"], 0)
        self.assertEqual(metrics["h100"]["last_error"], "")
        self.assertEqual(metrics["h100"]["last_error_zh"], "")
        self.assertEqual(metrics["h100"]["next_retry_at"], 0)
        # 非本 START 机型池的 l4 不被误清
        self.assertEqual(metrics["l4"]["fail_streak"], 2)
        self.assertIn("HTTP 503", metrics["l4"]["last_error"])

    def test_occupied_auto_stop_and_no_runtimes_short_backoff(self):
        """回归：同账号已在别处抢到机器时立即停抢（零误杀外部机器），且纯缺货 NO_RUNTIMES 走短退避。"""
        import shutil
        import subprocess as sp

        repo_root = Path(__file__).resolve().parent.parent
        dst_scripts = self.root / "scripts" / "ninfer"
        dst_scripts.mkdir(parents=True, exist_ok=True)
        for fn in ("acquire-gpu.sh", "colab_state.py", "rate_limiter.py"):
            shutil.copy2(repo_root / "scripts" / "ninfer" / fn, dst_scripts / fn)
            os.chmod(dst_scripts / fn, 0o755)

        fake_bin = self.root / "fakebin_occ"
        fake_bin.mkdir(parents=True, exist_ok=True)
        events_log = self.root / "occ_events.log"
        sleep_log = self.root / "occ_sleeps.log"

        # 1) colab_state.py 契约：session 模式遇到 [?] 保持 UNKNOWN，allocate 模式返回 OCCUPIED
        fake_colab = fake_bin / "colab"
        fake_colab.write_text(
            "#!/bin/sh\n"
            f'echo "$*" >> "{events_log}"\n'
            'if [ "$1" = "sessions" ]; then\n'
            '  echo "[?] gpu-a100-hm-euw4a0-23gcj9378kh9d | Hardware: A100 | Shape: High-RAM | Variant: GPU"\n'
            '  exit 0\n'
            'fi\n'
            'if [ "$1" = "usage" ]; then\n'
            '  echo "Current balance: 1800.00 compute units"\n'
            '  echo "Active assignments: 1"\n'
            '  exit 0\n'
            'fi\n'
            'exit 1\n',
            encoding="utf-8",
        )
        os.chmod(fake_colab, 0o755)
        fake_sleep = fake_bin / "sleep"
        fake_sleep.write_text(f'#!/bin/sh\necho "$1" >> "{sleep_log}"\nexit 0\n', encoding="utf-8")
        os.chmod(fake_sleep, 0o755)

        env = os.environ.copy()
        env["PATH"] = f"{fake_bin}:{env.get('PATH', '')}"
        env["HOME"] = str(self.root)
        env["COLAB_PRIVATE_DIR"] = str(self.private_dir)
        local_bin = self.root / ".local" / "bin"
        local_bin.mkdir(parents=True, exist_ok=True)
        if (local_bin / "colab").exists() or (local_bin / "colab").is_symlink():
            (local_bin / "colab").unlink()
        if (local_bin / "sleep").exists() or (local_bin / "sleep").is_symlink():
            (local_bin / "sleep").unlink()
        (local_bin / "colab").symlink_to(fake_colab)
        (local_bin / "sleep").symlink_to(fake_sleep)

        p_sess = sp.run(["python3", str(dst_scripts / "colab_state.py"), "session", "h100-ninfer"], env=env, text=True, capture_output=True, timeout=15)
        self.assertEqual(p_sess.stdout.strip(), "UNKNOWN")
        p_alloc = sp.run(["python3", str(dst_scripts / "colab_state.py"), "allocate", "h100-ninfer"], env=env, text=True, capture_output=True, timeout=15)
        self.assertEqual(p_alloc.stdout.strip(), "OCCUPIED")
        self.assertIn("untracked assignment (gpu-a100-hm-euw4a0-23gcj9378kh9d)", p_alloc.stderr)

        # 2) acquire-gpu.sh 遇到 OCCUPIED 应立即 exit 4，绝不调 colab new 或 colab stop
        events_log.write_text("", encoding="utf-8")
        p_acq = sp.run(
            ["bash", str(dst_scripts / "acquire-gpu.sh"), "h100", "h100-ninfer", "H100"],
            env={**env, "COLAB_ASSIGN_BACKEND": "cli"},
            text=True,
            capture_output=True,
            timeout=15,
        )
        self.assertEqual(p_acq.returncode, 4, p_acq.stderr)
        st_txt = (self.private_dir / "acquire-h100.status").read_text(encoding="utf-8")
        self.assertTrue(st_txt.startswith("OCCUPIED "), st_txt)
        ev_txt = events_log.read_text(encoding="utf-8")
        self.assertNotIn("new", ev_txt)
        self.assertNotIn("stop", ev_txt)

        # 3) build_acquire_alert 即使 has_existing_machine=True 也准确提示已自动停抢
        alert = server.build_acquire_alert(
            None,
            f"STOPPED {datetime.now().strftime('%Y-%m-%d')} 10:35:00 检测到同账号云端已有在线实例，已自动停止本端抢卡",
            "",
            "",
            {},
            server.normalize_config({"mode": "custom", "gpuPool": ["h100", "a100"]}),
            has_existing_machine=True,
            status_by_slug={"h100": st_txt},
        )
        self.assertEqual(alert["level"], "warn")
        self.assertTrue(alert.get("occupied_stop"))
        self.assertIn("已自动停止抢卡", alert["title"])

        # 4) acquire-gpu.sh 遇到纯缺货 NO_RUNTIMES 走短退避（<=63s，不触发 180s 长退避）
        fake_colab.write_text(
            "#!/bin/sh\n"
            'if [ "$1" = "sessions" ]; then\n'
            '  echo "[colab] No active sessions found on server."\n'
            '  exit 0\n'
            'fi\n'
            'if [ "$1" = "usage" ]; then\n'
            '  echo "Current balance: 1800.00 compute units"\n'
            '  echo "Active assignments: 0"\n'
            '  exit 0\n'
            'fi\n'
            'if [ "$1" = "new" ]; then\n'
            '  echo "[colab-api] NO_RUNTIMES (allocating H100, code=9): CreateAssignment: generic::resource_exhausted: assignWithRetry: context deadline exceeded" >&2\n'
            '  exit 1\n'
            'fi\n'
            'exit 1\n',
            encoding="utf-8",
        )
        os.chmod(fake_colab, 0o755)
        sleep_log.write_text("", encoding="utf-8")
        p_nort = sp.run(
            ["bash", str(dst_scripts / "acquire-gpu.sh"), "h100", "h100-ninfer", "H100"],
            env={
                **env,
                "COLAB_ASSIGN_BACKEND": "cli",
                "ACQUIRE_INTERVAL": "90",
                "ACQUIRE_MAX_INTERVAL": "600",
                "ACQUIRE_CIRCUIT_BREAKER": "5",
            },
            text=True,
            capture_output=True,
            timeout=20,
        )
        self.assertEqual(p_nort.returncode, 3, p_nort.stderr)
        nort_sleeps = [int(x.strip()) for x in sleep_log.read_text(encoding="utf-8").splitlines() if x.strip()]
        self.assertEqual(len(nort_sleeps), 4)
        self.assertTrue(all(55 <= s <= 63 for s in nort_sleeps), f"NO_RUNTIMES 应保持 55~63s 短退避，实际 {nort_sleeps}")

        # 5) slot_worker.py：验证按轮次退避 + 缺货切机型 5s 短间隔 + is_no_runtimes_error 过滤 429
        import importlib.util
        spec = importlib.util.spec_from_file_location("slot_worker_mod", str(repo_root / "scripts" / "ninfer" / "slot_worker.py"))
        sw_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sw_mod)
        self.assertTrue(sw_mod.is_no_runtimes_error("[colab-api] NO_RUNTIMES (allocating H100, code=9)"))
        self.assertFalse(sw_mod.is_no_runtimes_error("[colab-api] RESOURCE_EXHAUSTED (code=429): RATE_LIMIT"))

        plan_file = self.private_dir / "slot-1.plan.json"
        plan_file.write_text(
            json.dumps({"gpuPool": ["h100", "a100", "g4"], "retryWait": 90, "maxRetryWait": 600, "circuitBreaker": 20}),
            encoding="utf-8",
        )
        worker = sw_mod.IndependentSlotWorker(1, plan_file)
        # 同轮切不同机型缺货仅等 5s
        self.assertEqual(worker.calc_backoff(1, is_no_runtimes=True, switching_gpu=True), 5)
        # 扫完一整轮缺货短退避 50~58s
        w_round_end = worker.calc_backoff(3, is_no_runtimes=True, switching_gpu=False)
        self.assertTrue(50 <= w_round_end <= 58, w_round_end)
        # 非缺货异常：3 机型池里第 4 次尝试才刚进第 2 轮（round_streak=2），绝不应翻倍到 180s
        w_err_4 = worker.calc_backoff(4, is_no_runtimes=False, switching_gpu=False)
        self.assertTrue(90 <= w_err_4 <= 105, f"第 2 轮异常不应提前翻倍，实际 {w_err_4}")
        # 第 10 次尝试进入第 4 轮（round_streak=4），才开始翻倍到 180~195s
        w_err_10 = worker.calc_backoff(10, is_no_runtimes=False, switching_gpu=False)
        self.assertTrue(180 <= w_err_10 <= 195, f"第 4 轮异常应翻倍，实际 {w_err_10}")

        # 6) slot_worker.py 遇到 OCCUPIED 立即退出、保留 quota_cap 状态给前端且绝不调用 colab stop
        worker.status_file = self.private_dir / "slot-1.status.json"
        worker.pid_file = self.private_dir / "slot-1.pid"
        worker.lock_file = self.private_dir / "slot-1.lock"
        worker.pause_file = self.private_dir / "slot-1.paused"
        worker._last_probe_reason = "[colab-state] untracked assignment (gpu-a100-hm-euw4a0-23gcj9378kh9d)"
        stop_calls = []
        with mock.patch.object(sw_mod, "PRIVATE_DIR", self.private_dir), \
             mock.patch.object(sw_mod, "LOG_DIR", self.log_dir), \
             mock.patch.object(sw_mod, "WINDOW_LOG", self.log_dir / "daily-window.log"), \
             mock.patch.object(sw_mod, "ACQUIRE_LOG", self.log_dir / "acquire-gpu.log"), \
             mock.patch.object(worker, "probe_session", return_value="OCCUPIED"), \
             mock.patch.object(sw_mod.subprocess, "run", side_effect=lambda *a, **kw: stop_calls.append(a)):
            worker.run()
        self.assertEqual(stop_calls, [], "遇到外部占用自动停抢时绝不能调 colab stop")
        st_slot = json.loads(worker.status_file.read_text(encoding="utf-8"))
        self.assertEqual(st_slot["state"], "quota_cap")
        self.assertTrue(st_slot["quota_cap"])
        self.assertEqual(st_slot["pid"], 0)
        self.assertIn("已自动停止本台抢卡", st_slot["last_error"])
        # read_cluster_slots 应保留已退出槽位的 quota_cap 原因供前端展示
        cluster = server.read_cluster_slots(None, server.DEFAULT_CONFIG, None, [], {"ok": False}, {})
        self.assertEqual(cluster["mode"], "independent_slots")
        self.assertEqual(cluster["slots"][0]["state"], "quota_cap")
        self.assertFalse(cluster["slots"][0]["running"])

    def test_diag_connectivity_timeout_with_residual_reports_unreleased(self):
        """回归 High #3：超时且释放失败并复查仍有残留时，released 必须为 False 且带告警。"""
        import subprocess as sp

        def fake_run(cmd, **kwargs):
            if cmd[:2] == ["colab", "new"]:
                raise sp.TimeoutExpired(cmd, 55)
            if cmd[:2] == ["colab", "stop"]:
                return mock.Mock(returncode=1, stdout="", stderr="stop failed")
            return mock.Mock(returncode=0, stdout="", stderr="")

        session_seq = [
            {"known": True, "items": [], "checked_at": "12:00:00", "error": "", "consecutive_failures": 0},
            {"known": True, "items": [{"name": "diag-probe-t4", "hardware": "T4"}], "checked_at": "12:01:00", "error": "", "consecutive_failures": 0},
        ]
        with mock.patch.object(server, "get_running_process", return_value=(None, False)), \
             mock.patch.object(server, "get_cloud_sessions", side_effect=session_seq), \
             mock.patch.object(server.subprocess, "run", side_effect=fake_run):
            res = server.run_connectivity_diag(target="t4")
        self.assertTrue(res["ok"])
        self.assertFalse(res["passed"])
        self.assertFalse(res["released"])
        self.assertEqual(res["remaining_count"], 1)
        self.assertIn("仍有 1 台活跃会话", res["diagnosis"])

    def test_start_action_rejected_while_diag_in_progress(self):
        """回归 High #2：连通性自检持锁期间，并发 start 必须被拒绝。"""
        server.DIAG_LOCK.acquire()
        server.ACTIVE_OP_STATE["kind"] = "diag"
        try:
            status, _, raw = self.request(
                "POST",
                "/api/action",
                body=json.dumps({"action": "start"}),
                headers={"Content-Type": "application/json", "Origin": f"http://127.0.0.1:{self.port}"},
            )
        finally:
            server.ACTIVE_OP_STATE["kind"] = ""
            server.DIAG_LOCK.release()
        self.assertEqual(status, 200)
        data = json.loads(raw.decode("utf-8"))
        self.assertFalse(data["ok"])
        self.assertIn("连通性自检正在执行中", data["msg"])

    def test_detect_tag_for_diag_results_and_circuit_breaker_zero(self):
        """回归 Medium #7 & circuitBreaker=0：自检失败标 ERROR，0 表示关闭熔断。"""
        handler = object.__new__(server.ConsoleHandler)
        self.assertEqual(handler.detect_tag("连通性自检未通过（CPU，耗时 55.0s）：单次申请超时"), "ERROR")
        self.assertEqual(handler.detect_tag("连通性自检未通过（T4，耗时 30.1s）：HTTP 503"), "ERROR")
        self.assertEqual(handler.detect_tag("连通性自检通过（CPU，耗时 4.3s，云端残留 0 台）"), "HEALTHY")

        cfg_zero = server.normalize_config({"circuitBreaker": 0, "retryWait": 60, "maxRetryWait": 300})
        self.assertEqual(cfg_zero["circuitBreaker"], 0)

    def test_colab_api_assign_helpers_and_humanize(self):
        """校验官方 Colab API 分配模块的 endpoint 解析、错误格式化与日志中文化。"""
        api_path = Path(__file__).resolve().parent.parent / "scripts" / "ninfer" / "colab_api_assign.py"
        api_spec = importlib.util.spec_from_file_location("colab_api_assign_mod", api_path)
        api_mod = importlib.util.module_from_spec(api_spec)
        assert api_spec.loader is not None
        api_spec.loader.exec_module(api_mod)

        # 优先取 connectionInfo.endpoint；缺省时能从 URL 精准解析
        self.assertEqual(
            api_mod.extract_endpoint({
                "name": "runtimes/r-abc",
                "connectionInfo": {
                    "endpoint": "gpu-g4-s-usw4a1-xyz",
                    "url": "https://8080-gpu-g4-s-usw4a1-xyz-a.us-west4.prod.r.colab.dev",
                },
            }),
            "gpu-g4-s-usw4a1-xyz",
        )
        self.assertEqual(
            api_mod.extract_endpoint({
                "name": "runtimes/r-abc",
                "connectionInfo": {
                    "url": "https://8080-gpu-g4-s-usw4a1-example00001-a.us-west4.prod.r.colab.dev",
                },
            }),
            "gpu-g4-s-usw4a1-example00001",
        )

        err_txt = api_mod.format_api_error(
            "allocating A100",
            {
                "code": 9,
                "message": "CreateAssignment: context deadline exceeded",
                "details": [{"reason": "NO_RUNTIMES"}],
            },
        )
        self.assertIn("NO_RUNTIMES", err_txt)
        self.assertIn("allocating A100", err_txt)

        zh = server.humanize_log_text(f"[a100] FAIL (连败 2 次，退避 90s) {err_txt}")
        self.assertIn("NO_RUNTIMES", zh)
        self.assertIn("当前无可用算力", zh)

        zh_429 = server.humanize_log_text("[g4] FAIL (连败 1 次，退避 90s) [colab-api] RESOURCE_EXHAUSTED (code=429): quota")
        self.assertIn("频控", zh_429)


class TestV5ModelCatalogAndMatching(ConsoleServerTestBase):
    """v5.0 多模型（HF 查找 + Drive 复用）× 多机型严格匹配与配额节流测试。"""

    def setUp(self):
        super().setUp()
        with server.model_catalog.DRIVE_INDEX_LOCK:
            server.model_catalog.DRIVE_INDEX_CACHE.update({
                "checked_monotonic": 0.0,
                "checked_at": "",
                "available": False,
                "files": [],
                "error": "",
                "rclone_bin": "",
                "conf_path": "",
            })

    def test_strict_match_rejects_under_vram_and_wrong_engine(self):
        """A3 严格不降级：显存不足或引擎不兼容机型必须被 POST /api/config 拦截（400）。"""
        fake_scan = {"available": True, "files": [], "checked_at": "12:00:00", "error": ""}
        with mock.patch.object(server.model_catalog, "scan_drive_files", return_value=fake_scan):
            # 1. 选 54GB NInfer-all 模型却勾选 L4 (24GB) -> 400 拒绝
            status, _, raw = self.request(
                "POST",
                "/api/config",
                body=json.dumps({
                    "selectedModel": server.model_catalog.BUILTIN_BY_ID["qwen4-35b-a3b-iq3-xxs-v3"],
                    "gpuPool": ["g4", "l4"],
                }),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(status, 400)
            data = json.loads(raw.decode("utf-8"))
            self.assertFalse(data["ok"])
            self.assertIn("L4", data["msg"])

            # 2. 选 G4 专用 allowA4 却勾选 A100 -> 400 拒绝
            status, _, raw = self.request(
                "POST",
                "/api/config",
                body=json.dumps({
                    "selectedModel": server.model_catalog.BUILTIN_BY_ID["qwen4-35b-a3b-allowa4"],
                    "gpuPool": ["a100"],
                }),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(status, 400)
            data = json.loads(raw.decode("utf-8"))
            self.assertIn("引擎不兼容", data["msg"])

            # 3. 选 8GB 公开 GGUF 模型 -> 自动兼容全 6 种 GPU 且可保存 4 机型池并带 2/min 提示
            server.model_catalog._put_cached_hf_asset_meta(
                "Qwen/Qwen3-14B-GGUF",
                "Qwen3-14B-Q4_K_M.gguf",
                9 * (1024 ** 3),
                "",
            )
            gguf_model = {
                "id": "hf-qwen3-14b-q4",
                "name": "Qwen3-14B-Q4_K_M.gguf",
                "repo": "Qwen/Qwen3-14B-GGUF",
                "file": "Qwen3-14B-Q4_K_M.gguf",
                "format": "gguf",
                "size_bytes": 9 * (1024 ** 3),
                "assets": [{
                    "role": "model",
                    "name": "Qwen3-14B-Q4_K_M.gguf",
                    "remote_path": "Qwen3-14B-Q4_K_M.gguf",
                    "size": 9 * (1024 ** 3),
                    "sha256": "",
                    "repo": "Qwen/Qwen3-14B-GGUF",
                }],
            }
            status, _, raw = self.request(
                "POST",
                "/api/config",
                body=json.dumps({
                    "selectedModel": gguf_model,
                    "gpuPool": ["g4", "h100", "a100_std", "l4", "t4"],
                    "autoCacheDrive": True,
                }),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(status, 200)
            data = json.loads(raw.decode("utf-8"))
            self.assertTrue(data["ok"])
            self.assertEqual(data["config"]["gpuPool"], ["g4", "h100", "a100_std", "l4", "t4"])
            self.assertEqual(data["match"]["model"]["engine"], "llama.cpp")
            self.assertIn("每批最多 2 路", data["match"]["rate_limit_note"])

    def test_drive_index_and_size_mismatch_guard(self):
        """S1 & S8：同名同字节大小标 hit，大小不一致标 size_mismatch 防半截文件误复用。"""
        drive_files = [
            {
                "name": "qwen4_35b_a3b_uncensored_allowA4.ninfer",
                "size": 34205650948,
                "size_gb": 31.86,
                "mod_time": "2026-12-20T00:00:00Z",
                "kind": "weight",
                "format": "ninfer",
            },
            {
                "name": "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-Uncensored-ninfer-v3.ninfer",
                "size": 12345,  # 刻意残损大小
                "size_gb": 0.01,
                "mod_time": "2026-12-20T00:00:00Z",
                "kind": "weight",
                "format": "ninfer",
            },
            {
                "name": "Qwen2.5-7B-Instruct-Q4_K_M.gguf",
                "size": 5 * (1024 ** 3),
                "size_gb": 5.0,
                "mod_time": "2026-12-21T00:00:00Z",
                "kind": "weight",
                "format": "gguf",
            },
        ]
        fake_scan = {
            "available": True,
            "checked_at": "12:00:00",
            "error": "",
            "files": drive_files,
            "rclone_bin": "/usr/bin/rclone",
            "conf_path": str(self.cred_dir / "rclone.conf"),
        }
        with mock.patch.object(server.model_catalog, "scan_drive_files", return_value=fake_scan):
            status, _, raw = self.request("GET", "/api/drive-models")
        self.assertEqual(status, 200)
        data = json.loads(raw.decode("utf-8"))
        by_id = {m["id"]: m for m in data["models"]}
        self.assertEqual(by_id["qwen4-35b-a3b-allowa4"]["drive_status"], "hit")
        self.assertEqual(by_id["qwen4-35b-a3b-iq3-xxs-v3"]["drive_status"], "size_mismatch")
        # Drive 独立 .gguf 文件应自动成为可选模型且全 6 机型兼容
        gguf_entry = next(m for m in data["models"] if m["file"] == "Qwen2.5-7B-Instruct-Q4_K_M.gguf")
        self.assertEqual(gguf_entry["drive_status"], "hit")
        self.assertEqual(gguf_entry["engine"], "llama.cpp")
        self.assertEqual(len(gguf_entry["compatible_gpus"]), 6)

    def test_hf_search_and_files_blocks_gated_and_marks_drive_hits(self):
        """A4 & S2 & S11：拦截门控仓库，校验 repo 注入防护，精确比对 Drive 文件大小。"""
        drive_map = {
            "model-q4.gguf": {"name": "model-q4.gguf", "size": 5000000000},
            "model-broken.gguf": {"name": "model-broken.gguf", "size": 100},
        }
        fake_search_resp = [
            {
                "id": "Qwen/Qwen3-8B-GGUF",
                "downloads": 50000,
                "likes": 200,
                "gated": False,
                "private": False,
                "siblings": [{"rfilename": "model-q4.gguf"}, {"rfilename": "model-broken.gguf"}],
            },
            {
                "id": "meta-llama/Llama-4-GGUF",
                "downloads": 99999,
                "likes": 500,
                "gated": "manual",
                "private": False,
                "siblings": [{"rfilename": "llama4.gguf"}],
            },
        ]
        with mock.patch.object(server.model_catalog, "_hf_get_json", return_value=fake_search_resp):
            res = server.model_catalog.search_hf_models("Qwen", drive_files_by_name=drive_map)
        self.assertTrue(res["ok"])
        self.assertEqual(len(res["items"]), 2)
        self.assertFalse(res["items"][0]["blocked"])
        self.assertEqual(res["items"][0]["drive_hits"], 2)
        self.assertTrue(res["items"][1]["blocked"])
        self.assertIn("门控", res["items"][1]["blocked_reason"])

        # 非法 repo 名防路径遍历/SSRF
        bad = server.model_catalog.list_hf_model_files("../etc/passwd")
        self.assertFalse(bad["ok"])
        self.assertIn("无效", bad["msg"])

        # 展开门控仓库应直接拒绝
        with mock.patch.object(server.model_catalog, "_hf_get_json", return_value={"id": "meta-llama/Llama-4-GGUF", "gated": True}):
            gated_files = server.model_catalog.list_hf_model_files("meta-llama/Llama-4-GGUF")
        self.assertFalse(gated_files["ok"])
        self.assertTrue(gated_files["gated"])

        # 展开公开仓库：精确比对大小区分 hit 与 size_mismatch
        def fake_hf(url, timeout=12):
            if "/tree/main" in url:
                return [
                    {"type": "file", "path": "model-q4.gguf", "lfs": {"size": 5000000000, "oid": "a" * 64}},
                    {"type": "file", "path": "model-broken.gguf", "lfs": {"size": 6000000000, "oid": "b" * 64}},
                    {"type": "file", "path": "model-new.gguf", "lfs": {"size": 4000000000, "oid": "c" * 64}},
                ]
            return {"id": "Qwen/Qwen3-8B-GGUF", "gated": False, "private": False}

        with mock.patch.object(server.model_catalog, "_hf_get_json", side_effect=fake_hf):
            listed = server.model_catalog.list_hf_model_files("Qwen/Qwen3-8B-GGUF", drive_files_by_name=drive_map)
        self.assertTrue(listed["ok"])
        by_file = {f["file"]: f for f in listed["files"]}
        self.assertEqual(by_file["model-q4.gguf"]["drive_status"], "hit")
        self.assertEqual(by_file["model-broken.gguf"]["drive_status"], "size_mismatch")
        self.assertEqual(by_file["model-new.gguf"]["drive_status"], "miss")

    def test_rate_limiter_enforces_two_per_window(self):
        """S6：验证全局 2/min 配额滑动窗口节流器。"""
        rl_path = Path(__file__).resolve().parent.parent / "scripts" / "ninfer" / "rate_limiter.py"
        rl_spec = importlib.util.spec_from_file_location("colab_rate_limiter", rl_path)
        rl_mod = importlib.util.module_from_spec(rl_spec)
        assert rl_spec.loader is not None
        rl_spec.loader.exec_module(rl_mod)

        state_file = self.private_dir / ".rate-test.json"
        self.assertEqual(rl_mod.try_acquire(state_file, max_per_window=2, window_seconds=60.0), 0)
        self.assertEqual(rl_mod.try_acquire(state_file, max_per_window=2, window_seconds=60.0), 0)
        wait_sec = rl_mod.try_acquire(state_file, max_per_window=2, window_seconds=60.0)
        self.assertGreater(wait_sec, 0)
        self.assertLessEqual(wait_sec, 60)

    def test_unified_config_renderer_and_supervise_llama_env(self):
        """A1 & S10：验证统一配置渲染器支持 llama.cpp 并把 API_TOKEN 放入环境变量而非命令行明文。"""
        import subprocess as sp

        script = Path(__file__).resolve().parent.parent / "scripts" / "ninfer" / "render_unified_config.py"
        spec_data = {
            "gpu_id": "l4",
            "engine": "llama.cpp",
            "format": "gguf",
            "model_id": "qwen3-14b-q4",
            "max_context": 32768,
            "auto_cache_drive": True,
            "assets": [{"role": "model", "name": "Qwen3-14B-Q4_K_M.gguf", "size": 9000000000, "sha256": "", "repo": "Qwen/Qwen3-14B-GGUF"}],
        }
        spec_file = self.root / "deploy-spec.json"
        out_dir = self.root / "rendered"
        spec_file.write_text(json.dumps(spec_data), encoding="utf-8")
        env = os.environ.copy()
        env.update({"API_TOKEN": "tok-secret-123", "FRP_TOKEN": "frp-secret-456", "VPS_HOST": "1.2.3.4"})
        proc = sp.run(["python3", str(script), str(spec_file), str(out_dir)], env=env, text=True, capture_output=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        llama_json = out_dir / "llama-server.json"
        self.assertTrue(llama_json.is_file())
        self.assertEqual(os.stat(llama_json).st_mode & 0o777, 0o600)
        cfg_obj = json.loads(llama_json.read_text(encoding="utf-8"))
        self.assertEqual(cfg_obj["port"], 18080)
        self.assertEqual(cfg_obj["model_id"], "qwen3-14b-q4")
        self.assertEqual(cfg_obj["api_key"], "tok-secret-123")

    def test_active_deploy_plan_frozen_and_dirty_detection(self):
        """S12：运行中修改配置不会污染冻结的 active-deploy-plan.json，且准确标出待重启生效。"""
        fake_scan = {"available": True, "files": [], "checked_at": "12:00:00", "error": ""}
        with mock.patch.object(server.model_catalog, "scan_drive_files", return_value=fake_scan):
            cfg1 = server.normalize_config({
                "gpuPool": ["g4", "a100"],
                "selectedModel": server.model_catalog.BUILTIN_BY_ID["qwen4-35b-a3b-iq3-xxs-v3"],
                "autoCacheDrive": True,
                "interval": 300,
                "stopMode": "forever",
            })
            plan = server.save_active_deploy_plan(cfg1)
            self.assertEqual(plan["selectedModel"]["id"], "qwen4-35b-a3b-iq3-xxs-v3")

            (self.private_dir / "daily-window.meta").write_text(
                f"RUN_STARTED_AT={int(time.time()) - 60}\nMODE=auto\nGPU_POOL=g4,a100\n"
                "END_SPEC=forever\nEND_DAY=today\nMAX_USAGE_SECONDS=0\n"
                "RETRY_WAIT=90\nMAX_RETRY_WAIT=600\nCIRCUIT_BREAKER=20\n"
                "KEEPALIVE_INTERVAL=300\nREAPPLY_ON_RECYCLE=true\nROUND=1\n",
                encoding="utf-8",
            )
            meta = server.read_runtime_meta()
            self.assertFalse(server.is_policy_dirty(cfg1, meta))

            # 运行中改为仅 G4 + allowA4，不碰冻结文件，dirty 应为 True
            cfg2 = server.normalize_config({
                "gpuPool": ["g4"],
                "selectedModel": server.model_catalog.BUILTIN_BY_ID["qwen4-35b-a3b-allowa4"],
                "autoCacheDrive": True,
                "stopMode": "forever",
            })
            self.assertTrue(server.is_policy_dirty(cfg2, meta))
            frozen_after = server.load_active_deploy_plan()
            self.assertEqual(frozen_after["selectedModel"]["id"], "qwen4-35b-a3b-iq3-xxs-v3")

    def test_colab_state_supports_a100_std_hardware_match(self):
        """验证 colab_state.py：inventory() 维持字符串契约，inventory_detailed() 与 session() 精确区分 A100 HIGH_RAM/STANDARD。"""
        cs_path = Path(__file__).resolve().parent.parent / "scripts" / "ninfer" / "colab_state.py"
        cs_spec = importlib.util.spec_from_file_location("colab_state_mod", cs_path)
        cs_mod = importlib.util.module_from_spec(cs_spec)
        assert cs_spec.loader is not None
        cs_spec.loader.exec_module(cs_mod)

        std_out = "[a100_std-ninfer] m-s-1 | Hardware: A100 | Shape: STANDARD | Variant: GPU"
        high_out = "[a100-ninfer] m-s-2 | Hardware: A100 | Shape: HIGH_RAM | Variant: GPU"
        mismatch_out = "[a100_std-ninfer] m-s-3 | Hardware: A100 | Shape: HIGH_RAM | Variant: GPU"

        with mock.patch.object(cs_mod, "query", return_value=std_out):
            self.assertEqual(cs_mod.inventory(), {"a100_std-ninfer": "A100"})
            self.assertEqual(cs_mod.inventory_detailed(), {"a100_std-ninfer": ("A100", "STANDARD")})
            self.assertEqual(cs_mod.session("a100_std-ninfer", exclusive=True, allocating=True), "ONLINE")
        with mock.patch.object(cs_mod, "query", return_value=mismatch_out):
            self.assertEqual(cs_mod.session("a100_std-ninfer", exclusive=True, allocating=True), "UNKNOWN")
        with mock.patch.object(cs_mod, "query", return_value=high_out):
            self.assertEqual(cs_mod.inventory(), {"a100-ninfer": "A100"})
            self.assertEqual(cs_mod.session("a100-ninfer", exclusive=True, allocating=True), "ONLINE")

    def test_review_regressions_forged_size_sharded_and_injection(self):
        """审查回归 High #1/#2/#3：伪造 size=0、分片 GGUF、前导连字符路径、save_and_restart 双入口联防。"""
        fake_scan = {"available": True, "files": [], "checked_at": "12:00:00", "error": ""}
        with mock.patch.object(server.model_catalog, "scan_drive_files", return_value=fake_scan):
            # 1. 伪造 size: 0 企图绕过显存门槛 -> 必须 400
            status, _, raw = self.request(
                "POST",
                "/api/config",
                body=json.dumps({
                    "selectedModel": {
                        "name": "FakeBig.gguf",
                        "file": "FakeBig.gguf",
                        "size_bytes": 0,
                        "assets": [{"role": "model", "name": "FakeBig.gguf", "size": 0}],
                    },
                    "gpuPool": ["t4"],
                }),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(status, 400)
            self.assertIn("字节大小", json.loads(raw.decode("utf-8"))["msg"])

            # 2. 分片 GGUF 后端强拦截 -> 必须 400
            status, _, raw = self.request(
                "POST",
                "/api/config",
                body=json.dumps({
                    "selectedModel": {
                        "name": "Big-00001-of-00003.gguf",
                        "file": "Big-00001-of-00003.gguf",
                        "assets": [{"role": "model", "name": "Big-00001-of-00003.gguf", "size": 5000000000}],
                    },
                    "gpuPool": ["g4"],
                }),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(status, 400)
            self.assertIn("分片", json.loads(raw.decode("utf-8"))["msg"])

            # 3. 参数注入前导连字符与路径遍历 -> 必须 400
            status, _, _ = self.request(
                "POST",
                "/api/config",
                body=json.dumps({
                    "selectedModel": {
                        "name": "evil",
                        "file": "--revision=evil/bad.gguf",
                        "assets": [{"role": "model", "name": "bad.gguf", "remote_path": "--revision=evil/bad.gguf", "size": 5000000000}],
                    },
                    "gpuPool": ["g4"],
                }),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(status, 400)

            # 4. 伪造客户端小体积但后端 HF 权威缓存是大模型 -> 自动以权威体积覆盖并拦截 T4
            server.model_catalog._put_cached_hf_asset_meta("BigOrg/BigModel", "huge.gguf", 60 * (1024 ** 3), "a" * 64)
            status, _, raw = self.request(
                "POST",
                "/api/config",
                body=json.dumps({
                    "selectedModel": {
                        "name": "huge.gguf",
                        "repo": "BigOrg/BigModel",
                        "file": "huge.gguf",
                        "assets": [{"role": "model", "name": "huge.gguf", "remote_path": "huge.gguf", "size": 1024, "repo": "BigOrg/BigModel"}],
                    },
                    "gpuPool": ["t4"],
                }),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(status, 400)
            self.assertIn("显存不足", json.loads(raw.decode("utf-8"))["msg"])

            # 5. save_and_restart 必须受宿主机双入口联防保护
            with mock.patch.object(server, "get_external_runtime", return_value={"available": True, "active": True, "status_line": "PHASE 抢卡中"}):
                status, _, raw = self.request(
                    "POST",
                    "/api/action",
                    body=json.dumps({"action": "save_and_restart"}),
                    headers={"Content-Type": "application/json"},
                )
            self.assertEqual(status, 200)
            data = json.loads(raw.decode("utf-8"))
            self.assertFalse(data["ok"])
            self.assertIn("宿主机调度窗口正在运行", data["msg"])

    def test_render_unified_config_blocks_newline_injection(self):
        """审查回归 High #2：render_unified_config 拒绝带换行符的配置注入。"""
        import subprocess as sp

        script = Path(__file__).resolve().parent.parent / "scripts" / "ninfer" / "render_unified_config.py"
        spec_file = self.root / "bad-spec.json"
        spec_file.write_text(json.dumps({
            "engine": "ninfer",
            "model_id": "bad\n[evil]",
            "assets": [{"role": "model", "name": "ok.ninfer"}],
        }), encoding="utf-8")
        env = os.environ.copy()
        env.update({"API_TOKEN": "tok", "FRP_TOKEN": "frp", "VPS_HOST": "1.2.3.4"})
        proc = sp.run(["python3", str(script), str(spec_file), str(self.root / "out")], env=env, text=True, capture_output=True)
        self.assertNotEqual(proc.returncode, 0)

    def test_drive_scan_stale_snapshot_flag_and_short_ttl(self):
        """OCR 回归 #4：Drive 扫描失败回退磁盘快照时透出 stale=True 与原始错误，并使用短 TTL。"""
        cred_dir = self.private_dir / "credentials"
        cred_dir.mkdir(parents=True, exist_ok=True)
        (cred_dir / "rclone.conf").write_text("[gdrive]\ntype = drive\n", encoding="utf-8")
        snap = self.private_dir / "drive-index-cache.json"
        snap.write_text(json.dumps({
            "checked_at": "10:00:00",
            "files": [{"name": "demo.gguf", "size": 5 * (1024 ** 3), "size_gb": 5.0, "kind": "weight", "format": "gguf"}],
        }), encoding="utf-8")

        failed_proc = mock.Mock(returncode=1, stdout="", stderr="403 RATE_LIMIT_EXCEEDED")
        server.model_catalog.DRIVE_INDEX_CACHE["checked_monotonic"] = 0.0
        with mock.patch.object(server.model_catalog.shutil, "which", return_value="/usr/local/bin/rclone"), \
             mock.patch.object(server.model_catalog.subprocess, "run", return_value=failed_proc) as run_mock, \
             mock.patch.object(server.model_catalog.time, "sleep"):
            cat = server.model_catalog.build_drive_models_catalog(self.private_dir, force=True)
            self.assertTrue(cat["available"])
            self.assertTrue(cat["stale"])
            self.assertIn("403", cat["error"])
            # 非鉴权瞬时限流触发 1 次自动短退避重试（1 + 1 = 2 次调用）
            self.assertEqual(run_mock.call_count, 2)

            # 模拟经过 50 秒（> STALE_TTL 45s 但 < 正常 TTL 300s），应触发重新扫描
            server.model_catalog.DRIVE_INDEX_CACHE["checked_monotonic"] -= 50.0
            cat2 = server.model_catalog.build_drive_models_catalog(self.private_dir, force=False)
            self.assertTrue(cat2["stale"])
            self.assertEqual(run_mock.call_count, 4)

            # 真实 HTTP 接缝校验：/api/catalog 与 /api/drive-models 必须完整透出 stale=True 与 error
            st_cat, _, raw_cat = self.request("GET", "/api/catalog?force=0")
            self.assertEqual(st_cat, 200)
            body_cat = json.loads(raw_cat.decode("utf-8"))
            self.assertTrue(body_cat["drive"]["available"])
            self.assertTrue(body_cat["drive"]["stale"])
            self.assertIn("403", body_cat["drive"]["error"])

            st_drv, _, raw_drv = self.request("GET", "/api/drive-models?force=0")
            self.assertEqual(st_drv, 200)
            body_drv = json.loads(raw_drv.decode("utf-8"))
            self.assertTrue(body_drv["stale"])
            self.assertIn("403", body_drv["error"])

            # 无磁盘快照失败时同样使用 45s 短 TTL，不锁死 300s
            snap.unlink()
            server.model_catalog.DRIVE_INDEX_CACHE["checked_monotonic"] = 0.0
            cat_fail = server.model_catalog.build_drive_models_catalog(self.private_dir, force=True)
            self.assertFalse(cat_fail["available"])
            calls_before = run_mock.call_count
            server.model_catalog.DRIVE_INDEX_CACHE["checked_monotonic"] -= 50.0
            server.model_catalog.build_drive_models_catalog(self.private_dir, force=False)
            self.assertEqual(run_mock.call_count, calls_before + 2)

    def test_restore_cache_remote_size_flags_and_probe_error_skips_upload(self):
        """OCR 回归 #6 + v6.1：drive_api_remote_size 携带精简 fields 参数，探测超时/异常(-1)时跳过上传避免重复覆盖。"""
        rc_path = Path(__file__).resolve().parent.parent / "scripts" / "ninfer" / "restore_cache.py"
        rc_spec = importlib.util.spec_from_file_location("restore_cache_mod", rc_path)
        rc_mod = importlib.util.module_from_spec(rc_spec)
        assert rc_spec.loader is not None
        rc_spec.loader.exec_module(rc_mod)

        fake_api_cfg = {"access_token": "tok-abc", "folder_id": "1FolderIdAbCdEf", "files": {}}
        # 1. API 异常应返回 -1，且查询 URL 携带精简 fields=files(id,size)
        with mock.patch.object(rc_mod, "_drive_api_request_json", side_effect=OSError("rateLimitExceeded")) as req_mock:
            sz = rc_mod.drive_api_remote_size("big.gguf", api_cfg=fake_api_cfg)
            self.assertEqual(sz, -1)
            called_url = req_mock.call_args[0][1]
            self.assertIn("fields=files%28id%2Csize%29", called_url)

        # 2. 探测返回 -1 时重试后仍失败 -> 跳过上传，不调用 _drive_api_resumable_upload
        models_dir = self.root / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        local_model = models_dir / "big.gguf"
        local_model.write_bytes(b"123456")
        spec_json = self.root / "spec.json"
        spec_json.write_text(json.dumps({
            "auto_cache_drive": True,
            "assets": [{
                "role": "model",
                "name": "big.gguf",
                "size": 6,
            }],
        }), encoding="utf-8")
        report_json = self.root / "report.json"
        report_json.write_text(json.dumps({"big.gguf": "hf"}), encoding="utf-8")

        fake_conf = self.root / "drive_api.json"
        fake_conf.write_text(json.dumps(fake_api_cfg), encoding="utf-8")
        fake_lock = self.root / "upload.lock"
        with mock.patch.object(rc_mod, "DRIVE_API_CONF", fake_conf), \
             mock.patch.object(rc_mod, "UPLOAD_LOCK", fake_lock), \
             mock.patch.object(rc_mod.shutil, "which", return_value="/usr/bin/curl"), \
             mock.patch.object(rc_mod, "drive_api_remote_size", return_value=-1) as probe_mock, \
             mock.patch.object(rc_mod.time, "sleep"), \
             mock.patch.object(rc_mod, "_drive_api_resumable_upload") as upload_mock, \
             mock.patch.object(rc_mod, "log") as log_mock:
            rc_mod.upload_missing_to_drive(self.root, spec_json, None, report_path=report_json)
            self.assertEqual(probe_mock.call_count, 2)
            upload_mock.assert_not_called()
            self.assertTrue(any(c.args[3] == "skipped-probe-error" for c in log_mock.call_args_list))

    def test_deploy_unified_cleans_temp_spec_on_early_exit(self):
        """OCR 回归 #5：deploy-unified.sh 提前退出时 trap 必须自动清理 deploy-spec-*.json。"""
        import subprocess as sp

        fake_root = self.root / "fake-deploy-root"
        fake_scripts = fake_root / "scripts" / "ninfer"
        fake_scripts.mkdir(parents=True, exist_ok=True)
        real_script = Path(__file__).resolve().parent.parent / "scripts" / "ninfer" / "deploy-unified.sh"
        copied_script = fake_scripts / "deploy-unified.sh"
        copied_script.write_text(real_script.read_text(encoding="utf-8"), encoding="utf-8")
        copied_script.chmod(0o755)

        temp_spec = fake_root / "private" / "deploy-spec-test123.json"
        temp_spec.parent.mkdir(parents=True, exist_ok=True)
        temp_spec.write_text("{}", encoding="utf-8")

        env = os.environ.copy()
        env["NINFER_DEPLOY_SPEC"] = str(temp_spec)
        proc = sp.run(["bash", str(copied_script)], env=env, text=True, capture_output=True)
        self.assertNotEqual(proc.returncode, 0)
        self.assertFalse(temp_spec.exists(), "早退路径下临时 deploy-spec-*.json 应已被 trap 清理")

    def test_redeploy_popen_failure_cleans_temp_spec(self):
        """OCR 回归 #5：server.py redeploy 若 Popen 抛异常，须同步清理 deploy-spec-*.json 并返回 500。"""
        stub_unified = self.root / "scripts" / "ninfer" / "deploy-unified.sh"
        stub_unified.parent.mkdir(parents=True, exist_ok=True)
        stub_unified.write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
        server.save_config(server.normalize_config({
            "mode": "g4",
            "selectedModel": server.model_catalog.BUILTIN_BY_ID["qwen4-35b-a3b-iq3-xxs-v3"],
        }))

        fake_sessions = {
            "known": True,
            "items": [{"name": "g4-ninfer", "hardware": "G4"}],
            "names": ["g4-ninfer"],
            "error": "",
        }
        fake_scan = {"available": True, "stale": False, "files": [], "checked_at": "12:00:00", "error": ""}
        with mock.patch.object(server, "get_cloud_sessions", return_value=fake_sessions), \
             mock.patch.object(server.model_catalog, "scan_drive_files", return_value=fake_scan), \
             mock.patch.object(server.subprocess, "Popen", side_effect=OSError("mock spawn failure")):
            status, _, raw = self.request(
                "POST",
                "/api/action",
                body=json.dumps({"action": "redeploy"}),
                headers={"Content-Type": "application/json"},
            )
        self.assertEqual(status, 500)
        self.assertFalse(json.loads(raw.decode("utf-8"))["ok"])
        leaked = list(self.private_dir.glob("deploy-spec-*.json"))
        self.assertEqual(leaked, [], f"Popen 失败不应泄漏临时文件：{leaked}")

        # 并发重部署互斥：若已有活跃 redeploy.pid，必须返回 HTTP 409 拒绝
        (self.private_dir / "redeploy.pid").write_text(str(os.getpid()), encoding="utf-8")
        with mock.patch.object(server, "get_cloud_sessions", return_value=fake_sessions):
            st_conflict, _, raw_conflict = self.request(
                "POST",
                "/api/action",
                body=json.dumps({"action": "redeploy"}),
                headers={"Content-Type": "application/json"},
            )
        self.assertEqual(st_conflict, 409)
        self.assertIn("正在执行中", json.loads(raw_conflict.decode("utf-8"))["msg"])

    def test_ocr_v51_security_and_deploy_state_guards(self):
        """OCR + v5.2 独立审查回归：校验固定版本 rclone+SHA256、部署状态机、防自杀与前端防护。"""
        repo_root = Path(__file__).resolve().parent.parent
        dockerfile = (repo_root / "Dockerfile").read_text(encoding="utf-8")
        self.assertIn("RCLONE_VERSION=1.76.1", dockerfile)
        self.assertIn("sha256sum -c -", dockerfile)
        self.assertNotIn("rclone-current", dockerfile)

        remote_sh = (repo_root / "scripts" / "ninfer" / "deploy-unified-remote.sh").read_text(encoding="utf-8")
        # v6.1 防 Colab 反滥用秒杀守卫：本地 Docker 保留固定版 rclone+SHA256，但 Colab 远端严禁安装或执行 rclone
        self.assertNotIn("ensure_rclone", remote_sh)
        self.assertNotIn("rclone copyto", remote_sh)
        self.assertNotIn("downloads.rclone.org", remote_sh)
        self.assertIn("DRIVE_API_FILE=\"/root/.config/colab-drive/api.json\"", remote_sh)
        self.assertIn("liburing2", remote_sh, "命中预编译 NInfer 缓存时必须确保安装运行时库 liburing2")
        self.assertIn("trap on_exit EXIT", remote_sh)
        self.assertNotIn("zstd rclone", remote_sh)

        supervise_py = (repo_root / "scripts" / "ninfer" / "supervise.py").read_text(encoding="utf-8")
        self.assertIn("SUPERVISING:{deploy_id}", supervise_py)

        deploy_sh = (repo_root / "scripts" / "ninfer" / "deploy-unified.sh").read_text(encoding="utf-8")
        self.assertIn("DEPLOY_ID=", deploy_sh)
        self.assertIn("colab restart-kernel", deploy_sh)
        self.assertIn("[p]ython3 /content/supervise", deploy_sh)
        self.assertIn("SUPERVISING:${DEPLOY_ID}", deploy_sh)
        self.assertIn("已被新批次接管", deploy_sh)

        html = (repo_root / "web" / "index.html").read_text(encoding="utf-8")
        self.assertIn("saveSeq: 0", html)
        self.assertIn("busyButtons: new Set()", html)
        self.assertIn("computeSlotReadiness", html)
        self.assertIn("sticky-dock", html)
        self.assertIn("computeClientPreflight", html)
        self.assertIn("dd.available && dd.stale", html)
        self.assertIn("const saved = await persistDraftConfig(true);", html)

    def test_v53_preflight_gate_smart_rules_and_drive_quota(self):
        """v5.3：智能严格前置门禁（Colab 余额 + 按需云盘连通/剩余容量 + 纯 HF 关回传放行）。"""
        ok_usage = {"known": True, "balance": 100.0, "rate": 1.0, "assignments": 0, "error": ""}
        zero_usage = {"known": True, "balance": 0.0, "rate": 0.0, "assignments": 0, "error": ""}
        empty_sessions = {"known": True, "items": [], "names": [], "error": ""}
        ok_vps = {"mode": "vps_frp", "known": True, "ok": True, "latency_ms": 10.0, "error": ""}
        small_quota = {
            "known": True,
            "total": 15 * (1024 ** 3),
            "used": 10 * (1024 ** 3),
            "free": 5 * (1024 ** 3),
            "total_text": "15.00 GiB",
            "used_text": "10.00 GiB",
            "free_text": "5.00 GiB",
            "free_gb": 5.0,
        }
        drive_small_ok = {"available": True, "stale": False, "files": [], "quota": small_quota, "error": ""}
        drive_down = {"available": False, "stale": False, "files": [], "quota": {"known": False}, "error": "rclone offline"}

        hf_big_model = {
            "id": "hf-demo-big",
            "name": "DemoOrg / big-14b.gguf",
            "repo": "DemoOrg/DemoRepo",
            "file": "big-14b.gguf",
            "assets": [{"role": "model", "name": "big-14b.gguf", "remote_path": "big-14b.gguf", "size": 10 * (1024 ** 3), "repo": "DemoOrg/DemoRepo"}],
        }
        server.model_catalog._put_cached_hf_asset_meta("DemoOrg/DemoRepo", "big-14b.gguf", 10 * (1024 ** 3), "b" * 64)

        with mock.patch.object(server, "get_cloud_sessions", return_value=empty_sessions), \
             mock.patch.object(server, "get_vps_tunnel_status", return_value=ok_vps), \
             mock.patch.object(server, "start_window_with_config", return_value=(True, "started")) as start_mock:
            # 1. Colab 余额为 0 -> HTTP 400 拦截
            with mock.patch.object(server, "get_colab_usage", return_value=zero_usage), \
                 mock.patch.object(server.model_catalog, "scan_drive_files", return_value=drive_small_ok):
                st, _, raw = self.request("POST", "/api/action", body=json.dumps({"action": "start"}), headers={"Content-Type": "application/json"})
                self.assertEqual(st, 400)
                self.assertIn("余额", json.loads(raw.decode("utf-8"))["msg"])

            # 2. 选 HF 10GiB 模型 + 开启自动回传，但云盘仅剩 5GiB -> HTTP 400 拦截
            with mock.patch.object(server, "get_colab_usage", return_value=ok_usage), \
                 mock.patch.object(server.model_catalog, "scan_drive_files", return_value=drive_small_ok):
                st, _, raw = self.request(
                    "POST",
                    "/api/action",
                    body=json.dumps({"action": "start", "config": {"selectedModel": hf_big_model, "gpuPool": ["g4"], "autoCacheDrive": True}}),
                    headers={"Content-Type": "application/json"},
                )
                self.assertEqual(st, 400)
                self.assertIn("不足以存下", json.loads(raw.decode("utf-8"))["msg"])

            # 3. 同一 HF 模型关闭自动回传 -> 即使云盘彻底断连也放行
            with mock.patch.object(server, "get_colab_usage", return_value=ok_usage), \
                 mock.patch.object(server.model_catalog, "scan_drive_files", return_value=drive_down):
                st, _, raw = self.request(
                    "POST",
                    "/api/action",
                    body=json.dumps({"action": "start", "config": {"selectedModel": hf_big_model, "gpuPool": ["g4"], "autoCacheDrive": False}}),
                    headers={"Content-Type": "application/json"},
                )
                self.assertEqual(st, 200)
                self.assertTrue(json.loads(raw.decode("utf-8"))["ok"])
                start_mock.assert_called_once()

    def test_v53_local_forward_fallback_without_vps(self):
        """v5.3：未配置 VPS_HOST/FRP_TOKEN 时自动降级本机转发模式且跳过渲染 frpc.toml。"""
        import subprocess as sp

        (self.cred_dir / "ninfer.env").write_text('API_TOKEN="only-api-token"\n', encoding="utf-8")
        ep = server.resolve_endpoint_info()
        self.assertEqual(ep["access_mode"], "local_forward")
        self.assertEqual(ep["base_url"], "http://127.0.0.1:18080")
        vps = server._refresh_vps_tunnel_status()
        self.assertTrue(vps["known"] and vps["ok"])
        self.assertEqual(vps["mode"], "local_forward")

        script = Path(__file__).resolve().parent.parent / "scripts" / "ninfer" / "render_unified_config.py"
        spec_file = self.root / "local-spec.json"
        out_dir = self.root / "local-out"
        spec_file.write_text(json.dumps({
            "engine": "llama.cpp",
            "model_id": "qwen-7b",
            "assets": [{"role": "model", "name": "qwen-7b.gguf"}],
        }), encoding="utf-8")
        env = {"PATH": os.environ.get("PATH", ""), "API_TOKEN": "local-tok"}
        proc = sp.run(["python3", str(script), str(spec_file), str(out_dir)], env=env, text=True, capture_output=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue((out_dir / "llama-server.json").is_file())
        self.assertFalse((out_dir / "frpc.toml").exists())

    def test_v53_hf_search_and_files_usable_classification(self):
        """v5.3：HF 搜索与量化文件列表明确标注 usable / unusable_reason 并将可用项置顶。"""
        fake_repos = [
            {"id": "Org/OnlySafetensors", "downloads": 99999, "gated": False, "private": False, "siblings": [{"rfilename": "model.safetensors"}]},
            {"id": "Org/GatedGGUF", "downloads": 88888, "gated": True, "private": False, "siblings": [{"rfilename": "a.gguf"}]},
            {"id": "Org/UsableGGUF", "downloads": 5000, "gated": False, "private": False, "siblings": [{"rfilename": "ok-q4.gguf"}]},
        ]
        with mock.patch.object(server.model_catalog, "_hf_get_json", return_value=fake_repos):
            res = server.model_catalog.search_hf_models("Org", fmt="all", limit=10)
        self.assertTrue(res["ok"])
        self.assertEqual(res["items"][0]["repo"], "Org/UsableGGUF")
        self.assertTrue(res["items"][0]["usable"])
        unusable_map = {it["repo"]: it for it in res["items"] if not it["usable"]}
        self.assertIn("Org/OnlySafetensors", unusable_map)
        self.assertIn("Org/GatedGGUF", unusable_map)
        self.assertTrue(unusable_map["Org/OnlySafetensors"]["unusable_reason"])

        fake_meta = {"id": "Org/UsableGGUF", "gated": False, "private": False}
        fake_tree = [
            {"type": "file", "path": "huge-120g.gguf", "size": 120 * (1024 ** 3)},
            {"type": "file", "path": "part-00001-of-00002.gguf", "size": 5 * (1024 ** 3)},
            {"type": "file", "path": "ok-q4.gguf", "size": 4 * (1024 ** 3)},
        ]
        with mock.patch.object(server.model_catalog, "_hf_get_json", side_effect=[fake_meta, fake_tree]):
            fres = server.model_catalog.list_hf_model_files("Org/UsableGGUF")
        self.assertTrue(fres["ok"])
        self.assertEqual(fres["files"][0]["file"], "ok-q4.gguf")
        self.assertTrue(fres["files"][0]["usable"])
        by_name = {f["file"]: f for f in fres["files"]}
        self.assertFalse(by_name["huge-120g.gguf"]["usable"])
        self.assertFalse(by_name["part-00001-of-00002.gguf"]["usable"])
        self.assertIn("显存", by_name["huge-120g.gguf"]["unusable_reason"])
        self.assertIn("分片", by_name["part-00001-of-00002.gguf"]["unusable_reason"])

    def test_v53_restore_cache_skips_upload_when_quota_full(self):
        """v5.3：远端回传云盘前若剩余空间不足，记录 skipped-quota-full 跳过上传。"""
        rc_path = Path(__file__).resolve().parent.parent / "scripts" / "ninfer" / "restore_cache.py"
        rc_spec = importlib.util.spec_from_file_location("restore_cache_quota_mod", rc_path)
        rc_mod = importlib.util.module_from_spec(rc_spec)
        assert rc_spec.loader is not None
        rc_spec.loader.exec_module(rc_mod)

        models_dir = self.root / "models_q"
        models_dir.mkdir(parents=True, exist_ok=True)
        (models_dir / "big.gguf").write_bytes(b"123456")
        spec_json = self.root / "spec_q.json"
        spec_json.write_text(json.dumps({"auto_cache_drive": True, "assets": [{"role": "model", "name": "big.gguf", "size": 6}]}), encoding="utf-8")
        rep_json = self.root / "rep_q.json"
        rep_json.write_text(json.dumps({"big.gguf": "hf"}), encoding="utf-8")
        fake_api_conf = self.root / "drive_api_q.json"
        fake_api_conf.write_text(
            json.dumps({"access_token": "tok-test", "folder_id": "1FolderId123456", "free_bytes": 1024, "files": {}}),
            encoding="utf-8",
        )
        fake_lock = self.root / "upload_q.lock"

        # 构造 root 使 root / 'models' 指向 models_q
        sub_root = self.root / "quota_root"
        (sub_root / "models").mkdir(parents=True, exist_ok=True)
        (sub_root / "models" / "big.gguf").write_bytes(b"123456")

        with mock.patch.object(rc_mod, "DRIVE_API_CONF", fake_api_conf), \
             mock.patch.object(rc_mod, "UPLOAD_LOCK", fake_lock), \
             mock.patch.object(rc_mod.shutil, "which", return_value="/usr/bin/curl"), \
             mock.patch.object(rc_mod, "drive_api_remote_size", return_value=None), \
             mock.patch.object(rc_mod, "drive_api_remote_free_bytes", return_value=1024), \
             mock.patch.object(rc_mod, "_drive_api_resumable_upload") as upload_mock, \
             mock.patch.object(rc_mod, "log") as log_mock:
            rc_mod.upload_missing_to_drive(sub_root, spec_json, None, report_path=rep_json)
            upload_mock.assert_not_called()
            self.assertTrue(any(c.args[3] == "skipped-quota-full" for c in log_mock.call_args_list))

    def test_v54_winner_triggers_force_refresh_and_immediate_acquired_session(self):
        """v5.4 回归：刚抢到卡写 winner 时若云端列表命中旧空缓存，必须穿透刷新并即时暴露已抢到会话，且停机残留不误报。"""
        (self.private_dir / "acquire-gpu.winner").write_text("g4\n", encoding="utf-8")
        (self.private_dir / "daily-window.status").write_text(
            "PHASE 2026-12-26 17:37:12 已抢到 g4-ninfer\n", encoding="utf-8"
        )
        stale_cloud = {"known": True, "items": [], "checked_at": "17:37:00", "error": ""}
        fake_probes = {
            "cloud": stale_cloud,
            "usage": {"known": True, "balance": 2491.38, "rate": 0.0, "assignments": 0, "error": ""},
            "public_health": {"known": True, "ok": False, "code": 502, "error": ""},
            "vps_tunnel": {"known": True, "ok": True, "latency_ms": 10.0, "error": ""},
        }
        fake_drive = {"available": True, "stale": False, "files": [], "models": [], "quota": {"known": False}, "error": ""}

        # 场景 1：调度在跑 + 刚写入 winner，即使 force 刷新瞬时仍延迟，也应立刻暴露 g4-ninfer 且触发通知
        with mock.patch.object(server, "get_running_process", return_value=(10961, False)), \
             mock.patch.object(server, "fetch_status_probes", return_value=fake_probes), \
             mock.patch.object(server, "get_cloud_sessions", return_value=stale_cloud) as force_cloud, \
             mock.patch.object(server.model_catalog, "scan_drive_files", return_value=fake_drive), \
             mock.patch.object(server, "maybe_dispatch_notifications") as notify_mock:
            st, _, raw = self.request("GET", "/api/status")
        self.assertEqual(st, 200)
        data = json.loads(raw.decode("utf-8"))
        force_cloud.assert_called_once_with(force=True)
        self.assertTrue(data["has_existing_machine"])
        self.assertEqual(data["session"], "g4-ninfer")
        self.assertFalse(data["acquiring"])
        self.assertGreaterEqual(data["pos"], 2)
        self.assertTrue(notify_mock.call_args.args[1], "应立即以 has_existing_machine=True 触发通知分发")

        # 场景 2（反例）：调度已停止且云端确认无实例，残留 winner 不得误报在线机器
        (self.private_dir / "daily-window.status").write_text(
            "STOPPED 2026-12-26 17:37:24 手动收盘\n", encoding="utf-8"
        )
        with mock.patch.object(server, "get_running_process", return_value=(None, False)), \
             mock.patch.object(server, "fetch_status_probes", return_value=fake_probes), \
             mock.patch.object(server, "get_cloud_sessions", return_value=stale_cloud) as force_cloud2, \
             mock.patch.object(server.model_catalog, "scan_drive_files", return_value=fake_drive):
            st2, _, raw2 = self.request("GET", "/api/status")
        self.assertEqual(st2, 200)
        data2 = json.loads(raw2.decode("utf-8"))
        force_cloud2.assert_not_called()
        self.assertFalse(data2["has_existing_machine"])

    def test_v54_frontend_html_contains_loading_expand_log_and_alert_hooks(self):
        """v5.4 前端守卫：当前节点加载动效、日志放大隐藏模型区并可缩小、抢到强提醒与中断提示齐全。"""
        html = (Path(__file__).resolve().parent.parent / "web" / "index.html").read_text(encoding="utf-8")
        for token in (
            "is-loading",
            "rail-spinner",
            "btnExpandLog",
            "log-expanded",
            "milestoneBanner",
            "btnSoundToggle",
            "playAlertTone",
            "staleNoticeBanner",
            "prefers-reduced-motion",
        ):
            self.assertIn(token, html, f"前端缺少 v5.4 关键交互钩子：{token}")

    def test_v55_rclone_fast_upload_and_ssh_without_force_polling(self):
        """v5.5 + v6.1 回归：本地预解析短效 Drive API v3 凭据（零 rclone 入 Colab）、无头跳过 90s drivemount、轮询去 --force 并检测部署中回收退出码 42。"""
        import subprocess as sp

        repo_root = Path(__file__).resolve().parent.parent
        deploy_sh = (repo_root / "scripts" / "ninfer" / "deploy-unified.sh").read_text(encoding="utf-8")
        remote_sh = (repo_root / "scripts" / "ninfer" / "deploy-unified-remote.sh").read_text(encoding="utf-8")
        mount_sh = (repo_root / "scripts" / "ninfer" / "mount-drive.sh").read_text(encoding="utf-8")
        restore_py = (repo_root / "scripts" / "ninfer" / "restore_cache.py").read_text(encoding="utf-8")

        self.assertIn("prepare_drive_token.py", deploy_sh)
        self.assertIn("/content/.drive-api.json", deploy_sh)
        self.assertNotIn('colab upload -s "$SESSION" "$RCLONE_LOCAL"', deploy_sh)
        self.assertNotIn('colab upload -s "$session" "$RCLONE_CONF"', mount_sh)
        self.assertIn("ssh_exec()", deploy_sh)
        self.assertIn("exit 42", deploy_sh)
        self.assertNotIn('state_line="$(colab ssh --force', deploy_sh)
        self.assertIn("mv -f /content/.drive-api.json \"$DRIVE_API_FILE\"", remote_sh)
        self.assertIn("chmod 600 \"$DRIVE_API_FILE\"", remote_sh)
        self.assertNotIn("['rclone'", restore_py, "restore_cache.py 严禁在 Colab 容器内调用 rclone 子进程")
        self.assertNotIn("shutil.which('rclone')", restore_py, "restore_cache.py 严禁在 Colab 容器内探测/调用 rclone")

        # 实测 mount-drive.sh：在无头非 TTY 且存在有效 [gdrive] rclone.conf 时跳过 drivemount 秒退 0 且绝不上传 rclone.conf
        fake_root = self.root / "mount_fast_root"
        fake_scripts = fake_root / "scripts" / "ninfer"
        fake_creds = fake_root / "private" / "credentials"
        fake_scripts.mkdir(parents=True, exist_ok=True)
        fake_creds.mkdir(parents=True, exist_ok=True)
        (fake_creds / "rclone.conf").write_text("[gdrive]\ntype = drive\n", encoding="utf-8")
        for fn in ("mount-drive.sh", "colab_state.py"):
            src = repo_root / "scripts" / "ninfer" / fn
            dst = fake_scripts / fn
            dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
            dst.chmod(0o755)
        fake_bin = self.root / "fake_mount_bin"
        fake_bin.mkdir(parents=True, exist_ok=True)
        events = self.root / "mount_events.log"
        cli = fake_bin / "colab"
        cli.write_text(
            f"#!/bin/sh\necho \"$1\" >> \"{events}\"\n"
            "case \"$1\" in\n"
            "  sessions) echo '[g4-ninfer] vm-1 | Hardware: G4 | Shape: Standard | Variant: GPU' ;;\n"
            "  ssh) exit 1 ;;\n"
            "  upload) exit 98 ;;\n"
            "  drivemount) exit 99 ;;\n"
            "esac\n",
            encoding="utf-8",
        )
        cli.chmod(0o755)
        env = os.environ.copy()
        env["PATH"] = f"{fake_bin}:/usr/bin:/bin"
        proc = sp.run(
            ["bash", str(fake_scripts / "mount-drive.sh"), "g4-ninfer"],
            stdin=sp.DEVNULL,
            capture_output=True,
            text=True,
            env=env,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        called = events.read_text(encoding="utf-8").splitlines()
        self.assertNotIn("drivemount", called, "无头且具备有效 rclone.conf 时不得再调用 90s 超时的 drivemount")
        self.assertNotIn("upload", called, "mount-drive.sh 严禁再把本地 rclone.conf 上传到 Colab")

    def test_v61_prepare_drive_token_and_zero_rclone_drive_api_download(self):
        """v6.1 回归：本地 prepare_drive_token 生成 600 权限短效清单（不含 refresh_token），远端 restore_cache 纯 curl 直连 Drive API v3 且零 rclone。"""
        import hashlib
        import stat

        repo_root = Path(__file__).resolve().parent.parent
        prep_path = repo_root / "scripts" / "ninfer" / "prepare_drive_token.py"
        prep_spec = importlib.util.spec_from_file_location("prepare_drive_token_mod", prep_path)
        prep_mod = importlib.util.module_from_spec(prep_spec)
        assert prep_spec.loader is not None
        prep_spec.loader.exec_module(prep_mod)

        # 构造即将过期的本地 rclone.conf 与假 rclone（模拟刷新并输出 about / dirs / files）
        fake_conf = self.root / "local_rclone.conf"
        fake_conf.write_text(
            '[gdrive]\ntype = drive\nscope = drive\n'
            'token = {"access_token":"old-tok","refresh_token":"super-secret-refresh","expiry":"2020-01-01T00:00:00Z"}\n',
            encoding="utf-8",
        )
        fake_rclone = self.root / "fake_rclone.py"
        fake_rclone.write_text(
            "#!/usr/bin/env python3\n"
            "import configparser, json, sys\n"
            "args = sys.argv[1:]\n"
            "cfg_idx = args.index('--config') + 1\n"
            "cfg_path = args[cfg_idx]\n"
            "if args[0] == 'about':\n"
            "    cp = configparser.ConfigParser()\n"
            "    cp.read(cfg_path)\n"
            "    tok = json.loads(cp['gdrive']['token'])\n"
            "    tok['access_token'] = 'fresh-short-lived-token'\n"
            "    tok['expiry'] = '2099-01-01T00:00:00Z'\n"
            "    cp['gdrive']['token'] = json.dumps(tok)\n"
            "    with open(cfg_path, 'w') as f: cp.write(f)\n"
            "    print(json.dumps({'total': 100000000000, 'used': 1000000000, 'free': 99000000000}))\n"
            "elif '--dirs-only' in args:\n"
            "    print(json.dumps([{'Name': 'LLM_Models', 'ID': '1FolderIdAbCdEf'}]))\n"
            "else:\n"
            "    print(json.dumps([{'Name': 'demo.ninfer', 'ID': '1FileIdAbCdEf1234', 'Size': 5}]))\n",
            encoding="utf-8",
        )
        fake_rclone.chmod(0o755)

        out_manifest = self.root / "drive-api.json"
        manifest = prep_mod.prepare_drive_api_manifest(out_manifest, rclone_conf=fake_conf, rclone_bin=str(fake_rclone))
        self.assertEqual(stat.S_IMODE(out_manifest.stat().st_mode), 0o600)
        raw_text = out_manifest.read_text(encoding="utf-8")
        self.assertNotIn("super-secret-refresh", raw_text, "严禁把永久 refresh_token 导出到远端清单")
        self.assertEqual(manifest["access_token"], "fresh-short-lived-token")
        self.assertEqual(manifest["folder_id"], "1FolderIdAbCdEf")
        self.assertEqual(manifest["files"]["demo.ninfer"]["id"], "1FileIdAbCdEf1234")
        # 确认未篡改原始 rclone.conf
        self.assertIn("old-tok", fake_conf.read_text(encoding="utf-8"))

        # 实测 restore_cache.py 通过 drive_api 使用 curl -H @<hdr> 下载并校验 sha256
        rc_path = repo_root / "scripts" / "ninfer" / "restore_cache.py"
        rc_spec = importlib.util.spec_from_file_location("restore_cache_v61_mod", rc_path)
        rc_mod = importlib.util.module_from_spec(rc_spec)
        assert rc_spec.loader is not None
        rc_spec.loader.exec_module(rc_mod)

        captured = {"calls": 0}
        def fake_run(cmd, **kwargs):
            captured["calls"] += 1
            captured["cmd"] = list(cmd)
            out_idx = cmd.index("-o") + 1
            hdr_idx = cmd.index("-H") + 1
            hdr_arg = cmd[hdr_idx]
            self.assertTrue(hdr_arg.startswith("@"), "必须通过 -H @<file> 传令牌防止 ps aux 泄露")
            hdr_text = Path(hdr_arg[1:]).read_text(encoding="utf-8")
            self.assertIn("Authorization: Bearer fresh-short-lived-token", hdr_text)
            if captured["calls"] == 1:
                Path(cmd[out_idx]).write_text(
                    json.dumps({"error": {"errors": [{"reason": "userRateLimitExceeded"}]}}),
                    encoding="utf-8",
                )
                return mock.Mock(returncode=0, stdout="403", stderr="")
            Path(cmd[out_idx]).write_bytes(b"hello")
            return mock.Mock(returncode=0, stdout="200", stderr="")

        asset = rc_mod.Asset("demo.ninfer", 5, hashlib.sha256(b"hello").hexdigest())
        dl_dir = self.root / "dl_v61"
        with mock.patch.object(rc_mod, "DRIVE_API_CONF", out_manifest), \
             mock.patch.object(rc_mod.shutil, "which", return_value="/usr/bin/curl"), \
             mock.patch.object(rc_mod.time, "sleep"), \
             mock.patch.object(rc_mod.subprocess, "run", side_effect=fake_run):
            target, src = rc_mod.fetch_with_source(asset, dl_dir, None)
        self.assertEqual(captured["calls"], 2, "遇到瞬时 403 userRateLimitExceeded 必须自动重试")
        self.assertEqual(src, "drive_api")
        self.assertEqual(target.read_bytes(), b"hello")
        self.assertEqual(captured["cmd"][0], "curl")
        self.assertTrue(any("1FileIdAbCdEf1234?alt=media&acknowledgeAbuse=true" in a for a in captured["cmd"]))

        # 验证 server.py 进度识别兼容 drive_api
        log_file = self.log_dir / "deploy-unified.log"
        log_file.write_text(
            "2026-12-26 21:20:01 [RUNNING:deploy-2] CACHE stage=drive_api asset=demo.ninfer result=downloaded seconds=6.00\n",
            encoding="utf-8",
        )
        self.assertEqual(server.detect_deploy_substage("g4-ninfer"), "从 Google 云盘极速拉取缓存")

        # 验证 render_unified_config 默认视觉预算安全保持 1GiB（G4 稳态）并支持安全环境变量覆写
        import subprocess as sp
        render_script = repo_root / "scripts" / "ninfer" / "render_unified_config.py"
        spec_v = self.root / "ninfer-vision-spec.json"
        spec_v.write_text(json.dumps({
            "engine": "ninfer",
            "model_id": "qwen4-35b-a3b-uncensored",
            "max_context": 524288,
            "assets": [{"role": "model", "name": "demo.ninfer"}],
        }), encoding="utf-8")
        out_default = self.root / "out_vision_default"
        r1 = sp.run(
            ["python3", str(render_script), str(spec_v), str(out_default)],
            env={"PATH": os.environ.get("PATH", ""), "API_TOKEN": "tok-v"},
            text=True, capture_output=True,
        )
        self.assertEqual(r1.returncode, 0, r1.stderr)
        self.assertIn('memory_budget = "1GiB"', (out_default / "ninfer.local.toml").read_text(encoding="utf-8"))

        out_custom = self.root / "out_vision_custom"
        r2 = sp.run(
            ["python3", str(render_script), str(spec_v), str(out_custom)],
            env={"PATH": os.environ.get("PATH", ""), "API_TOKEN": "tok-v", "VISION_MEMORY_BUDGET": "6GiB"},
            text=True, capture_output=True,
        )
        self.assertEqual(r2.returncode, 0, r2.stderr)
        self.assertIn('memory_budget = "6GiB"', (out_custom / "ninfer.local.toml").read_text(encoding="utf-8"))

    def test_v55_deploy_substage_parses_compile_progress_and_ignores_upload_line(self):
        """v5.5 回归：上传 supervise.py 不得误判为拉起守护，应倒序精准解析最新编译进度 [1008/1020] 与真正 SUPERVISING。"""
        log_file = self.log_dir / "deploy-unified.log"
        log_file.write_text(
            "[colab] Uploaded '/app/scripts/ninfer/supervise.py' to '/content/supervise.py'\n"
            "2026-12-26 18:09:45 [RUNNING:deploy-1] CACHE stage=hf asset=a.ninfer result=downloaded seconds=104.21\n"
            "2026-12-26 18:15:07 [RUNNING:deploy-1] [1008/1020] Building CUDA object src/ops/launch.cu.o\n",
            encoding="utf-8",
        )
        sub = server.detect_deploy_substage("g4-ninfer")
        self.assertIn("1008/1020", sub)
        self.assertNotIn("拉起", sub)

        log_file.write_text(
            log_file.read_text(encoding="utf-8")
            + "2026-12-26 18:18:00 [SUPERVISING:deploy-1] 启动 supervise.py 守护服务\n",
            encoding="utf-8",
        )
        self.assertEqual(server.detect_deploy_substage("g4-ninfer"), "拉起推理引擎与隧道守护")

    def test_v55_auto_start_config_and_scheduler_tick(self):
        """v5.5：定时启动配置规范化（可开关）、到点自检自动开抢、当日防重及关闭不触发。"""
        cfg_off = server.normalize_config({"autoStartEnabled": False, "autoStartHour": 8, "autoStartMinute": 30})
        self.assertFalse(cfg_off["autoStartEnabled"])
        self.assertEqual(cfg_off["autoStartHour"], "08")
        self.assertEqual(cfg_off["autoStartMinute"], "30")

        cfg_on = server.normalize_config({"autoStartEnabled": True, "autoStartHour": 9, "autoStartMinute": 15, "reapplyOnDeployRecycle": False})
        self.assertTrue(cfg_on["autoStartEnabled"])
        self.assertFalse(cfg_on["reapplyOnDeployRecycle"])
        server.save_config(cfg_on)

        now_hit = server.datetime(2026, 12, 27, 9, 16, 0)
        fake_probes = {
            "cloud": {"known": True, "items": [], "checked_at": "09:16:00", "error": ""},
            "usage": {"known": True, "balance": 100.0, "rate": 0.0, "assignments": 0, "error": ""},
            "public_health": {"known": True, "ok": False, "code": 502, "error": ""},
            "vps_tunnel": {"known": True, "ok": True, "latency_ms": 10.0, "error": ""},
        }
        fake_drive = {"available": True, "stale": False, "files": [], "models": [], "quota": {"known": True, "free": 10**12}, "error": ""}

        with mock.patch.object(server, "get_running_process", return_value=(None, False)), \
             mock.patch.object(server, "is_stopping", return_value=False), \
             mock.patch.object(server, "get_external_runtime", return_value={"available": False, "active": False}), \
             mock.patch.object(server, "fetch_status_probes", return_value=fake_probes), \
             mock.patch.object(server.model_catalog, "scan_drive_files", return_value=fake_drive), \
             mock.patch.object(server, "evaluate_preflight_gate", return_value={"ready": True, "blockers": [], "checks": []}), \
             mock.patch.object(server, "start_window_with_config", return_value=(True, "ok")) as start_mock:
            res1 = server.maybe_trigger_auto_start(now_dt=now_hit)
            res2 = server.maybe_trigger_auto_start(now_dt=now_hit)  # 同一天同时间不得重复触发
        self.assertEqual(res1["status"], "triggered")
        self.assertEqual(res2["status"], "already_triggered")
        start_mock.assert_called_once()

        # 关闭开关时即使到点也绝不触发
        server.save_config(cfg_off)
        with mock.patch.object(server, "start_window_with_config") as start_mock2:
            res_off = server.maybe_trigger_auto_start(now_dt=server.datetime(2026, 12, 27, 8, 31, 0))
        self.assertEqual(res_off["status"], "disabled")
        start_mock2.assert_not_called()

    def test_v55_deploy_recycle_reapply_policy_and_daily_window_script(self):
        """v5.5：部署途中机器被回收的自动回退重抢开关（env 传递、meta 读取、dirty 判定与 daily-window.sh 退出码 42 处理）。"""
        repo_root = Path(__file__).resolve().parent.parent
        dw_sh = (repo_root / "scripts" / "ninfer" / "daily-window.sh").read_text(encoding="utf-8")
        self.assertIn("REAPPLY_ON_DEPLOY_RECYCLE", dw_sh)
        self.assertIn("deploy_rc", dw_sh)
        self.assertIn("42", dw_sh)

        # 验证 read_runtime_meta 与 is_policy_dirty 支持 reapplyOnDeployRecycle
        (self.private_dir / "daily-window.meta").write_text(
            "RUN_STARTED_AT=100\nMODE=g4\nGPU_POOL=g4\nEND_SPEC=forever\nREAPPLY_ON_RECYCLE=true\nREAPPLY_ON_DEPLOY_RECYCLE=false\n",
            encoding="utf-8",
        )
        meta = server.read_runtime_meta(running=True)
        self.assertFalse(meta["active_policy"]["reapplyOnDeployRecycle"])
        cfg_true = server.normalize_config({"mode": "g4", "stopMode": "forever", "reapplyOnDeployRecycle": True})
        self.assertTrue(server.is_policy_dirty(cfg_true, meta))

    def test_v55_frontend_contains_auto_start_and_deploy_recycle_controls(self):
        """v5.5 前端守卫：定时启动开关/时间选择器、部署途中回收自动回退开关与顶部定时开抢胶囊齐全。"""
        html = (Path(__file__).resolve().parent.parent / "web" / "index.html").read_text(encoding="utf-8")
        for token in (
            "cfgAutoStartEnabled",
            "cfgAutoStartHour",
            "cfgAutoStartMinute",
            "cfgReapplyOnDeployRecycle",
            "autoStartPill",
            "autoStartHint",
            "heroKeepalivePill",
            "statusOrbModal",
            "orbModelBadge",
            "orbKeepaliveBadge",
            "cfgOrbReopenSec",
            'if (raw === null || raw === "") return 60;',
        ):
            self.assertIn(token, html, f"前端缺少 v5.5 关键配置控件：{token}")

    def test_v60_orphan_session_parsing_no_stale_deploy_and_actions(self):
        """v6.0 回归：识别 [?] 孤儿会话及其 endpoint，不串显陈旧部署日志，并支持安全释放接口。"""
        raw_out = (
            "[?] gpu-g4-s-use5a0-example00002 | Hardware: G4 | Shape: Standard | Variant: GPU\n"
            "[?] gpu-a100-s-use1b2-abcdef123456 | Hardware: A100 | Shape: High-RAM | Variant: GPU\n"
        )
        known, items, err = server.parse_sessions_output(raw_out)
        self.assertTrue(known, err)
        self.assertEqual(len(items), 2)
        self.assertTrue(items[0]["orphaned"])
        self.assertEqual(items[0]["endpoint"], "gpu-g4-s-use5a0-example00002")
        self.assertIn("未登记 G4", items[0]["display_name"])

        # 写入陈旧部署完成日志，验证孤儿状态下 /api/status 绝不误显“部署完成，入口健康检查通过”
        (self.log_dir / "deploy-unified.log").write_text(
            "2026-12-26 18:17:37 统一部署完成，公网健康检查通过（会话 g4-ninfer · deploy-old）\n",
            encoding="utf-8",
        )
        fake_probes = {
            "cloud": {"known": True, "items": [items[0]], "checked_at": "18:52:00", "error": ""},
            "usage": {"known": True, "balance": 2485.3, "rate": 12.35, "assignments": 1, "error": ""},
            "public_health": {"known": True, "ok": False, "code": 502, "error": ""},
            "vps_tunnel": {"known": True, "ok": True, "latency_ms": 1.6, "error": ""},
        }
        fake_drive = {"available": True, "stale": False, "files": [], "models": [], "quota": {"known": True, "free": 10**12}, "error": ""}
        with mock.patch.object(server, "get_running_process", return_value=(None, False)), \
             mock.patch.object(server, "fetch_status_probes", return_value=fake_probes), \
             mock.patch.object(server.model_catalog, "scan_drive_files", return_value=fake_drive):
            st, _, raw = self.request("GET", "/api/status")
        self.assertEqual(st, 200)
        data = json.loads(raw.decode("utf-8"))
        self.assertTrue(data["has_orphan_machine"])
        self.assertEqual(data["deploy_substage"], "", "孤儿会话绝不能串显陈旧部署完成日志")
        self.assertNotEqual(data["session"], "?")
        self.assertEqual(data["orphan_items"][0]["endpoint"], "gpu-g4-s-use5a0-example00002")

        # stop_orphan 拦截非法注入 endpoint，合法 endpoint 调用 colab stop -s <endpoint>
        hdrs = {"Content-Type": "application/json", "Origin": f"http://127.0.0.1:{self.port}"}
        st_bad, _, _ = self.request("POST", "/api/action", json.dumps({"action": "stop_orphan", "endpoint": "../bad;rm"}).encode("utf-8"), hdrs)
        self.assertEqual(st_bad, 400)
        fake_proc = mock.Mock(returncode=0, stdout="[colab] Session terminated.\n", stderr="")
        with mock.patch.object(server.subprocess, "run", return_value=fake_proc) as run_mock, \
             mock.patch.object(server, "get_cloud_sessions", side_effect=[
                 {"known": True, "items": [items[0]], "checked_at": "18:52:50", "error": ""},
                 {"known": True, "items": [], "checked_at": "18:53:00", "error": ""},
             ]):
            st_ok, _, raw_ok = self.request("POST", "/api/action", json.dumps({"action": "stop_orphan", "endpoint": "gpu-g4-s-use5a0-example00002"}).encode("utf-8"), hdrs)
        self.assertEqual(st_ok, 200)
        self.assertTrue(json.loads(raw_ok.decode("utf-8"))["ok"])
        self.assertEqual(run_mock.call_args.args[0], ["colab", "stop", "-s", "gpu-g4-s-use5a0-example00002"])

        # 追加日志按最新批次起点截断：旧批次 DEPLOY_FAILED 绝不污染新批次“渲染并上传配置”
        (self.log_dir / "deploy-unified.log").write_text(
            "2026-12-26 18:10:00 DEPLOY_FAILED(deploy-old): boom\n"
            "2026-12-26 19:00:01 渲染并上传配置（会话 g4-ninfer · 机型 g4）\n"
            "2026-12-26 19:00:02 已生成 deploy-spec.json：gpu=g4 engine=ninfer model=test\n",
            encoding="utf-8",
        )
        sub_new = server.detect_deploy_substage("g4-ninfer")
        self.assertNotIn("报错", sub_new)

    def test_v60_dual_keepalive_script_and_parser_with_torch_telemetry(self):
        """v6.0：实跑 keepalive.sh 双保险真保活（colab exec + Torch 遥测）与断网不误杀守卫。"""
        import subprocess as sp

        repo_root = Path(__file__).resolve().parent.parent
        fake_root = self.root / "ka_dual_root"
        fake_scripts = fake_root / "scripts" / "ninfer"
        (fake_root / "private" / "logs").mkdir(parents=True, exist_ok=True)
        fake_scripts.mkdir(parents=True, exist_ok=True)
        for fn in ("keepalive.sh", "colab_state.py"):
            src = repo_root / "scripts" / "ninfer" / fn
            dst = fake_scripts / fn
            dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
            dst.chmod(0o755)
        fake_bin = self.root / "fake_ka_bin"
        fake_bin.mkdir(parents=True, exist_ok=True)
        cli = fake_bin / "colab"
        # 严格校验 colab exec 不得携带非法 -c 选项，必须通过 stdin 传入 Python 心跳脚本
        cli.write_text(
            "#!/bin/sh\n"
            "case \"$1\" in\n"
            "  sessions) echo '[g4-ninfer] vm-1 | Hardware: G4 | Shape: Standard | Variant: GPU' ;;\n"
            "  exec)\n"
            "    for arg in \"$@\"; do\n"
            "      if [ \"$arg\" = \"-c\" ]; then echo 'unexpected -c' >&2; exit 2; fi\n"
            "    done\n"
            "    stdin_code=\"$(cat)\"\n"
            "    case \"$stdin_code\" in\n"
            "      *nvidia-smi*HB_OK*) echo 'HB_OK kernel=OK torch=1.8ms free=18.4G health=200 rtt=42ms' ;;\n"
            "      *) echo 'missing stdin heartbeat code' >&2; exit 2 ;;\n"
            "    esac\n"
            "    ;;\n"
            "esac\n",
            encoding="utf-8",
        )
        cli.chmod(0o755)
        env = os.environ.copy()
        env["PATH"] = f"{fake_bin}:/usr/bin:/bin"
        env["KEEPALIVE_MODE"] = "dual"
        env["KEEPALIVE_TORCH_ENABLED"] = "true"
        env["KEEPALIVE_TORCH_INTERVAL"] = "60"
        proc = sp.Popen(["bash", str(fake_scripts / "keepalive.sh"), "g4-ninfer", "1"], env=env, stdin=sp.DEVNULL, stdout=sp.PIPE, stderr=sp.PIPE)
        st_file = fake_root / "private" / "keepalive-g4-ninfer.status"
        try:
            deadline = time.monotonic() + 8
            while time.monotonic() < deadline:
                if st_file.is_file() and "ALIVE" in st_file.read_text(encoding="utf-8", errors="ignore"):
                    break
                time.sleep(0.15)
        finally:
            proc.terminate()
            proc.wait(timeout=5)
            if proc.stdout:
                proc.stdout.close()
            if proc.stderr:
                proc.stderr.close()
        status_txt = st_file.read_text(encoding="utf-8")
        self.assertIn("mode=dual", status_txt)
        self.assertIn("torch=1.8ms", status_txt)
        self.assertIn("free=18.4G", status_txt)

        # 验证 server.parse_keepalive_info 精准解析双保险与 Torch 遥测
        (self.private_dir / "keepalive-g4-ninfer.status").write_text(status_txt, encoding="utf-8")
        with mock.patch.object(server, "is_keepalive_running", return_value=True):
            info = server.parse_keepalive_info("g4-ninfer", 123, {"interval": 120, "keepaliveMode": "dual", "keepaliveTorchEnabled": True})
        self.assertEqual(info["mode_code"], "dual")
        self.assertEqual(info["torch_info"], "1.8ms")
        self.assertEqual(info["free_vram"], "18.4G")
        self.assertEqual(info["remote_health"], "200")
        self.assertIn("内核+Torch", info["mode"])

    def test_v60_frp_load_balancer_and_http_healthcheck_render(self):
        """v6.0：render_unified_config 为多机节点生成唯一代理名、共享 FRP 负载均衡组与 HTTP /health 检查。"""
        import re as _re
        import subprocess as sp

        repo_root = Path(__file__).resolve().parent.parent
        spec = {
            "engine": "ninfer",
            "model_id": "qwen4-35b-a3b-uncensored",
            "max_context": 32768,
            "assets": [{"role": "model", "name": "qwen4_35b_a3b_uncensored_allowA4.ninfer"}],
        }
        spec_file = self.root / "lb_spec.json"
        spec_file.write_text(json.dumps(spec), encoding="utf-8")
        frp_contents = []
        for sess in ("g4-ninfer", "g4-ninfer-2"):
            out_dir = self.root / f"frp_out_{sess}"
            env = os.environ.copy()
            env.update({
                "API_TOKEN": "tok-test-123",
                "VPS_HOST": "vps.example.com",
                "FRP_TOKEN": "super-secret-frp-token",
                "NINFER_SESSION": sess,
            })
            r = sp.run(
                ["python3", str(repo_root / "scripts" / "ninfer" / "render_unified_config.py"), str(spec_file), str(out_dir)],
                env=env, capture_output=True, text=True, check=True,
            )
            self.assertEqual(r.returncode, 0)
            txt = (out_dir / "frpc.toml").read_text(encoding="utf-8")
            frp_contents.append(txt)
            self.assertIn(f'name = "ninfer-{sess}"', txt)
            self.assertIn("remotePort = 28080", txt)
            self.assertIn('loadBalancer.group = "ninfer-pool"', txt)
            self.assertIn('healthCheck.type = "http"', txt)
            self.assertIn('healthCheck.path = "/health"', txt)
            self.assertNotIn('groupKey = "super-secret-frp-token"', txt)
        # 两个节点必须有完全一致的 groupKey 才能加入同一个 frps 负载均衡组
        k1 = _re.search(r'loadBalancer\.groupKey = "([^"]+)"', frp_contents[0]).group(1)
        k2 = _re.search(r'loadBalancer\.groupKey = "([^"]+)"', frp_contents[1]).group(1)
        self.assertEqual(k1, k2)

    def test_v60_colab_state_multi_allocate_and_numbered_slots(self):
        """v6.0：colab_state.py multi_allocate 允许在已有槽位 1 在线时并行申请槽位 2，并正确识别编号会话规格。"""
        import importlib.util

        repo_root = Path(__file__).resolve().parent.parent
        spec = importlib.util.spec_from_file_location("colab_state_v60", repo_root / "scripts" / "ninfer" / "colab_state.py")
        cs = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cs)

        self.assertEqual(cs._session_slug("g4-ninfer-2"), "g4")
        self.assertEqual(cs._session_slug("a100_std-ninfer-3"), "a100_std")

        fake_sessions = "[g4-ninfer] vm-1 | Hardware: G4 | Shape: Standard | Variant: GPU\n"
        fake_usage = "Current balance: 2000.0 compute units\nUsage rate: 11.9/hr\nActive assignments: 1\n"
        with mock.patch.object(cs, "query", side_effect=lambda *a: fake_sessions if a[0] == "sessions" else fake_usage):
            # 独占模式仍拒抢
            self.assertEqual(cs.session("g4-ninfer-2", exclusive=True, allocating=True), "UNKNOWN")
            # 多机模式放行槽位 2 申请（返回 OFFLINE 表示槽位 2 尚未分配，可以开抢）
            self.assertEqual(cs.session("g4-ninfer-2", exclusive=False, allocating=True), "OFFLINE")

    def test_v60_reacquire_timer_reset_cluster_slots_and_config_dirty(self):
        """v6.0：重抢时 ACQUIRE_STARTED_AT 独立归零、多槽位视图解析、以及多机/Torch 配置校验与 dirty 判定。"""
        cfg = server.normalize_config({
            "targetMachines": 9,
            "keepaliveMode": "invalid",
            "keepaliveTorchEnabled": True,
            "keepaliveTorchInterval": 10,
        })
        self.assertEqual(cfg["targetMachines"], server.MAX_MACHINES)
        self.assertEqual(cfg["keepaliveMode"], "dual")
        self.assertEqual(cfg["keepaliveTorchInterval"], 60)

        now = int(time.time())
        (self.private_dir / "daily-window.meta").write_text(
            f"RUN_STARTED_AT={now - 2400}\nACQUIRE_STARTED_AT={now - 15}\nMODE=g4\nGPU_POOL=g4\n"
            "TARGET_MACHINES=2\nEND_SPEC=forever\nKEEPALIVE_INTERVAL=120\n"
            "KEEPALIVE_MODE=dual\nKEEPALIVE_TORCH_ENABLED=true\nKEEPALIVE_TORCH_INTERVAL=300\n"
            "REAPPLY_ON_RECYCLE=true\nREAPPLY_ON_DEPLOY_RECYCLE=true\nROUND=2\n",
            encoding="utf-8",
        )
        meta = server.read_runtime_meta(running=True)
        self.assertEqual(meta["acquire_started_at"], now - 15)
        self.assertEqual(meta["target_machines"], 2)
        self.assertNotEqual(meta["acquire_started_at"], meta["run_started_at"])

        # 验证多槽位 cluster-slots.json 读取（槽位 1 在线 + 槽位 2 归零排队）
        (self.private_dir / "cluster-slots.json").write_text(json.dumps({
            "schema_version": 1,
            "target_machines": 2,
            "slots": [
                {"slot_id": 1, "state": "online", "session": "g4-ninfer", "gpu": "g4", "round": 1, "acquire_started_at": now - 900},
                {"slot_id": 2, "state": "acquiring", "session": "", "gpu": "", "preferred_gpu": "g4", "round": 2, "acquire_started_at": now - 8},
            ],
        }), encoding="utf-8")
        cl = server.read_cluster_slots(123, cfg, meta, [], {"ok": True}, None)
        self.assertEqual(cl["target_machines"], 2)
        self.assertEqual(cl["online_count"], 1)
        self.assertEqual(cl["acquiring_count"], 1)
        self.assertEqual(cl["slots"][1]["acquire_started_at"], now - 8)

    def test_v60_frontend_html_contains_cluster_orphan_and_torch_hooks(self):
        """v6.0 前端守卫：孤儿会话认领/强停按钮、多机台数选择器、集群槽位条、归零计时与双保险 Torch 配置齐全。"""
        html = (Path(__file__).resolve().parent.parent / "web" / "index.html").read_text(encoding="utf-8")
        for token in (
            "btnAdoptOrphanMain",
            "btnStopOrphanMain",
            "clusterCommandBar",
            "cmdStats",
            "sharedResourcesCard",
            "machineFleetGrid",
            "btnAddMachineSlot",
            "cfgKeepaliveMode",
            "cfgKeepaliveTorchEnabled",
            "cfgKeepaliveTorchInterval",
            "orbNodesRow",
            "acquire_started_at",
            "adopt_orphan",
            "stop_orphan",
        ):
            self.assertIn(token, html, f"前端缺少关键钩子：{token}")
        # v6.3.2：1 账号 1 机多账号编排架构下，单机抽屉内已移除过时的多台并行台数控件
        self.assertNotIn("targetCountBar", html)
        self.assertNotIn("targetMachinesSeg", html)
        # v6.4.0：首屏升级为集群指挥条 + 共享资源区 + 按机器独立就绪检查与等高机器卡
        self.assertIn('id="clusterCommandBar"', html)
        self.assertIn('id="sharedResourcesCard"', html)
        self.assertIn('id="sharedAcctRow"', html)
        self.assertIn("computeSlotReadiness", html)
        self.assertIn("handleSlotFix", html)
        self.assertIn("formatStartResultToast", html)
        self.assertIn("mc-body", html)

    def test_v61_logs_dynamic_keepalive_no_120_truncation_and_raw_mode(self):
        """v6.1 回归：动态扫描任意会话与宿主机保活日志、解除 120 行硬截断、支持原文模式与无错排时间戳。"""
        # 1. 超过 120 行（240 行）的孤儿认领编号会话保活日志（旧版硬编码完全漏扫且单文件截断 120 行）
        lines_7 = []
        for idx in range(1, 241):
            hh = 10 + (idx // 60)
            mm = idx % 60
            lines_7.append(
                f"2026-12-26 {hh:02d}:{mm:02d}:00 ALIVE 第 {idx} 次双保险真保活在线（mode=dual kernel=OK torch=1.6ms free=24.8G health=200 rtt=610ms）"
            )
        (self.log_dir / "keepalive-g4-ninfer-7.log").write_text("\n".join(lines_7) + "\n", encoding="utf-8")

        # 2. 带顶部无时间戳 stderr 续行的自定义保活日志，验证不会被 mtime 倒排到最新之后
        custom_lines = [
            "Traceback (most recent call last):",
            "│ urllib.error.URLError: temporary timeout",
            "2026-12-26 09:00:00 ALIVE 第 1 次保活在线（mode=dual exec_warn=rc124，云端会话仍在列表）",
        ]
        (self.log_dir / "keepalive-custom.log").write_text("\n".join(custom_lines) + "\n", encoding="utf-8")

        # 3. 模拟宿主机挂载目录下的保活日志
        host_dir = Path(self.tmp.name) / "host-runtime"
        host_logs = host_dir / "logs"
        host_logs.mkdir(parents=True, exist_ok=True)
        (host_logs / "keepalive-h100-ninfer.log").write_text(
            "2026-12-26 15:00:00 ALIVE 第 9 次双保险真保活在线（mode=dual kernel=OK free=40.0G）\n",
            encoding="utf-8",
        )

        with mock.patch.object(server, "HOST_RUNTIME_DIR", host_dir):
            # 全量拉取（500 条以内应全部覆盖，不被 120 行截断）
            st, _, raw = self.request("GET", "/api/logs?source=keepalive&limit=500")
            self.assertEqual(st, 200)
            data = json.loads(raw.decode("utf-8"))
            self.assertGreaterEqual(data["total"], 244)
            self.assertGreaterEqual(data["total_matched"], 244)
            self.assertIn("keepalive-g4-ninfer-7.log", data["files"])
            self.assertIn("keepalive-custom.log", data["files"])
            self.assertIn("host/keepalive-h100-ninfer.log", data["files"])
            texts = [it["text"] for it in data["logs"]]
            self.assertTrue(any("第 1 次双保险真保活在线" in t for t in texts), "第 1 条保活日志被截断丢失")
            self.assertTrue(any("第 240 次双保险真保活在线" in t for t in texts), "第 240 条保活日志丢失")
            self.assertTrue(any("temporary timeout" in t for t in texts), "错误关键原因不应被替换为空洞占位语")
            # 最新一条必须是 15:00:00 的宿主机日志，顶部无时间戳 Traceback 不能倒排到最后
            self.assertEqual(data["logs"][-1]["full_time"], "2026-12-26 15:00:00")
            self.assertEqual(data["logs"][-1]["origin"], "host")

            # 按小 limit 拉取应准确返回 truncated=True 与 total_matched
            st_small, _, raw_small = self.request("GET", "/api/logs?source=keepalive&limit=50")
            self.assertEqual(st_small, 200)
            d_small = json.loads(raw_small.decode("utf-8"))
            self.assertEqual(d_small["total"], 50)
            self.assertTrue(d_small["truncated"])
            self.assertGreater(d_small["total_matched"], 50)

            # 按 session 精准过滤 + raw=1 原文模式
            st_raw, _, raw_body = self.request("GET", "/api/logs?source=keepalive&session=g4-ninfer-7&limit=300&raw=1")
            self.assertEqual(st_raw, 200)
            d_raw = json.loads(raw_body.decode("utf-8"))
            self.assertEqual(d_raw["total"], 240)
            self.assertTrue(d_raw["logs"][0]["text"].startswith("ALIVE 第 1 次"))
            self.assertEqual(d_raw["logs"][0]["session"], "g4-ninfer-7")

            # 完整导出（full=1&download=1）应完整包含首尾全部 240 条
            st_dl, _, dl_body = self.request("GET", "/api/logs?source=keepalive&session=g4-ninfer-7&full=1&download=1")
            self.assertEqual(st_dl, 200)
            dl_text = dl_body.decode("utf-8")
            self.assertIn("第 1 次双保险真保活在线", dl_text)
            self.assertIn("第 240 次双保险真保活在线", dl_text)

            # 4. 符号链接越界安全防护：LOG_DIR 中指向目录外敏感文件的软链必须被忽略
            outside_secret = Path(self.tmp.name) / "outside-secret.txt"
            outside_secret.write_text("2026-12-26 16:00:00 ALIVE TOP_SECRET_TOKEN_LEAK\n", encoding="utf-8")
            bad_link = self.log_dir / "keepalive-evil.log"
            try:
                bad_link.symlink_to(outside_secret)
            except OSError:
                bad_link = None
            if bad_link is not None:
                st_sec, _, sec_body = self.request("GET", "/api/logs?source=keepalive&raw=1&limit=500")
                self.assertEqual(st_sec, 200)
                self.assertNotIn("TOP_SECRET_TOKEN_LEAK", sec_body.decode("utf-8"))

            # 5. 跨文件同秒多行不撕裂：两文件在 16:30:00 各写 2 行，合并后同一文件两行必须相邻
            (self.log_dir / "keepalive-order-a.log").write_text(
                "2026-12-26 16:30:00 ALIVE ORDER_A_LINE_1\n"
                "ORDER_A_LINE_2\n",
                encoding="utf-8",
            )
            (self.log_dir / "keepalive-order-b.log").write_text(
                "2026-12-26 16:30:00 ALIVE ORDER_B_LINE_1\n"
                "ORDER_B_LINE_2\n",
                encoding="utf-8",
            )
            st_ord, _, ord_body = self.request("GET", "/api/logs?source=keepalive&raw=1&limit=500")
            self.assertEqual(st_ord, 200)
            ord_texts = [it["text"] for it in json.loads(ord_body.decode("utf-8"))["logs"]]
            i_a1 = next(i for i, t in enumerate(ord_texts) if "ORDER_A_LINE_1" in t)
            i_a2 = next(i for i, t in enumerate(ord_texts) if "ORDER_A_LINE_2" in t)
            i_b1 = next(i for i, t in enumerate(ord_texts) if "ORDER_B_LINE_1" in t)
            i_b2 = next(i for i, t in enumerate(ord_texts) if "ORDER_B_LINE_2" in t)
            self.assertEqual(i_a2, i_a1 + 1, "同秒文件 A 的两行被其他文件撕裂交错")
            self.assertEqual(i_b2, i_b1 + 1, "同秒文件 B 的两行被其他文件撕裂交错")

    def test_v61_frontend_html_telemetry_status_modal_and_full_log_controls(self):
        """v6.1 前端守卫：底部悬浮灵动状态岛、快捷复制、内置保活流水与完整日志防竞态控件齐全且无悬空变量。"""
        html = (Path(__file__).resolve().parent.parent / "web" / "index.html").read_text(encoding="utf-8")
        for token in (
            "islandBar",
            "islandExpandBody",
            "btnOrbToggle",
            "island-mounted",
            "orbBaseUrlText",
            "orbModelIdText",
            "btnOrbCopyUrl",
            "btnOrbCopyModel",
            "orbKaDrawer",
            "btnOrbKaOpenFull",
            "btnOrbRemoteGpu",
            "btnOrbRestartSup",
            "orbQuickReopenSec",
            "canShowStatusOrb",
            "logLimitSelect",
            "btnLogRawToggle",
            "btnLogLoadAll",
            "btnLogUndoClear",
            "App.logSeq",
        ):
            self.assertIn(token, html, f"前端缺少 v6.1 关键控件或钩子：{token}")
        self.assertNotIn("var(--surface-2)", html, "前端不应引用未定义的 --surface-2 变量")

    def test_v61_supervise_tail_summary_and_deploy_crash_diag_fast_stop(self):
        """v6.1 回归：supervise 退出摘要脱敏、deploy-unified.sh 连续 serve False 快速止损并自动拉回远端 serve.log。"""
        import importlib.util
        import shutil
        import subprocess as sp

        repo_root = Path(__file__).resolve().parent.parent
        sup_path = repo_root / "scripts" / "ninfer" / "supervise.py"
        spec = importlib.util.spec_from_file_location("test_supervise_mod", sup_path)
        sup_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sup_mod)

        fake_logdir = self.root / "sup_logs"
        fake_logdir.mkdir(parents=True, exist_ok=True)
        (fake_logdir / "serve.log").write_text(
            'Authorization: Bearer sk-bearer-leak-111 {"api_key": "sk-json-leak-222"}\n'
            "--token sk-cli-leak-333 api_key=sk-super-secret-999 Bearer sk-solo-444\n"
            "ERROR: CUDA out of memory when allocating vision buffer\n",
            encoding="utf-8",
        )
        summary = sup_mod.read_log_tail_summary("serve", logdir=str(fake_logdir))
        self.assertIn("CUDA out of memory", summary)
        for leak in ("sk-bearer-leak-111", "sk-json-leak-222", "sk-cli-leak-333", "sk-super-secret-999", "sk-solo-444"):
            self.assertNotIn(leak, summary, f"脱敏遗漏：{leak}")
        self.assertIn("Authorization: ***", summary)
        self.assertIn("Bearer ***", summary)

        # 实跑隔离 deploy-unified.sh：
        # (A) 慢 OOM + frpc 同时刷屏场景：即使 tail_out 已被 serve True / frpc 行覆盖，依靠 __SERVE_RESTARTS__ 也能精准早停并全量脱敏拉回三份远端日志
        fake_root = self.root / "deploy_diag_root"
        (fake_root / "app").mkdir(parents=True, exist_ok=True)
        (fake_root / "scripts" / "ninfer").mkdir(parents=True, exist_ok=True)
        (fake_root / "private" / "logs").mkdir(parents=True, exist_ok=True)
        (fake_root / "private" / "credentials").mkdir(parents=True, exist_ok=True)
        shutil.copy2(repo_root / "app" / "model_catalog.py", fake_root / "app" / "model_catalog.py")
        shutil.copy2(repo_root / "app" / "engine_capabilities.py", fake_root / "app" / "engine_capabilities.py")
        shutil.copy2(repo_root / "app" / "engine_capabilities.json", fake_root / "app" / "engine_capabilities.json")
        for fn in (
            "deploy-unified.sh",
            "render_unified_config.py",
            "supervise.py",
            "restore_cache.py",
            "deploy-unified-remote.sh",
            "mount-drive.sh",
            "colab_state.py",
        ):
            src = repo_root / "scripts" / "ninfer" / fn
            dst = fake_root / "scripts" / "ninfer" / fn
            dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
            dst.chmod(0o755)
        (fake_root / "private" / "credentials" / "ninfer.env").write_text(
            "API_TOKEN=tok-diag\nFRP_TOKEN=frp-diag\nVPS_HOST=127.0.0.1\nLLM_SUBDOMAIN=llm.test.local\n",
            encoding="utf-8",
        )
        (fake_root / "private" / "credentials" / "ninfer.env").chmod(0o600)
        (fake_root / "private" / "deploy-spec.json").write_text(
            json.dumps({
                "gpu_id": "g4",
                "engine": "ninfer",
                "model_id": "qwen4-35b-a3b-uncensored",
                "model_name": "Qwen4 Test",
                "max_context": 524288,
                "assets": [{"role": "model", "name": "demo.ninfer"}],
            }),
            encoding="utf-8",
        )

        fake_home = self.root / "fake_deploy_home"
        fake_bin = fake_home / ".local" / "bin"
        fake_bin.mkdir(parents=True, exist_ok=True)
        state_file = self.root / "fake_deploy_id.txt"
        poll_count_file = self.root / "fake_poll_count.txt"
        cli = fake_bin / "colab"
        cli.write_text(
            "#!/bin/sh\n"
            f'ID_FILE="{state_file}"\n'
            f'POLL_FILE="{poll_count_file}"\n'
            'cmd="$1"; shift\n'
            'case "$cmd" in\n'
            '  sessions) echo "[g4-ninfer] vm-1 | Hardware: G4 | Shape: Standard | Variant: GPU"; exit 0 ;;\n'
            '  upload) exit 0 ;;\n'
            '  restart-kernel) exit 0 ;;\n'
            '  ssh)\n'
            '    all="$*"\n'
            '    case "$all" in\n'
            '      *"pgrep -f"*"supervise"*) exit 1 ;;\n'
            '      *"NINFER_DEPLOY_ID="*) \n'
            '        did=$(python3 -c \'import re,sys; m=re.search(r"NINFER_DEPLOY_ID=.([^\\x27\\x22\\s]+)", sys.argv[1]); print(m.group(1) if m else "")\' "$all")\n'
            '        printf "%s" "$did" > "$ID_FILE"\n'
            '        echo "0" > "$POLL_FILE"\n'
            '        echo "started $did"\n'
            '        exit 0 ;;\n'
            '      *"__STATE__="*) \n'
            '        did=$(cat "$ID_FILE" 2>/dev/null || echo deploy-unknown)\n'
            '        cnt=$(( $(cat "$POLL_FILE" 2>/dev/null || echo 0) + 1 ))\n'
            '        echo "$cnt" > "$POLL_FILE"\n'
            '        if [ "${FAKE_DEPLOY_MODE:-crash}" = "slow_load" ]; then\n'
            '          if [ "$cnt" -ge 3 ]; then\n'
            '            printf "__STATE__=SUPERVISING:%s\\n__ALIVE__=1\\n__HEALTH__=1\\n__SERVE_RESTARTS__=0\\n__TAIL_START__\\n01:28:00 serve True frpc True restarts=0\\n" "$did"\n'
            '          else\n'
            '            printf "__STATE__=SUPERVISING:%s\\n__ALIVE__=1\\n__HEALTH__=0\\n__SERVE_RESTARTS__=0\\n__TAIL_START__\\n01:28:00 serve True frpc True restarts=0\\n" "$did"\n'
            '          fi\n'
            '        else\n'
            '          printf "__STATE__=SUPERVISING:%s\\n__ALIVE__=1\\n__HEALTH__=0\\n__SERVE_RESTARTS__=%s\\n__TAIL_START__\\n01:28:00 serve True frpc False restarts=%s\\nfrpc exited rc=1\\nfrpc pid 999\\n" "$did" "$cnt" "$cnt"\n'
            '        fi\n'
            '        exit 0 ;;\n'
            '      *"REMOTE /content/logs/serve.log"*) \n'
            '        printf "%s\\n" "----- REMOTE /content/logs/serve.log (tail 30) -----" "FATAL: CUDA out of memory (needed 4GiB vision)" "Authorization: Bearer sk-remote-bearer-888" \'{"api_key": "sk-remote-json-777"}\'\n'
            '        exit 0 ;;\n'
            '      *) exit 0 ;;\n'
            '    esac\n'
            '    ;;\n'
            'esac\n',
            encoding="utf-8",
        )
        cli.chmod(0o755)

        env = os.environ.copy()
        env["HOME"] = str(fake_home)
        env["PATH"] = f"{fake_bin}:/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin"
        env["NINFER_SESSION"] = "g4-ninfer"
        env["NINFER_GPU_ID"] = "g4"
        env["DEPLOY_POLL_INTERVAL"] = "0"
        env["DEPLOY_CRASH_STREAK_LIMIT"] = "2"
        env["DEPLOY_TIMEOUT_SECONDS"] = "30"
        proc = sp.run(
            ["bash", str(fake_root / "scripts" / "ninfer" / "deploy-unified.sh")],
            stdin=sp.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=20,
        )
        self.assertEqual(proc.returncode, 1, f"预期快速止损退出码 1，实际 {proc.returncode}: {proc.stdout}\n{proc.stderr}")
        deploy_log = (fake_root / "private" / "logs" / "deploy-unified.log").read_text(encoding="utf-8")
        self.assertIn("检测到推理服务累计崩溃重启 2 次（阈值 2）", deploy_log)
        self.assertIn("[REMOTE-DIAG] FATAL: CUDA out of memory (needed 4GiB vision)", deploy_log)
        self.assertNotIn("sk-remote-bearer-888", deploy_log)
        self.assertNotIn("sk-remote-json-777", deploy_log)
        self.assertIn("Authorization: ***", deploy_log)

        # (B) 反例验证：正常慢加载（serve_restarts=0，连续 2 次 health=0，第 3 次 health=1）绝不误杀
        fake_curl = fake_bin / "curl"
        fake_curl.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        fake_curl.chmod(0o755)
        (fake_root / "private" / "deploy-spec.json").write_text(
            json.dumps({
                "gpu_id": "g4",
                "engine": "ninfer",
                "model_id": "qwen4-35b-a3b-uncensored",
                "model_name": "Qwen4 Test",
                "max_context": 524288,
                "assets": [{"role": "model", "name": "demo.ninfer"}],
            }),
            encoding="utf-8",
        )
        env_slow = env.copy()
        env_slow["FAKE_DEPLOY_MODE"] = "slow_load"
        proc_slow = sp.run(
            ["bash", str(fake_root / "scripts" / "ninfer" / "deploy-unified.sh")],
            stdin=sp.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env_slow,
            timeout=20,
        )
        self.assertEqual(proc_slow.returncode, 0, f"慢加载不得误杀：{proc_slow.stdout}\n{proc_slow.stderr}")

    def test_v61_oss_security_hardening_and_privacy_guard(self):
        """开源安全与隐私守卫：验证可选鉴权、Webhook 防内网 SSRF、日志与导出脱敏及零本机绝对路径硬编码。"""
        # 1. Webhook 防 SSRF 校验（含 IPv4-mapped IPv6）
        for bad_url in (
            "http://127.0.0.1:8080/hook",
            "http://[::ffff:127.0.0.1]:8080/hook",
            "http://localhost/hook",
            "http://169.254.169.254/latest/meta-data/",
            "http://10.0.0.1/internal",
            "http://192.168.1.5/hook",
            "http://service.local/notify",
            "file:///etc/passwd",
        ):
            ok, msg = server.validate_webhook_url(bad_url, resolve_dns=False)
            self.assertFalse(ok, f"应拦截内网/非法 Webhook：{bad_url}")
            self.assertTrue(bool(msg))
        ok_pub, _ = server.validate_webhook_url("https://open.feishu.cn/open-apis/bot/v2/hook/demo", resolve_dns=False)
        self.assertTrue(ok_pub)

        # 2. 日志脱敏（JSON 返回 + download=1 导出分支）
        (self.log_dir / "keepalive-sec.log").write_text(
            '2026-12-27 12:00:00 ALIVE Authorization: Bearer sk-log-secret-1 {"api_key": "sk-log-secret-2"}\n',
            encoding="utf-8",
        )
        for q in ("/api/logs?source=keepalive&raw=1&limit=20", "/api/logs?source=keepalive&raw=1&limit=20&download=1"):
            st, _, raw = self.request("GET", q)
            self.assertEqual(st, 200)
            body_txt = raw.decode("utf-8")
            self.assertNotIn("sk-log-secret-1", body_txt, f"脱敏遗漏：{q}")
            self.assertNotIn("sk-log-secret-2", body_txt, f"脱敏遗漏：{q}")

        # 3. 可选控制台令牌鉴权（含非 ASCII 令牌不抛 500）
        with mock.patch.dict(os.environ, {"COLAB_CONSOLE_AUTH_TOKEN": "oss-secret-token-42"}):
            st_hz, _, _ = self.request("GET", "/healthz")
            self.assertEqual(st_hz, 200)
            st_no, _, _ = self.request("GET", "/api/config")
            self.assertEqual(st_no, 401)
            st_bad, _, _ = self.request("GET", "/api/config", headers={"X-Console-Token": "wrong"})
            self.assertEqual(st_bad, 401)
            st_uni, _, _ = self.request("GET", "/api/config", headers={"Cookie": "colab_console_token=%E4%B8%AD%E6%96%87"})
            self.assertEqual(st_uni, 401)
            st_ok1, _, _ = self.request("GET", "/api/config", headers={"X-Console-Token": "oss-secret-token-42"})
            self.assertEqual(st_ok1, 200)
            st_ok2, _, _ = self.request("GET", "/api/config", headers={"Authorization": "Bearer oss-secret-token-42"})
            self.assertEqual(st_ok2, 200)

        # 4. 开源仓库泛化隐私守卫（禁止硬编码 macOS 个人目录 /Users/<name>/ 等）
        import re as _re
        repo_root = Path(__file__).resolve().parent.parent
        local_user_re = _re.compile(r"/Users/[A-Za-z0-9._-]+/")
        for p in repo_root.rglob("*"):
            if not p.is_file() or ".git" in p.parts or "__pycache__" in p.parts or "private-dev" in p.parts:
                continue
            if p.suffix in (".png", ".jpg", ".pyc"):
                continue
            content = p.read_text(encoding="utf-8", errors="ignore")
            self.assertIsNone(
                local_user_re.search(content),
                f"文件 {p.relative_to(repo_root)} 含硬编码本机用户绝对路径",
            )

        # 5. 前端样式移动端兼容性守卫（禁止嵌套 @media 与括号失衡导致 iOS Safari / WebView 丢弃后续规则）
        index_html = (repo_root / "web" / "index.html").read_text(encoding="utf-8")
        style_m = _re.search(r"<style>(.*?)</style>", index_html, _re.S)
        self.assertIsNotNone(style_m, "web/index.html 缺少 <style> 块")
        clean_css = _re.sub(r"/\*.*?\*/", "", style_m.group(1), flags=_re.S)
        brace_depth = 0
        nested_media = []
        for idx, line in enumerate(clean_css.splitlines(), 1):
            if "@media" in line and brace_depth > 0:
                nested_media.append((idx, line.strip()))
            brace_depth += line.count("{") - line.count("}")
        self.assertEqual(brace_depth, 0, f"web/index.html CSS 大括号未闭合：depth={brace_depth}")
        self.assertEqual(nested_media, [], f"web/index.html 存在不兼容旧版 Safari/WebView 的嵌套 @media：{nested_media}")
        self.assertIn(f"v{server.APP_VERSION}", index_html, "web/index.html 版本号未与 server.APP_VERSION 同步")


class TestPerformanceOptimizations(ConsoleServerTestBase):
    """一、二、三阶段全套性能优化回归与真实接缝测试。"""

    def setUp(self):
        super().setUp()
        with server.model_catalog.DRIVE_INDEX_LOCK:
            server.model_catalog.DRIVE_INDEX_CACHE.update({
                "checked_monotonic": 0.0,
                "checked_at": "",
                "available": False,
                "stale": False,
                "files": [],
                "quota": {"known": False},
                "error": "",
                "rclone_bin": "",
                "conf_path": "",
            })
            server.model_catalog._DRIVE_REFRESH_STATE.update({
                "refreshing": False,
                "conf_path": "",
                "event": None,
            })
        with server._FILE_CACHE_LOCK:
            server._ENV_KV_CACHE.clear()
            server._CONFIG_FILE_CACHE.update({"key": None, "value": None})
            server._ACQUIRE_METRICS_CACHE.clear()
            server._DEPLOY_SUBSTAGE_CACHE.clear()
            server._DRIVE_CACHE_STATUS_CACHE.update({"key": None, "value": None})
            server._API_LOGS_CACHE.clear()
            server._HTML_ASSET_CACHE.update({"key": None, "raw": b"", "gzip": b"", "etag": ""})

    def test_status_and_catalog_never_block_on_slow_drive_scan(self):
        """P0 核心：即使后台 rclone 扫描慢卡 2 秒持锁，/api/status 与 /api/catalog?force=0 必须毫秒级返回。"""
        snap = self.private_dir / "drive-index-cache.json"
        snap.write_text(json.dumps({
            "checked_at": "11:11:11",
            "files": [{"name": "fast-snap.gguf", "size": 5 * (1024 ** 3), "size_gb": 5.0, "kind": "weight", "format": "gguf"}],
            "quota": {"known": True, "total": 100 * (1024 ** 3), "used": 10 * (1024 ** 3), "free": 90 * (1024 ** 3), "free_text": "90.00 GiB", "total_text": "100.00 GiB", "used_text": "10.00 GiB"},
        }), encoding="utf-8")

        scan_started = threading.Event()
        release_scan = threading.Event()
        scan_calls = []

        def slow_rclone(cmd, **kwargs):
            scan_calls.append(cmd)
            scan_started.set()
            release_scan.wait(timeout=3.0)
            return mock.Mock(returncode=0, stdout="[]", stderr="")

        fake_probes = {
            "cloud": {"known": True, "items": [], "checked_at": "12:00:00", "error": "", "consecutive_failures": 0},
            "usage": {"known": True, "balance": 100.0, "rate": 0.0, "assignments": 0, "checked_at": "12:00:00", "error": "", "consecutive_failures": 0},
            "public_health": {"known": True, "ok": False, "code": 502, "url": "https://llm.test.local/health", "checked_at": "12:00:00", "error": ""},
            "vps_tunnel": {"known": True, "ok": True, "host": "127.0.0.1", "port": 7000, "latency_ms": 1.0, "checked_at": "12:00:00", "error": ""},
        }

        with mock.patch.object(server.model_catalog.shutil, "which", return_value="/usr/local/bin/rclone"), \
             mock.patch.object(server.model_catalog.subprocess, "run", side_effect=slow_rclone), \
             mock.patch.object(server, "get_running_process", return_value=(None, False)), \
             mock.patch.object(server, "fetch_status_probes", return_value=fake_probes):
            # 后台启动一次慢扫描占住 DRIVE_SCAN_RUN_LOCK
            t = threading.Thread(target=server.model_catalog.scan_drive_files, args=(self.private_dir, True), daemon=True)
            t.start()
            self.assertTrue(scan_started.wait(timeout=2.0))

            t0 = time.monotonic()
            st1, _, raw1 = self.request("GET", "/api/status")
            dt1 = time.monotonic() - t0
            st2, _, raw2 = self.request("GET", "/api/catalog?force=0")
            dt2 = time.monotonic() - t0

            release_scan.set()
            t.join(timeout=3.0)

        self.assertEqual(st1, 200)
        self.assertEqual(st2, 200)
        self.assertLess(dt1, 0.5, f"/api/status 不应被 Drive 扫描阻塞，实际耗时 {dt1:.2f}s")
        self.assertLess(dt2, 0.5, f"/api/catalog?force=0 不应被 Drive 扫描阻塞，实际耗时 {dt2:.2f}s")
        d1 = json.loads(raw1.decode("utf-8"))
        d2 = json.loads(raw2.decode("utf-8"))
        self.assertTrue(d1["drive_refreshing"])
        self.assertTrue(d2["drive"]["refreshing"])
        self.assertTrue(any(f["name"] == "fast-snap.gguf" for f in d2["drive"]["files"]))

    def test_probe_singleflight_deduplicates_concurrent_force_refreshes(self):
        """P0 核心：并发 4 线程 force=True 查询云端会话时，Singleflight 仅执行 1 次底层刷新。"""
        original = dict(server.SESSION_CACHE)
        started = threading.Event()
        release = threading.Event()
        call_count = {"n": 0}

        def slow_refresh():
            call_count["n"] += 1
            started.set()
            release.wait(timeout=2.0)
            with server.SESSION_CACHE_LOCK:
                server.SESSION_CACHE.update({
                    "checked_monotonic": time.monotonic(),
                    "checked_at": "12:00:01",
                    "known": True,
                    "items": [{"name": "g4-ninfer", "hardware": "G4"}],
                    "error": "",
                    "consecutive_failures": 0,
                    "refreshing": False,
                })
                return server._snapshot_session_cache()

        try:
            with server.SESSION_CACHE_LOCK:
                server.SESSION_CACHE["refreshing"] = False
                server.SESSION_CACHE["checked_monotonic"] = 0.0
                server._PROBE_EVENTS["session"] = None

            results = []
            with mock.patch.object(server, "_refresh_cloud_sessions", side_effect=slow_refresh):
                threads = [
                    threading.Thread(target=lambda: results.append(server.get_cloud_sessions(force=True)))
                    for _ in range(4)
                ]
                for th in threads:
                    th.start()
                self.assertTrue(started.wait(timeout=2.0))
                time.sleep(0.08)
                release.set()
                for th in threads:
                    th.join(timeout=3.0)

            self.assertEqual(call_count["n"], 1, f"4 路并发刷新应被 Singleflight 合并为 1 次，实际 {call_count['n']} 次")
            self.assertEqual(len(results), 4)
            self.assertTrue(all(r["known"] and r["items"][0]["name"] == "g4-ninfer" for r in results))
        finally:
            with server.SESSION_CACHE_LOCK:
                server.SESSION_CACHE.clear()
                server.SESSION_CACHE.update(original)
                server._PROBE_EVENTS["session"] = None

    def test_http11_keepalive_gzip_and_etag_304_for_index_and_logs(self):
        """阶段 1+2：验证 HTTP/1.1 Keep-Alive 复用、Gzip 压缩、首页 ETag 304 及 /api/logs 304 零读盘。"""
        import gzip as _gzip

        # 放入较大的测试页面验证 gzip 压缩率与 ETag 304
        big_html = "<!doctype html><html><body>" + ("Colab Performance Test Block " * 400) + "</body></html>"
        (self.web_dir / "index.html").write_text(big_html, encoding="utf-8")

        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            # 1. 同一 TCP 连接第 1 次请求：带 gzip，返回 200 + Content-Encoding: gzip + ETag
            conn.request("GET", "/", headers={"Accept-Encoding": "gzip"})
            r1 = conn.getresponse()
            b1 = r1.read()
            self.assertEqual(r1.version, 11, "必须启用 HTTP/1.1 协议")
            self.assertEqual(r1.status, 200)
            self.assertEqual(r1.getheader("Content-Encoding"), "gzip")
            self.assertLess(len(b1), len(big_html.encode("utf-8")) // 5)
            self.assertEqual(_gzip.decompress(b1).decode("utf-8"), big_html)
            etag = r1.getheader("ETag")
            self.assertTrue(bool(etag))

            # 2. 同一连接第 2 次请求：带 If-None-Match 命中 304 Not Modified（0 字节传输且不发 Content-Length）
            conn.request("GET", "/", headers={"Accept-Encoding": "gzip", "If-None-Match": etag})
            r2 = conn.getresponse()
            b2 = r2.read()
            self.assertEqual(r2.status, 304)
            self.assertIsNone(r2.getheader("Content-Length"))
            self.assertEqual(b2, b"")

            # 2.5 验证 Accept-Encoding: gzip;q=0 不会被强行压缩
            conn.request("GET", "/", headers={"Accept-Encoding": "gzip;q=0"})
            r2b = conn.getresponse()
            b2b = r2b.read()
            self.assertEqual(r2b.status, 200)
            self.assertIsNone(r2b.getheader("Content-Encoding"))
            self.assertEqual(b2b.decode("utf-8"), big_html)

            # 3. 同一连接第 3 次请求：/api/logs 首次 200 + ETag，再查 304 且不触发 read_tail_with_meta
            log_f = self.log_dir / "keepalive-g4-ninfer.log"
            log_f.write_text(
                "\n".join(f"2026-12-27 10:{i // 60:02d}:{i % 60:02d} ALIVE 第 {i} 次双保险真保活在线" for i in range(1, 40)) + "\n",
                encoding="utf-8",
            )
            conn.request("GET", "/api/logs?source=keepalive&limit=100", headers={"Accept-Encoding": "gzip"})
            r3 = conn.getresponse()
            b3 = r3.read()
            self.assertEqual(r3.status, 200)
            self.assertEqual(r3.getheader("Content-Encoding"), "gzip")
            log_etag = r3.getheader("ETag")
            self.assertTrue(bool(log_etag))
            log_data = json.loads(_gzip.decompress(b3).decode("utf-8"))
            self.assertEqual(log_data["total"], 39)

            with mock.patch.object(server, "read_tail_with_meta", side_effect=AssertionError("304 命中不得再次读盘")):
                conn.request("GET", "/api/logs?source=keepalive&limit=100", headers={"If-None-Match": log_etag})
                r4 = conn.getresponse()
                b4 = r4.read()
            self.assertEqual(r4.status, 304)
            self.assertEqual(b4, b"")

            # 追加新日志后旧 ETag 自动失效返回 200 新数据
            with open(log_f, "a", encoding="utf-8") as f:
                f.write("2026-12-27 11:00:00 ALIVE 第 40 次双保险真保活在线\n")
            conn.request("GET", "/api/logs?source=keepalive&limit=100", headers={"If-None-Match": log_etag})
            r5 = conn.getresponse()
            b5 = r5.read()
            self.assertEqual(r5.status, 200)
            self.assertEqual(json.loads(b5.decode("utf-8"))["total"], 40)
            self.assertNotEqual(r5.getheader("ETag"), log_etag)

            # 4. 验证 HTTP/1.1 POST 提前拒绝时显式关闭连接（防未读 body 串包 Desync）
            conn.request(
                "POST",
                "/api/config",
                body='{"mode":"g4"}',
                headers={"Content-Type": "text/plain"},
            )
            r6 = conn.getresponse()
            r6.read()
            self.assertEqual(r6.status, 415)
            self.assertEqual((r6.getheader("Connection") or "").lower(), "close")
        finally:
            conn.close()

    def test_inprocess_colab_cli_probes_and_cli_fallback(self):
        """阶段 3：进程内直调 colab_cli 零子进程开销，且导入/调用异常时自动回退 CLI 子进程。"""
        import sys as _sys
        import types

        fake_assign_1 = types.SimpleNamespace(
            endpoint="gpu-g4-ep-11112222",
            accelerator=types.SimpleNamespace(value="G4"),
            machine_shape=types.SimpleNamespace(name="STANDARD"),
        )
        fake_assign_2 = types.SimpleNamespace(
            endpoint="gpu-a100-ep-99998888",
            accelerator="A100",
            machine_shape=types.SimpleNamespace(name="HIGH_RAM"),
        )
        fake_store = mock.Mock()
        fake_store.list.return_value = {
            "g4-ninfer": types.SimpleNamespace(endpoint="gpu-g4-ep-11112222"),
        }
        fake_client = mock.Mock()
        fake_client.list_assignments.return_value = [fake_assign_1, fake_assign_2]
        fake_client.get_consumption_user_info.return_value = types.SimpleNamespace(
            paid_compute_units_balance=1234.5,
            consumption_rate_hourly=11.9,
            assignments_count=2,
        )

        mod_pkg = types.ModuleType("colab_cli")
        mod_common = types.ModuleType("colab_cli.common")
        mod_common.state = types.SimpleNamespace(client=fake_client, store=fake_store)

        orig_sess = dict(server.SESSION_CACHE)
        orig_usage = dict(server.USAGE_CACHE)
        try:
            with mock.patch.dict(_sys.modules, {"colab_cli": mod_pkg, "colab_cli.common": mod_common}), \
                 mock.patch.object(server.subprocess, "run", side_effect=AssertionError("进程内快路径不应派生子进程")):
                sess_res = server._refresh_cloud_sessions()
                usage_res = server._refresh_colab_usage()

            self.assertTrue(sess_res["known"])
            self.assertEqual(len(sess_res["items"]), 2)
            self.assertEqual(sess_res["items"][0]["name"], "g4-ninfer")
            self.assertFalse(sess_res["items"][0]["orphaned"])
            self.assertEqual(sess_res["items"][1]["name"], "?")
            self.assertTrue(sess_res["items"][1]["orphaned"])
            self.assertTrue(usage_res["known"])
            self.assertAlmostEqual(usage_res["balance"], 1234.5)
            self.assertAlmostEqual(usage_res["rate"], 11.9)
            self.assertEqual(usage_res["assignments"], 2)

            # 异常回退 CLI 验证：进程内 client 抛错时自动透明降级 subprocess.run(["colab", "sessions"])
            fake_client.list_assignments.side_effect = RuntimeError("sdk transient error")
            fake_proc = mock.Mock(returncode=0, stdout="[colab] No active sessions found on server.\n", stderr="")
            with mock.patch.dict(_sys.modules, {"colab_cli": mod_pkg, "colab_cli.common": mod_common}), \
                 mock.patch.object(server.subprocess, "run", return_value=fake_proc) as sub_mock:
                fallback_res = server._refresh_cloud_sessions()
            self.assertTrue(fallback_res["known"])
            self.assertEqual(fallback_res["items"], [])
            sub_mock.assert_called_once()
        finally:
            with server.SESSION_CACHE_LOCK:
                server.SESSION_CACHE.clear()
                server.SESSION_CACHE.update(orig_sess)
            with server.USAGE_CACHE_LOCK:
                server.USAGE_CACHE.clear()
                server.USAGE_CACHE.update(orig_usage)

    def test_log_rotation_preserves_inode_and_tail_lines(self):
        """阶段 3：日志超限原地截断保留末尾整行并维持 inode 不变（兼容外部 bash >>）。"""
        lf = self.log_dir / "big-test.log"
        lines = [f"2026-12-27 12:00:{i % 60:02d} LINE-{i:05d} " + ("X" * 80) for i in range(400)]
        lf.write_text("\n".join(lines) + "\n", encoding="utf-8")
        orig_ino = lf.stat().st_ino
        orig_size = lf.stat().st_size
        self.assertGreater(orig_size, 20000)

        rotated = server.rotate_log_if_needed(lf, max_bytes=16384, keep_bytes=6000)
        self.assertTrue(rotated)
        new_stat = lf.stat()
        self.assertEqual(new_stat.st_ino, orig_ino, "原地截断必须保持 inode 不变")
        self.assertLessEqual(new_stat.st_size, 6000)
        kept_lines = lf.read_text(encoding="utf-8").splitlines()
        self.assertTrue(kept_lines[0].startswith("2026-12-27 "), f"首行不应被拦腰截断：{kept_lines[0]}")
        self.assertIn("LINE-00399", kept_lines[-1])

    def test_acquire_metrics_file_cache_hit_and_invalidation(self):
        """阶段 2：acquire-gpu.log 未变化时命中指纹缓存跳过重复读盘，追加后立刻失效更新。"""
        today = datetime.now().strftime("%Y-%m-%d")
        lf = self.log_dir / "acquire-gpu.log"
        lf.write_text(f"{today} 16:00:00 [g4] FAIL HTTP 503\n", encoding="utf-8")

        with mock.patch.object(server, "read_tail", wraps=server.read_tail) as spy_tail:
            m1 = server.parse_acquire_log_metrics(lf)
            m2 = server.parse_acquire_log_metrics(lf)
            self.assertEqual(spy_tail.call_count, 1, "文件未变应命中缓存，只读盘 1 次")
            self.assertEqual(m1["g4"]["attempts_today"], 1)
            self.assertEqual(m2["g4"]["attempts_today"], 1)

            with open(lf, "a", encoding="utf-8") as f:
                f.write(f"{today} 16:01:30 [g4] FAIL HTTP 503\n")
            m3 = server.parse_acquire_log_metrics(lf)
            self.assertEqual(spy_tail.call_count, 2)
            self.assertEqual(m3["g4"]["attempts_today"], 2)

    def test_frontend_html_performance_hooks_present(self):
        """验证前端关键性能优化钩子齐全：首屏并发、签名防抖、秒表局部刷新、ETag 304 与后台降频。"""
        html = (Path(__file__).resolve().parent.parent / "web" / "index.html").read_text(encoding="utf-8")
        for token in (
            "Promise.all([syncStatus(), loadCatalog(false)])",
            "gpuStageRenderSig",
            "driveRenderSig",
            "clusterRenderSig",
            "logRenderSig",
            "updateRealtimeClocks",
            "If-None-Match",
            "schedulePollTimers",
            "contain: content;",
        ):
            self.assertIn(token, html, f"前端缺少性能优化钩子：{token}")


class TestSetupCenterCleanInitAndDynamicEndpoint(ConsoleServerTestBase):
    """干净初始态 + 前端直配中心（Colab/Drive/VPS）+ 按访问入口动态显示对话地址。"""

    def setUp(self):
        super().setUp()
        with server.model_catalog.DRIVE_INDEX_LOCK:
            server.model_catalog.DRIVE_INDEX_CACHE.update({
                "checked_monotonic": 0.0,
                "checked_at": "",
                "available": False,
                "stale": False,
                "files": [],
                "quota": {"known": False},
                "error": "",
                "rclone_bin": "",
                "conf_path": "",
                "drive_dir": "LLM_Models",
            })
            server.model_catalog._DRIVE_REFRESH_STATE.update({
                "refreshing": False,
                "conf_path": "",
                "drive_dir": "LLM_Models",
                "event": None,
            })
        with server._FILE_CACHE_LOCK:
            server._ENV_KV_CACHE.clear()
            server._CONFIG_FILE_CACHE.update({"key": None, "value": None})
            server._DRIVE_CACHE_STATUS_CACHE.update({"key": None, "value": None})
        with server._OAUTH_FLOWS_LOCK:
            server._COLAB_OAUTH_FLOWS.clear()
            server._DRIVE_OAUTH_FLOWS.clear()

    def test_clean_initial_state_no_fake_drive_models_and_no_default_qwen4(self):
        """全新部署：无 rclone.conf 时云盘列表为空、不预选 Qwen4、且禁止未选模型开抢。"""
        (self.private_dir / "credentials" / "rclone.conf").unlink(missing_ok=True)
        (self.private_dir / "credentials" / "ninfer.env").unlink(missing_ok=True)
        (self.private_dir / "console_config.json").unlink(missing_ok=True)

        fake_probes = {
            "cloud": {"known": False, "items": [], "checked_at": "12:00:00", "error": "未登录 Colab", "consecutive_failures": 1},
            "usage": {"known": False, "balance": None, "rate": None, "assignments": 0, "checked_at": "12:00:00", "error": "未登录 Colab", "consecutive_failures": 1},
            "public_health": {"known": False, "ok": False, "code": 0, "url": "http://127.0.0.1:18080/health", "checked_at": "12:00:00", "error": ""},
            "vps_tunnel": {"known": False, "ok": False, "host": "", "port": 7000, "latency_ms": 0.0, "checked_at": "12:00:00", "error": ""},
        }
        with mock.patch.object(server, "fetch_status_probes", return_value=fake_probes):
            st_cat, _, raw_cat = self.request("GET", "/api/catalog?force=1")
            st_drv, _, raw_drv = self.request("GET", "/api/drive-models?force=1")
            st_st, _, raw_st = self.request("GET", "/api/status")

        self.assertEqual(st_cat, 200)
        cat = json.loads(raw_cat.decode("utf-8"))
        self.assertFalse(cat["drive"]["available"])
        self.assertEqual(cat["drive"]["models"], [], "云盘未连接时绝不能硬塞内置 Qwen4 模型列表")
        self.assertIsNone(cat["current_match"]["model"])
        self.assertTrue(cat["current_match"]["unselected"])
        self.assertFalse(cat["current_match"]["valid"])

        self.assertEqual(st_drv, 200)
        drv = json.loads(raw_drv.decode("utf-8"))
        self.assertEqual(drv["models"], [])

        self.assertEqual(st_st, 200)
        status_data = json.loads(raw_st.decode("utf-8"))
        self.assertIsNone(status_data["config"]["selectedModel"])
        self.assertTrue(status_data["model_match"]["unselected"])
        self.assertFalse(status_data["preflight"]["ready"])

        # 即使环境放行，未选模型时也不可开抢
        ok_start, msg_start = server.start_window_with_config(server.load_config())
        self.assertFalse(ok_start)
        self.assertIn("选择目标模型", msg_start)

        # 当云盘真正扫描到对应文件时，才会展示对应模型，并尊重自定义 driveModelsDir
        server.save_config(server.normalize_config({"driveModelsDir": "My_Models"}))
        fake_scan_hit = {
            "available": True,
            "stale": False,
            "refreshing": False,
            "checked_at": "12:00:01",
            "error": "",
            "drive_dir": "My_Models",
            "quota": {"known": True, "free": 50 * (1024 ** 3), "total": 100 * (1024 ** 3), "used": 50 * (1024 ** 3), "free_text": "50.00 GiB", "total_text": "100.00 GiB", "used_text": "50.00 GiB"},
            "files": [
                {"name": "demo-7b-q4_k_m.gguf", "size": 4 * (1024 ** 3), "size_gb": 4.0, "kind": "weight", "format": "gguf"},
            ],
        }
        with mock.patch.object(server.model_catalog, "scan_drive_files", return_value=fake_scan_hit):
            built = server.model_catalog.build_drive_models_catalog(self.private_dir, force=True)
        self.assertEqual(len(built["models"]), 1)
        self.assertEqual(built["models"][0]["file"], "demo-7b-q4_k_m.gguf")
        self.assertEqual(built["drive_dir"], "My_Models")

    def test_dynamic_endpoint_follows_request_host_while_health_stays_loopback(self):
        """免 VPS 模式下对话入口按访问 Host / X-Forwarded-Host 动态展示，探活锁定回环防 SSRF。"""
        (self.private_dir / "credentials" / "ninfer.env").unlink(missing_ok=True)

        ep_lan = server.resolve_endpoint_info(request_host="192.168.1.88:18888")
        self.assertEqual(ep_lan["access_mode"], "local_forward")
        self.assertEqual(ep_lan["base_url"], "http://192.168.1.88:18080")
        self.assertEqual(ep_lan["display_host"], "192.168.1.88")
        self.assertEqual(ep_lan["health_url"], "http://127.0.0.1:18080/health")

        ep_v6 = server.resolve_endpoint_info(request_host="[::1]:18888")
        self.assertEqual(ep_v6["base_url"], "http://[::1]:18080")
        self.assertEqual(ep_v6["health_url"], "http://127.0.0.1:18080/health")

        # 畸形 Host 必须安全回落到 127.0.0.1
        ep_bad = server.resolve_endpoint_info(request_host="evil.com/path@hack")
        self.assertEqual(ep_bad["base_url"], "http://127.0.0.1:18080")

        # HTTP 接缝：通过 X-Forwarded-Host 访问 /api/status 和 /api/setup/status
        fake_probes = {
            "cloud": {"known": True, "items": [], "checked_at": "12:00:00", "error": "", "consecutive_failures": 0},
            "usage": {"known": True, "balance": 50.0, "rate": 0.0, "assignments": 0, "checked_at": "12:00:00", "error": "", "consecutive_failures": 0},
            "public_health": {"known": False, "ok": False, "code": 0, "url": "http://127.0.0.1:18080/health", "checked_at": "12:00:00", "error": ""},
            "vps_tunnel": {"known": False, "ok": False, "host": "", "port": 7000, "latency_ms": 0.0, "checked_at": "12:00:00", "error": ""},
        }
        with mock.patch.object(server, "fetch_status_probes", return_value=fake_probes):
            st1, _, raw1 = self.request("GET", "/api/status", headers={"X-Forwarded-Host": "10.0.0.66:18888"})
            st2, _, raw2 = self.request("GET", "/api/setup/status", headers={"X-Forwarded-Host": "nas.home.arpa:18888"})
        self.assertEqual(st1, 200)
        self.assertEqual(json.loads(raw1.decode("utf-8"))["endpoint"]["base_url"], "http://10.0.0.66:18080")
        self.assertEqual(st2, 200)
        self.assertEqual(json.loads(raw2.decode("utf-8"))["vps"]["base_url"], "http://nas.home.arpa:18080")

    def test_setup_center_drive_vps_colab_apis_and_secret_redaction(self):
        """直配中心全链路：Drive 粘贴/纯 JSON/OAuth/解绑、VPS 切换保留密钥、Colab 授权与密钥零回显。"""
        # 1. Drive 粘贴纯 token JSON + 自定义目录名（同时校验目录穿越被拦截）
        st_bad_dir, _, raw_bad_dir = self.request(
            "POST",
            "/api/setup/drive/save",
            body=json.dumps({"raw_conf": '{"access_token":"tok-a","refresh_token":"ref-secret-1"}', "drive_dir": "../etc"}),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(st_bad_dir, 400)
        self.assertIn("目录名无效", json.loads(raw_bad_dir.decode("utf-8"))["msg"])

        fake_ok_scan = {
            "available": True,
            "stale": False,
            "files": [{"name": "tiny.gguf", "size": 1024 ** 3, "size_gb": 1.0, "kind": "weight", "format": "gguf"}],
            "quota": {"known": True, "free": 20 * (1024 ** 3), "total": 50 * (1024 ** 3), "used": 30 * (1024 ** 3), "free_text": "20.00 GiB", "total_text": "50.00 GiB", "used_text": "30.00 GiB"},
            "error": "",
            "checked_at": "12:00:00",
        }
        with mock.patch.object(server.model_catalog, "scan_drive_files", return_value=fake_ok_scan):
            st_drv, _, raw_drv = self.request(
                "POST",
                "/api/setup/drive/save",
                body=json.dumps({
                    "raw_conf": '{"access_token":"tok-a","refresh_token":"ref-secret-999"}',
                    "drive_dir": "Custom_LLM",
                }),
                headers={"Content-Type": "application/json"},
            )
        self.assertEqual(st_drv, 200)
        res_drv = json.loads(raw_drv.decode("utf-8"))
        self.assertTrue(res_drv["ok"])
        conf_path = self.private_dir / "credentials" / "rclone.conf"
        self.assertTrue(conf_path.is_file())
        self.assertEqual(conf_path.stat().st_mode & 0o777, 0o600)
        self.assertIn("[gdrive]", conf_path.read_text(encoding="utf-8"))
        self.assertEqual(server.load_config()["driveModelsDir"], "Custom_LLM")

        # 2. Drive OAuth Start + Callback（高熵 state 防伪造 + 正常换票落盘）
        st_oa, _, raw_oa = self.request(
            "POST",
            "/api/setup/drive/oauth/start",
            body=json.dumps({
                "client_id": "12345.apps.googleusercontent.com",
                "client_secret": "GOCSPX-super-secret",
                "drive_dir": "OAuth_Models",
            }),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(st_oa, 200)
        oa = json.loads(raw_oa.decode("utf-8"))
        self.assertTrue(oa["ok"])
        self.assertIn("accounts.google.com/o/oauth2/v2/auth", oa["auth_url"])

        # 伪造 state 必须被拒绝
        st_bad_cb, _, _ = self.request("GET", "/api/setup/drive/oauth/callback?state=forged-state&code=abc")
        self.assertEqual(st_bad_cb, 400)

        class _FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return json.dumps({
                    "access_token": "ya29.fake-access",
                    "refresh_token": "1//fake-refresh-secret",
                    "expires_in": 3600,
                    "token_type": "Bearer",
                }).encode("utf-8")

        with mock.patch.object(server.urllib.request, "urlopen", return_value=_FakeResp()), \
             mock.patch.object(server.model_catalog, "scan_drive_files", return_value=fake_ok_scan):
            st_cb, _, raw_cb = self.request(
                "GET",
                f"/api/setup/drive/oauth/callback?state={server.urllib.parse.quote(oa['state'])}&code=4/0A-fake-code",
            )
        self.assertEqual(st_cb, 200)
        self.assertIn("Google Drive 授权成功", raw_cb.decode("utf-8"))
        self.assertIn("1//fake-refresh-secret", conf_path.read_text(encoding="utf-8"))

        # 3. VPS 配置保存、留空保留原 FRP_TOKEN、拦截换行注入
        with mock.patch.object(server, "get_vps_tunnel_status", return_value={"known": True, "ok": True, "latency_ms": 12.0}), \
             mock.patch.object(server, "get_public_health", return_value={"known": True, "ok": False, "code": 502}):
            st_v1, _, raw_v1 = self.request(
                "POST",
                "/api/setup/vps/save",
                body=json.dumps({
                    "mode": "vps",
                    "local_port": 18080,
                    "vps_host": "203.0.113.10",
                    "llm_subdomain": "llm.demo.example",
                    "frp_token": "frp-secret-xyz",
                    "api_token": "api-secret-xyz",
                }),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(st_v1, 200)
            self.assertEqual(json.loads(raw_v1.decode("utf-8"))["endpoint"]["base_url"], "https://llm.demo.example")

            # 二次保存留空 frp_token 应保留原密钥
            st_v2, _, _ = self.request(
                "POST",
                "/api/setup/vps/save",
                body=json.dumps({
                    "mode": "vps",
                    "local_port": 18081,
                    "vps_host": "203.0.113.11",
                    "llm_subdomain": "llm2.demo.example",
                    "frp_token": "",
                }),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(st_v2, 200)
            env_txt = (self.private_dir / "credentials" / "ninfer.env").read_text(encoding="utf-8")
            self.assertIn("FRP_TOKEN='frp-secret-xyz'", env_txt)
            self.assertEqual((self.private_dir / "credentials" / "ninfer.env").stat().st_mode & 0o777, 0o600)

        # 拦截 Shell 命令注入（$(...) / `...` / 换行 / 单引号）与非法主机名、危险 rclone 键、目录名 "."
        for bad_vps in (
            {"mode": "vps", "vps_host": "1.2.3.4\nINJECT=1", "llm_subdomain": "a.b.c", "frp_token": "tok"},
            {"mode": "vps", "vps_host": "203.0.113.10", "llm_subdomain": "llm.demo.example", "frp_token": "$(id)"},
            {"mode": "vps", "vps_host": "203.0.113.10", "llm_subdomain": "llm.demo.example", "frp_token": "ok", "api_token": "`whoami`"},
            {"mode": "vps", "vps_host": "169.254.169.254", "llm_subdomain": "llm.demo.example", "frp_token": "ok"},
            {"mode": "vps", "vps_host": "203.0.113.10", "llm_subdomain": "127.0.0.1", "frp_token": "ok"},
        ):
            st_inj, _, _ = self.request(
                "POST",
                "/api/setup/vps/save",
                body=json.dumps(bad_vps),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(st_inj, 400, f"应拦截危险 VPS/env 输入：{bad_vps}")

        # 拦截危险 rclone.conf 键（如 service_account_file）不会被透传落盘，且拒绝 "." 目录名
        st_dot, _, _ = self.request(
            "POST",
            "/api/setup/drive/save",
            body=json.dumps({"raw_conf": '{"access_token":"t","refresh_token":"r"}', "drive_dir": "."}),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(st_dot, 400)
        with mock.patch.object(server.model_catalog, "scan_drive_files", return_value=fake_ok_scan):
            st_sa, _, _ = self.request(
                "POST",
                "/api/setup/drive/save",
                body=json.dumps({
                    "raw_conf": '[gdrive]\ntype = drive\nclient_id = 12345.apps.googleusercontent.com\nservice_account_file = /etc/passwd\ntoken = {"access_token":"t","refresh_token":"r"}\n',
                    "drive_dir": "Clean_Dir",
                }),
                headers={"Content-Type": "application/json"},
            )
        self.assertEqual(st_sa, 200)
        self.assertNotIn("service_account_file", conf_path.read_text(encoding="utf-8"))

        # 磁盘快照必须按 drive_dir 隔离，避免切换新目录后串显旧目录模型
        snap_file = server.model_catalog._drive_snapshot_file(self.private_dir)
        snap_file.write_text(json.dumps({
            "checked_at": "12:00:00",
            "drive_dir": "Dir_A",
            "files": [{"name": "a.gguf", "size": 1024, "size_gb": 0.0, "kind": "weight", "format": "gguf"}],
            "quota": {"known": False},
        }), encoding="utf-8")
        self.assertIsNotNone(server.model_catalog._read_drive_disk_snapshot(conf_path, snap_file, "Dir_A"))
        self.assertIsNone(server.model_catalog._read_drive_disk_snapshot(conf_path, snap_file, "Dir_B"))

        # 4. /api/setup/status 严禁回显任何明文密钥
        st_ss, _, raw_ss = self.request("GET", "/api/setup/status")
        self.assertEqual(st_ss, 200)
        ss_txt = raw_ss.decode("utf-8")
        for secret_val in ("frp-secret-xyz", "api-secret-xyz", "1//fake-refresh-secret", "GOCSPX-super-secret", "ya29.fake-access"):
            self.assertNotIn(secret_val, ss_txt, f"/api/setup/status 泄露密钥：{secret_val}")
        ss_obj = json.loads(ss_txt)
        self.assertTrue(ss_obj["vps"]["has_frp_token"])
        self.assertTrue(ss_obj["vps"]["has_api_token"])
        self.assertTrue(ss_obj["drive"]["configured"])
        self.assertTrue(ss_obj["drive"]["has_custom_client"])

        # 5. Drive 解绑 + 切回 local 模式
        st_clr, _, _ = self.request("POST", "/api/setup/drive/clear", body="{}", headers={"Content-Type": "application/json"})
        self.assertEqual(st_clr, 200)
        self.assertFalse(conf_path.exists())

        with mock.patch.object(server, "get_vps_tunnel_status", return_value={"known": False, "ok": False}), \
             mock.patch.object(server, "get_public_health", return_value={"known": False, "ok": False}):
            st_loc, _, raw_loc = self.request(
                "POST",
                "/api/setup/vps/save",
                body=json.dumps({"mode": "local", "local_port": 18090}),
                headers={"Content-Type": "application/json", "X-Forwarded-Host": "192.168.50.9:18888"},
            )
        self.assertEqual(st_loc, 200)
        self.assertEqual(json.loads(raw_loc.decode("utf-8"))["endpoint"]["base_url"], "http://192.168.50.9:18090")

        # 6. Colab Finish 无效 flow_id 拒绝 + 跨站 CSRF Origin 拒绝
        st_cf, _, _ = self.request(
            "POST",
            "/api/setup/colab/finish",
            body=json.dumps({"flow_id": "non-existent", "code": "4/0A-demo"}),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(st_cf, 400)
        st_csrf, _, _ = self.request(
            "POST",
            "/api/setup/vps/save",
            body=json.dumps({"mode": "local"}),
            headers={"Content-Type": "application/json", "Origin": "https://evil.attacker.invalid"},
        )
        self.assertEqual(st_csrf, 403)

    def test_frontend_html_setup_center_and_dynamic_endpoint_hooks(self):
        """验证前端配置中心弹窗、干净初始态与按访问入口动态解析逻辑存在且无旧 Qwen4 预设按钮残余。"""
        html = (Path(__file__).resolve().parent.parent / "web" / "index.html").read_text(encoding="utf-8")
        for token in (
            "setupModal",
            "btnOpenSetup",
            "openSetupModal",
            "updateSetupFormVisibility",
            "setupColabBoundCard",
            "setupDriveBoundCard",
            "setupDriveCallbackPreview",
            "https://console.cloud.google.com/apis/library/drive.googleapis.com",
            "https://console.cloud.google.com/apis/credentials/consent",
            "https://console.cloud.google.com/apis/credentials",
            "resolveDisplayEndpoint",
            "refreshSetupOnReturn",
            "/api/setup/status",
            "/api/setup/colab/start",
            "/api/setup/colab/finish",
            "/api/setup/drive/save",
            "/api/setup/drive/oauth/start",
            "/api/setup/vps/save",
            "尚未连接 Google Drive 云盘",
            "Qwen4 ninfer",
        ):
            self.assertIn(token, html, f"前端缺少关键要素：{token}")
        self.assertNotIn("presetDriveV3", html, "左侧快捷按钮不应保留写死的 Qwen4 云盘预设")
        self.assertNotIn("presetG4Flagship", html, "左侧快捷按钮不应保留写死的 G4 Qwen4 预设")

    def test_ocr_delegate_fixes_regression(self):
        """OCR 委托审查全套回归：chunked POST 拦截、redeploy 目录透传、代际号防竞态与 OAuth 失败契约统一。"""
        # 1. HTTP/1.1 POST 带 Transfer-Encoding: chunked 必须拒绝返回 501 且关闭连接防 desync
        st_chk, hdrs_chk, _ = self.request(
            "POST",
            "/api/config",
            body="0\r\n\r\n",
            headers={"Content-Type": "application/json", "Transfer-Encoding": "chunked"},
        )
        self.assertEqual(st_chk, 501)
        self.assertEqual((hdrs_chk.get("Connection") or "").lower(), "close")

        # 2. redeploy 必须透传 DRIVE_MODELS_DIR 且 build_deploy_spec 写入 drive_models_dir
        stub_unified = self.root / "scripts" / "ninfer" / "deploy-unified.sh"
        stub_unified.parent.mkdir(parents=True, exist_ok=True)
        stub_unified.write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
        cfg_custom = server.save_config(server.normalize_config({
            "mode": "g4",
            "driveModelsDir": "Team_Models",
            "selectedModel": server.model_catalog.BUILTIN_BY_ID["qwen4-35b-a3b-iq3-xxs-v3"],
        }))
        spec_out = server.model_catalog.build_deploy_spec("g4", cfg_custom)
        self.assertEqual(spec_out["drive_models_dir"], "Team_Models")

        captured_env = {}

        class _FakeProc:
            pid = 99999

        def _capture_popen(cmd, cwd=None, env=None, **kwargs):
            captured_env.update(env or {})
            return _FakeProc()

        fake_sessions = {"known": True, "items": [{"name": "g4-ninfer", "hardware": "G4"}], "names": ["g4-ninfer"], "error": ""}
        fake_scan = {"available": True, "stale": False, "files": [], "checked_at": "12:00:00", "error": ""}
        with mock.patch.object(server, "get_cloud_sessions", return_value=fake_sessions), \
             mock.patch.object(server.model_catalog, "scan_drive_files", return_value=fake_scan), \
             mock.patch.object(server.subprocess, "Popen", side_effect=_capture_popen):
            st_rd, _, _ = self.request(
                "POST",
                "/api/action",
                body=json.dumps({"action": "redeploy"}),
                headers={"Content-Type": "application/json"},
            )
        self.assertEqual(st_rd, 200)
        self.assertEqual(captured_env.get("DRIVE_MODELS_DIR"), "Team_Models")

        # 3. _reset_colab_caches 递增 epoch，防止在途旧探针回写已退出的账号余额
        entered = threading.Event()
        release = threading.Event()

        def _slow_usage():
            entered.set()
            release.wait(timeout=2.0)
            return {"known": True, "balance": 777.0, "rate": 1.0, "assignments": 1, "error": ""}

        with mock.patch.object(server, "_query_colab_usage_inprocess", side_effect=_slow_usage):
            t_u = threading.Thread(target=server._refresh_colab_usage, daemon=True)
            t_u.start()
            self.assertTrue(entered.wait(timeout=2.0))
            server._reset_colab_caches()
            release.set()
            t_u.join(timeout=2.0)
        with server.USAGE_CACHE_LOCK:
            self.assertFalse(server.USAGE_CACHE["known"], "退出后在途旧探针结果不应回写缓存")
            self.assertIsNone(server.USAGE_CACHE["balance"])

        # 4. Drive 扫描代际号防竞态：扫描期间目录代际递增时，旧结果必须被丢弃
        gen_before = server.model_catalog._DRIVE_REFRESH_STATE.get("generation", 0)
        server.model_catalog._DRIVE_REFRESH_STATE["generation"] = gen_before + 2
        with server.model_catalog.DRIVE_INDEX_LOCK:
            server.model_catalog.DRIVE_INDEX_CACHE["files"] = []
            server.model_catalog.DRIVE_INDEX_CACHE["available"] = False
        stale_res = server.model_catalog._execute_drive_scan_sync(self.private_dir, force=True, expected_gen=gen_before)
        self.assertFalse(stale_res["available"])

        # 5. Drive OAuth 换票成功但扫描失败时统一返回 ok=False, saved=True, verified=False (HTTP 400)
        st_oa, _, raw_oa = self.request(
            "POST",
            "/api/setup/drive/oauth/start",
            body=json.dumps({"client_id": "cid.apps.googleusercontent.com", "client_secret": "csec", "drive_dir": "EmptyDir"}),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(st_oa, 200)
        oa_state = json.loads(raw_oa.decode("utf-8"))["state"]

        class _TokResp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return json.dumps({"access_token": "tok-1", "refresh_token": "ref-1", "expires_in": 3600}).encode("utf-8")

        fake_fail_scan = {"available": False, "stale": False, "files": [], "error": "directory not found", "checked_at": "12:00:00"}
        with mock.patch.object(server.urllib.request, "urlopen", return_value=_TokResp()), \
             mock.patch.object(server.model_catalog, "scan_drive_files", return_value=fake_fail_scan):
            st_fin, _, raw_fin = self.request(
                "POST",
                "/api/setup/drive/oauth/finish",
                body=json.dumps({"state": oa_state, "code": "4/0A-code"}),
                headers={"Content-Type": "application/json"},
            )
        self.assertEqual(st_fin, 400)
        fin_obj = json.loads(raw_fin.decode("utf-8"))
        self.assertFalse(fin_obj["ok"])
        self.assertTrue(fin_obj["saved"])
        self.assertFalse(fin_obj["verified"])

    def test_v62_round_cu_consumption_balance_diff_recharge_fallback_and_freeze(self):
        """v6.2：本轮算力消耗支持实测余额差值、中途充值自动回退估算、旧轮次无起点估算与停机冻结。"""
        rm1 = {"used_seconds": 15240, "start_balance": 2400.63, "last_rate": 12.35, "final_consumed_cu": None}
        usage1 = {"known": True, "balance": 2348.25, "rate": 12.35}
        ru1 = server.compute_round_usage(rm1, usage1, running=True)
        self.assertTrue(ru1["available"])
        self.assertEqual(ru1["source"], "balance_diff")
        self.assertFalse(ru1["is_estimated"])
        self.assertAlmostEqual(ru1["consumed_cu"], 52.38, places=2)

        usage_recharged = {"known": True, "balance": 2900.00, "rate": 12.00}
        rm2 = {"used_seconds": 3600, "start_balance": 2400.00, "last_rate": 12.00, "final_consumed_cu": None}
        ru2 = server.compute_round_usage(rm2, usage_recharged, running=True)
        self.assertTrue(ru2["available"])
        self.assertTrue(ru2["recharged_detected"])
        self.assertEqual(ru2["source"], "rate_estimate")
        self.assertTrue(ru2["is_estimated"])
        self.assertAlmostEqual(ru2["consumed_cu"], 12.00, places=2)

        rm3 = {"used_seconds": 7200, "start_balance": None, "last_rate": 12.35, "final_consumed_cu": None}
        ru3 = server.compute_round_usage(rm3, {"known": True, "balance": 2348.25, "rate": 12.35}, running=True)
        self.assertTrue(ru3["available"])
        self.assertEqual(ru3["source"], "rate_estimate")
        self.assertAlmostEqual(ru3["consumed_cu"], 24.70, places=2)

        rm4 = {"used_seconds": 7200, "start_balance": 2400.00, "last_rate": 12.35, "final_consumed_cu": 24.85}
        ru4 = server.compute_round_usage(rm4, {"known": True, "balance": 1999.00, "rate": 0.0}, running=False)
        self.assertTrue(ru4["available"])
        self.assertEqual(ru4["source"], "frozen")
        self.assertAlmostEqual(ru4["consumed_cu"], 24.85, places=2)

        now = int(time.time())
        (self.private_dir / "daily-window.meta").write_text(
            f"RUN_STARTED_AT={now - 7200}\nACQUIRE_STARTED_AT={now - 7200}\nRUN_STOPPED_AT=0\n"
            f"MODE=g4\nGPU_POOL=g4\nTARGET_MACHINES=1\nEND_SPEC=forever\nEND_DAY=today\nEND_EPOCH=0\n"
            f"MAX_USAGE_SECONDS=0\nROUND=1\nONLINE_SINCE={now - 3600}\nACCUMULATED_USAGE_SECONDS=0\n"
            f"START_BALANCE=\nLAST_RATE=\nFINAL_CONSUMED_CU=\n",
            encoding="utf-8",
        )
        fake_probes = {
            "cloud": {"known": True, "items": [{"name": "g4-ninfer", "hardware": "G4"}], "checked_at": "16:30:00", "error": ""},
            "usage": {"known": True, "balance": 2348.25, "rate": 12.35, "assignments": 1, "checked_at": "16:30:00", "error": ""},
            "public_health": {"known": True, "ok": True, "code": 200, "url": "https://llm.test.local/health", "checked_at": "16:30:00", "error": ""},
            "vps_tunnel": {"known": True, "ok": True, "host": "127.0.0.1", "port": 7000, "latency_ms": 1.2, "checked_at": "16:30:00", "error": ""},
        }
        fake_drive = {"available": True, "stale": False, "refreshing": False, "checked_at": "16:30:00", "error": "", "files": [], "quota": {"known": False}}
        with mock.patch.object(server, "get_running_process", return_value=(os.getpid(), False)), \
             mock.patch.object(server, "fetch_status_probes", return_value=fake_probes), \
             mock.patch.object(server.model_catalog, "scan_drive_files", return_value=fake_drive):
            st, _, raw = self.request("GET", "/api/status")
        self.assertEqual(st, 200)
        body = json.loads(raw.decode("utf-8"))
        self.assertTrue(body["round_usage"]["available"])
        self.assertEqual(body["round_usage"]["source"], "rate_estimate")
        self.assertAlmostEqual(body["round_usage"]["consumed_cu"], 12.35, delta=0.1)
        meta_after = server.read_env_kv(self.private_dir / "daily-window.meta")
        self.assertEqual(meta_after.get("START_BALANCE", ""), "")
        self.assertEqual(meta_after.get("LAST_RATE", ""), "12.3500")

    def test_v62_hot_restart_detach_no_colab_stop_and_auto_resume(self):
        """v6.2：无显式停止或过期标记收到 SIGTERM 必须无损脱离（0 次 colab stop）并写 .resume-on-boot，显式停止才释放。"""
        import signal as _sig
        import subprocess as sp

        repo_root = Path(__file__).resolve().parent.parent
        fake_root = self.root / "hot_restart_root"
        fake_priv = fake_root / "private"
        fake_scripts = fake_root / "scripts" / "ninfer"
        (fake_priv / "logs").mkdir(parents=True, exist_ok=True)
        (fake_priv / "credentials").mkdir(parents=True, exist_ok=True)
        fake_scripts.mkdir(parents=True, exist_ok=True)

        dst_dw = fake_scripts / "daily-window.sh"
        dst_dw.write_text((repo_root / "scripts" / "ninfer" / "daily-window.sh").read_text(encoding="utf-8"), encoding="utf-8")
        dst_dw.chmod(0o755)
        (fake_priv / "credentials" / "ninfer.env").write_text('LLM_SUBDOMAIN="llm.test.local"\n', encoding="utf-8")
        (fake_scripts / "colab_state.py").write_text(
            "#!/usr/bin/env python3\nimport sys\n"
            "print('HEALTHY' if (len(sys.argv)>1 and sys.argv[1]=='backend') else 'ONLINE')\n",
            encoding="utf-8",
        )
        (fake_scripts / "keepalive.sh").write_text(
            "#!/bin/bash\n"
            "echo \"$$\" > \"$(cd \"$(dirname \"$0\")/../..\" && pwd)/private/keepalive-$1.pid\"\n"
            "trap 'exit 0' TERM INT\n"
            "while true; do sleep 1; done\n",
            encoding="utf-8",
        )
        (fake_scripts / "keepalive.sh").chmod(0o755)

        fake_bin = self.root / "fake_hot_bin"
        fake_bin.mkdir(parents=True, exist_ok=True)
        colab_calls = fake_root / "colab_calls.log"
        cli = fake_bin / "colab"
        cli.write_text(
            f"#!/bin/sh\necho \"$*\" >> \"{colab_calls}\"\n"
            "if [ \"$1\" = \"sessions\" ]; then echo '[g4-ninfer] vm-1 | Hardware: G4 | Shape: Standard | Variant: GPU'; fi\n"
            "exit 0\n",
            encoding="utf-8",
        )
        cli.chmod(0o755)
        fake_curl = fake_bin / "curl"
        fake_curl.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        fake_curl.chmod(0o755)

        now = int(time.time())
        (fake_priv / "acquire-gpu.winner").write_text("g4\n", encoding="utf-8")
        (fake_priv / "daily-window.meta").write_text(
            f"RUN_STARTED_AT={now - 300}\nACQUIRE_STARTED_AT={now - 300}\nRUN_STOPPED_AT=0\n"
            f"MODE=g4\nGPU_POOL=g4\nTARGET_MACHINES=1\nEND_SPEC=forever\nEND_DAY=today\nEND_EPOCH=0\n"
            f"MAX_USAGE_SECONDS=0\nRETRY_WAIT=90\nMAX_RETRY_WAIT=600\nCIRCUIT_BREAKER=20\n"
            f"KEEPALIVE_INTERVAL=120\nKEEPALIVE_MODE=dual\nKEEPALIVE_TORCH_ENABLED=true\nKEEPALIVE_TORCH_INTERVAL=300\n"
            f"REAPPLY_ON_RECYCLE=true\nREAPPLY_ON_DEPLOY_RECYCLE=true\nROUND=1\n"
            f"ONLINE_SINCE={now - 120}\nACCUMULATED_USAGE_SECONDS=60\nSTART_BALANCE=2400.00\nLAST_RATE=12.35\nFINAL_CONSUMED_CU=\n",
            encoding="utf-8",
        )
        fake_home = self.root / "fake_hot_home"
        fake_home.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env["HOME"] = str(fake_home)
        env["PATH"] = f"{fake_bin}:/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin"
        env["RESUME_EXISTING"] = "1"

        ka_pid_file = fake_priv / "keepalive-g4-ninfer.pid"
        proc_a = sp.Popen(
            ["bash", str(dst_dw), "_run", "0", "g4"],
            cwd=str(fake_root), env=env, stdin=sp.DEVNULL, stdout=sp.PIPE, stderr=sp.STDOUT, start_new_session=True,
        )
        (fake_priv / "daily-window.pid").write_text(f"{proc_a.pid}\n", encoding="utf-8")
        deadline = time.monotonic() + 6.0
        while time.monotonic() < deadline and not ka_pid_file.is_file():
            time.sleep(0.1)
        self.assertTrue(ka_pid_file.is_file())
        proc_a.send_signal(_sig.SIGTERM)
        rc_a = proc_a.wait(timeout=6)
        if proc_a.stdout:
            proc_a.stdout.close()
        self.assertEqual(rc_a, 0)
        calls_txt = colab_calls.read_text(encoding="utf-8") if colab_calls.is_file() else ""
        self.assertNotIn("stop", calls_txt)
        self.assertTrue((fake_priv / "acquire-gpu.winner").is_file())
        self.assertTrue((fake_priv / ".resume-on-boot").is_file())

        # 过期残留标记不误杀
        (fake_priv / ".explicit-stop-release").write_text(f"{now - 600}\nstale\n", encoding="utf-8")
        proc_s = sp.Popen(
            ["bash", str(dst_dw), "_run", "0", "g4"],
            cwd=str(fake_root), env=env, stdin=sp.DEVNULL, stdout=sp.PIPE, stderr=sp.STDOUT, start_new_session=True,
        )
        (fake_priv / "daily-window.pid").write_text(f"{proc_s.pid}\n", encoding="utf-8")
        deadline = time.monotonic() + 6.0
        while time.monotonic() < deadline and not ka_pid_file.is_file():
            time.sleep(0.1)
        proc_s.send_signal(_sig.SIGTERM)
        proc_s.wait(timeout=6)
        if proc_s.stdout:
            proc_s.stdout.close()
        calls_after_s = colab_calls.read_text(encoding="utf-8") if colab_calls.is_file() else ""
        self.assertNotIn("stop", calls_after_s)
        self.assertFalse((fake_priv / ".explicit-stop-release").exists())

        # 有效期内显式停止必须释放并保留 FINAL_CONSUMED_CU
        (fake_priv / ".explicit-stop-release").write_text(f"{int(time.time())}\nexplicit\n", encoding="utf-8")
        (fake_priv / "daily-window.meta").write_text(
            (fake_priv / "daily-window.meta").read_text(encoding="utf-8").replace("FINAL_CONSUMED_CU=", "FINAL_CONSUMED_CU=18.45"),
            encoding="utf-8",
        )
        proc_b = sp.Popen(
            ["bash", str(dst_dw), "_run", "0", "g4"],
            cwd=str(fake_root), env=env, stdin=sp.DEVNULL, stdout=sp.PIPE, stderr=sp.STDOUT, start_new_session=True,
        )
        (fake_priv / "daily-window.pid").write_text(f"{proc_b.pid}\n", encoding="utf-8")
        deadline = time.monotonic() + 6.0
        while time.monotonic() < deadline and not ka_pid_file.is_file():
            time.sleep(0.1)
        proc_b.send_signal(_sig.SIGTERM)
        proc_b.wait(timeout=6)
        if proc_b.stdout:
            proc_b.stdout.close()
        self.assertIn("stop -s g4-ninfer", colab_calls.read_text(encoding="utf-8"))
        self.assertEqual(server.read_env_kv(fake_priv / "daily-window.meta").get("FINAL_CONSUMED_CU"), "18.45")

        # 重启自动续接 15 分钟守卫
        (self.private_dir / "daily-window.meta").write_text("END_EPOCH=0\nMODE=g4\n", encoding="utf-8")
        (self.private_dir / ".resume-on-boot").write_text(f"DETACHED_AT={now - 1200}\nEND_EPOCH=0\nMODE=g4\nTARGET_MACHINES=1\nPAUSED=0\n", encoding="utf-8")
        self.assertEqual(server._auto_resume_after_restart(max_age_seconds=900)["reason"], "expired")
        (self.private_dir / ".resume-on-boot").write_text(f"DETACHED_AT={now - 5}\nEND_EPOCH=0\nMODE=g4\nTARGET_MACHINES=1\nPAUSED=0\n", encoding="utf-8")
        with mock.patch.object(server, "get_running_process", return_value=(None, False)), \
             mock.patch.object(server.subprocess, "run", return_value=mock.Mock(returncode=0, stdout="已无损续接", stderr="")) as r_run:
            self.assertTrue(server._auto_resume_after_restart(max_age_seconds=900)["resumed"])
            self.assertEqual(r_run.call_args.args[0][-1], "resume")

    def test_v62_slot_orchestrator_detach_and_resume(self):
        """v6.2：多机编排器无损脱离（0 次 colab stop）与 RESUME_EXISTING=1 状态恢复。"""
        import importlib.util

        repo_root = Path(__file__).resolve().parent.parent
        spec = importlib.util.spec_from_file_location("slot_orch_v62_os", repo_root / "scripts" / "ninfer" / "slot_orchestrator.py")
        so = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(so)

        now = int(time.time())
        meta_file = self.private_dir / "daily-window.meta"
        slots_file = self.private_dir / "cluster-slots.json"
        status_file = self.private_dir / "daily-window.status"
        meta_file.write_text("ROUND=1\nTARGET_MACHINES=2\nACCUMULATED_USAGE_SECONDS=60\nONLINE_SINCE=0\n", encoding="utf-8")

        env_patch = {"TARGET_MACHINES": "2", "GPU_POOL": "g4", "RESUME_EXISTING": "0"}
        with mock.patch.object(so, "PRIVATE_DIR", self.private_dir), \
             mock.patch.object(so, "LOG_DIR", self.log_dir), \
             mock.patch.object(so, "WINDOW_LOG", self.log_dir / "daily-window.log"), \
             mock.patch.object(so, "STATUS_FILE", status_file), \
             mock.patch.object(so, "META_FILE", meta_file), \
             mock.patch.object(so, "SLOTS_FILE", slots_file), \
             mock.patch.object(so, "EXPLICIT_STOP_FILE", self.private_dir / ".explicit-stop-release"), \
             mock.patch.dict(os.environ, env_patch, clear=False), \
             mock.patch.object(so.subprocess, "run") as sp_run:
            orch = so.ClusterOrchestrator()
            orch.accumulated_usage_seconds = 60
            orch.slots[1]["state"] = "online"
            orch.slots[1]["session"] = "g4-ninfer"
            orch.slots[1]["gpu"] = "g4"
            orch.slots[1]["online_since"] = now - 120
            orch.known_sessions.add("g4-ninfer")
            orch.detach_all([], reason="热重启测试")
            self.assertEqual(sp_run.call_count, 0)
            with mock.patch.dict(os.environ, {**env_patch, "RESUME_EXISTING": "1"}, clear=False):
                orch2 = so.ClusterOrchestrator()
                self.assertGreaterEqual(orch2.accumulated_usage_seconds, 175)
                self.assertEqual(orch2.slots[1]["session"], "g4-ninfer")
                self.assertEqual(orch2._resumed_slots[1]["state"], "online")


class TestCloudExistingInstancesPlanA(ConsoleServerTestBase):
    """方案 A：云端已有机器精细管理（孤儿机去状态打架、仅接管保活不重装、定向复用部署、单台释放）。"""

    def test_pure_orphan_keeps_pos_zero_and_enriches_machine_items(self):
        """云端仅有未登记孤儿机时，status.pos 必须保持 0（绝不为 2 误弹绿色部署横幅），且每台补充 gpu_short 与 keepalive。"""
        fake_probes = {
            "cloud": {
                "known": True,
                "items": [
                    {
                        "name": "?",
                        "orphaned": True,
                        "endpoint": "m-s-orphan9988",
                        "hardware": "NVIDIA RTX PRO 6000",
                        "shape": "STANDARD",
                    },
                ],
                "checked_at": "12:00:00",
                "error": "",
                "consecutive_failures": 0,
            },
            "usage": {"known": True, "balance": 1200.0, "rate": 11.9, "assignments": 1, "checked_at": "12:00:00", "error": "", "consecutive_failures": 0},
            "public_health": {"known": False, "ok": False, "code": 0, "url": "http://127.0.0.1:18080/health", "checked_at": "12:00:00", "error": ""},
            "vps_tunnel": {"known": False, "ok": False, "host": "", "port": 7000, "latency_ms": 0.0, "checked_at": "12:00:00", "error": ""},
        }
        with mock.patch.object(server, "fetch_status_probes", return_value=fake_probes):
            st, _, raw = self.request("GET", "/api/status")
        self.assertEqual(st, 200)
        d = json.loads(raw.decode("utf-8"))
        self.assertEqual(d["pos"], 0, "纯未登记孤儿机绝不可把 pos 置为 2")
        self.assertTrue(d["has_orphan_machine"])
        self.assertEqual(len(d["machines"]["items"]), 1)
        it = d["machines"]["items"][0]
        self.assertEqual(it["gpu_slug"], "g4")
        self.assertEqual(it["gpu_short"], "G4 96G")
        self.assertEqual(it["vram_gb"], 96)
        self.assertFalse(it["keepalive"]["process_running"])

    def test_adopt_orphan_keepalive_only_and_start_stop_keepalive(self):
        """接管孤儿机仅开启防回收保活（start_keepalive=True, start_deploy=False）不触发重装，并支持独立启停保活。"""
        ka_script = self.root / "scripts" / "ninfer" / "keepalive.sh"
        ka_script.parent.mkdir(parents=True, exist_ok=True)
        ka_script.write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")

        fake_cloud = {
            "known": True,
            "items": [
                {"name": "?", "orphaned": True, "endpoint": "m-s-adopt1234", "hardware": "G4", "shape": "STANDARD"},
            ],
            "names": [],
            "error": "",
        }
        adopted_state = {}

        class _FakeRpi:
            token = "tok-fake"
            url = "https://colab.example/proxy"

            def expires_at(self):
                return 9999999999

        class _FakeAssign:
            endpoint = "m-s-adopt1234"
            accelerator = "G4"
            machine_shape = "STANDARD"
            variant = 1
            runtime_proxy_info = _FakeRpi()

        class _FakeStore:
            def list(self):
                return {}

            def add(self, st_obj):
                adopted_state[st_obj.name] = st_obj

        class _FakeSessionState:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)

        fake_cli_state = mock.Mock(
            client=mock.Mock(list_assignments=mock.Mock(return_value=[_FakeAssign()])),
            store=_FakeStore(),
        )
        fake_common_mod = mock.Mock(state=fake_cli_state)
        fake_state_mod = mock.Mock(SessionState=_FakeSessionState)

        fake_popen_cmds = []

        class _FakeProc:
            pid = 45678

        def _fake_popen(cmd, **kwargs):
            fake_popen_cmds.append(cmd)
            return _FakeProc()

        with mock.patch.object(server, "get_cloud_sessions", return_value=fake_cloud), \
             mock.patch.object(server, "_refresh_cloud_sessions", return_value=fake_cloud), \
             mock.patch.object(server, "is_keepalive_running", return_value=False), \
             mock.patch.object(server, "start_window_with_config") as mock_deploy, \
             mock.patch.object(server.subprocess, "Popen", side_effect=_fake_popen), \
             mock.patch.dict("sys.modules", {
                 "colab_cli": mock.Mock(common=fake_common_mod, state=fake_state_mod),
                 "colab_cli.common": fake_common_mod,
                 "colab_cli.state": fake_state_mod,
             }):
            st, _, raw = self.request(
                "POST",
                "/api/action",
                body=json.dumps({"action": "adopt_orphan", "endpoint": "m-s-adopt1234", "start_keepalive": True, "start_deploy": False}),
                headers={"Content-Type": "application/json"},
            )
        self.assertEqual(st, 200)
        res = json.loads(raw.decode("utf-8"))
        self.assertTrue(res["ok"])
        self.assertIn("防回收保活", res["msg"])
        mock_deploy.assert_not_called()
        self.assertTrue(any("keepalive.sh" in str(c) for c in fake_popen_cmds))
        self.assertIn(res["session"], adopted_state)

        # 非法会话名调用 start_keepalive / stop_keepalive 必须返回 400
        st_bad, _, _ = self.request(
            "POST",
            "/api/action",
            body=json.dumps({"action": "start_keepalive", "session": "../evil;rm"}),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(st_bad, 400)

        # 正常调用 start_keepalive / stop_keepalive
        fake_managed = {"known": True, "items": [{"name": "a100-ninfer", "orphaned": False, "endpoint": "m-s-a100", "hardware": "A100", "shape": "HIGHMEM"}], "names": ["a100-ninfer"], "error": ""}
        with mock.patch.object(server, "get_cloud_sessions", return_value=fake_managed), \
             mock.patch.object(server, "is_keepalive_running", return_value=False), \
             mock.patch.object(server.subprocess, "Popen", side_effect=_fake_popen):
            st_ka, _, raw_ka = self.request(
                "POST",
                "/api/action",
                body=json.dumps({"action": "start_keepalive", "session": "a100-ninfer"}),
                headers={"Content-Type": "application/json"},
            )
            st_stop_ka, _, raw_stop_ka = self.request(
                "POST",
                "/api/action",
                body=json.dumps({"action": "stop_keepalive", "session": "a100-ninfer"}),
                headers={"Content-Type": "application/json"},
            )
        self.assertEqual(st_ka, 200)
        self.assertTrue(json.loads(raw_ka.decode("utf-8"))["ok"])
        self.assertEqual(st_stop_ka, 200)
        self.assertTrue(json.loads(raw_stop_ka.decode("utf-8"))["ok"])

    def test_redeploy_and_stop_instance_target_specific_session(self):
        """多台在线时，redeploy 与 stop_instance 支持按 session 精准指向目标机器，不误伤其他实例。"""
        stub_unified = self.root / "scripts" / "ninfer" / "deploy-unified.sh"
        stub_unified.parent.mkdir(parents=True, exist_ok=True)
        stub_unified.write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
        server.save_config(server.normalize_config({
            "mode": "both",
            "selectedModel": server.model_catalog.BUILTIN_BY_ID["qwen4-35b-a3b-iq3-xxs-v3"],
        }))
        multi_sessions = {
            "known": True,
            "items": [
                {"name": "g4-ninfer", "orphaned": False, "endpoint": "m-s-g4001", "hardware": "G4", "shape": "STANDARD"},
                {"name": "a100-ninfer-2", "orphaned": False, "endpoint": "m-s-a1002", "hardware": "A100", "shape": "HIGHMEM"},
            ],
            "names": ["g4-ninfer", "a100-ninfer-2"],
            "error": "",
        }
        seen_envs = []

        class _FakeProc:
            pid = 77889

        def _fake_popen(cmd, env=None, **kwargs):
            seen_envs.append(dict(env or {}))
            return _FakeProc()

        fake_scan = {"available": True, "stale": False, "files": [], "checked_at": "12:00:00", "error": ""}
        with mock.patch.object(server, "get_cloud_sessions", return_value=multi_sessions), \
             mock.patch.object(server.model_catalog, "scan_drive_files", return_value=fake_scan), \
             mock.patch.object(server.subprocess, "Popen", side_effect=_fake_popen):
            st_rd, _, raw_rd = self.request(
                "POST",
                "/api/action",
                body=json.dumps({"action": "redeploy", "session": "a100-ninfer-2"}),
                headers={"Content-Type": "application/json"},
            )
        self.assertEqual(st_rd, 200)
        self.assertIn("a100-ninfer-2", json.loads(raw_rd.decode("utf-8"))["msg"])
        self.assertEqual(seen_envs[0].get("NINFER_SESSION"), "a100-ninfer-2")
        self.assertEqual(seen_envs[0].get("NINFER_GPU_ID"), "a100")
        spec_data = json.loads(Path(seen_envs[0]["NINFER_DEPLOY_SPEC"]).read_text(encoding="utf-8"))
        self.assertEqual(spec_data["gpu_id"], "a100")

        # stop_instance 只停目标 session（a100-ninfer-2），校验 CLI 参数与剩余会话复查
        after_stop_sessions = {
            "known": True,
            "items": [multi_sessions["items"][0]],
            "names": ["g4-ninfer"],
            "error": "",
        }
        run_calls = []

        def _fake_run(cmd, **kwargs):
            run_calls.append(cmd)
            return mock.Mock(returncode=0, stdout="stopped a100-ninfer-2\n", stderr="")

        with mock.patch.object(server.subprocess, "run", side_effect=_fake_run), \
             mock.patch.object(server, "_refresh_cloud_sessions", return_value=after_stop_sessions):
            st_si, _, raw_si = self.request(
                "POST",
                "/api/action",
                body=json.dumps({"action": "stop_instance", "session": "a100-ninfer-2"}),
                headers={"Content-Type": "application/json"},
            )
        self.assertEqual(st_si, 200)
        si_obj = json.loads(raw_si.decode("utf-8"))
        self.assertTrue(si_obj["ok"])
        self.assertEqual(run_calls[0], ["colab", "stop", "-s", "a100-ninfer-2"])

    def test_frontend_html_plan_a_instances_panel_hooks(self):
        """方案 A 前端守卫：云端已有实例面板、四态操作、右侧复用提示与孤儿不误弹绿色横幅逻辑齐全。"""
        html = (Path(__file__).resolve().parent.parent / "web" / "index.html").read_text(encoding="utf-8")
        for token in (
            "cloudInstancesCard",
            "cloudInstancesList",
            "existingGpuReuseNote",
            "renderCloudInstances",
            "promptSelectModelForReuse",
            "openStopInstanceConfirm",
            "start_keepalive",
            "stop_instance",
            "stop_orphan",
            "hasManagedNow",
            "接管并保活（不重装）",
            "复用部署当前模型",
            "单独释放",
        ):
            self.assertIn(token, html, f"前端缺少方案 A 关键钩子：{token}")


class TestHeteroMultiMachineAndUnifiedGateway(ConsoleServerTestBase):
    """异构多机并发编排 + 统一模型路由网关（:18080/v1）+ 悬浮灵动岛升级全链路测试。"""

    def test_unified_model_gateway_routes_by_model_and_round_robin_and_streams(self):
        """真起两个本地模拟推理后端 + UnifiedModelGateway，验证按 model 精准分发、同名轮询与 SSE 流式透传。"""
        import http.client
        import http.server
        import socket
        import socketserver
        import gateway as gw_mod

        hits = []

        def _make_backend(tag, model_id):
            class _BackendHandler(http.server.BaseHTTPRequestHandler):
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
                    body = json.loads(self.rfile.read(cl).decode("utf-8")) if cl else {}
                    hits.append((tag, body.get("model")))
                    if body.get("stream"):
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.end_headers()
                        self.wfile.write(f'data: {{"backend":"{tag}","chunk":1}}\n\n'.encode("utf-8"))
                        self.wfile.flush()
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                        return
                    raw = json.dumps({"backend": tag, "model": body.get("model")}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)

            srv = socketserver.ThreadingTCPServer(("127.0.0.1", 0), _BackendHandler)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
            t.start()
            return srv, port

        b1, p1 = _make_backend("g4-heavy", "qwen4-35b")
        b2, p2 = _make_backend("t4-light", "qwen2.5-7b")
        b3, p3 = _make_backend("t4-light-2", "qwen2.5-7b")

        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            gw_port = s.getsockname()[1]

        routes = [
            {"slot_id": 1, "label": "机器 #1", "session": "g4-ninfer", "gpu": "g4", "model_id": "qwen4-35b", "model_name": "Qwen4 35B", "host": "127.0.0.1", "internal_port": p1, "state": "online"},
            {"slot_id": 2, "label": "机器 #2", "session": "t4-ninfer-2", "gpu": "t4", "model_id": "qwen2.5-7b", "model_name": "Qwen2.5 7B", "host": "127.0.0.1", "internal_port": p2, "state": "online"},
            {"slot_id": 3, "label": "机器 #3", "session": "t4-ninfer-3", "gpu": "t4", "model_id": "qwen2.5-7b", "model_name": "Qwen2.5 7B", "host": "127.0.0.1", "internal_port": p3, "state": "online"},
        ]
        gw = gw_mod.UnifiedModelGateway(lambda: routes, bind_host="127.0.0.1", port=gw_port)
        ok, err = gw.start()
        self.assertTrue(ok, err)
        try:
            def _gw_req(method, path, payload=None):
                conn = http.client.HTTPConnection("127.0.0.1", gw_port, timeout=5)
                try:
                    hdrs = {"Content-Type": "application/json"} if payload is not None else {}
                    body = json.dumps(payload).encode("utf-8") if payload is not None else None
                    conn.request(method, path, body=body, headers=hdrs)
                    resp = conn.getresponse()
                    return resp.status, dict(resp.getheaders()), resp.read()
                finally:
                    conn.close()

            # 1. /health 与 /v1/models 聚合
            st_h, _, raw_h = _gw_req("GET", "/health")
            self.assertEqual(st_h, 200)
            self.assertEqual(json.loads(raw_h)["online_count"], 3)

            st_m, _, raw_m = _gw_req("GET", "/v1/models")
            self.assertEqual(st_m, 200)
            ids = {x["id"] for x in json.loads(raw_m)["data"]}
            self.assertEqual(ids, {"qwen4-35b", "qwen2.5-7b"})

            # 2. 按 model 精准路由到 G4 vs T4
            st_1, _, raw_1 = _gw_req("POST", "/v1/chat/completions", {"model": "qwen4-35b", "messages": []})
            self.assertEqual(st_1, 200)
            self.assertEqual(json.loads(raw_1)["backend"], "g4-heavy")

            # 3. 同名模型自动轮询负载均衡（b2 -> b3）
            st_2, _, raw_2 = _gw_req("POST", "/v1/chat/completions", {"model": "qwen2.5-7b", "messages": []})
            st_3, _, raw_3 = _gw_req("POST", "/v1/chat/completions", {"model": "qwen2.5-7b", "messages": []})
            self.assertEqual(st_2, 200)
            self.assertEqual(st_3, 200)
            self.assertEqual({json.loads(raw_2)["backend"], json.loads(raw_3)["backend"]}, {"t4-light", "t4-light-2"})

            # 4. SSE 流式响应零缓冲透传
            st_s, hdrs_s, raw_s = _gw_req("POST", "/v1/chat/completions", {"model": "qwen4-35b", "stream": True})
            self.assertEqual(st_s, 200)
            self.assertIn("text/event-stream", hdrs_s.get("Content-Type", ""))
            self.assertIn(b'"backend":"g4-heavy"', raw_s)
            self.assertIn(b"data: [DONE]", raw_s)

            # 5. 不存在的模型返回 404 并列出当前可用模型
            st_nf, _, raw_nf = _gw_req("POST", "/v1/chat/completions", {"model": "unknown-999b"})
            self.assertEqual(st_nf, 404)
            nf_obj = json.loads(raw_nf)
            self.assertIn("qwen4-35b", nf_obj["error"]["available_models"])
        finally:
            gw.stop()
            for s in (b1, b2, b3):
                s.shutdown()
                s.server_close()

    def test_hetero_machines_config_validation_and_plan_freezing(self):
        """异构多机配置：G4 跑 Qwen4 + T4 跑 7B GGUF + 第 3 台仅保活不部署，分别校验兼容性并冻结专属 specs 与内部端口。"""
        m_big = dict(server.model_catalog.BUILTIN_BY_ID["qwen4-35b-a3b-iq3-xxs-v3"])
        m_small = {
            "id": "hf:demo/qwen2.5-7b-gguf:qwen2.5-7b-q4_k_m.gguf",
            "name": "Qwen2.5-7B-Q4_K_M",
            "model_id": "qwen2.5-7b-q4",
            "source": "hf",
            "repo": "demo/qwen2.5-7b-gguf",
            "file": "qwen2.5-7b-q4_k_m.gguf",
            "format": "gguf",
            "engine": "llama.cpp",
            "size_bytes": int(4.5 * (1024 ** 3)),
            "size_gb": 4.5,
            "min_vram_gb": 8,
            "compatible_gpus": ["g4", "h100", "a100", "a100_std", "l4", "t4"],
        }
        fake_scan = {"available": True, "stale": False, "files": [], "checked_at": "12:00:00", "error": ""}
        server.model_catalog._put_cached_hf_asset_meta(
            "demo/qwen2.5-7b-gguf", "qwen2.5-7b-q4_k_m.gguf", int(4.5 * (1024 ** 3)), ""
        )

        # 1. 不兼容组合（把 68G 大模型塞给 T4 16G）必须返回 400 明确指出是哪台机器
        with mock.patch.object(server.model_catalog, "scan_drive_files", return_value=fake_scan):
            st_bad, _, raw_bad = self.request(
                "POST",
                "/api/config",
                body=json.dumps({
                    "machines": [
                        {"slot_id": 1, "label": "机器 #1", "gpuPool": ["g4"], "selectedModel": m_big, "keepaliveOnly": False},
                        {"slot_id": 2, "label": "机器 #2", "gpuPool": ["t4"], "selectedModel": m_big, "keepaliveOnly": False},
                    ]
                }),
                headers={"Content-Type": "application/json"},
            )
        self.assertEqual(st_bad, 400)
        self.assertIn("机器 #2", json.loads(raw_bad.decode("utf-8"))["msg"])

        # 2. 合法异构 3 台（多账号 1 号 1 机：G4 大模型 + T4 小模型 + A100 仅保活）保存成功并冻结各自 specs_by_gpu 与 internalPort
        server.account_pool.add_account(self.private_dir, label="账号 #2")
        server.account_pool.add_account(self.private_dir, label="账号 #3")
        with mock.patch.object(server.model_catalog, "scan_drive_files", return_value=fake_scan):
            st_ok, _, raw_ok = self.request(
                "POST",
                "/api/config",
                body=json.dumps({
                    "machines": [
                        {"slot_id": 1, "label": "机器 #1", "accountId": "default", "gpuPool": ["g4"], "selectedModel": m_big, "keepaliveOnly": False},
                        {"slot_id": 2, "label": "机器 #2", "accountId": "acct-2", "gpuPool": ["t4", "l4"], "selectedModel": m_small, "keepaliveOnly": False},
                        {"slot_id": 3, "label": "机器 #3", "accountId": "acct-3", "gpuPool": ["a100"], "selectedModel": None, "keepaliveOnly": True},
                    ]
                }),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(st_ok, 200)
            saved_cfg = json.loads(raw_ok.decode("utf-8"))["config"]
            self.assertEqual(saved_cfg["targetMachines"], 3)
            self.assertEqual(len(saved_cfg["machines"]), 3)
            self.assertTrue(saved_cfg["machines"][2]["keepaliveOnly"])

            plan = server.save_active_deploy_plan(saved_cfg)
        self.assertEqual(plan["schema_version"], 2)
        self.assertEqual(len(plan["machines"]), 3)
        self.assertEqual(plan["machines"][0]["internalPort"], 18101)
        self.assertEqual(plan["machines"][1]["internalPort"], 18102)
        self.assertEqual(plan["machines"][2]["internalPort"], 18103)
        self.assertIn("g4", plan["machines"][0]["specs_by_gpu"])
        self.assertIn("t4", plan["machines"][1]["specs_by_gpu"])
        self.assertEqual(plan["machines"][2]["specs_by_gpu"], {})

    def test_frontend_html_multi_machine_fleet_and_always_accessible_orb(self):
        """验证前端多机添加工作台（+ 添加机器、异构卡片、统一路由标识）与随时可唤起的悬浮灵动岛钩子齐全。"""
        html = (Path(__file__).resolve().parent.parent / "web" / "index.html").read_text(encoding="utf-8")
        for token in (
            "machineFleetCard",
            "btnAddMachineSlot",
            "fleetAddHint",
            "machineFleetGrid",
            "topPillGateway",
            "addMachineSlot",
            "switchActiveMachine",
            "toggleMachineKeepaliveOnly",
            "btnTopStatusOrb",
            "hasAutoOrbActivity",
            "orbPinned",
            "startReadyMachines",
            "startSingleMachineSlot",
            "单独申请此台",
            "停止此台",
            "start_slot",
            "stop_slot",
            "pause_slot",
        ):
            self.assertIn(token, html, f"前端缺少多机工作台或灵动岛关键钩子：{token}")

    def test_independent_slot_incremental_and_concurrent_lifecycle(self):
        """端到端验证：先独立申请机器 #1 -> 运行中再独立申请机器 #2 -> 批量启动剩余 #3 -> 仅停止 #1 不影响 #2/#3 -> 热更新网关路由。"""
        m_big = dict(server.model_catalog.BUILTIN_BY_ID["qwen4-35b-a3b-iq3-xxs-v3"])
        m_small = {
            "id": "hf:demo/qwen2.5-7b-gguf:qwen2.5-7b-q4_k_m.gguf",
            "name": "Qwen2.5-7B-Q4_K_M",
            "model_id": "qwen2.5-7b-q4",
            "source": "hf",
            "repo": "demo/qwen2.5-7b-gguf",
            "file": "qwen2.5-7b-q4_k_m.gguf",
            "format": "gguf",
            "engine": "llama.cpp",
            "size_bytes": int(4.5 * (1024 ** 3)),
            "size_gb": 4.5,
            "min_vram_gb": 8,
            "compatible_gpus": ["g4", "h100", "a100", "a100_std", "l4", "t4"],
        }
        server.model_catalog._put_cached_hf_asset_meta(
            "demo/qwen2.5-7b-gguf", "qwen2.5-7b-q4_k_m.gguf", int(4.5 * (1024 ** 3)), ""
        )
        worker_stub = self.root / "scripts" / "ninfer" / "slot_worker.py"
        worker_stub.parent.mkdir(parents=True, exist_ok=True)
        worker_stub.write_text("#!/usr/bin/env python3\n", encoding="utf-8")

        fake_scan = {"available": True, "stale": False, "files": [], "checked_at": "18:00:00", "error": ""}
        fake_usage = {"known": True, "balance": 500.0, "rate": 0.0, "assignments": 0, "checked_at": "18:00:00", "error": "", "consecutive_failures": 0}
        fake_cloud = {"known": True, "items": [], "names": [], "checked_at": "18:00:00", "error": "", "consecutive_failures": 0}
        alive_pids = set()
        next_pid = [31001]

        def _fake_popen(cmd, **kwargs):
            p = next_pid[0]
            next_pid[0] += 1
            alive_pids.add(p)
            return mock.Mock(pid=p)

        def _fake_killpg(pgid, sig):
            alive_pids.discard(pgid)

        def _fake_kill(pid_val, sig):
            alive_pids.discard(pid_val)

        with mock.patch.object(server.model_catalog, "scan_drive_files", return_value=fake_scan), \
             mock.patch.object(server, "get_colab_usage", return_value=fake_usage), \
             mock.patch.object(server, "get_cloud_sessions", return_value=fake_cloud), \
             mock.patch.object(server, "ensure_unified_gateway", return_value=(True, "")), \
             mock.patch.object(server, "_is_pid_alive", side_effect=lambda pv: pv in alive_pids), \
             mock.patch.object(server.subprocess, "Popen", side_effect=_fake_popen), \
             mock.patch.object(server.os, "getpgid", side_effect=lambda pv: pv), \
             mock.patch.object(server.os, "killpg", side_effect=_fake_killpg), \
             mock.patch.object(server.os, "kill", side_effect=_fake_kill):

            # 1. 先单独启动机器 #1（G4 跑 Qwen4）
            st1, _, raw1 = self.request(
                "POST",
                "/api/action",
                body=json.dumps({
                    "action": "start_slot",
                    "slot_id": 1,
                    "slot_config": {"slot_id": 1, "label": "机器 #1", "gpuPool": ["g4"], "selectedModel": m_big, "keepaliveOnly": False},
                }),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(st1, 200)
            self.assertTrue(json.loads(raw1.decode("utf-8"))["ok"])
            self.assertEqual(sorted(server.list_active_slot_workers().keys()), [1])

            # 重复启动已在运行的机器 #1 返回 409
            st1_dup, _, _ = self.request(
                "POST",
                "/api/action",
                body=json.dumps({"action": "start_slot", "slot_id": 1}),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(st1_dup, 409)

            # 2. 机器 #1 正在运行时，用独立账号 acct-2 启动机器 #2（T4 跑 7B）—— 绝不拦截、不中断 #1
            server.account_pool.add_account(self.private_dir, label="账号 #2")
            server.account_pool.add_account(self.private_dir, label="账号 #3")
            with mock.patch.object(server, "get_account_usage", return_value={"known": True, "balance": 100.0, "rate": 0.0, "assignments": 0, "error": ""}), \
                 mock.patch.object(server, "get_account_cloud_sessions", return_value={"known": True, "items": [], "error": ""}):
                st2, _, raw2 = self.request(
                    "POST",
                    "/api/action",
                    body=json.dumps({
                        "action": "start_slot",
                        "slot_id": 2,
                        "slot_config": {"slot_id": 2, "label": "机器 #2", "accountId": "acct-2", "gpuPool": ["t4", "l4"], "selectedModel": m_small, "keepaliveOnly": False},
                    }),
                    headers={"Content-Type": "application/json"},
                )
                self.assertEqual(st2, 200)
                self.assertTrue(json.loads(raw2.decode("utf-8"))["ok"])
                self.assertEqual(sorted(server.list_active_slot_workers().keys()), [1, 2])

                # 校验统一网关路由表已热更新包含 #1(18101) 和 #2(18102)
                routes_12 = server.build_gateway_routes()
                self.assertEqual({r["internal_port"] for r in routes_12}, {18101, 18102})

                # 3. 批量同时启动 [1, 2, 3]：应自动跳过运行中的 #1/#2，只启动待命的 #3（仅保活，绑定 acct-3）
                cfg_3 = {
                    "machines": [
                        {"slot_id": 1, "label": "机器 #1", "accountId": "default", "gpuPool": ["g4"], "selectedModel": m_big, "keepaliveOnly": False},
                        {"slot_id": 2, "label": "机器 #2", "accountId": "acct-2", "gpuPool": ["t4", "l4"], "selectedModel": m_small, "keepaliveOnly": False},
                        {"slot_id": 3, "label": "机器 #3", "accountId": "acct-3", "gpuPool": ["h100"], "selectedModel": None, "keepaliveOnly": True},
                    ]
                }
                st_batch, _, raw_batch = self.request(
                    "POST",
                    "/api/action",
                    body=json.dumps({"action": "start_slots", "slot_ids": [1, 2, 3], "config": cfg_3}),
                    headers={"Content-Type": "application/json"},
                )
                self.assertEqual(st_batch, 200)
                batch_obj = json.loads(raw_batch.decode("utf-8"))
                self.assertEqual(batch_obj["started"], [3])
            self.assertEqual(batch_obj["skipped"], [1, 2])
            self.assertEqual(sorted(server.list_active_slot_workers().keys()), [1, 2, 3])

            # 4. 仅暂停 #2、仅停止 #1 —— #2 与 #3 继续保持活跃，网关路由自动剔除 #1 仅保留 #2
            st_p2, _, _ = self.request(
                "POST",
                "/api/action",
                body=json.dumps({"action": "pause_slot", "slot_id": 2}),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(st_p2, 200)
            self.assertTrue((self.private_dir / "slot-2.paused").is_file())

            st_stop1, _, raw_stop1 = self.request(
                "POST",
                "/api/action",
                body=json.dumps({"action": "stop_slot", "slot_id": 1}),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(st_stop1, 200)
            self.assertTrue(json.loads(raw_stop1.decode("utf-8"))["ok"])
            self.assertEqual(sorted(server.list_active_slot_workers().keys()), [2, 3])
            routes_after = server.build_gateway_routes()
            self.assertEqual([r["slot_id"] for r in routes_after], [2])

    def test_ui_plan_a_drawer_slim_header_and_mobile_navigation_hooks(self):
        """方案 A 极简主舞台 + 滑出配置抽屉 + 手机端原生底部 4-Tab 栏前端守卫。"""
        html = (Path(__file__).resolve().parent.parent / "web" / "index.html").read_text(encoding="utf-8")
        for token in (
            "topStatusPills",
            "topPillColab",
            "topPillDrive",
            "topPillGateway",
            "btnTopMore",
            "topMoreMenu",
            "clusterCommandBar",
            "sharedResourcesCard",
            "configDrawerBackdrop",
            "configDrawerPanel",
            "configDrawerTabs",
            "btnDrawerTabModel",
            "btnDrawerTabGpu",
            "btnDrawerSaveDone",
            "btnDrawerSaveAndStart",
            "openConfigDrawer",
            "closeConfigDrawer",
            "setConfigDrawerTab",
            "syncTopStatusPills",
            "mobileStatusRibbon",
            "mobileBottomNav",
            "btnMobileAddMachine",
            "setMobileTab",
            "env(safe-area-inset-bottom",
            "配置",
        ):
            self.assertIn(token, html, f"前端缺少 UI 方案 A 或手机端适配关键元素：{token}")

    def test_ocr_review_security_and_correctness_regressions(self):
        """OCR 委托审查全部关键高危修复回归：网关鉴权/路径/模糊匹配/chunked、深拷贝隔离、死槽剔除、前端唯一导航与合法传参。"""
        # 1. 前端 <nav id="mobileBottomNav"> 必须严格只出现 1 次且不得出现错误参数 openSetupModal("colab"/"drive")
        html = (Path(__file__).resolve().parent.parent / "web" / "index.html").read_text(encoding="utf-8")
        self.assertEqual(html.count('id="mobileBottomNav"'), 1, "mobileBottomNav 不应重复出现")
        self.assertNotIn('openSetupModal("colab")', html)
        self.assertNotIn('openSetupModal("drive")', html)
        self.assertIn('openSetupModal("setupPaneColab")', html)
        self.assertIn('openSetupModal("setupPaneDrive")', html)

        # 2. _clone_config_dict 必须深拷贝嵌套 machines，互不污染
        orig = {
            "gpuPool": ["g4"],
            "machines": [{"slot_id": 1, "gpuPool": ["g4"], "selectedModel": {"id": "m1", "name": "M1"}}],
        }
        cloned = server._clone_config_dict(orig)
        cloned["machines"][0]["gpuPool"].append("a100")
        cloned["machines"][0]["selectedModel"]["name"] = "MUTATED"
        self.assertEqual(orig["machines"][0]["gpuPool"], ["g4"])
        self.assertEqual(orig["machines"][0]["selectedModel"]["name"], "M1")

        # 3. 统一网关安全与边界：启用 api_token 后拒绝无认证请求、拒绝非 /v1/ 路径、拒绝 1~2 字符模糊误匹配、忽略非在线槽位
        routes_holder = [
            {"slot_id": 1, "model_id": "alpha-7b", "model_name": "Alpha 7B", "host": "127.0.0.1", "internal_port": 18191, "state": "online"},
            {"slot_id": 2, "model_id": "beta-14b", "model_name": "Beta 14B", "host": "127.0.0.1", "internal_port": 18192, "state": "acquiring"},
        ]
        gw = server.gateway.UnifiedModelGateway(lambda: list(routes_holder), bind_host="127.0.0.1", port=0, api_token="secret-tok-123")
        ok, err = gw.start()
        self.assertTrue(ok, err)
        try:
            gw_port = gw._server.server_address[1]
            # 1 字符模糊匹配不得命中 alpha-7b
            chosen_short, _ = gw.select_route("a")
            self.assertIsNone(chosen_short)
            # acquiring 状态槽位不得被 select_route 选中
            chosen_acq, _ = gw.select_route("beta-14b")
            self.assertIsNone(chosen_acq)
            # 无认证请求 /v1/models 应返回 401
            conn = http.client.HTTPConnection("127.0.0.1", gw_port, timeout=3)
            conn.request("GET", "/v1/models")
            r1 = conn.getresponse()
            r1.read()
            conn.close()
            self.assertEqual(r1.status, 401)
            # POST 非 /v1/ 路径应直接 404 拒绝
            conn = http.client.HTTPConnection("127.0.0.1", gw_port, timeout=3)
            conn.request("POST", "/admin/shutdown", body=b"{}", headers={"Authorization": "Bearer secret-tok-123", "Content-Type": "application/json"})
            r2 = conn.getresponse()
            r2.read()
            conn.close()
            self.assertEqual(r2.status, 404)
        finally:
            gw.stop()

        # 4. 死进程残留 state="online" 不得进入 build_gateway_routes，且 read_cluster_slots 应归零为 stopped
        (self.private_dir / "slot-1.status.json").write_text(
            json.dumps({"slot_id": 1, "state": "online", "model_id": "dead-m", "internal_port": 18101, "session": "g4-ninfer"}),
            encoding="utf-8",
        )
        (self.private_dir / "slot-1.pid").unlink(missing_ok=True)
        self.assertEqual(server.build_gateway_routes(), [])

        # 5. start_slot 传入非法 driveModelsDir 时返回 400 且不污染落盘配置
        st_bad, _, raw_bad = self.request(
            "POST",
            "/api/action",
            body=json.dumps({"action": "start_slot", "slot_id": 1, "config": {"driveModelsDir": "../evil"}}),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(st_bad, 400)
        self.assertFalse(json.loads(raw_bad.decode("utf-8"))["ok"])

        # 6. slot_worker 信号处理器不含 proc_lock 锁争抢且 daily-window.sh cmd_start 已对齐 1..5
        sw_src = (Path(__file__).resolve().parent.parent / "scripts" / "ninfer" / "slot_worker.py").read_text(encoding="utf-8")
        self.assertNotIn("with self.proc_lock", sw_src)
        self.assertIn("preserve_circuit", sw_src)
        dw_src = (Path(__file__).resolve().parent.parent / "scripts" / "ninfer" / "daily-window.sh").read_text(encoding="utf-8")
        self.assertIn('[[ "$target_machines" =~ ^[1-5]$ ]]', dw_src)

    def test_setup_wizard_drive_guide_realtime_clocks_and_rounded_balance(self):
        """验证向导式 3 步配置、Drive 保姆级接入引导、全站秒级实时时钟与整数四舍五入余额。"""
        html = (Path(__file__).resolve().parent.parent / "web" / "index.html").read_text(encoding="utf-8")
        for token in (
            "wizard-stepper",
            "wizStepBtn1",
            "wizStepBtn2",
            "wizStepBtn3",
            "setupDriveDecisionCards",
            "btnWizardPrev",
            "btnWizardNext",
            "btnWizardSkip",
            "btnWizardFinish",
            "wizardFinalSummary",
            "updateWizardNavUi",
            "btnSetupDriveQuickStart",
            "setupDriveQuickUrlBox",
            "setupDriveQuickCodeInput",
            "btnSetupDriveQuickFinish",
            "setupDriveAdvancedDetails",
            "/api/setup/drive/quick/start",
            "/api/setup/drive/quick/status",
            "/api/setup/drive/quick/finish",
            'data-copy-cmd=\'rclone authorize "drive"\'',
            "formatRoundedCu",
            "getLiveUsedSeconds",
            "updateRealtimeClocks",
            "usedSecondsSyncedAt",
            'data-mc-since="',
        ):
            self.assertIn(token, html, f"前端缺少向导/实时时钟/四舍五入余额关键标记：{token}")
        # 确保余额展示不再残留未四舍五入的小数写法
        self.assertNotIn("Number(App.usage.balance).toFixed(1)", html)
        self.assertNotIn("Number(c.balance).toFixed(1)", html)

    def test_setup_drive_quick_auth_local_and_remote_replay(self):
        """端到端测试后端托管 rclone 一键网页授权：支持远程粘贴回调回放、防错 state 校验与本机自动回调。"""
        import stat
        import urllib.request

        fake_rclone = Path(self.tmp.name) / "fake-rclone"
        fake_rclone.write_text(
            "#!/usr/bin/env python3\n"
            "import http.server, json, sys, urllib.parse\n"
            "STATE = 'TEST_STATE_QUICK_999'\n"
            "received = {'done': False}\n"
            "class H(http.server.BaseHTTPRequestHandler):\n"
            "    def log_message(self, *a): pass\n"
            "    def do_GET(self):\n"
            "        u = urllib.parse.urlparse(self.path)\n"
            "        if u.path == '/auth':\n"
            "            self.send_response(307)\n"
            "            self.send_header('Location', f'https://accounts.google.com/o/oauth2/auth?state={STATE}&client_id=202264815644.apps.googleusercontent.com&scope=https%3A%2F%2Fwww.googleapis.com%2Fauth%2Fdrive')\n"
            "            self.end_headers()\n"
            "            return\n"
            "        qs = urllib.parse.parse_qs(u.query)\n"
            "        if (qs.get('state') or [''])[0] == STATE and (qs.get('code') or [''])[0]:\n"
            "            self.send_response(200)\n"
            "            self.end_headers()\n"
            "            self.wfile.write(b'Success!')\n"
            "            received['done'] = True\n"
            "            return\n"
            "        self.send_response(400)\n"
            "        self.end_headers()\n"
            "srv = http.server.HTTPServer(('127.0.0.1', 0), H)\n"
            "port = srv.server_address[1]\n"
            "print(f'NOTICE: Please go to the following link: http://127.0.0.1:{port}/auth?state={STATE}', file=sys.stderr, flush=True)\n"
            "while not received['done']:\n"
            "    srv.handle_request()\n"
            "srv.server_close()\n"
            "print('Paste the following into your remote machine --->', flush=True)\n"
            "print(json.dumps({'access_token': 'ya29.fake_access', 'refresh_token': '1//fake_refresh', 'token_type': 'Bearer', 'expiry': '2099-01-01T00:00:00Z'}), flush=True)\n"
            "print('<---End paste', flush=True)\n",
            encoding="utf-8",
        )
        os.chmod(fake_rclone, 0o755)

        fake_scan = {
            "available": True,
            "stale": False,
            "files": [{"name": "demo.gguf", "kind": "weight"}],
            "quota": {"known": True, "free_text": "1.2 TB"},
            "error": "",
        }

        with mock.patch.object(server.shutil, "which", return_value=str(fake_rclone)), \
             mock.patch.object(server.model_catalog, "scan_drive_files", return_value=fake_scan):
            # 1) 远程场景：start → 错误 state 拦截 → 正确回调 URL 回放落盘
            st, _, raw = self.request(
                "POST",
                "/api/setup/drive/quick/start",
                body=json.dumps({"drive_dir": "LLM_Models"}),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(st, 200, raw.decode("utf-8", "ignore"))
            started = json.loads(raw.decode("utf-8"))
            self.assertTrue(started["ok"])
            self.assertTrue(started["auth_url"].startswith("https://accounts.google.com/"))
            sid = started["session_id"]

            # 校验空 session_id 绝不能绕过校验（防跨页误操作/状态泄漏）
            st_empty_s, _, raw_empty_s = self.request("GET", "/api/setup/drive/quick/status")
            self.assertEqual(st_empty_s, 200)
            self.assertEqual(json.loads(raw_empty_s.decode("utf-8"))["status"], "idle")
            st_empty_f, _, raw_empty_f = self.request(
                "POST",
                "/api/setup/drive/quick/finish",
                body=json.dumps({"session_id": "", "code": "4/0A_DEMO_CODE"}),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(st_empty_f, 400)
            self.assertIn("缺少授权会话标识", json.loads(raw_empty_f.decode("utf-8"))["msg"])

            # 校验 state 不匹配必须拒绝
            st_mismatch, _, raw_mismatch = self.request(
                "POST",
                "/api/setup/drive/quick/finish",
                body=json.dumps({
                    "session_id": sid,
                    "code": "http://127.0.0.1:53682/?state=WRONG_STATE&code=4/0A_DEMO_CODE",
                }),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(st_mismatch, 400)
            self.assertIn("不匹配", json.loads(raw_mismatch.decode("utf-8"))["msg"])

            # 正确远程回调 URL 回放完成
            st_fin, _, raw_fin = self.request(
                "POST",
                "/api/setup/drive/quick/finish",
                body=json.dumps({
                    "session_id": sid,
                    "code": "http://127.0.0.1:53682/?state=TEST_STATE_QUICK_999&code=4/0A_DEMO_CODE",
                }),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(st_fin, 200, raw_fin.decode("utf-8", "ignore"))
            fin = json.loads(raw_fin.decode("utf-8"))
            self.assertTrue(fin["ok"])
            self.assertTrue(fin["verified"])

            conf_path = server.PRIVATE_DIR / "credentials" / "rclone.conf"
            self.assertTrue(conf_path.is_file())
            self.assertEqual(stat.S_IMODE(conf_path.stat().st_mode), 0o600)
            conf_text = conf_path.read_text(encoding="utf-8")
            self.assertIn("[gdrive]", conf_text)
            self.assertIn("ya29.fake_access", conf_text)
            self.assertNotIn("client_id =", conf_text)

            # 2) 本机自动回调场景：start → 直接向本地监听端口发回调 → 轮询 /status 自动变 succeeded
            conf_path.unlink()
            st2, _, raw2 = self.request(
                "POST",
                "/api/setup/drive/quick/start",
                body=json.dumps({}),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(st2, 200)
            started2 = json.loads(raw2.decode("utf-8"))
            sid2 = started2["session_id"]
            cb_port = int(started2["local_callback_port"])
            with urllib.request.urlopen(f"http://127.0.0.1:{cb_port}/?state=TEST_STATE_QUICK_999&code=4/0A_AUTO", timeout=5) as r:
                self.assertEqual(r.status, 200)

            auto_status = None
            for _ in range(30):
                st_q, _, raw_q = self.request("GET", f"/api/setup/drive/quick/status?session_id={sid2}")
                self.assertEqual(st_q, 200)
                auto_status = json.loads(raw_q.decode("utf-8"))
                if auto_status.get("status") == "succeeded":
                    break
                time.sleep(0.1)
            self.assertIsNotNone(auto_status)
            self.assertEqual(auto_status["status"], "succeeded")
            self.assertTrue(conf_path.is_file())

            # 3) 启动一键授权后改用高级粘贴保存，必须立即清理挂起子进程与会话
            st3, _, raw3 = self.request(
                "POST",
                "/api/setup/drive/quick/start",
                body=json.dumps({}),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(st3, 200)
            sid3 = json.loads(raw3.decode("utf-8"))["session_id"]
            active_proc = server._DRIVE_QUICK_AUTH_SESSION["proc"]
            st_save, _, raw_save = self.request(
                "POST",
                "/api/setup/drive/save",
                body=json.dumps({
                    "token_json": json.dumps({"access_token": "ya29.manual", "refresh_token": "1//manual"}),
                    "drive_dir": "LLM_Models",
                }),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(st_save, 200, raw_save.decode("utf-8", "ignore"))
            self.assertIsNotNone(active_proc.poll())
            st_after, _, raw_after = self.request("GET", f"/api/setup/drive/quick/status?session_id={sid3}")
            self.assertEqual(st_after, 200)
            self.assertEqual(json.loads(raw_after.decode("utf-8"))["status"], "idle")

            # 4) 并发双请求 quick/start 串行化，最终只保留 1 个活跃进程且前一个已终止无孤儿进程
            res_list = []
            def _do_start():
                s, _, b = self.request(
                    "POST",
                    "/api/setup/drive/quick/start",
                    body=json.dumps({}),
                    headers={"Content-Type": "application/json"},
                )
                res_list.append((s, json.loads(b.decode("utf-8"))))
            t1 = threading.Thread(target=_do_start)
            t2 = threading.Thread(target=_do_start)
            t1.start()
            t2.start()
            t1.join(timeout=10)
            t2.join(timeout=10)
            self.assertEqual(len(res_list), 2)
            self.assertTrue(all(s == 200 and d["ok"] for s, d in res_list))
            self.assertNotEqual(res_list[0][1]["session_id"], res_list[1][1]["session_id"])
            # 清理最后一个测试进程
            server._cancel_active_drive_quick_session()

    def test_drive_scan_concurrent_nonblocking_poll_does_not_abort_sync_save(self):
        """回归验证：同步 force=True 云盘扫描期间并发 /api/status 非阻塞轮询绝不会顶废代际号导致误报失败。"""
        mc = server.model_catalog
        (self.cred_dir / "rclone.conf").write_text(
            '[gdrive]\ntype = drive\ntoken = {"access_token":"tok"}\n',
            encoding="utf-8",
        )
        started = threading.Event()
        proceed = threading.Event()

        def fake_run(cmd, **kw):
            started.set()
            proceed.wait(timeout=3)
            return mock.Mock(returncode=0, stdout=json.dumps([{"Name": "m.gguf", "Size": 1024, "IsDir": False}]), stderr="")

        with mock.patch.object(mc.shutil, "which", return_value="/usr/bin/rclone"), \
             mock.patch.object(mc.subprocess, "run", side_effect=fake_run), \
             mock.patch.object(mc, "probe_drive_quota", return_value={"known": True, "free_text": "29.91 TiB"}):
            server._reset_drive_cache_state()
            box = {}
            t = threading.Thread(target=lambda: box.setdefault("scan", mc.scan_drive_files(self.private_dir, force=True)))
            t.start()
            self.assertTrue(started.wait(timeout=3))
            # 模拟同步扫描期间前端 /api/status 触发的非阻塞轮询
            mc.scan_drive_files(self.private_dir, force=False, nonblocking=True)
            proceed.set()
            t.join(timeout=5)
            scan = box["scan"]
            self.assertTrue(scan["available"], f"同步扫描不应被并发轮询顶废：{scan}")
            self.assertFalse(scan["stale"])
            self.assertEqual(scan["quota"]["free_text"], "29.91 TiB")

    def test_reverse_proxy_same_origin_v1_gateway_and_no_port_endpoint(self):
        """回归验证：HTTPS 反代域名展示无 :18080 入口，且控制台端口原生透传 /v1/*（带 API_TOKEN 鉴权与流式输出）。"""
        (self.cred_dir / "ninfer.env").unlink(missing_ok=True)
        with server._FILE_CACHE_LOCK:
            server._ENV_KV_CACHE.clear()
        ep_https = server.resolve_endpoint_info(request_host="colab.example.com", request_proto="https")
        self.assertEqual(ep_https["base_url"], "https://colab.example.com")
        self.assertNotIn(":18080", ep_https["base_url"])

        ep_https_custom = server.resolve_endpoint_info(request_host="colab.example.com:8443", request_proto="https")
        self.assertEqual(ep_https_custom["base_url"], "https://colab.example.com:8443")

        ep_https_443 = server.resolve_endpoint_info(request_host="colab.example.com:443", request_proto="https")
        self.assertEqual(ep_https_443["base_url"], "https://colab.example.com")

        ep_local = server.resolve_endpoint_info(request_host="127.0.0.1:18888", request_proto="http")
        self.assertEqual(ep_local["base_url"], "http://127.0.0.1:18080")

        # 验证 _resolve_gateway_api_token 正确读取 ninfer.env 与 local-api.token（修补密钥源脱节）
        (self.cred_dir / "local-api.token").write_text("sk-local-auto\n", encoding="utf-8")
        self.assertEqual(server._resolve_gateway_api_token(), "sk-local-auto")
        (self.cred_dir / "ninfer.env").write_text("API_TOKEN=sk-from-ninfer\n", encoding="utf-8")
        with server._FILE_CACHE_LOCK:
            server._ENV_KV_CACHE.clear()
        self.assertEqual(server._resolve_gateway_api_token(), "sk-from-ninfer")
        (self.cred_dir / "ninfer.env").unlink()
        (self.cred_dir / "local-api.token").unlink()
        with server._FILE_CACHE_LOCK:
            server._ENV_KV_CACHE.clear()

        # 真实起一个模拟内部网关，验证控制台同端口 /v1/* 透传与鉴权
        import http.server as _hs
        class _DummyGw(_hs.BaseHTTPRequestHandler):
            def log_message(self, *a): pass
            def do_GET(self):
                raw = json.dumps({"object": "list", "data": [{"id": "demo-qwen"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                _ = self.rfile.read(n) if n else b""
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n')
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        gw_srv = _hs.HTTPServer(("127.0.0.1", 0), _DummyGw)
        gw_port = gw_srv.server_address[1]
        gw_thread = threading.Thread(target=gw_srv.serve_forever, daemon=True)
        gw_thread.start()
        try:
            # 0) 公网已开 CONSOLE_AUTH_TOKEN 但未配置任何 API_TOKEN 时，必须 Fail-Closed 拒绝匿名访问（401）
            with mock.patch.object(server, "_resolve_local_llm_port", return_value=gw_port), \
                 mock.patch.object(server, "_resolve_gateway_api_token", return_value=""), \
                 mock.patch.object(server, "CONSOLE_AUTH_TOKEN", "console-admin-tok"):
                st_fc, _, raw_fc = self.request("GET", "/v1/models")
                self.assertEqual(st_fc, 401)
                self.assertIn("尚未配置推理 API_TOKEN", raw_fc.decode("utf-8", "ignore"))

            with mock.patch.object(server, "_resolve_local_llm_port", return_value=gw_port), \
                 mock.patch.object(server, "_resolve_gateway_api_token", return_value="sk-proxy-secret"), \
                 mock.patch.object(server, "CONSOLE_AUTH_TOKEN", "console-admin-tok"):
                # 1) 缺推理令牌必须 401
                st401, _, _ = self.request("GET", "/v1/models")
                self.assertEqual(st401, 401)
                # 2) 原文与 URL 编码/双层编码路径穿越必须全部 404
                for bad_path in ("/v1/../etc/passwd", "/v1/%2e%2e/health", "/v1/%252e%252e/health", "/v1/foo%5cbar"):
                    st404, _, _ = self.request("GET", bad_path, headers={"Authorization": "Bearer sk-proxy-secret"})
                    self.assertEqual(st404, 404, f"应拦截非法路径 {bad_path}")
                # 3) OPTIONS 预检放行 204
                st_opt, _, _ = self.request("OPTIONS", "/v1/chat/completions")
                self.assertEqual(st_opt, 204)
                # 4) 并发信号量占满时立刻返回 503 保护控制台管理线程
                zero_sem = threading.BoundedSemaphore(1)
                zero_sem.acquire()
                with mock.patch.object(server, "_V1_PROXY_SEM", zero_sem):
                    st503, _, _ = self.request("GET", "/v1/models", headers={"Authorization": "Bearer sk-proxy-secret"})
                    self.assertEqual(st503, 503)
                # 5) 带正确推理 Bearer 令牌成功透传 GET /v1/models 与 POST SSE
                st_m, _, raw_m = self.request("GET", "/v1/models", headers={"Authorization": "Bearer sk-proxy-secret"})
                self.assertEqual(st_m, 200)
                self.assertEqual(json.loads(raw_m.decode("utf-8"))["data"][0]["id"], "demo-qwen")

                st_c, _, raw_c = self.request(
                    "POST",
                    "/v1/chat/completions",
                    body=json.dumps({"model": "demo-qwen", "stream": True, "messages": [{"role": "user", "content": "hi"}]}),
                    headers={"Authorization": "Bearer sk-proxy-secret", "Content-Type": "application/json"},
                )
                self.assertEqual(st_c, 200)
                self.assertIn(b"data: [DONE]", raw_c)
        finally:
            gw_srv.shutdown()
            gw_srv.server_close()

    def test_keepalive_started_at_slot_online_since_and_standalone_round_usage(self):
        """回归：跨机接管仅开独立保活时，精准解析保活起点 started_at、槽位 online_since 与估算消耗，停机时归零。"""
        from datetime import datetime, timedelta

        now_dt = datetime.now().replace(microsecond=0)
        old_start = (now_dt - timedelta(hours=3)).strftime("%Y-%m-%d %H:%M:%S")
        cur_start_dt = now_dt - timedelta(minutes=6, seconds=15)
        cur_start = cur_start_dt.strftime("%Y-%m-%d %H:%M:%S")
        cur_beat = (now_dt - timedelta(seconds=10)).strftime("%Y-%m-%d %H:%M:%S")
        expected_ts = int(cur_start_dt.timestamp())

        ka_log = server.LOG_DIR / "keepalive-g4-ninfer.log"
        ka_log.write_text(
            f"{old_start} START 旧轮保活启动\n"
            f"{cur_start} START 双保险真保活启动（内核每 120s + 轻量 Torch 每 300s）\n"
            f"{cur_beat} ALIVE 第 1 次双保险真保活在线（mode=dual kernel=OK torch=skip_low_vram free=1.0G health=200 rtt=24ms）\n",
            encoding="utf-8",
        )
        ka_status = server.PRIVATE_DIR / "keepalive-g4-ninfer.status"
        ka_status.write_text(
            f"ALIVE {cur_beat} 第 1 次双保险真保活在线（mode=dual kernel=OK torch=skip_low_vram free=1.0G health=200 uptime=7200 rtt=24ms）\n",
            encoding="utf-8",
        )
        expected_boot_at = int((now_dt - timedelta(seconds=10)).timestamp()) - 7200

        # 1) 独立保活进程存活（无调度 pid）时，started_at 命中最新 START，vm_boot_at 命中远端 uptime，并透传到 slot_one.online_since
        with mock.patch.object(server, "is_keepalive_running", return_value=True):
            ka_info = server.parse_keepalive_info("g4-ninfer", None, {"interval": 120})
        self.assertEqual(ka_info["status"], "ONLINE")
        self.assertEqual(ka_info["started_at"], expected_ts)
        self.assertGreaterEqual(ka_info["elapsed_seconds"], 360)
        self.assertEqual(ka_info["vm_boot_at"], expected_boot_at)
        self.assertGreaterEqual(ka_info["vm_uptime_seconds"], 7200)

        fake_machine = [{"name": "g4-ninfer", "orphaned": False, "hardware": "G4", "endpoint": "m-s-g4"}]
        cl = server.read_cluster_slots(None, {"gpuPool": ["g4"]}, None, fake_machine, {"ok": False}, ka_info)
        self.assertEqual(cl["slots"][0]["online_since"], expected_boot_at)
        self.assertEqual(cl["slots"][0]["vm_boot_at"], expected_boot_at)

        # 2) 保活进程已停（STALE / GONE）时，started_at / vm_boot_at / remote_health 必须全部归零，绝不误继续走表或误报旧健康
        with mock.patch.object(server, "is_keepalive_running", return_value=False):
            ka_stale = server.parse_keepalive_info("g4-ninfer", None, {"interval": 120})
        self.assertEqual(ka_stale["status"], "STALE")
        self.assertEqual(ka_stale["started_at"], 0)
        self.assertEqual(ka_stale["elapsed_seconds"], 0)
        self.assertEqual(ka_stale["vm_boot_at"], 0)
        self.assertEqual(ka_stale["vm_uptime_seconds"], 0)
        self.assertEqual(ka_stale["remote_health"], "")

        # 2a) 偶发单轮 exec_warn 不含 uptime= 时，应从本轮 START 后的最近 ALIVE 日志回溯 vm_boot_at 防时钟回跳
        ka_log.write_text(
            f"{old_start} START 旧轮保活启动\n"
            f"{cur_start} START 双保险真保活启动（内核每 120s + 轻量 Torch 每 300s）\n"
            f"{cur_beat} ALIVE 第 1 次双保险真保活在线（mode=dual kernel=OK torch=skip_low_vram free=1.0G health=200 uptime=7200 rtt=24ms）\n",
            encoding="utf-8",
        )
        ka_status.write_text(
            f"ALIVE {cur_beat} 第 2 次保活在线（mode=dual exec_warn=rc124，云端会话仍在列表）\n",
            encoding="utf-8",
        )
        with mock.patch.object(server, "is_keepalive_running", return_value=True):
            ka_backtrack = server.parse_keepalive_info("g4-ninfer", None, {"interval": 120})
        self.assertEqual(ka_backtrack["vm_boot_at"], expected_boot_at)
        ka_status.write_text(
            f"ALIVE {cur_beat} 第 1 次双保险真保活在线（mode=dual kernel=OK torch=skip_low_vram free=1.0G health=200 uptime=7200 rtt=24ms）\n",
            encoding="utf-8",
        )

        # 2a-2) 正式调度部署期（pid 存活且 rm_online_since=0）严禁把 ka_boot_at 写入 slot_one.online_since
        cl_deploy = server.read_cluster_slots(9876, {"gpuPool": ["g4"]}, {"online_since": 0}, fake_machine, {"ok": False}, ka_info)
        self.assertEqual(cl_deploy["slots"][0]["state"], "deploying")
        self.assertEqual(cl_deploy["slots"][0]["online_since"], 0)

        # 2a-3) 正式调度运行中但保活进程未跑（running_proc=False, pid!=None）时，必须清空过期 remote_health
        with mock.patch.object(server, "is_keepalive_running", return_value=False), \
             mock.patch.object(server, "has_child_process", return_value=False):
            ka_no_proc = server.parse_keepalive_info("g4-ninfer", 9876, {"interval": 120})
        self.assertEqual(ka_no_proc["remote_health"], "")

        # 2a-4) 多机独立保活下，read_cluster_slots 优先绑定 first_m 自带的 keepalive 避免张冠李戴
        m1_ka = {"status": "IDLE", "started_at": 0, "vm_boot_at": 0}
        m2_ka = {"status": "ONLINE", "started_at": expected_ts, "vm_boot_at": expected_boot_at}
        multi_machines = [
            {"name": "g4-ninfer", "orphaned": False, "hardware": "G4", "endpoint": "m-s-g4", "keepalive": m1_ka},
            {"name": "a100-ninfer", "orphaned": False, "hardware": "A100", "endpoint": "m-s-a100", "keepalive": m2_ka},
        ]
        cl_multi = server.read_cluster_slots(None, {"gpuPool": ["g4"]}, None, multi_machines, {"ok": False}, m2_ka)
        self.assertEqual(cl_multi["slots"][0]["online_since"], 0)
        self.assertEqual(cl_multi["slots"][0]["keepalive"]["status"], "IDLE")

        # 2b) 日志无 START 时，保活运行中可回退读取 PID 文件 mtime
        ka_log.unlink()
        pid_file = server.PRIVATE_DIR / "keepalive-g4-ninfer.pid"
        pid_file.write_text("99999\n", encoding="utf-8")
        pid_mtime = int(pid_file.stat().st_mtime)
        with mock.patch.object(server, "is_keepalive_running", return_value=True):
            ka_pid_fallback = server.parse_keepalive_info("g4-ninfer", None, {"interval": 120})
        self.assertEqual(ka_pid_fallback["started_at"], pid_mtime)
        # 恢复含 START 日志供后续断言使用
        ka_log.write_text(
            f"{old_start} START 旧轮保活启动\n"
            f"{cur_start} START 双保险真保活启动（内核每 120s + 轻量 Torch 每 300s）\n"
            f"{cur_beat} ALIVE 第 1 次双保险真保活在线（mode=dual kernel=OK torch=skip_low_vram free=1.0G health=200 rtt=24ms）\n",
            encoding="utf-8",
        )
        # 2c) GONE 状态必须归零
        ka_status.write_text(f"GONE {cur_beat} 会话已离线\n", encoding="utf-8")
        with mock.patch.object(server, "is_keepalive_running", return_value=False):
            ka_gone = server.parse_keepalive_info("g4-ninfer", None, {"interval": 120})
        self.assertEqual(ka_gone["status"], "GONE")
        self.assertEqual(ka_gone["started_at"], 0)
        self.assertEqual(ka_gone["vm_boot_at"], 0)
        ka_status.write_text(
            f"ALIVE {cur_beat} 第 1 次双保险真保活在线（mode=dual kernel=OK torch=skip_low_vram free=1.0G health=200 uptime=7200 rtt=24ms）\n",
            encoding="utf-8",
        )

        # 3) 真实 HTTP GET /api/status 接缝验证：独立保活接管 + 历史停机残留 daily-window.meta（未冻结且带旧 ONLINE_SINCE）
        #    必须：① slot_one.online_since 采用当前保活起点而非历史残留；② 不得把独立保活临时估算误写进磁盘 FINAL_CONSUMED_CU；
        #    ③ 返回当前活跃独立保活的估算消耗而非停机 0.00 / 历史冻结值。
        stale_online_since = int((now_dt - timedelta(days=2)).timestamp())
        server.META_FILE.write_text(
            f"RUN_STARTED_AT={stale_online_since}\n"
            f"RUN_STOPPED_AT={stale_online_since + 60}\n"
            f"ONLINE_SINCE={stale_online_since}\n"
            f"ACCUMULATED_USAGE_SECONDS=0\n",
            encoding="utf-8",
        )
        server.STATUS_FILE.write_text("STOPPED 手动停止\n", encoding="utf-8")
        fake_cloud = {
            "known": True,
            "items": fake_machine,
            "names": ["g4-ninfer"],
            "checked_at": "11:45:00",
            "error": "",
        }
        fake_probes = {
            "cloud": fake_cloud,
            "usage": {"known": True, "balance": 2172.0, "rate": 12.0, "assignments": 1, "checked_at": "11:45:00", "error": ""},
            "public_health": {"known": False, "ok": False, "code": None, "url": "http://127.0.0.1:18080/health", "error": "ConnectionRefusedError"},
            "vps_tunnel": {"known": False, "ok": False, "latency_ms": None, "error": ""},
        }
        with mock.patch.object(server, "get_running_process", return_value=(None, False)), \
             mock.patch.object(server, "list_active_slot_workers", return_value={}), \
             mock.patch.object(server, "fetch_status_probes", return_value=fake_probes), \
             mock.patch.object(server, "is_keepalive_running", return_value=True):
            st, _, raw = self.request("GET", "/api/status")
        self.assertEqual(st, 200)
        body = json.loads(raw.decode("utf-8"))
        self.assertEqual(body["keepalive"]["started_at"], expected_ts)
        self.assertEqual(body["keepalive"]["vm_boot_at"], expected_boot_at)
        self.assertEqual(body["cluster"]["slots"][0]["online_since"], expected_boot_at)
        self.assertTrue(body["round_usage"]["available"])
        self.assertEqual(body["round_usage"]["source"], "rate_estimate")
        self.assertEqual(body["round_usage"]["basis"], "vm_uptime")
        self.assertGreaterEqual(body["round_usage"]["consumed_cu"], 23.5)
        # 确认磁盘 meta 写入的是历史停机的 0.20（60s*12/3600），绝不会被独立保活估算值（~24.0）污染
        saved_meta = server.read_env_kv(server.META_FILE)
        self.assertNotAlmostEqual(float(saved_meta.get("FINAL_CONSUMED_CU", "-1")), float(body["round_usage"]["consumed_cu"]), places=2)

        # 3b) 历史停机 meta 已冻结（FINAL_CONSUMED_CU=9.99）时，独立保活仍优先展示按机器开机时长估算（~24.0）而非历史 9.99
        server.patch_runtime_meta({"FINAL_CONSUMED_CU": "9.99"})
        with mock.patch.object(server, "get_running_process", return_value=(None, False)), \
             mock.patch.object(server, "list_active_slot_workers", return_value={}), \
             mock.patch.object(server, "fetch_status_probes", return_value=fake_probes), \
             mock.patch.object(server, "is_keepalive_running", return_value=True):
            st2, _, raw2 = self.request("GET", "/api/status")
        self.assertEqual(st2, 200)
        body2 = json.loads(raw2.decode("utf-8"))
        self.assertEqual(body2["round_usage"]["source"], "rate_estimate")
        self.assertEqual(body2["round_usage"]["basis"], "vm_uptime")
        self.assertGreaterEqual(body2["round_usage"]["consumed_cu"], 23.5)

        # 3c) 独立接管但尚无可用速率（无法估算）时，绝不泄漏历史停机冻结值 9.99
        fake_probes_no_rate = dict(fake_probes)
        fake_probes_no_rate["usage"] = {"known": True, "balance": 2172.0, "rate": 0.0, "assignments": 1, "checked_at": "11:45:00", "error": ""}
        with mock.patch.object(server, "get_running_process", return_value=(None, False)), \
             mock.patch.object(server, "list_active_slot_workers", return_value={}), \
             mock.patch.object(server, "fetch_status_probes", return_value=fake_probes_no_rate), \
             mock.patch.object(server, "is_keepalive_running", return_value=True):
            st3, _, raw3 = self.request("GET", "/api/status")
        self.assertEqual(st3, 200)
        body3 = json.loads(raw3.decode("utf-8"))
        self.assertFalse(body3["round_usage"]["available"])
        self.assertNotEqual(body3["round_usage"]["source"], "frozen")

    def test_frontend_orb_live_clock_and_log_state_default_filter(self):
        """回归：校验 web/index.html 全部脚本语法，并在 Node 沙箱真实执行灵动岛计时与日志按状态默认展开逻辑。"""
        import shutil
        import subprocess

        node_bin = shutil.which("node")
        if not node_bin:
            self.skipTest("当前环境未安装 node，跳过前端脚本执行验证")

        html_path = Path(__file__).resolve().parents[1] / "web" / "index.html"
        self.assertTrue(html_path.is_file(), "缺少前端页面文件 web/index.html")
        proc = subprocess.run(
            [node_bin, "-e", _FRONTEND_ORB_LOG_HARNESS, str(html_path)],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, f"前端脚本沙箱验证失败:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        res = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertGreaterEqual(res["script_count"], 2)
        self.assertGreaterEqual(res["live_ka"], 184)
        self.assertLessEqual(res["live_ka"], 195)
        self.assertEqual(res["live_deploy"], 0)
        self.assertGreaterEqual(res["live_fallback"], 24)
        self.assertEqual(res["live_idle"], 0)
        self.assertEqual(res["live_frozen"], 1234)
        self.assertEqual(res["state_filters"], {
            "keepalive": ["keepalive", "all"],
            "acquire": ["acquire", "all"],
            "deploy": ["deploy", "all"],
            "stopping": ["window", "all"],
            "ka_gone": ["all", "error"],
            "circuit_open": ["all", "error"],
            "idle": ["all", "all"],
        })
        self.assertEqual(res["drawer_auto_source"], "keepalive")
        self.assertTrue(res["drawer_keepalive_pill_active"])
        self.assertEqual(res["expand_preserved_source"], "window")
        self.assertEqual(res["collapse_preview_calls"], 1)
        self.assertEqual(res["explicit_open_source"], "deploy")
        self.assertGreaterEqual(res["live_vm_boot"], 7198)
        self.assertEqual(res["orb_badges"]["adopted_remote_200"]["cls"], "ok")
        self.assertIn("远端模型 HTTP 200", res["orb_badges"]["adopted_remote_200"]["html"])
        self.assertEqual(res["orb_badges"]["adopted_pending"]["cls"], "info")
        self.assertNotIn("模型异常", res["orb_badges"]["adopted_pending"]["html"])
        self.assertEqual(res["orb_badges"]["adopted_no_serve"]["cls"], "info")
        self.assertEqual(res["orb_badges"]["adopted_remote_503"]["cls"], "danger")
        self.assertEqual(res["orb_badges"]["adopted_vps_mismatch"]["cls"], "warn")
        self.assertEqual(res["orb_badges"]["running_down"]["cls"], "danger")
        self.assertIn("模型异常", res["orb_badges"]["running_down"]["html"])
        self.assertEqual(res["orb_badges"]["acquiring_wait"]["cls"], "info")
        self.assertNotIn("模型异常", res["orb_badges"]["acquiring_wait"]["html"])
        self.assertEqual(res["orb_badges"]["pure_orphan"]["cls"], "warn")
        self.assertNotIn("模型异常", res["orb_badges"]["pure_orphan"]["html"])
        self.assertEqual(res["orb_badges"]["adopted_no_ka"]["cls"], "warn")
        self.assertNotIn("模型异常", res["orb_badges"]["adopted_no_ka"]["html"])
        self.assertEqual(res["live_paused"], 600)
        self.assertFalse(res["cleared_after_reopen"])
        self.assertEqual(res["catalog_first_machine_model"], "qwen4-35b-a3b-uncensored")
        self.assertEqual(res["catalog_first_machine_pool"], ["g4", "h100", "a100"])
        self.assertEqual(res["status_hydrate_machine_model"], "qwen4-35b-a3b-uncensored")
        self.assertEqual(res["status_hydrate_machine_pool"], ["g4", "h100", "a100"])
        self.assertEqual(res["route_displays"]["vps"]["topLabel"], "路由 llm.example.com/v1")
        self.assertEqual(res["route_displays"]["vps"]["baseUrlV1"], "https://llm.example.com/v1")
        self.assertEqual(res["route_displays"]["rev_proxy"]["topLabel"], "路由 colab.example.com/v1")
        self.assertIn("colab.example.com/v1", res["route_displays"]["rev_proxy"]["fleetLabel"])
        self.assertEqual(res["route_displays"]["local"]["topLabel"], "路由 :18080/v1")


_FRONTEND_ORB_LOG_HARNESS = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

const html = fs.readFileSync(process.argv[1], "utf8");
const scripts = [...html.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/gi)].map(m => m[1]);
assert(scripts.length >= 2, "应包含主脚本");
for (const s of scripts) {
  new Function(s);
}
const mainScript = scripts.reduce((a, b) => (b.length > a.length ? b : a), "");

const pillDefs = [
  { source: "all", level: "all" },
  { source: "acquire", level: "all" },
  { source: "deploy", level: "all" },
  { source: "keepalive", level: "all" },
  { source: "window", level: "all" },
  { source: "all", level: "error" },
];
const makeClassList = () => {
  const set = new Set();
  return {
    add: (...xs) => xs.forEach(x => set.add(x)),
    remove: (...xs) => xs.forEach(x => set.delete(x)),
    toggle: (x, force) => {
      if (force === undefined) { if (set.has(x)) { set.delete(x); return false; } set.add(x); return true; }
      if (force) set.add(x); else set.delete(x);
      return Boolean(force);
    },
    contains: x => set.has(x),
  };
};
const pills = pillDefs.map(d => ({ dataset: { ...d }, classList: makeClassList() }));
const elMap = {
  logDrawer: { classList: makeClassList() },
  btnToggleLogDrawer: { textContent: "" },
  btnExpandLog: { textContent: "", classList: makeClassList(), setAttribute() {} },
  progressCard: { style: {}, getBoundingClientRect: () => ({ top: 100, height: 200 }) },
};
let fetchLogCalls = [];
const sandbox = {
  console, Math, Date, Number, String, Boolean, Array, Object, Set, Map, JSON, RegExp, Error, Promise, URLSearchParams,
  setTimeout: () => 0, clearTimeout: () => {}, setInterval: () => 0, clearInterval: () => {},
  requestAnimationFrame: () => 0,
  location: { hostname: "127.0.0.1", protocol: "http:", host: "127.0.0.1:18888", origin: "http://127.0.0.1:18888", pathname: "/", search: "" },
  navigator: {},
  window: {
    scrollY: 0,
    scrollTo() {},
    addEventListener() {},
    location: { hostname: "127.0.0.1", protocol: "http:", host: "127.0.0.1:18888", origin: "http://127.0.0.1:18888", pathname: "/", search: "" },
  },
  document: {
    body: { classList: makeClassList() },
    documentElement: { style: { setProperty() {} } },
    addEventListener() {},
    getElementById: id => elMap[id] || null,
    querySelector: () => null,
    querySelectorAll: sel => (sel === "#logFilterPills .filter-pill" ? pills : []),
  },
  getComputedStyle: () => ({ position: "static" }),
  sessionStorage: { getItem: () => "", setItem() {} },
  localStorage: { getItem: () => "", setItem() {} },
};
vm.createContext(sandbox);
vm.runInContext(mainScript, sandbox);

vm.runInContext(`
  globalThis.__App = App;
  fetchLogs = async () => { __fetchLogCalls.push({ source: App.logSource, level: App.logLevel, open: App.logDrawerOpen }); };
`, Object.assign(sandbox, { __fetchLogCalls: fetchLogCalls }));

const App = sandbox.__App;
const nowSec = Math.floor(Date.now() / 1000);

// 1) 独立接管保活（含历史停机残留 usedSeconds=3600 及已停槽位残留 online_since 不得压盖回跳）
Object.assign(App, {
  online: true, stopping: false, running: false, paused: false, acquiring: false, pos: 2,
  hasMachine: true, hasOrphan: false, managedMachineNames: ["g4-ninfer"],
  usedSeconds: 3600, usedSecondsSyncedAt: Date.now() - 5000, managedOnlineFallbackAt: 0,
  runtimeMeta: { online_since: 0, used_seconds: 3600 },
  publicHealth: { ok: false, code: null },
  keepalive: { status: "ONLINE", process_running: true, started_at: nowSec - 185, elapsed_seconds: 185 },
  cluster: {
    slots: [
      { slot_id: 1, state: "stopped", session: "", online_since: nowSec - 99999 },
      { slot_id: 2, state: "idle", session: "g4-ninfer", online_since: nowSec - 185, keepalive: { status: "ONLINE", process_running: true, started_at: nowSec - 185 } },
    ],
  },
});
const liveKa = sandbox.getLiveUsedSeconds();

// 1a) 独立接管且后端返回 vm_boot_at（约 7200s 前）时，优先按机器真实开机时长计时
App.keepalive = { status: "ONLINE", process_running: true, started_at: nowSec - 185, elapsed_seconds: 185, vm_boot_at: nowSec - 7200, vm_uptime_seconds: 7200 };
App.cluster = { slots: [{ slot_id: 1, state: "idle", session: "g4-ninfer", online_since: nowSec - 7200, keepalive: App.keepalive }] };
const liveVmBoot = sandbox.getLiveUsedSeconds();

// 1b) 正式调度部署阶段（running=true, pos=3, online_since=0，即使 keepalive 已启动并带 vm_boot_at）不得误走表
Object.assign(App, {
  online: true, stopping: false, running: true, paused: false, acquiring: false, pos: 3,
  hasMachine: true, hasOrphan: false, managedMachineNames: ["g4-ninfer"],
  usedSeconds: 0, usedSecondsSyncedAt: Date.now() - 4000, managedOnlineFallbackAt: 0,
  runtimeMeta: { online_since: 0, used_seconds: 0 },
  publicHealth: { ok: false, code: null },
  keepalive: { status: "ONLINE", process_running: true, started_at: nowSec - 60, elapsed_seconds: 60, vm_boot_at: nowSec - 7200, vm_uptime_seconds: 7200 },
  cluster: { slots: [{ slot_id: 1, state: "deploying", online_since: 0, keepalive: { status: "ONLINE", process_running: true, vm_boot_at: nowSec - 7200 } }] },
});
const liveDeploy = sandbox.getLiveUsedSeconds();

// 1c) 正式调度暂停态（running=true, paused=true）不得继续递增，也不得被 vm_boot_at 压盖
Object.assign(App, {
  running: true, paused: true, pos: 5, usedSeconds: 600, usedSecondsSyncedAt: Date.now() - 10000,
  runtimeMeta: { online_since: nowSec - 600, used_seconds: 600 },
  publicHealth: { ok: true, code: 200 },
  cluster: { slots: [{ slot_id: 1, state: "online", online_since: nowSec - 600 }] },
});
const livePaused = sandbox.getLiveUsedSeconds();

// 2) 老服务端兜底
Object.assign(App, {
  running: false, pos: 2, hasMachine: true, hasOrphan: false, managedMachineNames: ["g4-ninfer"],
  usedSeconds: 0, usedSecondsSyncedAt: Date.now(),
  keepalive: { status: "ONLINE", process_running: true, started_at: 0, elapsed_seconds: 0 },
  cluster: { slots: [{ slot_id: 1, state: "idle", online_since: 0 }] },
  managedOnlineFallbackAt: Date.now() - 25000,
});
const liveFallback = sandbox.getLiveUsedSeconds();

// 3) 空闲与停机冻结态
Object.assign(App, {
  running: false, hasMachine: false, hasOrphan: false, managedMachineNames: [],
  usedSeconds: 0, usedSecondsSyncedAt: Date.now() - 10000, managedOnlineFallbackAt: 0,
  keepalive: { status: "IDLE", process_running: false, started_at: 0 },
  cluster: { slots: [] },
});
const liveIdle = sandbox.getLiveUsedSeconds();
App.usedSeconds = 1234;
const liveFrozen = sandbox.getLiveUsedSeconds();

// 4) 各状态默认日志分组
const evalFilter = patch => {
  Object.assign(App, {
    online: true, stopping: false, running: false, paused: false, acquiring: false, pos: 0,
    schedulerStatus: "stopped", hasMachine: false, hasOrphan: false, managedMachineNames: [],
    publicHealth: { ok: false }, keepalive: { status: "IDLE", process_running: false },
    acquireAlert: { circuit_open: false }, cluster: { acquiring_count: 0, deploying_count: 0, online_count: 0, slots: [] },
  }, patch);
  const r = sandbox.resolveDefaultLogFilterForCurrentState();
  return [r.source, r.level];
};
const stateFilters = {
  keepalive: evalFilter({ hasMachine: true, managedMachineNames: ["g4-ninfer"], keepalive: { status: "ONLINE", process_running: true } }),
  acquire: evalFilter({ running: true, acquiring: true, pos: 1 }),
  deploy: evalFilter({ running: true, hasMachine: true, managedMachineNames: ["g4-ninfer"], pos: 3 }),
  stopping: evalFilter({ stopping: true, schedulerStatus: "stopping" }),
  ka_gone: evalFilter({ hasMachine: true, managedMachineNames: ["g4-ninfer"], keepalive: { status: "GONE", process_running: false } }),
  circuit_open: evalFilter({ acquireAlert: { circuit_open: true } }),
  idle: evalFilter({}),
};

// 5) 展开/放大/收起/显式指定分组交互流
Object.assign(App, {
  hasMachine: true, managedMachineNames: ["g4-ninfer"], keepalive: { status: "ONLINE", process_running: true },
  logDrawerOpen: false, logExpanded: false, logSource: "all", logLevel: "all",
});
sandbox.toggleLogDrawer();
const drawerAutoSource = App.logSource;
const drawerKeepalivePillActive = pills.find(p => p.dataset.source === "keepalive").classList.contains("active");

sandbox.setActiveLogFilter("window", "all");
sandbox.setLogExpanded(true);
const expandPreservedSource = App.logSource;

fetchLogCalls.length = 0;
App.clearedActive = true;
sandbox.toggleLogDrawer(false);
const collapsePreviewCalls = fetchLogCalls.filter(x => x.open === false).length;
sandbox.toggleLogDrawer(true);
const clearedAfterReopen = Boolean(App.clearedActive);
sandbox.toggleLogDrawer(false);

sandbox.openLogsWithFilter("deploy", "all", { expand: false });
const explicitOpenSource = App.logSource;

// 6) 独立接管保活的灵动岛模型状态胶囊（不误报「模型异常」）
const evalBadge = (appPatch, opts) => {
  Object.assign(App, {
    online: true, stopping: false, running: false, paused: false, hasMachine: true, hasOrphan: false,
    managedMachineNames: ["g4-ninfer"],
    endpoint: { access_mode: "local_forward", base_url: "https://colab.example.com", model_id: "qwen" },
    publicHealth: { ok: false, code: null },
    keepalive: { status: "ONLINE", process_running: true, remote_health: "" },
  }, appPatch);
  const b = sandbox.resolveOrbModelBadgeState(opts);
  return { cls: b.cls, html: b.html };
};
const orbBadges = {
  adopted_remote_200: evalBadge({ keepalive: { status: "ONLINE", process_running: true, remote_health: "200" } }, { modelOk: false, kaOk: true }),
  adopted_pending: evalBadge({ keepalive: { status: "STARTING", process_running: true, remote_health: "" } }, { modelOk: false, kaOk: true }),
  adopted_no_serve: evalBadge({ keepalive: { status: "ONLINE", process_running: true, remote_health: "0" } }, { modelOk: false, kaOk: true }),
  adopted_remote_503: evalBadge({ keepalive: { status: "ONLINE", process_running: true, remote_health: "503" } }, { modelOk: false, kaOk: true }),
  adopted_vps_mismatch: evalBadge({
    endpoint: { access_mode: "vps_frp", base_url: "https://llm.example.com", model_id: "qwen" },
    publicHealth: { ok: false, code: 502 },
    keepalive: { status: "ONLINE", process_running: true, remote_health: "200" },
  }, { modelOk: false, kaOk: true }),
  running_down: evalBadge({
    running: true,
    keepalive: { status: "ONLINE", process_running: true, remote_health: "0" },
  }, { modelOk: false, kaOk: true }),
  acquiring_wait: evalBadge({
    running: true, acquiring: true, hasMachine: false, hasOrphan: false, managedMachineNames: [], machineItems: [], machineNames: [],
  }, { modelOk: false, kaOk: false }),
  pure_orphan: evalBadge({
    running: false, acquiring: false, hasMachine: false, hasOrphan: true, managedMachineNames: [], machineItems: [{ orphaned: true }], machineNames: ["?"],
  }, { modelOk: false, kaOk: false }),
  adopted_no_ka: evalBadge({
    running: false, hasMachine: true, hasOrphan: false, managedMachineNames: ["g4-ninfer"],
    endpoint: { access_mode: "local_forward", base_url: "https://colab.example.com", model_id: "qwen" },
    keepalive: { status: "IDLE", process_running: false, remote_health: "" },
  }, { modelOk: false, kaOk: false }),
};

// 7) 回归：loadCatalog 先于 syncStatus 返回且服务端 machines=[] 时，机器 #1 不得停留在「待选模型」
const demoModel = { id: "qwen4-demo", name: "Qwen4 Demo", model_id: "qwen4-35b-a3b-uncensored", format: "ninfer" };
const demoMatch = { valid: true, model: demoModel, gpu_pool: ["g4", "h100", "a100"] };
vm.runInContext(`
  renderDriveModels = () => {};
  renderGpuStage = () => {};
  renderMachineFleet = () => {};
  renderCockpit = () => {};
  renderAll = () => {};
  updateEnvironmentStrip = () => {};
  updateHealthHubAndBanners = () => {};
  maybeTriggerSetupGuideOnBoot = () => {};
  apiRequest = async (url) => {
    if (String(url).startsWith("/api/catalog")) {
      return { gpus: [], drive: { available: true, models: [] }, current_match: __demoMatch };
    }
    return {
      running: false, is_paused: false, acquiring: false, stopping: false,
      config: { mode: "custom", gpuPool: ["g4", "h100", "a100"], targetMachines: 1, selectedModel: __demoModel, machines: [] },
      model_match: __demoMatch,
      machines: { state: "online", items: [], names: [], managed_names: [] },
      keepalive: { status: "IDLE", process_running: false },
    };
  };
`, Object.assign(sandbox, { __demoModel: demoModel, __demoMatch: demoMatch }));

(async () => {
  Object.assign(App, {
    draftInitialized: false, draftDirty: false, configDrawerOpen: false,
    draftModel: null, draftPool: [], draftMachines: [], activeMachineIdx: 0,
    catalogInFlight: false, syncInFlight: false,
  });
  await sandbox.loadCatalog(false);
  const catalogFirstMachineModel = App.draftMachines[0]?.selectedModel?.model_id || "";
  const catalogFirstMachinePool = [...(App.draftMachines[0]?.gpuPool || [])];

  // 即使 draftInitialized 已为 true 且 draftMachines 为空，syncStatus 也必须补齐机器 #1
  App.draftMachines = [];
  App.draftInitialized = true;
  App.draftDirty = false;
  App.configDrawerOpen = false;
  await sandbox.syncStatus();
  const statusHydrateMachineModel = App.draftMachines[0]?.selectedModel?.model_id || "";
  const statusHydrateMachinePool = [...(App.draftMachines[0]?.gpuPool || [])];

  // 8) 顶部/多机路由文案与三种入口模式实时同步
  const routeDisplays = {
    vps: sandbox.formatRouteDisplayInfo({ access_mode: "vps_frp", base_url: "https://llm.example.com", local_port: 18080 }),
    rev_proxy: sandbox.formatRouteDisplayInfo({ access_mode: "local_forward", is_reverse_proxy: true, base_url: "https://colab.example.com", local_port: 18080 }),
    local: sandbox.formatRouteDisplayInfo({ access_mode: "local_forward", is_reverse_proxy: false, base_url: "http://127.0.0.1:18080", local_port: 18080 }),
  };

  console.log(JSON.stringify({
    script_count: scripts.length,
    live_ka: liveKa,
    live_vm_boot: liveVmBoot,
    live_deploy: liveDeploy,
    live_paused: livePaused,
    live_fallback: liveFallback,
    live_idle: liveIdle,
    live_frozen: liveFrozen,
    state_filters: stateFilters,
    drawer_auto_source: drawerAutoSource,
    drawer_keepalive_pill_active: drawerKeepalivePillActive,
    expand_preserved_source: expandPreservedSource,
    collapse_preview_calls: collapsePreviewCalls,
    cleared_after_reopen: clearedAfterReopen,
    explicit_open_source: explicitOpenSource,
    orb_badges: orbBadges,
    catalog_first_machine_model: catalogFirstMachineModel,
    catalog_first_machine_pool: catalogFirstMachinePool,
    status_hydrate_machine_model: statusHydrateMachineModel,
    status_hydrate_machine_pool: statusHydrateMachinePool,
    route_displays: routeDisplays,
  }));
})().catch(err => {
  console.error(err);
  process.exit(1);
});
"""


if __name__ == "__main__":
    unittest.main()
