#!/usr/bin/env python3
"""GitHub 开源项目极简无弹窗 Star 单元测试（纯离线隔离 + 真实 HTTP 接缝 + Node 前端沙盒）。"""

import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "app"))

import github_star  # noqa: E402
import server  # noqa: E402


class GitHubStarUnitTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="test-github-star-"))
        self.private_dir = self.tmp / "private"
        self.private_dir.mkdir(parents=True)
        self._orig_env = {
            k: os.environ.get(k)
            for k in (
                "COLAB_PRIVATE_DIR",
                "COLAB_UPDATE_REPO",
                "GITHUB_TOKEN",
                "COLAB_GITHUB_DISABLE_GH_CLI",
            )
        }
        os.environ["COLAB_PRIVATE_DIR"] = str(self.private_dir)
        os.environ["COLAB_UPDATE_REPO"] = "panda-z519/colab-gpu-console"
        os.environ["COLAB_GITHUB_DISABLE_GH_CLI"] = "1"
        os.environ.pop("GITHUB_TOKEN", None)

    def tearDown(self):
        for k, v in self._orig_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_public_count_fetch_with_etag_and_0600_persistence(self):
        mgr = github_star.GitHubStarManager(private_dir=self.private_dir)
        calls = []

        def fake_http(url, method="GET", headers=None, body=None, timeout=12):
            calls.append((url, method, dict(headers or {})))
            if len(calls) == 1:
                return 200, {"etag": 'W/"etag-star-1"'}, {"stargazers_count": 321}, ""
            return 304, {"etag": 'W/"etag-star-1"'}, None, ""

        with mock.patch.object(github_star, "_http_json", side_effect=fake_http):
            snap1 = mgr.get_status(force=True)
            self.assertEqual(snap1["stargazers_count"], 321)
            self.assertEqual(snap1["repo"], "panda-z519/colab-gpu-console")
            self.assertFalse(snap1["starred"])
            self.assertFalse(snap1["can_instant_star"])

            self.assertTrue(mgr.state_file.is_file())
            self.assertEqual(stat.S_IMODE(mgr.state_file.stat().st_mode), 0o600)

            mgr._last_force_mono = 0.0
            snap2 = mgr.get_status(force=True)
            self.assertEqual(snap2["stargazers_count"], 321)
            self.assertEqual(calls[1][2].get("If-None-Match"), 'W/"etag-star-1"')

    def test_env_token_instant_star_sends_content_length_zero_and_never_persists_token(self):
        fake_tok = "ghu_exampleTokenValue1234567890"
        os.environ["GITHUB_TOKEN"] = fake_tok
        mgr = github_star.GitHubStarManager(private_dir=self.private_dir)
        recorded = []

        def fake_http(url, method="GET", headers=None, body=None, timeout=12):
            recorded.append((url, method, dict(headers or {})))
            if method == "PUT" and "/user/starred/" in url:
                return 204, {}, None, ""
            if url == "https://api.github.com/user":
                return 200, {}, {"login": "octo-dev"}, ""
            if "/repos/" in url:
                return 200, {"etag": '"e2"'}, {"stargazers_count": 88}, ""
            raise AssertionError(f"Unexpected call: {method} {url}")

        with mock.patch.object(github_star, "_http_json", side_effect=fake_http):
            snap = mgr.get_status(force=False, allow_network=False)
            self.assertTrue(snap["can_instant_star"])
            res = mgr.instant_star()

        self.assertTrue(res["ok"])
        self.assertEqual(res["status"], "starred")
        self.assertEqual(res["mode"], "env_token")
        self.assertTrue(res["star"]["starred"])
        self.assertEqual(res["star"]["github_login"], "octo-dev")
        self.assertEqual(res["star"]["stargazers_count"], 88)

        put_call = [c for c in recorded if c[1] == "PUT"][0]
        self.assertEqual(put_call[0], "https://api.github.com/user/starred/panda-z519/colab-gpu-console")
        self.assertEqual(put_call[2].get("Content-Length"), "0")
        self.assertEqual(put_call[2].get("Authorization"), f"Bearer {fake_tok}")

        raw_disk = mgr.state_file.read_text(encoding="utf-8")
        self.assertNotIn(fake_tok, raw_disk)

    def test_gh_cli_probe_and_instant_star(self):
        os.environ["COLAB_GITHUB_DISABLE_GH_CLI"] = "0"
        mgr = github_star.GitHubStarManager(private_dir=self.private_dir)

        def fake_run(cmd, **kwargs):
            if "auth" in cmd and "status" in cmd:
                return subprocess.CompletedProcess(cmd, 0, stdout="Logged in", stderr="")
            if "user/starred/panda-z519/colab-gpu-console" in cmd:
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            if "user" in cmd and "--jq" in cmd:
                return subprocess.CompletedProcess(cmd, 0, stdout="cli-user\n", stderr="")
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="err")

        with (
            mock.patch.object(github_star.shutil, "which", return_value="/usr/local/bin/gh"),
            mock.patch.object(github_star.subprocess, "run", side_effect=fake_run),
            mock.patch.object(github_star, "_http_json", return_value=(200, {}, {"stargazers_count": 42}, "")),
        ):
            snap = mgr.get_status(force=False, allow_network=False)
            self.assertTrue(snap["has_gh_cli"])
            self.assertTrue(snap["can_instant_star"])

            res = mgr.instant_star()
            self.assertTrue(res["ok"])
            self.assertEqual(res["status"], "starred")
            self.assertEqual(res["mode"], "gh_cli")
            self.assertEqual(res["star"]["github_login"], "cli-user")

    def test_unauthenticated_or_403_falls_back_cleanly_to_open_repo(self):
        os.environ["GITHUB_TOKEN"] = "ghu_readonlyToken1234567890"
        mgr = github_star.GitHubStarManager(private_dir=self.private_dir)

        with mock.patch.object(github_star, "_http_json", return_value=(403, {}, {"message": "Forbidden"}, "")):
            res = mgr.instant_star()

        self.assertTrue(res["ok"])
        self.assertEqual(res["status"], "open_repo")
        self.assertEqual(res["repo_url"], "https://github.com/panda-z519/colab-gpu-console")
        # 回归 Medium #1：403 失败后必须立即把当前令牌的 can_instant_star 降级为 False
        self.assertFalse(res["star"]["can_instant_star"])
        self.assertFalse(mgr.get_status(force=False, allow_network=False)["can_instant_star"])

        # 更换新令牌后立即恢复可用
        os.environ["GITHUB_TOKEN"] = "ghu_freshTokenValue9876543210"
        self.assertTrue(mgr.get_status(force=False, allow_network=False)["can_instant_star"])

    def test_count_fetch_network_error_uses_short_retry_cooldown(self):
        """回归 Low #4：首次网络异常不得把 Star 数拉取锁死 600s，应回退为短冷却重试。"""
        mgr = github_star.GitHubStarManager(private_dir=self.private_dir)
        now_box = {"t": 1000.0}
        calls = {"n": 0}

        def fake_http(url, method="GET", headers=None, body=None, timeout=12):
            calls["n"] += 1
            if calls["n"] == 1:
                raise urllib.error.URLError("offline")
            return 200, {}, {"stargazers_count": 77}, ""

        with (
            mock.patch.object(github_star.time, "monotonic", side_effect=lambda: now_box["t"]),
            mock.patch.object(github_star, "_http_json", side_effect=fake_http),
        ):
            snap1 = mgr.get_status(force=False)
            self.assertIsNone(snap1["stargazers_count"])
            self.assertEqual(calls["n"], 1)

            # 30 秒内仍在短冷却，不重复发请求
            now_box["t"] += 30.0
            mgr.get_status(force=False)
            self.assertEqual(calls["n"], 1)

            # 超过 60 秒短冷却后恢复重试并成功拿到计数（无需等满 600 秒）
            now_box["t"] += 35.0
            snap2 = mgr.get_status(force=False)
            self.assertEqual(calls["n"], 2)
            self.assertEqual(snap2["stargazers_count"], 77)

    def test_http_json_closes_http_error_response(self):
        """回归 Low #3：_http_json 捕获 HTTPError 后必须显式关闭响应句柄。"""
        closed = {"flag": False}

        class FakeHttpError(urllib.error.HTTPError):
            def read(self, amt=None):
                return b'{"message":"Forbidden"}'

            def close(self):
                closed["flag"] = True

        fake_err = FakeHttpError("https://api.github.com/user/starred/a/b", 403, "Forbidden", {}, None)

        class FakeOpener:
            def open(self, req, timeout=12):
                raise fake_err

        with mock.patch.object(github_star, "_build_opener", return_value=FakeOpener()):
            status, _, parsed, _ = github_star._http_json("https://api.github.com/user/starred/a/b")
        self.assertEqual(status, 403)
        self.assertEqual(parsed, {"message": "Forbidden"})
        self.assertTrue(closed["flag"])

    def test_redirect_handler_blocks_untrusted_host(self):
        handler = github_star._SafeGitHubApiRedirectHandler()
        req = urllib.request.Request("https://api.github.com/repos/a/b", headers={"Authorization": "Bearer secret"})
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            handler.redirect_request(req, None, 302, "Found", {}, "https://evil.example.com/steal")
        ctx.exception.close()

    def test_redact_secrets_covers_github_tokens(self):
        sample = "err Bearer ghu_abcdef1234567890 token=ghp_1234567890abcdef123456 and github_pat_11ABCDEFGH_0123456789abcdef"
        redacted = server.redact_secrets(sample)
        self.assertNotIn("ghu_abcdef", redacted)
        self.assertNotIn("ghp_123456", redacted)
        self.assertNotIn("github_pat_11", redacted)


class GitHubStarHttpIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="test-ghstar-http-"))
        self.private_dir = self.tmp / "private"
        self.private_dir.mkdir(parents=True)

        self._orig_private = server.PRIVATE_DIR
        self._orig_auth = server.CONSOLE_AUTH_TOKEN
        self._orig_env = {
            k: os.environ.get(k)
            for k in ("COLAB_PRIVATE_DIR", "GITHUB_TOKEN", "COLAB_GITHUB_DISABLE_GH_CLI")
        }

        server.PRIVATE_DIR = self.private_dir
        server.CONSOLE_AUTH_TOKEN = "star-test-auth-token"
        server._GITHUB_STAR_MANAGER = None
        server._GITHUB_STAR_MANAGER_KEY = None
        os.environ["COLAB_PRIVATE_DIR"] = str(self.private_dir)
        os.environ["COLAB_GITHUB_DISABLE_GH_CLI"] = "1"
        os.environ.pop("GITHUB_TOKEN", None)

        self.httpd = server.ReusableThreadingTCPServer(("127.0.0.1", 0), server.ConsoleHandler)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        server.PRIVATE_DIR = self._orig_private
        server.CONSOLE_AUTH_TOKEN = self._orig_auth
        server._GITHUB_STAR_MANAGER = None
        server._GITHUB_STAR_MANAGER_KEY = None
        for k, v in self._orig_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _req(self, method, path, body=None, headers=None):
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=body,
            headers=headers or {},
            method=method,
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            raw = e.read().decode("utf-8", errors="replace")
            code = e.code
            e.close()
            try:
                parsed = json.loads(raw)
            except Exception:
                parsed = {"raw": raw}
            return code, parsed

    def test_auth_csrf_and_end_to_end_routes(self):
        # 1) 未带鉴权令牌必须返回 401
        st_unauth, _ = self._req("GET", "/api/github/star/status")
        self.assertEqual(st_unauth, 401)

        auth_hdrs = {
            "X-Console-Token": "star-test-auth-token",
            "Content-Type": "application/json",
            "Origin": f"http://127.0.0.1:{self.port}",
        }

        # 2) 跨站 Origin 写请求必须被 403 拦截
        evil_hdrs = dict(auth_hdrs, Origin="https://evil.example.com")
        st_csrf, _ = self._req("POST", "/api/github/star/instant", body=b"{}", headers=evil_hdrs)
        self.assertEqual(st_csrf, 403)

        # 3) 正常状态查询 + 无本机凭据时直接返回 open_repo
        with mock.patch.object(github_star, "_http_json", return_value=(200, {}, {"stargazers_count": 256}, "")):
            st_get, data_get = self._req("GET", "/api/github/star/status?force=1", headers={"X-Console-Token": "star-test-auth-token"})
            self.assertEqual(st_get, 200)
            self.assertEqual(data_get["star"]["stargazers_count"], 256)
            self.assertFalse(data_get["star"]["can_instant_star"])

            st_go, data_go = self._req("POST", "/api/github/star/instant", body=b"{}", headers=auth_hdrs)
            self.assertEqual(st_go, 200)
            self.assertEqual(data_go["status"], "open_repo")
            self.assertEqual(data_go["repo_url"], "https://github.com/panda-z519/colab-gpu-console")

    def test_frontend_no_modal_and_instant_or_direct_open_behavior(self):
        html = (ROOT_DIR / "web" / "index.html").read_text(encoding="utf-8")
        # 确认无反人类验证码弹窗
        self.assertNotIn("githubStarModal", html)
        self.assertNotIn("ghStarUserCode", html)
        for token in (
            "githubStarSplit",
            "btnTopGithubStar",
            "topGithubStarCount",
            "btnMenuGithubStar",
            "btnIosPrefGithubStar",
            "/api/github/star/status",
            "/api/github/star/instant",
        ):
            self.assertIn(token, html)

        # Node 真执行前端点击控制器：验证无本机凭据同步 window.open，有本机凭据静默 POST instant
        node_bin = shutil.which("node")
        if node_bin:
            start_marker = "const GithubStarState = {"
            end_marker = 'document.getElementById("btnTopGithubStar")?.addEventListener'
            idx = html.index(start_marker)
            end = html.index(end_marker, idx)
            snippet = html[idx:end]
            js_test = (
                "const assert = require('assert');\n"
                "const opened = [];\n"
                "let openReturnVal = {};\n"
                "const apiCalls = [];\n"
                "const toasts = [];\n"
                "const window = { open(u, t, f) { opened.push([u, t, f]); return openReturnVal; } };\n"
                "const document = { getElementById() { return { tagName: 'BUTTON', classList: { toggle() {} }, textContent: '', title: '', disabled: false }; } };\n"
                "function showToast(m) { toasts.push(m); }\n"
                "let nextApiResp = { ok: true, status: 'starred', msg: '已自动点亮 Star ⭐', star: { repo: 'panda-z519/colab-gpu-console', starred: true, stargazers_count: 10, can_instant_star: true } };\n"
                "async function apiRequest(url, opts) {\n"
                "  apiCalls.push([url, opts]);\n"
                "  return nextApiResp;\n"
                "}\n"
                + snippet
                + "\n(async () => {\n"
                "  assert.strictEqual(formatStarCountShort(0), '0');\n"
                "  assert.strictEqual(formatStarCountShort(999), '999');\n"
                "  assert.strictEqual(formatStarCountShort(1000), '1k');\n"
                "  assert.strictEqual(formatStarCountShort(1540), '1.5k');\n"
                "  assert.strictEqual(formatStarCountShort(12345), '12.3k');\n"
                "  assert.strictEqual(formatStarCountShort(null), '');\n"
                "  // 1) 普通用户无本机凭据 -> 同步直跳 GitHub 仓库页，不调 POST\n"
                "  GithubStarState.info = { repo: 'panda-z519/colab-gpu-console', starred: false, can_instant_star: false };\n"
                "  handleGithubStarClick();\n"
                "  assert.strictEqual(opened.length, 1);\n"
                "  assert.strictEqual(opened[0][0], 'https://github.com/panda-z519/colab-gpu-console');\n"
                "  assert.strictEqual(apiCalls.length, 0);\n"
                "  assert.strictEqual(GithubStarState.pendingVisibilityRefresh, true);\n"
                "  // 2) 本机有凭据 -> 无跳转、直接静默 POST /api/github/star/instant 并置 starred=true\n"
                "  opened.length = 0;\n"
                "  GithubStarState.info = { repo: 'panda-z519/colab-gpu-console', starred: false, can_instant_star: true };\n"
                "  handleGithubStarClick();\n"
                "  await new Promise(r => setTimeout(r, 20));\n"
                "  assert.strictEqual(opened.length, 0);\n"
                "  assert.strictEqual(apiCalls.length, 1);\n"
                "  assert.strictEqual(apiCalls[0][0], '/api/github/star/instant');\n"
                "  assert.strictEqual(GithubStarState.info.starred, true);\n"
                "  // 3) 回归 Medium #2：异步回落 window.open 被浏览器拦截返回 null 时，不置刷新标记并给出拦截提示\n"
                "  openReturnVal = null;\n"
                "  toasts.length = 0;\n"
                "  GithubStarState.pendingVisibilityRefresh = false;\n"
                "  GithubStarState.info = { repo: 'panda-z519/colab-gpu-console', starred: false, can_instant_star: true };\n"
                "  nextApiResp = { ok: true, status: 'open_repo', repo_url: 'https://github.com/panda-z519/colab-gpu-console', star: { repo: 'panda-z519/colab-gpu-console', starred: false, can_instant_star: false } };\n"
                "  handleGithubStarClick();\n"
                "  await new Promise(r => setTimeout(r, 20));\n"
                "  assert.strictEqual(GithubStarState.pendingVisibilityRefresh, false);\n"
                "  assert.ok(toasts[toasts.length - 1].includes('拦截'));\n"
                "  assert.strictEqual(GithubStarState.info.can_instant_star, false);\n"
                "})().catch(err => { console.error(err); process.exit(1); });\n"
            )
            res = subprocess.run([node_bin, "-e", js_test], capture_output=True, text=True, timeout=10, check=False)
            self.assertEqual(res.returncode, 0, msg=res.stderr)


if __name__ == "__main__":
    unittest.main()
