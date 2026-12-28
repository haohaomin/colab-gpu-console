#!/usr/bin/env python3
"""Colab 多账号池与硬限制 1 账号 1 机器（最多 5 个账号 = 5 台机器）测试（覆盖 M1–M8）。"""

import base64
import json
import os
import stat
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "app") not in sys.path:
    sys.path.insert(0, str(ROOT / "app"))

import account_pool  # noqa: E402
import server  # noqa: E402


class TestAccountPoolIsolation(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="colab-multi-acct-")
        self.addCleanup(self.tmp.cleanup)
        self.priv = Path(self.tmp.name)

    def test_m1_m2_default_inheritance_add_cap_5_and_0700_sandbox(self):
        # M1：初始即存在 default 主账号，且沿用进程既有 HOME
        accts = account_pool.list_accounts(self.priv)
        self.assertEqual(len(accts), 1)
        self.assertEqual(accts[0]["id"], "default")
        self.assertTrue(accts[0]["is_default"])
        self.assertIsNone(account_pool.get_account_home(self.priv, "default"))

        orig_home = os.environ.get("HOME")
        env_def = account_pool.build_account_env(self.priv, "default", base_env={"HOME": "/home/colab", "COLAB_API_PROJECT": "proj-main"})
        self.assertEqual(env_def["HOME"], "/home/colab")
        self.assertEqual(env_def["COLAB_ACCOUNT_ID"], "default")
        self.assertEqual(env_def.get("COLAB_API_PROJECT"), "proj-main")

        # M2：依次新增第 2~5 个账号，校验独立 0700 沙箱与环境变量隔离；第 6 个被硬上限拒绝
        added_ids = []
        for idx in range(2, 6):
            ok, msg, obj = account_pool.add_account(self.priv, label=f"测试号 {idx}")
            self.assertTrue(ok, msg)
            self.assertEqual(obj["id"], f"acct-{idx}")
            added_ids.append(obj["id"])
            home = account_pool.get_account_home(self.priv, obj["id"])
            self.assertTrue(home.is_dir())
            self.assertEqual(stat.S_IMODE(home.stat().st_mode), 0o700)

        ok6, msg6, obj6 = account_pool.add_account(self.priv, label="超限号")
        self.assertFalse(ok6)
        self.assertIsNone(obj6)
        self.assertIn("最多支持绑定 5", msg6)

        # 非默认账号隔离 env 不污染全局 os.environ 且剥离主账号 COLAB_API_PROJECT
        env2 = account_pool.build_account_env(
            self.priv,
            "acct-2",
            base_env={"HOME": "/home/colab", "COLAB_API_PROJECT": "proj-main"},
        )
        self.assertNotEqual(env2["HOME"], "/home/colab")
        self.assertTrue(env2["HOME"].endswith("/accounts/acct-2/home"))
        self.assertEqual(env2["PYTHON_KEYRING_BACKEND"], "keyrings.alt.file.PlaintextKeyring")
        self.assertNotIn("COLAB_API_PROJECT", env2)
        self.assertTrue(env2["COLAB_API_PROJECT_CACHE"].endswith("/accounts/acct-2/home/colab-api-project.txt"))
        self.assertEqual(os.environ.get("HOME"), orig_home)

        # 路径穿越 ID 拒绝
        with self.assertRaises(ValueError):
            account_pool.get_account_home(self.priv, "../escape")
        self.assertFalse(account_pool.is_valid_account_id("../escape"))

        # accounts.json 权限为 0600
        idx_file = self.priv / "accounts" / "accounts.json"
        self.assertEqual(stat.S_IMODE(idx_file.stat().st_mode), 0o600)

    def test_m2_extract_email_from_jwt_id_token_and_rename_delete(self):
        payload = base64.urlsafe_b64encode(json.dumps({"email": "alice@example.com"}).encode("utf-8")).decode("ascii").rstrip("=")
        fake_creds = mock.Mock(id_token=f"hdr.{payload}.sig", token="")
        self.assertEqual(account_pool.extract_email_from_credentials(fake_creds), "alice@example.com")

        ok, _, obj = account_pool.add_account(self.priv, label="备用号")
        self.assertTrue(ok)
        ok_u, _, upd = account_pool.update_account(self.priv, obj["id"], label="二号机", email="alice@example.com")
        self.assertTrue(ok_u)
        self.assertEqual(upd["label"], "二号机")
        self.assertEqual(upd["email"], "alice@example.com")

        # 默认主账号不可删除
        ok_del_def, msg_del_def = account_pool.delete_account(self.priv, "default")
        self.assertFalse(ok_del_def)
        self.assertIn("主账号不可删除", msg_del_def)

        # 非默认账号删除后目录同步清理
        acct_home = account_pool.get_account_home(self.priv, obj["id"])
        self.assertTrue(acct_home.is_dir())
        ok_del, _ = account_pool.delete_account(self.priv, obj["id"])
        self.assertTrue(ok_del)
        self.assertFalse(acct_home.exists())


class TestHardOneAccountOneMachineEnforcement(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="colab-server-acct-")
        self.addCleanup(self.tmp.cleanup)
        self.priv = Path(self.tmp.name)
        (self.priv / "logs").mkdir(parents=True, exist_ok=True)
        (self.priv / "credentials").mkdir(parents=True, exist_ok=True)

    def test_m3_evaluate_machines_hard_blocks_duplicate_account_and_allows_distinct(self):
        with mock.patch.object(server, "PRIVATE_DIR", self.priv), \
             mock.patch.object(server, "LOG_DIR", self.priv / "logs"):
            account_pool.add_account(self.priv, label="账号 #2")
            account_pool.add_account(self.priv, label="账号 #3")

            # 反例：2 台机器都绑定 default -> 硬拦截
            m_dup = [
                {"slot_id": 1, "label": "机器 #1", "accountId": "default", "gpuPool": ["g4"], "keepaliveOnly": True},
                {"slot_id": 2, "label": "机器 #2", "accountId": "default", "gpuPool": ["a100"], "keepaliveOnly": True},
            ]
            ok_dup, errs_dup, _ = server.evaluate_machines_config(m_dup, {}, strict=True)
            self.assertFalse(ok_dup)
            self.assertTrue(any("重复绑定了同一 Colab 账号" in e for e in errs_dup))

            # 反例：绑定不存在的账号 -> 硬拦截
            m_bad = [
                {"slot_id": 1, "label": "机器 #1", "accountId": "acct-99", "gpuPool": ["g4"], "keepaliveOnly": True},
            ]
            ok_bad, errs_bad, _ = server.evaluate_machines_config(m_bad, {}, strict=True)
            self.assertFalse(ok_bad)
            self.assertTrue(any("不存在" in e for e in errs_bad))

            # 正例：3 台机器分别绑定 default / acct-2 / acct-3 -> 放行
            m_ok_list = [
                {"slot_id": 1, "label": "机器 #1", "accountId": "default", "gpuPool": ["g4"], "keepaliveOnly": True},
                {"slot_id": 2, "label": "机器 #2", "accountId": "acct-2", "gpuPool": ["a100"], "keepaliveOnly": True},
                {"slot_id": 3, "label": "机器 #3", "accountId": "acct-3", "gpuPool": ["h100"], "keepaliveOnly": True},
            ]
            ok_good, errs_good, norm = server.evaluate_machines_config(m_ok_list, {}, strict=True)
            self.assertTrue(ok_good, errs_good)
            self.assertEqual([n["accountId"] for n in norm], ["default", "acct-2", "acct-3"])

    def test_m3_m5_m8_runtime_slot_conflict_delete_guard_and_per_account_stop_env(self):
        with mock.patch.object(server, "PRIVATE_DIR", self.priv), \
             mock.patch.object(server, "LOG_DIR", self.priv / "logs"):
            account_pool.add_account(self.priv, label="二号账号")

            # 模拟槽位 1 正在运行并占用 default
            (self.priv / "slot-1.status.json").write_text(
                json.dumps({"slot_id": 1, "account_id": "default", "state": "online"}),
                encoding="utf-8",
            )
            cfg = {
                "gpuPool": ["g4"],
                "machines": [
                    {"slot_id": 1, "label": "机器 #1", "accountId": "default", "gpuPool": ["g4"], "keepaliveOnly": True},
                    {"slot_id": 2, "label": "机器 #2", "accountId": "default", "gpuPool": ["g4"], "keepaliveOnly": True},
                ],
            }
            with mock.patch.object(server, "get_slot_worker_pid", side_effect=lambda sid: 99999 if sid == 1 else None), \
                 mock.patch.object(server, "list_active_slot_workers", return_value={1: 99999}), \
                 mock.patch.object(server, "get_running_process", return_value=(None, "")), \
                 mock.patch.object(server, "is_stopping", return_value=False), \
                 mock.patch.object(server, "get_external_runtime", return_value={"available": False, "active": False}), \
                 mock.patch.object(server.model_catalog, "scan_drive_files", return_value={"available": False, "files": []}):
                ok_s2, msg_s2, code_s2 = server.start_independent_slot(2, cfg)
                self.assertFalse(ok_s2)
                self.assertEqual(code_s2, 409)
                self.assertIn("正被运行中的机器 #1 占用", msg_s2)

            # M5：删除正被运行中槽位占用的非默认账号必须被拒绝
            (self.priv / "slot-2.status.json").write_text(
                json.dumps({"slot_id": 2, "account_id": "acct-2", "state": "acquiring"}),
                encoding="utf-8",
            )
            with mock.patch.object(server, "list_active_slot_workers", return_value={2: 88888}):
                res_del = server.delete_colab_account_safe("acct-2")
                self.assertFalse(res_del["ok"])
                self.assertIn("正被运行中的机器 #2 使用", res_del["msg"])

            # M8：stop_orphan_session 对非默认账号必须注入对应账号的隔离 HOME env
            captured_env = {}

            def _fake_run(cmd, **kwargs):
                captured_env.update(kwargs.get("env") or {})
                return mock.Mock(returncode=0, stdout="stopped", stderr="")

            with mock.patch.object(server, "get_account_cloud_sessions", return_value={"known": True, "items": []}), \
                 mock.patch.object(server.subprocess, "run", side_effect=_fake_run):
                res_stop = server.stop_orphan_session("gpu-g4-s-ext0001", account_id="acct-2")
            self.assertTrue(res_stop["ok"], res_stop)
            self.assertEqual(captured_env.get("COLAB_ACCOUNT_ID"), "acct-2")
            self.assertTrue((captured_env.get("HOME") or "").endswith("/accounts/acct-2/home"))

    def test_m4_concurrent_build_account_env_thread_safe(self):
        for i in range(2, 6):
            account_pool.add_account(self.priv, label=f"并发号 {i}")
        results = {}
        errors = []

        def _worker(aid):
            try:
                for _ in range(20):
                    env = account_pool.build_account_env(self.priv, aid, base_env={"HOME": "/home/colab"})
                    results[aid] = env["HOME"]
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=_worker, args=(aid,)) for aid in ("default", "acct-2", "acct-3", "acct-4", "acct-5")]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        self.assertEqual(results["default"], "/home/colab")
        for i in range(2, 6):
            self.assertTrue(results[f"acct-{i}"].endswith(f"/accounts/acct-{i}/home"))

    def test_strict_ocr_fixes_and_cloud_occupied_account_block(self):
        """覆盖本轮严格审查关键回归与用户新增约束（云端已有/未认领机器禁开）。"""
        import shutil as _shutil
        import time as _time
        from app import gateway, model_catalog

        with mock.patch.object(server, "PRIVATE_DIR", self.priv), \
             mock.patch.object(server, "CONFIG_FILE", self.priv / "console-config.json"), \
             mock.patch.object(server, "LOG_DIR", self.priv / "logs"):
            # 1. 非默认账号沙箱必须自动生成 0600 SSH 密钥对（避免 colab ssh 部署必败）
            ok_add, _, a2 = account_pool.add_account(self.priv, label="二号机")
            self.assertTrue(ok_add)
            home2 = account_pool.ensure_account_sandbox(self.priv, a2["id"])
            if _shutil.which("ssh-keygen"):
                self.assertTrue((home2 / ".ssh" / "id_ed25519").is_file())
                self.assertTrue((home2 / ".ssh" / "id_ed25519.pub").is_file())
                self.assertEqual(os.stat(home2 / ".ssh" / "id_ed25519").st_mode & 0o777, 0o600)

            # 2. 非法 account_id 绝不能静默回退到 default 主账号
            self.assertEqual(account_pool.parse_account_id("../escape"), ("", False))
            self.assertEqual(account_pool.parse_account_id("acct bad!"), ("", False))
            self.assertEqual(account_pool.parse_account_id(""), ("default", True))
            res_bad_logout = server.setup_colab_logout("../escape")
            self.assertFalse(res_bad_logout["ok"])
            self.assertIn("无效", res_bad_logout["msg"])
            res_bad_stop = server.stop_single_instance(session_name="g4-ninfer", account_id="../escape")
            self.assertFalse(res_bad_stop["ok"])

            # 3. 账号命名空间隔离键：default 保持裸会话名，扩展账号加前缀防互踩
            self.assertEqual(account_pool.account_scoped_key("default", "g4-ninfer"), "g4-ninfer")
            self.assertEqual(account_pool.account_scoped_key("acct-2", "g4-ninfer"), "acct-2--g4-ninfer")

            # 4. 统一网关路由表必须扫描全部 1..5 槽位（含 #4/#5）
            (self.priv / "slot-4.status.json").write_text(
                json.dumps({"slot_id": 4, "state": "online", "internal_port": 18104, "model_id": "m4", "session": "g4-ninfer-4"}),
                encoding="utf-8",
            )
            (self.priv / "slot-5.status.json").write_text(
                json.dumps({"slot_id": 5, "state": "online", "internal_port": 18105, "model_id": "m5", "session": "h100-ninfer-5"}),
                encoding="utf-8",
            )
            with mock.patch.object(server, "list_active_slot_workers", return_value={4: 44444, 5: 55555}):
                routes45 = server.build_gateway_routes()
            self.assertEqual({r["internal_port"] for r in routes45}, {18104, 18105})

            # 5. 用户核心规则：账号云端已有未认领孤儿机器时，严禁继续新开机器（返回 409）
            cfg = {
                "machines": [
                    {"slot_id": 1, "label": "机器 #1", "accountId": "default", "gpuPool": ["g4"], "keepaliveOnly": True},
                    {"slot_id": 2, "label": "机器 #2", "accountId": "acct-2", "gpuPool": ["g4"], "keepaliveOnly": True},
                ]
            }
            orphan_cloud = {
                "known": True,
                "items": [{"name": "?", "orphaned": True, "endpoint": "gpu-g4-s-use5c1-ext999", "hardware": "G4"}],
                "error": "",
            }
            busy_usage = {"known": True, "balance": 2000.0, "rate": 12.35, "assignments": 1, "error": ""}
            with mock.patch.object(server, "list_active_slot_workers", return_value={}), \
                 mock.patch.object(server, "get_account_usage", return_value=busy_usage), \
                 mock.patch.object(server, "get_account_cloud_sessions", return_value=orphan_cloud):
                ok_occ, msg_occ, code_occ = server.start_independent_slot(1, cfg)
                self.assertFalse(ok_occ)
                self.assertEqual(code_occ, 409)
                self.assertIn("1 账号 1 台机器", msg_occ)
                self.assertIn("gpu-g4-s-use5c1-ext999", msg_occ)

            # 即使 cloud.items 暂为空但 usage.assignments >= 1 也必须拦截
            with mock.patch.object(server, "list_active_slot_workers", return_value={}), \
                 mock.patch.object(server, "get_account_usage", return_value=busy_usage), \
                 mock.patch.object(server, "get_account_cloud_sessions", return_value={"known": True, "items": [], "error": ""}):
                ok_occ2, msg_occ2, code_occ2 = server.start_independent_slot(2, cfg)
                self.assertFalse(ok_occ2)
                self.assertEqual(code_occ2, 409)
                self.assertIn("1 账号 1 台机器", msg_occ2)

            # overview 必须带出 cloud_occupied=True 供前端禁开提示
            ov = server.get_accounts_overview(cfg, default_usage=busy_usage, default_cloud=orphan_cloud)
            def_ov = next(x for x in ov if x["id"] == "default")
            self.assertTrue(def_ov["cloud_occupied"])
            self.assertTrue(def_ov["has_orphan"])
            self.assertIn("gpu-g4-s-use5c1-ext999", def_ov["cloud_occupied_reason"])

            # 6. _get_extra_account_snapshot 并发单飞（Singleflight）：多线程同时穿透仅调 1 次 CLI
            calls = []

            def _slow_probe(aid):
                calls.append(aid)
                _time.sleep(0.08)
                return (
                    {"known": True, "balance": 50.0, "rate": 0.0, "assignments": 0, "error": ""},
                    {"known": True, "items": [], "error": ""},
                )

            server._invalidate_account_probe_cache("acct-2")
            with mock.patch.object(server, "_probe_extra_account_cli", side_effect=_slow_probe):
                ts = [threading.Thread(target=server._get_extra_account_snapshot, args=("acct-2", False)) for _ in range(5)]
                for t in ts:
                    t.start()
                for t in ts:
                    t.join()
            self.assertEqual(len(calls), 1, f"Singleflight 失效，实际触发 {len(calls)} 次探测")

            # 7. OAuth 进行中删除账号后，setup_colab_finish 必须拒绝且不得复活沙箱目录
            fid = "flow_deleted_test"
            with server._OAUTH_FLOWS_LOCK:
                server._COLAB_OAUTH_FLOWS[fid] = {"flow": mock.Mock(), "created": _time.monotonic(), "account_id": "acct-2"}
            del_res = server.delete_colab_account_safe("acct-2")
            self.assertTrue(del_res["ok"])
            fin_res = server.setup_colab_finish(fid, "4/0fake_oauth_code_123456")
            self.assertFalse(fin_res["ok"])
            self.assertIn("已被删除", fin_res["msg"])
            self.assertFalse((self.priv / "accounts" / "acct-2").exists())

            # 8. gateway 双重编码路径穿越拒绝 & model_catalog 明确 404 拒绝伪造小体积
            self.assertTrue(gateway._has_unsafe_path_chars("/v1/%252e%252e/secret"))
            with mock.patch.object(model_catalog, "list_hf_model_files", return_value={"ok": False, "http_status": 404, "msg": "仓库不存在"}):
                with self.assertRaises(ValueError):
                    model_catalog.normalize_selected_model(
                        {
                            "name": "fake.gguf",
                            "source": "hf",
                            "hf_repo": "nobody/not-exist-404",
                            "hf_file": "fake.gguf",
                            "size": 1024,
                        },
                        strict=True,
                        verify_remote_hf=True,
                    )

    def test_cli_daily_window_stop_releases_extra_accounts(self):
        """验证 CLI `daily-window.sh stop` 会遍历非默认账号沙箱并释放其云端会话，不留孤儿扣费。"""
        import subprocess as sp

        ok_add, _, a2 = account_pool.add_account(self.priv, label="二号机")
        self.assertTrue(ok_add)
        home2 = account_pool.ensure_account_sandbox(self.priv, a2["id"])
        kr2 = home2 / ".local" / "share" / "python_keyring" / "keyring_pass.cfg"
        kr2.write_text("[google-colab-cli]\noauth_token = fake-token-acct2\n", encoding="utf-8")

        fake_bin = self.priv.parent / "fake_bin"
        fake_bin.mkdir(parents=True, exist_ok=True)
        call_log = self.priv.parent / "colab_calls.log"
        fake_colab = fake_bin / "colab"
        fake_colab.write_text(
            "#!/bin/bash\n"
            f"printf '%s|%s\\n' \"$HOME\" \"$*\" >> {json.dumps(str(call_log))}\n"
            "if [ \"$1\" = \"sessions\" ]; then\n"
            "  if [[ \"$HOME\" == *\"/accounts/acct-2/home\" ]]; then\n"
            "    echo '  [g4-ninfer] G4 (gpu-g4-s-acct2xyz)'\n"
            "  fi\n"
            "  exit 0\n"
            "fi\n"
            "exit 0\n",
            encoding="utf-8",
        )
        os.chmod(fake_colab, 0o755)

        env = os.environ.copy()
        env["COLAB_PRIVATE_DIR"] = str(self.priv)
        env["PATH"] = f"{fake_bin}:{env.get('PATH', '')}"
        proc = sp.run(
            ["bash", str(Path(__file__).resolve().parent.parent / "scripts" / "ninfer" / "daily-window.sh"), "stop"],
            env=env,
            capture_output=True,
            text=True,
            timeout=25,
        )
        self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")
        calls = call_log.read_text(encoding="utf-8").splitlines()
        self.assertTrue(
            any("/accounts/acct-2/home|stop -s g4-ninfer" in ln for ln in calls),
            f"未检测到非默认账号 acct-2 隔离沙箱的 colab stop 调用：{calls}",
        )


if __name__ == "__main__":
    unittest.main()
