#!/usr/bin/env python3
"""覆盖配置草稿保存、跨端暂不处理、多账号准入/Fail-Fast、多账号 CU 止损与前端去重逻辑的离线隔离单测。"""

import http.client
from http.server import ThreadingHTTPServer
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "scripts" / "ninfer"))

import account_pool  # noqa: E402
import server  # noqa: E402
import slot_worker  # noqa: E402


class SaveReadinessAndMultiAccountTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.private_dir = self.tmp_dir / "private"
        self.private_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir = self.private_dir / "logs"
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.config_file = self.private_dir / "console_config.json"

        self._patches = [
            mock.patch.object(server, "PRIVATE_DIR", self.private_dir),
            mock.patch.object(server, "LOG_DIR", self.logs_dir),
            mock.patch.object(server, "CONFIG_FILE", self.config_file),
            mock.patch.object(server, "PID_FILE", self.private_dir / "daily-window.pid"),
            mock.patch.object(server, "STATUS_FILE", self.private_dir / "daily-window.status"),
            mock.patch.object(server, "PAUSE_FILE", self.private_dir / "daily-window.paused"),
            mock.patch.object(server, "STOPPING_FILE", self.private_dir / "daily-window.stopping"),
            mock.patch.object(server, "EXPLICIT_STOP_FILE", self.private_dir / "daily-window.explicit-stop"),
            mock.patch.object(server, "RESUME_FILE", self.private_dir / ".resume-on-boot"),
            mock.patch.object(server, "WINNER_FILE", self.private_dir / "winner.session"),
            mock.patch.object(server, "META_FILE", self.private_dir / "runtime.meta"),
            mock.patch.object(server, "SLOTS_FILE", self.private_dir / "cluster-slots.json"),
            mock.patch.object(server, "CONSOLE_AUTH_TOKEN", ""),
            mock.patch.dict(os.environ, {"COLAB_DISABLE_AUTO_ONBOARDING_CHECK": "1"}),
        ]
        for p in self._patches:
            p.start()
        self.httpd = None
        self.port = 0

    def tearDown(self):
        if self.httpd is not None:
            self.httpd.shutdown()
            self.httpd.server_close()
        for p in reversed(self._patches):
            p.stop()
        self._tmp.cleanup()

    def _start_http(self):
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.ConsoleHandler)
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def _post_json(self, path, payload):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        conn.request(
            "POST",
            path,
            body=body,
            headers={
                "Content-Type": "application/json",
                "Origin": f"http://127.0.0.1:{self.port}",
            },
        )
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="ignore")
        conn.close()
        return resp.status, json.loads(raw)

    def test_s2_s3_incomplete_draft_save_and_per_slot_config_dirty(self):
        """S2/S3：允许保存含未选模型草稿槽位的多机配置，但仍拦截重复账号；按槽位独立判定 config_dirty。"""
        ok_a, _, a2 = account_pool.add_account(self.private_dir, label="副账号2")
        self.assertTrue(ok_a)
        aid2 = a2["id"]
        m_builtin = dict(server.model_catalog.BUILTIN_BY_ID["qwen4-35b-a3b-iq3-xxs-v3"])

        self._start_http()
        with mock.patch.object(server, "_get_drive_scan", return_value={"available": True, "files": []}):
            # 机器 #1 已选模型、机器 #2 空白草稿 -> 必须允许落盘保存
            st, data = self._post_json("/api/config", {
                "targetMachines": 2,
                "machines": [
                    {"slot_id": 1, "label": "机器 #1", "accountId": "default", "gpuPool": ["g4"], "selectedModel": m_builtin, "keepaliveOnly": False},
                    {"slot_id": 2, "label": "机器 #2", "accountId": aid2, "gpuPool": ["l4"], "selectedModel": None, "keepaliveOnly": False},
                ],
            })
            self.assertEqual(st, 200, data)
            self.assertTrue(data["ok"])
            saved_cfg = server.load_config()
            self.assertEqual(len(saved_cfg["machines"]), 2)
            self.assertIsNone(saved_cfg["machines"][1]["selectedModel"])

            # 反例：跨槽位重复绑定同一账号依然严格返回 400
            st_dup, data_dup = self._post_json("/api/config", {
                "targetMachines": 2,
                "machines": [
                    {"slot_id": 1, "label": "机器 #1", "accountId": "default", "gpuPool": ["g4"], "selectedModel": m_builtin, "keepaliveOnly": False},
                    {"slot_id": 2, "label": "机器 #2", "accountId": "default", "gpuPool": ["l4"], "selectedModel": None, "keepaliveOnly": False},
                ],
            })
            self.assertEqual(st_dup, 400)
            self.assertIn("重复绑定", data_dup["msg"])

        # 按槽位独立判定 config_dirty：仅改待命槽位 #2 时，运行中槽位 #1 必须仍为 False
        plan1 = {
            "slot_id": 1,
            "accountId": "default",
            "gpuPool": ["g4"],
            "selectedModel": dict(saved_cfg["machines"][0]["selectedModel"]),
            "keepaliveOnly": False,
        }
        (self.private_dir / "slot-1.plan.json").write_text(json.dumps(plan1), encoding="utf-8")
        with mock.patch.object(server, "get_slot_worker_pid", side_effect=lambda sid: 99991 if sid == 1 else None):
            cur_cfg = server.load_config()
            self.assertFalse(server.is_slot_config_dirty(1, cur_cfg))
            # 修改机器 #1 的显卡池后仅槽位 #1 标 dirty
            cur_cfg["machines"][0]["gpuPool"] = ["g4", "a100"]
            self.assertTrue(server.is_slot_config_dirty(1, cur_cfg))
            self.assertFalse(server.is_slot_config_dirty(2, cur_cfg))

    def test_s5_backend_deferred_orphans_persist_prune_and_clear(self):
        """S5/4A：外部孤儿机「暂不处理」持久化到后端 0600 文件，云端消失自动清理，非法输入返回 400。"""
        ok_a, _, a2 = account_pool.add_account(self.private_dir, label="副号2")
        self.assertTrue(ok_a)
        aid2 = a2["id"]
        self._start_http()

        st, res = self._post_json("/api/action", {
            "action": "defer_orphan",
            "account_id": aid2,
            "endpoint": "ep-orphan-987",
            "deferred": True,
        })
        self.assertEqual(st, 200, res)
        self.assertTrue(res["ok"])
        items = server.load_deferred_orphans()
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["key"], f"{aid2}::ep-orphan-987")

        # 反例：非法账号或非法布尔值报错
        st_bad, _ = self._post_json("/api/action", {"action": "defer_orphan", "account_id": "../bad", "endpoint": "ep-1", "deferred": True})
        self.assertEqual(st_bad, 400)
        st_bad2, _ = self._post_json("/api/action", {"action": "defer_orphan", "account_id": aid2, "endpoint": "ep-1", "deferred": "not-bool"})
        self.assertEqual(st_bad2, 400)

        # 当 aid2 云端探针 known 且该孤儿机不再存在时自动清理
        pruned = server.prune_deferred_orphans([], known_account_ids=[aid2])
        self.assertEqual(pruned, [])
        self.assertEqual(server.load_deferred_orphans(), [])

    def test_s7_s8_s13_s14_multi_account_preflight_readiness_and_gcp_project(self):
        """S7/S8/S13/S14：主账号未登不误锁正常副账号；缺 GCP 工作区标 blocked 禁止选中/启动；手填 Project ID 隔离写入。"""
        ok_a, _, a2 = account_pool.add_account(self.private_dir, label="可用副号")
        self.assertTrue(ok_a)
        aid2 = a2["id"]
        m_builtin = dict(server.model_catalog.BUILTIN_BY_ID["qwen4-35b-a3b-iq3-xxs-v3"])

        # 1) 主账号未登录（0 CU），但槽位 #1 绑定可用副号（60 CU）-> 门禁放行不误锁
        cfg = server.normalize_config({
            "targetMachines": 1,
            "machines": [
                {"slot_id": 1, "label": "机器 #1", "accountId": aid2, "gpuPool": ["g4"], "selectedModel": m_builtin, "keepaliveOnly": False}
            ],
        })
        accounts_ov = [
            {"id": "default", "label": "主账号", "known": False, "balance": None, "authorized": False, "readiness": {"ready": False, "selectable": False, "status": "blocked", "blocker_code": "NO_AUTH", "blocker_title": "未授权登录"}},
            {"id": aid2, "label": "可用副号", "known": True, "balance": 60.0, "authorized": True, "cloud_occupied": False, "readiness": {"ready": True, "selectable": True, "status": "ready", "blocker_code": ""}},
        ]
        pf = server.evaluate_preflight_gate(
            cfg,
            {"ok": False, "msg": "主账号未登录"},
            {"known": False, "balance": None, "error": "未登录"},
            {"available": True, "stale": False, "files": [{"name": m_builtin["file"], "kind": "weight", "size": 1024}], "quota": {"known": True, "free": 10**11, "free_text": "100 GiB"}},
            {"known": False, "ok": False},
            {"valid": True, "gpu_pool": ["g4"], "model": m_builtin},
            {"access_mode": "local_forward", "base_url": "http://127.0.0.1:18080"},
            accounts_overview=accounts_ov,
        )
        self.assertTrue(pf["ready"], pf)
        self.assertTrue(pf["slot_gates"][0]["ready"])

        # 2) 为 aid2 写入 NO_GCP_PROJECT 阻断 -> readiness 必须返回 blocked & selectable=False
        account_pool.save_account_readiness(self.private_dir, aid2, {"blocker_code": "NO_GCP_PROJECT", "blocker_detail": "无可用 GCP 项目"})
        rd = server.build_account_readiness(aid2, {"known": True, "balance": 60.0}, {"known": True, "items": []}, True, cfg=cfg)
        self.assertEqual(rd["status"], "blocked")
        self.assertFalse(rd["selectable"])
        self.assertEqual(rd["blocker_code"], "NO_GCP_PROJECT")

        # 3) 手动填写合法 GCP Project ID 隔离落盘（不污染 default），非法 Project ID 返回 400
        self._start_http()
        st_bad, _ = self._post_json("/api/accounts/project", {"account_id": aid2, "project_id": "INVALID_PROJ!!", "verify": False})
        self.assertEqual(st_bad, 400)
        st_ok, res_ok = self._post_json("/api/accounts/project", {"account_id": aid2, "project_id": "my-colab-proj-01", "verify": False})
        self.assertEqual(st_ok, 200, res_ok)
        self.assertEqual(account_pool.get_account_project_id(self.private_dir, aid2), "my-colab-proj-01")
        self.assertEqual(account_pool.get_account_project_id(self.private_dir, "default"), "")

    def test_s9_diag_connectivity_isolated_per_account(self):
        """S9：acct-2 运行中时，对空闲 acct-3 执行指定账号连通自检必须放行且隔离运行，对忙碌 acct-2 拦截。"""
        ok2, _, a2 = account_pool.add_account(self.private_dir, label="忙碌副号")
        ok3, _, a3 = account_pool.add_account(self.private_dir, label="空闲副号")
        self.assertTrue(ok2 and ok3)
        aid2, aid3 = a2["id"], a3["id"]

        fake_proc = mock.MagicMock(returncode=0, stdout="[colab] Session READY.\n", stderr="")
        with mock.patch.object(server, "_running_slots_for_account", side_effect=lambda a: [1] if a == aid2 else []), \
             mock.patch.object(server, "get_account_cloud_sessions", return_value={"known": True, "items": [], "error": ""}), \
             mock.patch.object(server.subprocess, "run", return_value=fake_proc) as run_mock:
            # 忙碌账号被拒绝
            res_busy = server.run_connectivity_diag(target="cpu", account_id=aid2)
            self.assertFalse(res_busy["ok"])
            self.assertIn("使用", res_busy["msg"])

            # 空闲账号正常隔离执行
            res_ok = server.run_connectivity_diag(target="cpu", account_id=aid3)
            self.assertTrue(res_ok["ok"], res_ok)
            self.assertTrue(res_ok["passed"])
            self.assertEqual(res_ok["account_id"], aid3)
            # 确认传入子进程 env 指向 aid3 隔离沙箱
            call_env = run_mock.call_args_list[0].kwargs.get("env") or {}
            self.assertEqual(call_env.get("COLAB_ACCOUNT_ID"), aid3)
            self.assertIn(aid3, call_env.get("HOME", ""))
            # 确认自检结果同步落盘到 aid3 readiness.json
            rd3 = account_pool.load_account_readiness(self.private_dir, aid3)
            self.assertEqual((rd3.get("cpu_check") or {}).get("status"), "passed")

    def test_s10_per_account_cu_guard_isolates_breached_account(self):
        """S10/3A：acct-2 触发 CU 保底线并经二次强制实时复核后，仅精准停止 acct-2 对应槽位，绝不误杀余额充裕的主账号槽位。"""
        ok2, _, a2 = account_pool.add_account(self.private_dir, label="低余额副号")
        self.assertTrue(ok2)
        aid2 = a2["id"]
        server.save_config(server.normalize_config({"minRemainingCu": 10.0, "maxConsumedCu": 0.0}))

        def fake_usage(aid, force=False):
            return {"known": True, "balance": 6.5 if aid == aid2 else 85.0, "rate": 10.0, "assignments": 1}

        with mock.patch.object(server, "get_running_process", return_value=(None, False)), \
             mock.patch.object(server, "list_active_slot_workers", return_value={1: 11111, 2: 22222}), \
             mock.patch.object(server, "_get_running_slot_account_id", side_effect=lambda sid: "default" if sid == 1 else aid2), \
             mock.patch.object(server, "get_colab_usage", side_effect=lambda force=False: fake_usage("default", force)), \
             mock.patch.object(server, "get_account_usage", side_effect=fake_usage), \
             mock.patch.object(server, "get_cloud_sessions", return_value={"known": True, "items": []}), \
             mock.patch.object(server, "get_account_cloud_sessions", return_value={"known": True, "items": []}), \
             mock.patch.object(server, "stop_independent_slot", return_value={"ok": True}) as stop_slot_mock, \
             mock.patch.object(server, "stop_all_independent_slots") as stop_all_mock:
            res = server.maybe_enforce_cu_guard()
            self.assertEqual(res["status"], "triggered")
            self.assertEqual(res["account_id"], aid2)
            stop_slot_mock.assert_called_once_with(2)
            stop_all_mock.assert_not_called()

    def test_s16_s17_slot_worker_fail_fast_blocker_classification(self):
        """S16/S17：slot_worker 精准识别不可重试阻断（工作区/API/账单/0额度/CAPTCHA风控），放行纯缺货与 429。"""
        # 纯缺货与限流不可判为致命阻断
        self.assertIsNone(slot_worker.classify_fatal_blocker("[colab-api] NO_RUNTIMES (allocating G4, code=412): no runtimes available"))
        self.assertIsNone(slot_worker.classify_fatal_blocker("[colab-api] RESOURCE_EXHAUSTED (code=429): rate limit exceeded"))

        # 各类真实账号/平台壁垒必须立即识别
        cases = [
            ("[colab-api] PROJECT_ERROR: 当前 Google 账号下没有可用的 ACTIVE GCP 项目", "NO_GCP_PROJECT"),
            ("[colab-api] SERVICE_DISABLED: colaboratory.googleapis.com has not been used in project", "API_NOT_ENABLED"),
            ("[colab-api] PERMISSION_DENIED: Google Workspace admin has disabled Colab API", "WORKSPACE_BLOCKED"),
            ("[colab-api] FAILED_PRECONDITION: billing account pre-authorization pending", "BILLING_PENDING"),
            ("[colab-api] FAILED_PRECONDITION: insufficient compute units", "ZERO_BALANCE"),
            ("[colab-api] FAILED_PRECONDITION: captcha verification required before continuing", "VERIFICATION_REQUIRED"),
            ("[colab-api] PERMISSION_DENIED (code=403): accelerator H100 not allowed for current subscription plan", "GPU_TIER_INELIGIBLE"),
        ]
        for raw_err, expected_code in cases:
            got = slot_worker.classify_fatal_blocker(raw_err)
            self.assertIsNotNone(got, f"未识别阻断：{raw_err}")
            self.assertEqual(got[0], expected_code, f"分类不符：{raw_err} -> {got}")

        # 边界反例：正常 Creating session 行内 project_id 含 401/workspace 时，瞬态错误绝不可误判为致命阻断
        noisy = "[colab-api] Creating session 'g4-ninfer' (G4/SHAPE_STANDARD, project=my-workspace-0401)...\n[colab-api] UNKNOWN_TEMP_ERR: transient glitch"
        self.assertIsNone(slot_worker.classify_fatal_blocker(noisy))

    def test_code_review_regressions_strict_account_id_and_restart_slot_validation(self):
        """回归：非法 account_id 绝不回退 default；check-readiness(async=true) 拦截非法/不存在账号；restart_slot 拦截重复账号并强刷探针。"""
        # 1) build_account_readiness / _orphan_storage_key 遇非法 ID 严禁回退 default
        bad_rd = server.build_account_readiness("../bad", {"known": True, "balance": 50}, {"known": True, "items": []}, True)
        self.assertEqual(bad_rd["blocker_code"], "INVALID_ACCOUNT")
        self.assertFalse(bad_rd["selectable"])
        self.assertEqual(server._orphan_storage_key("../bad", "ep-1"), "")

        self._start_http()
        # 2) check-readiness(async=true) 对非法账号返回 400、不存在账号返回 404
        st_bad, _ = self._post_json("/api/accounts/check-readiness", {"account_id": "../bad", "async": True})
        self.assertEqual(st_bad, 400)
        st_nf, _ = self._post_json("/api/accounts/check-readiness", {"account_id": "acct-99", "async": True})
        self.assertEqual(st_nf, 404)
        st_bool, _ = self._post_json("/api/accounts/project", {"account_id": False, "project_id": "my-colab-proj-01"})
        self.assertEqual(st_bool, 400)

        # 3) restart_slot 必须校验多机跨槽重复账号（返回 400），且正常重启时传 force_refresh_probes=True
        m_builtin = dict(server.model_catalog.BUILTIN_BY_ID["qwen4-35b-a3b-iq3-xxs-v3"])
        with mock.patch.object(server, "_get_drive_scan", return_value={"available": True, "files": []}):
            st_dup, data_dup = self._post_json("/api/action", {
                "action": "restart_slot",
                "slot_id": 1,
                "config": {
                    "targetMachines": 2,
                    "machines": [
                        {"slot_id": 1, "label": "机器 #1", "accountId": "default", "gpuPool": ["g4"], "selectedModel": m_builtin, "keepaliveOnly": False},
                        {"slot_id": 2, "label": "机器 #2", "accountId": "default", "gpuPool": ["l4"], "selectedModel": None, "keepaliveOnly": False},
                    ],
                },
            })
            self.assertEqual(st_dup, 400)
            self.assertIn("重复绑定", data_dup["msg"])

        with mock.patch.object(server, "get_slot_worker_pid", return_value=12345), \
             mock.patch.object(server, "stop_independent_slot", return_value={"ok": True}), \
             mock.patch.object(server, "start_independent_slot", return_value=(True, "ok", 200)) as start_mock:
            ok_rs, _, st_rs = server.restart_independent_slot(1, server.load_config())
            self.assertTrue(ok_rs)
            self.assertEqual(st_rs, 200)
            self.assertTrue(start_mock.call_args.kwargs.get("force_refresh_probes"))

    def test_s1_s6_s7_frontend_node_vm_save_readiness_and_dedup(self):
        """前端 Node vm 真执行：验证未准入账号禁选、主号未登副号放行、受控机收敛隐藏云端面板与保存徽章四态。"""
        html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
        # 静态守卫：无未定义令牌，且关键新锚点存在
        for forbidden in ("var(--panel)", "var(--panel-2", "var(--mono)", "var(--surface-2)"):
            self.assertNotIn(forbidden, html)
        for required in (
            'id="globalSaveBadge"',
            'id="drawerSaveBadge"',
            'id="clusterCommandBar"',
            'id="healthAccountsWrap"',
            'id="settingsCuAccountsWrap"',
            'id="settingsDirtyConfirmBar"',
            'id="diagAccountSelect"',
            'id="selftestModelSelect"',
            'id="remoteTargetSelect"',
            "function getAccountReadiness(",
            "function scheduleAutoSave(",
            "function updateSaveBadgeUi(",
            "/api/accounts/project",
            "/api/accounts/check-readiness",
            "defer_orphan",
            "restart_slot",
        ):
            self.assertIn(required, html)

        # 提取主 <script> 内核心函数在 Node vm 中真执行
        scripts = re.findall(r"<script>([\s\S]*?)</script>", html)
        main_js = scripts[-1]

        def extract_fn(name):
            idx = main_js.index(f"function {name}(")
            brace = main_js.index("{", idx)
            depth = 0
            for pos in range(brace, len(main_js)):
                ch = main_js[pos]
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        return main_js[idx:pos + 1]
            raise AssertionError(f"无法提取函数 {name}")

        snippet = "\n\n".join(extract_fn(fn) for fn in ("getAccountReadiness", "updateSaveBadgeUi"))
        harness = f"""
const vm = require("vm");
const elements = {{
  globalSaveBadge: {{ className: "", textContent: "", title: "" }},
  drawerSaveBadge: {{ className: "", textContent: "", title: "" }},
}};
const sandbox = {{
  App: {{ saveState: "saving", draftDirty: true, lastSavedAt: "14:20:00", lastSaveError: "" }},
  document: {{ getElementById: id => elements[id] || null }},
  setClassIfChanged: (el, cls) => {{ el.className = cls; }},
  setTextIfChanged: (el, txt) => {{ el.textContent = txt; }},
}};
vm.createContext(sandbox);
vm.runInContext({json.dumps(snippet)}, sandbox);

// 1. 准入状态与下拉框禁选验证（A2）
const rdNoProj = sandbox.getAccountReadiness({{ id: "acct-2", authorized: true, known: true, balance: 50, readiness: {{ ready: false, selectable: false, status: "blocked", blocker_code: "NO_GCP_PROJECT", blocker_title: "缺少 GCP 工作区项目" }} }});
const rdZero = sandbox.getAccountReadiness({{ id: "acct-3", authorized: true, known: true, balance: 0 }});
const rdOk = sandbox.getAccountReadiness({{ id: "acct-4", authorized: true, known: true, balance: 45, readiness: {{ ready: true, selectable: true, status: "ready", blocker_code: "" }} }});

// 2. 保存状态徽章四态验证（S1/S12）
sandbox.updateSaveBadgeUi();
const savingTxt = elements.globalSaveBadge.textContent;
sandbox.App.saveState = "saved";
sandbox.App.draftDirty = false;
sandbox.updateSaveBadgeUi();
const savedTxt = elements.globalSaveBadge.textContent;
sandbox.App.saveState = "error";
sandbox.App.lastSaveError = "timeout";
sandbox.updateSaveBadgeUi();
const errTxt = elements.drawerSaveBadge.textContent;

console.log(JSON.stringify({{
  noProjSelectable: rdNoProj.selectable,
  zeroSelectable: rdZero.selectable,
  okSelectable: rdOk.selectable,
  savingTxt,
  savedTxt,
  errTxt,
}}));
"""
        proc = subprocess.run(["node", "-e", harness], capture_output=True, text=True, timeout=15)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        out = json.loads(proc.stdout.strip())
        self.assertFalse(out["noProjSelectable"])
        self.assertFalse(out["zeroSelectable"])
        self.assertTrue(out["okSelectable"])
        self.assertIn("保存中", out["savingTxt"])
        self.assertIn("已保存 14:20:00", out["savedTxt"])
        self.assertIn("保存失败", out["errTxt"])

    def test_fleet_cloud_managed_distinct_accounts_and_prereq_jump(self):
        """前端 Node vm 回归：云端管理中置灰标语、多机显示不同账号标识、新建机器前置诊断与直达按钮。"""
        html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
        # 1. 静态钩子与 CSS 守卫
        self.assertIn("is-cloud-managed", html)
        self.assertIn("云端管理中", html)
        self.assertIn("fleet-acct-chip", html)
        self.assertIn("fleetAddHint", html)
        self.assertIn("function evaluateAddMachinePrereq()", html)

        # 2. Node vm 真执行验证 evaluateAddMachinePrereq 全分支 + formatAccountIdentityText
        scripts = re.findall(r"<script(?:\s[^>]*)?>(.*?)</script>", html, flags=re.S | re.I)
        main_js = max(scripts, key=len)

        def extract_fn(name):
            idx = main_js.index(f"function {name}(")
            brace = main_js.index("{", idx)
            depth = 0
            for pos in range(brace, len(main_js)):
                ch = main_js[pos]
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        return main_js[idx:pos + 1]
            raise AssertionError(f"无法提取函数 {name}")

        snippet = "\n\n".join(
            extract_fn(fn)
            for fn in ("getAccountsPool", "getAccountReadiness", "formatAccountIdentityText", "evaluateAddMachinePrereq")
        )
        harness = f"""
const vm = require("vm");
const sandbox = {{
  App: {{
    maxMachines: 5,
    maxAccounts: 5,
    draftMachines: [{{ slot_id: 1, label: "机器 #1", accountId: "default", gpuPool: ["g4"] }}],
    accounts: [],
  }},
}};
vm.createContext(sandbox);
vm.runInContext({json.dumps(snippet)}, sandbox);

// 多账号身份标识区分
const id1 = sandbox.formatAccountIdentityText({{ id: "default", label: "主账号", email: "main@example.com" }}, "default");
const id2 = sandbox.formatAccountIdentityText({{ id: "acct-2", label: "账号 #2", email: "sub2@example.com" }}, "acct-2");

// 场景 A: 空闲账号未授权 -> unauth_free
sandbox.App.accounts = [
  {{ id: "default", label: "主账号", authorized: true, known: true, balance: 100, cloud_occupied: true }},
  {{ id: "acct-2", label: "账号 #2", authorized: false, token_present: false, known: false }},
];
const pUnauth = sandbox.evaluateAddMachinePrereq();

// 场景 B: 空闲账号缺 GCP 工作区 -> blocked_free
sandbox.App.accounts[1] = {{
  id: "acct-2", label: "账号 #2", authorized: true, token_present: true, known: true, balance: 80,
  readiness: {{ ready: false, selectable: false, status: "blocked", blocker_code: "NO_GCP_PROJECT", blocker_title: "缺少 GCP 工作区项目", fix_label: "去创建 GCP 项目" }},
}};
const pBlocked = sandbox.evaluateAddMachinePrereq();

// 场景 C: 空闲账号云端已占坑 -> occupied_free
sandbox.App.accounts[1] = {{
  id: "acct-2", label: "账号 #2", authorized: true, token_present: true, known: true, balance: 80,
  cloud_occupied: true,
  readiness: {{ ready: true, selectable: true, status: "ready", blocker_code: "" }},
}};
const pOccupied = sandbox.evaluateAddMachinePrereq();

// 场景 D: 全部账号均已绑定机器且未满上限 -> need_new_account
sandbox.App.accounts = [
  {{ id: "default", label: "主账号", authorized: true, known: true, balance: 100, cloud_occupied: true }},
];
const pNeedNew = sandbox.evaluateAddMachinePrereq();

// 场景 E: 存在就绪空闲账号 -> ok: true
sandbox.App.accounts.push({{
  id: "acct-3", label: "账号 #3", authorized: true, token_present: true, known: true, balance: 95,
  cloud_occupied: false,
  readiness: {{ ready: true, selectable: true, status: "ready", blocker_code: "" }},
}});
const pReady = sandbox.evaluateAddMachinePrereq();

console.log(JSON.stringify({{ id1, id2, pUnauth, pBlocked, pOccupied, pNeedNew, pReady }}));
"""
        proc = subprocess.run(["node", "-e", harness], capture_output=True, text=True, timeout=15)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        out = json.loads(proc.stdout.strip())
        self.assertNotEqual(out["id1"], out["id2"])
        self.assertIn("main@example.com", out["id1"])
        self.assertIn("sub2@example.com", out["id2"])
        self.assertEqual(out["pUnauth"]["kind"], "unauth_free")
        self.assertEqual(out["pUnauth"]["actionMode"], "auth")
        self.assertEqual(out["pBlocked"]["kind"], "blocked_free")
        self.assertEqual(out["pBlocked"]["actionMode"], "fix")
        self.assertEqual(out["pOccupied"]["kind"], "occupied_free")
        self.assertEqual(out["pOccupied"]["actionMode"], "cloud")
        self.assertEqual(out["pNeedNew"]["kind"], "need_new_account")
        self.assertEqual(out["pNeedNew"]["actionMode"], "add")
        self.assertIsNone(out["pReady"])

    def test_frontend_setup_modal_sync_detects_check_completion_and_progress_sig(self):
        """回归：配置弹窗打开期间，轮询 syncSetupModalFromAccounts 必须感知步骤变化并在检测完成/失败时自动刷新与提示反馈。"""
        if not shutil.which("node"):
            self.skipTest("node 不可用，跳过前端逻辑真执行测试")
        html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
        scripts = re.findall(r"<script(?:\s[^>]*)?>([\s\S]*?)</script>", html)
        main_js = max(scripts, key=len)

        def extract_fn(name: str) -> str:
            marker = f"function {name}("
            idx = main_js.find(marker)
            self.assertGreaterEqual(idx, 0, f"缺少前端函数 {name}")
            brace = main_js.find("{", idx)
            depth = 0
            for pos in range(brace, len(main_js)):
                ch = main_js[pos]
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        return main_js[idx:pos + 1]
            raise AssertionError(f"无法提取函数 {name}")

        snippet = "\n\n".join(
            extract_fn(fn)
            for fn in (
                "formatRoundedCu",
                "getAccountsPool",
                "getAccountById",
                "getAccountReadiness",
                "computeSetupAccountsRenderSig",
                "summarizeAccountCheckResult",
                "syncSetupModalFromAccounts",
                "updateSetupFormVisibility",
            )
        )
        harness = f"""
const vm = require("vm");
const calls = {{ visibility: 0, loadSetup: 0, results: [], toasts: [] }};
const modalEl = {{ classList: {{ contains: (c) => c === "open" }} }};
const bindFormEl = {{ style: {{ display: "" }} }};
const sandbox = {{
  Date,
  Math,
  Number,
  String,
  Boolean,
  Array,
  Object,
  document: {{
    getElementById: (id) => {{
      if (id === "setupModal") return modalEl;
      if (id === "setupColabBindForm") return bindFormEl;
      return null;
    }},
  }},
  App: {{
    accounts: [],
    setup: {{
      colabAccountId: "acct-2",
      colabRebindOpen: false,
      driveRebindOpen: false,
      checkingIds: {{}},
      accountsRenderSig: "",
      lastStatus: {{ colab: {{ authorized: true, token_present: true, balance: 100 }}, drive: {{}}, accounts: [] }},
    }},
  }},
  escapeHtml: (s) => String(s || ""),
  renderSetupAccountsList: () => {{}},
  renderDriveStateCard: () => {{}},
  updateWizardNavUi: () => {{}},
  setSetupResultBox: (id, kind, html) => {{ calls.results.push({{ id, kind, html }}); }},
  showToast: (msg) => {{ calls.toasts.push(msg); }},
  loadSetupStatus: () => {{ calls.loadSetup += 1; return Promise.resolve(); }},
}};
vm.createContext(sandbox);
vm.runInContext({json.dumps(snippet)}, sandbox);
const realUpdateVis = sandbox.updateSetupFormVisibility;
sandbox.updateSetupFormVisibility = () => {{
  calls.visibility += 1;
  realUpdateVis();
  sandbox.App.setup.accountsRenderSig = sandbox.computeSetupAccountsRenderSig(
    sandbox.App.setup.lastStatus.accounts,
    sandbox.App.setup.colabAccountId
  );
}};

const step1Accts = [
  {{
    id: "acct-2", label: "账号 #2", authorized: true, token_present: true, known: false,
    readiness: {{
      ready: false, status: "checking", checking: true,
      check_progress: {{ step: 1, total: 3, stage: "sync_usage", msg: "步骤 1/3：同步余额…" }},
    }},
  }},
];
const step2Accts = [
  {{
    id: "acct-2", label: "账号 #2", authorized: true, token_present: true, known: true, balance: 150,
    readiness: {{
      ready: false, status: "checking", checking: true,
      check_progress: {{ step: 2, total: 3, stage: "probe_gcp", msg: "步骤 2/3：探测 GCP…" }},
    }},
  }},
];
const doneOkAccts = [
  {{
    id: "acct-2", label: "账号 #2", authorized: true, token_present: true, known: true, balance: 150,
    readiness: {{
      ready: true, status: "ready", checking: false, gcp_project: "my-colab-proj",
      cpu_check: {{ status: "passed", msg: "纯 CPU 零扣费实测通过（4.2s，已立即释放）", checked_at: "20:30:00" }},
    }},
  }},
];
const doneErrAccts = [
  {{
    id: "acct-2", label: "账号 #2", authorized: true, token_present: true, known: true, balance: 150,
    readiness: {{
      ready: false, status: "blocked", checking: false,
      blocker_code: "NO_GCP_PROJECT", blocker_title: "缺少 GCP 工作区项目", blocker_detail: "没有可用的 ACTIVE GCP 项目",
    }},
  }},
];
const expiredAccts = [
  {{
    id: "acct-2", label: "账号 #2", authorized: true, token_present: true, known: false,
    readiness: {{
      ready: false, status: "blocked", checking: false,
      blocker_code: "AUTH_EXPIRED", blocker_title: "授权已过期", blocker_detail: "凭据已过期",
    }},
  }},
];

// 1) 步骤 1 -> 步骤 2 必须产生不同签名并触发重绘
const sig1 = sandbox.computeSetupAccountsRenderSig(step1Accts, "acct-2");
const sig2 = sandbox.computeSetupAccountsRenderSig(step2Accts, "acct-2");
sandbox.App.accounts = step1Accts;
sandbox.syncSetupModalFromAccounts([], step1Accts);
const visAfterStep1 = calls.visibility;
const formDispChecking = bindFormEl.style.display;
sandbox.App.accounts = step2Accts;
sandbox.syncSetupModalFromAccounts(step1Accts, step2Accts);
const visAfterStep2 = calls.visibility;
// 同数据重复轮询不得重复重绘
sandbox.syncSetupModalFromAccounts(step2Accts, step2Accts);
const visAfterSame = calls.visibility;

// 2) 检测完成（通过）必须自动弹出成功结果并触发 loadSetupStatus
sandbox.App.accounts = doneOkAccts;
sandbox.syncSetupModalFromAccounts(step2Accts, doneOkAccts);
const okResult = calls.results[calls.results.length - 1];
const okToast = calls.toasts[calls.toasts.length - 1];
const loadCountAfterOk = calls.loadSetup;

// 3) 再次进入检测并失败时必须给出 err 结果反馈
sandbox.App.accounts = step1Accts;
sandbox.syncSetupModalFromAccounts(doneOkAccts, step1Accts);
sandbox.App.accounts = doneErrAccts;
sandbox.syncSetupModalFromAccounts(step1Accts, doneErrAccts);
const errResult = calls.results[calls.results.length - 1];

// 4) AUTH_EXPIRED 授权过期即使 token_present=true 也必须保持授权表单展开
sandbox.App.accounts = expiredAccts;
sandbox.syncSetupModalFromAccounts(doneErrAccts, expiredAccts);
const formDispExpired = bindFormEl.style.display;

console.log(JSON.stringify({{
  sigChanged: sig1 !== sig2,
  visAfterStep1,
  visAfterStep2,
  visAfterSame,
  formDispChecking,
  formDispExpired,
  okResult,
  okToast,
  loadCountAfterOk,
  errResult,
}}));
"""
        proc = subprocess.run(["node", "-e", harness], capture_output=True, text=True, timeout=15)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        out = json.loads(proc.stdout.strip())
        self.assertTrue(out["sigChanged"])
        self.assertEqual(out["visAfterStep1"], 1)
        self.assertEqual(out["visAfterStep2"], 2)
        self.assertEqual(out["visAfterSame"], 2)
        self.assertEqual(out["formDispChecking"], "none")
        self.assertEqual(out["formDispExpired"], "flex")
        self.assertEqual(out["okResult"]["kind"], "ok")
        self.assertIn("准入检测通过", out["okResult"]["html"])
        self.assertIn("my-colab-proj", out["okResult"]["html"])
        self.assertIn("准入检测通过", out["okToast"])
        self.assertEqual(out["loadCountAfterOk"], 1)
        self.assertEqual(out["errResult"]["kind"], "err")
        self.assertIn("缺少 GCP 工作区项目", out["errResult"]["html"])


if __name__ == "__main__":
    unittest.main()
