import http.client
import http.server
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
import server  # noqa: E402


class CuGuardAndStandaloneSlotTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.private_dir = self.root / "private"
        self.log_dir = self.private_dir / "logs"
        self.cred_dir = self.private_dir / "credentials"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.cred_dir.mkdir(parents=True, exist_ok=True)

        self.patches = [
            mock.patch.object(server, "PRIVATE_DIR", self.private_dir),
            mock.patch.object(server, "LOG_DIR", self.log_dir),
            mock.patch.object(server, "CONFIG_FILE", self.private_dir / "console_config.json"),
            mock.patch.object(server, "META_FILE", self.private_dir / "daily-window.meta"),
            mock.patch.object(server, "PID_FILE", self.private_dir / "daily-window.pid"),
            mock.patch.object(server, "STATUS_FILE", self.private_dir / "daily-window.status"),
            mock.patch.object(server, "PAUSE_FILE", self.private_dir / "daily-window.paused"),
            mock.patch.object(server, "STOPPING_FILE", self.private_dir / "daily-window.stopping"),
            mock.patch.object(server, "WINNER_FILE", self.private_dir / "acquire-gpu.winner"),
            mock.patch.object(server, "RESUME_FILE", self.private_dir / "daily-window.resume"),
            mock.patch.object(server, "SLOTS_FILE", self.private_dir / "cluster-slots.json"),
            mock.patch.object(server, "CONSOLE_AUTH_TOKEN", ""),
        ]
        for p in self.patches:
            p.start()
        with server._FILE_CACHE_LOCK:
            server._CONFIG_FILE_CACHE["key"] = None
            server._CONFIG_FILE_CACHE["value"] = None

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), server.ConsoleHandler)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=2)
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def request(self, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        conn.request(method, path, body=body, headers=headers or {})
        resp = conn.getresponse()
        raw = resp.read()
        conn.close()
        return resp.status, dict(resp.getheaders()), raw

    def test_cu_config_normalization_and_http_roundtrip(self):
        """CU 止损配置支持小数规范化、非法值收敛，并通过 /api/config 往返持久化。"""
        cfg = server.normalize_config({
            "maxConsumedCu": "12.345",
            "minRemainingCu": -5,
        })
        self.assertEqual(cfg["maxConsumedCu"], 12.35)
        self.assertEqual(cfg["minRemainingCu"], 0.0)

        cfg_nan = server.normalize_config({
            "maxConsumedCu": "nan",
            "minRemainingCu": "999999",
        })
        self.assertEqual(cfg_nan["maxConsumedCu"], 0.0)
        self.assertEqual(cfg_nan["minRemainingCu"], 10000.0)

        st, _, raw = self.request(
            "POST",
            "/api/config",
            body=json.dumps({"maxConsumedCu": 15.5, "minRemainingCu": 8.25, "stopMode": "forever"}),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(st, 200)
        data = json.loads(raw.decode("utf-8"))
        self.assertEqual(data["config"]["maxConsumedCu"], 15.5)
        self.assertEqual(data["config"]["minRemainingCu"], 8.25)

    def test_preflight_blocks_when_balance_at_or_below_min_remaining_cu(self):
        """余额低于或等于最低剩余 CU 保护线时，前置门禁必须拦截开抢；高于保护线则放行。"""
        cfg = server.normalize_config({"minRemainingCu": 10.0, "autoCacheDrive": False})
        auth_ok = {"ok": True, "msg": ""}
        drive_ok = {"available": False, "stale": False, "files": [], "quota": {"known": False}, "error": ""}
        vps_ok = {"known": True, "ok": True, "mode": "local_forward"}
        match_ok = {
            "valid": True,
            "gpu_pool": ["g4"],
            "model": {"id": "m1", "name": "demo", "source": "hf", "file": "demo.gguf", "builtin": False},
            "errors": [],
        }
        ep_ok = {"access_mode": "local_forward", "base_url": "http://127.0.0.1:18080", "local_port": 18080, "env_ready": True}

        pf_low = server.evaluate_preflight_gate(
            cfg, auth_ok, {"known": True, "balance": 10.0, "rate": 1.9}, drive_ok, vps_ok, match_ok, ep_ok
        )
        self.assertFalse(pf_low["ready"])
        # 按机器门禁：余额保护线属于机器 #1 的「账号准入」失败（blockers 只承载全局阻断），summary 给出首台待处理机器原因
        self.assertIn("保护线", pf_low["summary"])
        self.assertEqual(pf_low["ready_slot_ids"], [])
        adm_low = next(c for c in pf_low["slot_gates"][0]["checks"] if c["id"] == "admission")
        self.assertEqual(adm_low["state"], "fail")
        self.assertEqual(adm_low["fix"], "balance")
        self.assertIn("保护线", adm_low["detail"])

        pf_high = server.evaluate_preflight_gate(
            cfg, auth_ok, {"known": True, "balance": 25.0, "rate": 1.9}, drive_ok, vps_ok, match_ok, ep_ok
        )
        self.assertTrue(pf_high["ready"])

    def test_cu_guard_recheck_prevents_false_stop_and_triggers_on_confirmed_breach(self):
        """CU 止损守卫：缓存误报被实时复核纠偏时不误杀；二次确认命中保底线时自动释放独立保活机并支持忽略横幅。"""
        server.save_config(server.normalize_config({
            "minRemainingCu": 20.0,
            "maxConsumedCu": 0.0,
            "webhookUrl": "https://open.feishu.cn/open-apis/bot/v2/hook/test-guard",
        }))
        cloud_one = {
            "known": True,
            "items": [{"name": "g4-ninfer", "endpoint": "m-s-demo", "orphaned": False}],
        }

        # 反例 1：首次缓存余额 18 <= 20，但强制实时复查返回 55 > 20 -> 绝不误杀
        with mock.patch.object(server, "get_running_process", return_value=(None, False)), \
             mock.patch.object(server, "list_active_slot_workers", return_value={}), \
             mock.patch.object(server, "get_cloud_sessions", return_value=cloud_one), \
             mock.patch.object(
                 server,
                 "get_colab_usage",
                 side_effect=[
                     {"known": True, "balance": 18.0, "rate": 1.9},
                     {"known": True, "balance": 55.0, "rate": 1.9},
                 ],
             ), \
             mock.patch.object(server, "stop_single_instance") as stop_mock:
            res = server.maybe_enforce_cu_guard()
        self.assertEqual(res["status"], "recheck_ok")
        stop_mock.assert_not_called()

        # 正例：二次强制复查仍为 19.5 <= 20 -> 释放独立保活机 + 落盘告警 + 发 Webhook
        with mock.patch.object(server, "get_running_process", return_value=(None, False)), \
             mock.patch.object(server, "list_active_slot_workers", return_value={}), \
             mock.patch.object(server, "get_cloud_sessions", return_value=cloud_one), \
             mock.patch.object(
                 server,
                 "get_colab_usage",
                 side_effect=[
                     {"known": True, "balance": 19.5, "rate": 1.9},
                     {"known": True, "balance": 19.5, "rate": 1.9},
                 ],
             ), \
             mock.patch.object(server, "stop_session_keepalive") as ka_stop_mock, \
             mock.patch.object(server, "stop_single_instance", return_value={"ok": True}) as inst_stop_mock, \
             mock.patch.object(server, "send_webhook_async") as wh_mock:
            res2 = server.maybe_enforce_cu_guard()

        self.assertEqual(res2["status"], "triggered")
        self.assertEqual(res2["kind"], "min_remaining")
        ka_stop_mock.assert_called_once_with("g4-ninfer")
        inst_stop_mock.assert_called_once_with(session_name="g4-ninfer", endpoint="m-s-demo")
        wh_mock.assert_called_once()

        cu_st = server.get_cu_guard_status(server.load_config(), None, {"known": True, "balance": 19.5})
        self.assertIsNotNone(cu_st["last_trigger"])
        self.assertEqual(cu_st["last_trigger"]["kind"], "min_remaining")

        # HTTP 忽略告警后 last_trigger 消失
        st, _, raw = self.request(
            "POST",
            "/api/action",
            body=json.dumps({"action": "dismiss_cu_guard"}),
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(st, 200)
        self.assertTrue(json.loads(raw.decode("utf-8"))["ok"])
        cu_st_after = server.get_cu_guard_status(server.load_config(), None, {"known": True, "balance": 19.5})
        self.assertIsNone(cu_st_after["last_trigger"])

    def test_cu_guard_max_consumed_triggers_and_recharge_resets_baseline(self):
        """最大消耗 CU 上限命中时触发停机；中途余额增加（充值）自动刷新基线不误判。"""
        server.save_config(server.normalize_config({"maxConsumedCu": 5.0, "minRemainingCu": 0.0}))
        cloud_one = {
            "known": True,
            "items": [{"name": "g4-ninfer", "endpoint": "m-s-demo", "orphaned": False}],
        }

        with mock.patch.object(server, "get_running_process", return_value=(None, False)), \
             mock.patch.object(server, "list_active_slot_workers", return_value={}), \
             mock.patch.object(server, "get_cloud_sessions", return_value=cloud_one), \
             mock.patch.object(server, "stop_session_keepalive"), \
             mock.patch.object(server, "stop_single_instance", return_value={"ok": True}) as stop_mock:
            # 第 1 次：记录起点 100 CU
            with mock.patch.object(server, "get_colab_usage", return_value={"known": True, "balance": 100.0, "rate": 2.0}):
                r1 = server.maybe_enforce_cu_guard()
            self.assertEqual(r1["status"], "ok")
            self.assertEqual(r1["consumed_cu"], 0.0)

            # 第 2 次：中途充值到 150 CU -> 重置基线为 150，不触发
            with mock.patch.object(server, "get_colab_usage", return_value={"known": True, "balance": 150.0, "rate": 2.0}):
                r2 = server.maybe_enforce_cu_guard()
            self.assertEqual(r2["status"], "ok")
            self.assertEqual(r2["consumed_cu"], 0.0)
            stop_mock.assert_not_called()

            # 第 3 次：扩容新增第 2 台机器（活跃槽位集合变化），累计消耗基线不得被清零！
            with mock.patch.object(server, "list_active_slot_workers", return_value={1: 1111, 2: 2222}), \
                 mock.patch.object(server, "get_colab_usage", return_value={"known": True, "balance": 147.0, "rate": 4.0}):
                r_mid = server.maybe_enforce_cu_guard()
            self.assertEqual(r_mid["status"], "ok")
            self.assertEqual(r_mid["consumed_cu"], 3.0)
            stop_mock.assert_not_called()

            # 第 4 次：消耗 5.2 CU 至 144.8 CU -> 二次复查确认触发止损
            with mock.patch.object(
                server,
                "get_colab_usage",
                side_effect=[
                    {"known": True, "balance": 144.8, "rate": 2.0},
                    {"known": True, "balance": 144.8, "rate": 2.0},
                ],
            ):
                r3 = server.maybe_enforce_cu_guard()
            self.assertEqual(r3["status"], "triggered")
            self.assertEqual(r3["kind"], "max_consumed")
            stop_mock.assert_called_once()

    def test_read_cluster_slots_marks_standalone_keepalive_slot_online(self):
        """独立保活态的云端受控机器必须标记 standalone=True 且 state=online，避免前端误渲染「单独申请此台」。"""
        cfg = server.normalize_config({})
        ka = {"process_running": True, "count": 12, "vm_boot_at": 1700000000, "started_at": 1700000100}
        machine_items = [{
            "name": "g4-ninfer",
            "endpoint": "m-s-abc",
            "orphaned": False,
            "hardware": "G4",
            "gpu_slug": "g4",
            "gpu_short": "G4 96G",
            "keepalive": ka,
        }]
        cluster = server.read_cluster_slots(
            pid=None,
            cfg=cfg,
            runtime_meta=None,
            machine_items=machine_items,
            public_health={"known": True, "ok": False, "code": 502},
            keepalive_info=ka,
        )
        self.assertEqual(cluster["online_count"], 1)
        slot1 = cluster["slots"][0]
        self.assertTrue(slot1["standalone"])
        self.assertEqual(slot1["state"], "online")
        self.assertEqual(slot1["session"], "g4-ninfer")
        self.assertEqual(slot1["gpu_short"], "G4 96G")

    def test_read_cluster_slots_filters_deleted_slot_and_cleanup_orphan_files(self):
        """已删机器残留的 slot-2.status.json 不得污染槽位视图与 target_machines，且缩减配置应清理过期文件。"""
        cfg_one = server.normalize_config({
            "machines": [{
                "slot_id": 1,
                "label": "机器 #1",
                "accountId": "default",
                "gpuPool": ["g4", "h100", "a100"],
                "keepaliveOnly": True,
            }],
        })
        (self.private_dir / "slot-1.status.json").write_text(
            json.dumps({"slot_id": 1, "state": "acquiring", "gpu_pool": ["g4", "h100", "a100"], "model_name": "Wan2.2"}),
            encoding="utf-8",
        )
        (self.private_dir / "slot-2.status.json").write_text(
            json.dumps({"slot_id": 2, "state": "stopped", "gpu_pool": ["h100", "a100"], "model_name": "Wan2.2-old"}),
            encoding="utf-8",
        )
        (self.private_dir / "slot-2.plan.json").write_text("{}", encoding="utf-8")
        (self.private_dir / "slot-2.paused").write_text("1", encoding="utf-8")

        with mock.patch.object(server, "list_active_slot_workers", return_value={1: 43210}):
            cluster = server.read_cluster_slots(
                pid=None,
                cfg=cfg_one,
                runtime_meta=None,
                machine_items=[],
                public_health={"known": True, "ok": False, "code": 502},
                keepalive_info={},
            )
            self.assertEqual(cluster["mode"], "independent_slots")
            self.assertEqual(cluster["target_machines"], 1)
            self.assertEqual(cluster["acquiring_count"], 1)
            self.assertEqual([s["slot_id"] for s in cluster["slots"]], [1])

            # 已删槽位残留 quota_cap/circuit_open/blocked 且无存活进程时同样不得污染视图
            (self.private_dir / "slot-2.status.json").write_text(
                json.dumps({"slot_id": 2, "state": "quota_cap", "quota_cap": True, "gpu_pool": ["a100"]}),
                encoding="utf-8",
            )
            cluster_drop_qc = server.read_cluster_slots(
                pid=None,
                cfg=cfg_one,
                runtime_meta=None,
                machine_items=[],
                public_health={"known": True, "ok": False, "code": 502},
                keepalive_info={},
            )
            self.assertEqual(cluster_drop_qc["target_machines"], 1)
            self.assertEqual([s["slot_id"] for s in cluster_drop_qc["slots"]], [1])

            # 配置仍是 2 台时，已停止或 quota_cap 的 slot-2 必须保留且不被误清理
            cfg_two = server.normalize_config({
                "machines": [
                    {"slot_id": 1, "label": "机器 #1", "accountId": "default", "gpuPool": ["g4"], "keepaliveOnly": True},
                    {"slot_id": 2, "label": "机器 #2", "accountId": "acct2", "gpuPool": ["a100"], "keepaliveOnly": True},
                ],
            })
            cluster_two = server.read_cluster_slots(
                pid=None,
                cfg=cfg_two,
                runtime_meta=None,
                machine_items=[],
                public_health={"known": True, "ok": False, "code": 502},
                keepalive_info={},
            )
            self.assertEqual(cluster_two["target_machines"], 2)
            self.assertEqual([s["slot_id"] for s in cluster_two["slots"]], [1, 2])
            self.assertEqual(cluster_two["slots"][1]["state"], "quota_cap")

            # 并发 TOCTOU 保护：若落盘最新配置已扩容为 2 台，即使拿着旧的 1 台快照触发清理也不得误删 slot-2
            server.save_config(cfg_two)
            server._cleanup_orphan_slot_files(cfg_one)
            self.assertTrue((self.private_dir / "slot-2.status.json").is_file())

            # 反例：已移出配置但 worker 进程仍存活的槽位不得被过滤或误删
            server.save_config(cfg_one)
            with mock.patch.object(server, "list_active_slot_workers", return_value={1: 43210, 2: 43212}):
                cluster_alive_unlisted = server.read_cluster_slots(
                    pid=None,
                    cfg=cfg_one,
                    runtime_meta=None,
                    machine_items=[],
                    public_health={"known": True, "ok": False, "code": 502},
                    keepalive_info={},
                )
                self.assertEqual(cluster_alive_unlisted["target_machines"], 2)
                self.assertEqual([s["slot_id"] for s in cluster_alive_unlisted["slots"]], [1, 2])
                server._cleanup_orphan_slot_files(cfg_one)
                self.assertTrue((self.private_dir / "slot-2.status.json").is_file())

            # 跳号单台运行（如仅保留运行中的 slot #2）target_machines 应为 1 而非按 max(slot_id)=2 误判
            cfg_slot2_only = {"machines": [{"slot_id": 2, "label": "机器 #2", "accountId": "acct2", "gpuPool": ["a100"], "keepaliveOnly": True}]}
            with mock.patch.object(server, "list_active_slot_workers", return_value={2: 43211}):
                cluster_s2 = server.read_cluster_slots(
                    pid=None,
                    cfg=cfg_slot2_only,
                    runtime_meta=None,
                    machine_items=[],
                    public_health={"known": True, "ok": False, "code": 502},
                    keepalive_info={},
                )
                self.assertEqual(cluster_s2["target_machines"], 1)
                self.assertEqual([s["slot_id"] for s in cluster_s2["slots"]], [2])

            # 清理已移出配置且无存活进程的 slot-2 残留文件，但绝不误删存活的 slot-1
            server.save_config(cfg_one)
            server._cleanup_orphan_slot_files(cfg_one)
            self.assertTrue((self.private_dir / "slot-1.status.json").is_file())
            self.assertFalse((self.private_dir / "slot-2.status.json").exists())
            self.assertFalse((self.private_dir / "slot-2.plan.json").exists())
            self.assertFalse((self.private_dir / "slot-2.paused").exists())

    def test_http_config_shrink_and_delete_account_cleanup_orphan_slot_files(self):
        """真实接缝：通过 POST /api/config 缩容及 delete_colab_account_safe 删号均可无死锁清理已移除槽位残留文件。"""
        # 1. HTTP POST /api/config 从 2 台缩减为 1 台，自动清理无进程的 slot-2 残留文件
        (self.private_dir / "slot-2.status.json").write_text(json.dumps({"slot_id": 2, "state": "stopped"}), encoding="utf-8")
        (self.private_dir / "slot-2.plan.json").write_text("{}", encoding="utf-8")
        (self.private_dir / "slot-2.paused").write_text("1", encoding="utf-8")
        payload_one = {
            "machines": [{
                "slot_id": 1,
                "label": "机器 #1",
                "accountId": "default",
                "gpuPool": ["g4"],
                "keepaliveOnly": True,
            }],
        }
        with mock.patch.object(server, "list_active_slot_workers", return_value={}):
            st, _, raw = self.request(
                "POST",
                "/api/config",
                body=json.dumps(payload_one),
                headers={"Content-Type": "application/json"},
            )
        self.assertEqual(st, 200)
        data = json.loads(raw.decode("utf-8"))
        self.assertTrue(data["ok"])
        self.assertFalse((self.private_dir / "slot-2.status.json").exists())
        self.assertFalse((self.private_dir / "slot-2.plan.json").exists())
        self.assertFalse((self.private_dir / "slot-2.paused").exists())

        # 2. delete_colab_account_safe 删除绑定机器 #2 的账号时，持 SLOT_OP_LOCK -> _CONFIG_LOCK 无自死锁且同步清理 slot-2 文件
        ok_add, _, acct2 = server.account_pool.add_account(self.private_dir, "第二账号")
        self.assertTrue(ok_add)
        acct2_id = acct2["id"]
        cfg_two = server.normalize_config({
            "machines": [
                {"slot_id": 1, "label": "机器 #1", "accountId": "default", "gpuPool": ["g4"], "keepaliveOnly": True},
                {"slot_id": 2, "label": "机器 #2", "accountId": acct2_id, "gpuPool": ["a100"], "keepaliveOnly": True},
            ],
        })
        server.save_config(cfg_two)
        (self.private_dir / "slot-2.status.json").write_text(json.dumps({"slot_id": 2, "state": "stopped"}), encoding="utf-8")
        with mock.patch.object(server, "list_active_slot_workers", return_value={}), \
             mock.patch.object(server, "get_accounts_overview", return_value=[]):
            del_res = server.delete_colab_account_safe(acct2_id)
        self.assertTrue(del_res["ok"])
        self.assertFalse((self.private_dir / "slot-2.status.json").exists())

    def test_frontend_orb_title_and_nodes_filter_stale_and_idle_slots(self):
        """Node 沙盒实测灵动岛：过滤残留已删槽位，且按实际抢卡数展示标题（不把 1 抢 + 1 待命误报为同时申请 2 台）。"""
        proc = subprocess.run(
            ["node", "-e", _FRONTEND_ORB_SLOTS_JS, str(ROOT / "web" / "index.html")],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        res = json.loads(proc.stdout.strip().splitlines()[-1])
        # 场景 1：仅配置 1 台，即便后端混入残留 stopped slot #2，也应按单台排队显示且不渲染 0 / 2 在线
        self.assertEqual(res["singleWithStaleOpen"], "正在排队抢占目标显卡…")
        self.assertEqual(res["singleWithStaleCompact"], "排队抢卡中")
        self.assertFalse(res["singleWithStaleShowNodes"])
        self.assertEqual(res["singleWithStaleNodesHtml"], "")
        # 场景 2：配置 2 台但仅启动 1 台（另一台待命），标题应为单台排队而非“正在同时申请 2 台”
        self.assertEqual(res["twoConfiguredOneAcqOpen"], "正在排队抢占目标显卡…")
        self.assertEqual(res["twoConfiguredOneAcqCompact"], "排队抢卡中")
        self.assertTrue(res["twoConfiguredOneAcqShowNodes"])
        self.assertIn("0 / 2 在线", res["twoConfiguredOneAcqNodesHtml"])
        # 场景 3：2 台同时抢卡时才显示并发 2 台文案
        self.assertEqual(res["twoAcqOpen"], "正在同时申请 2 台不同机器…")
        self.assertEqual(res["twoAcqCompact"], "并发抢卡 · 2 台")
        # 场景 4：1 台抢卡 + 1 台已暂停，标题按 1 台排队而非同时申请 2 台，且节点行显示「已暂停」
        self.assertEqual(res["oneAcqOnePausedOpen"], "正在排队抢占目标显卡…")
        self.assertEqual(res["oneAcqOnePausedCompact"], "排队抢卡中")
        self.assertIn("已暂停", res["oneAcqOnePausedNodesHtml"])
        # 场景 5：2 台均已暂停，标题明确提示暂停而非抢卡中
        self.assertEqual(res["twoPausedOpen"], "已暂停 2 台机器排队")
        self.assertEqual(res["twoPausedCompact"], "已暂停 · 2 台")
        # 场景 6：熔断/受阻节点行显示准确状态标签
        self.assertIn("熔断暂停", res["stalledNodesHtml"])
        self.assertIn("前置受阻", res["stalledNodesHtml"])
        self.assertEqual(res["stalledOpen"], "目标机器抢卡受阻或已熔断 · 需排查")
        # 场景 7：刚点击暂停但 worker 尚未切换 state（state="acquiring", paused=true）时立刻排除出抢卡计数并显示「已暂停」
        self.assertEqual(res["pausedFlagTransitionOpen"], "正在排队抢占目标显卡…")
        self.assertEqual(res["pausedFlagTransitionCompact"], "排队抢卡中")
        self.assertIn("已暂停", res["pausedFlagTransitionNodesHtml"])
        # 场景 8：配置 2 台但 #2 从未启动（无 status 文件）时，节点明细自动补齐 #2 待命行与 0 / 2 在线一致
        self.assertIn("0 / 2 在线", res["unstartedPlannedNodesHtml"])
        self.assertIn("#1", res["unstartedPlannedNodesHtml"])
        self.assertIn("#2", res["unstartedPlannedNodesHtml"])
        self.assertIn("Qwen3-32B", res["unstartedPlannedNodesHtml"])
        self.assertIn("待命", res["unstartedPlannedNodesHtml"])

    def test_frontend_standalone_slot_capsule_auto_expand_and_drag_clamp(self):
        """Node 沙盒实测前端逻辑：#1 独立保活占用识别、胶囊倒计时自动展开、拖拽视口夹紧与 CU 策略摘要。"""
        proc = subprocess.run(
            ["node", "-e", _FRONTEND_SANDBOX_JS, str(ROOT / "web" / "index.html")],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        res = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertTrue(res["standaloneActive"])
        self.assertFalse(res["idleActive"])
        self.assertTrue(res["armed"])
        self.assertTrue(res["expandedAfterTick"])
        self.assertLessEqual(res["clampedOut"]["x"], 1280 - 320 - 10)
        self.assertGreaterEqual(res["clampedOut"]["y"], 58)
        self.assertIn("120", res["savedPosRaw"])
        self.assertIsNone(res["clearedPosRaw"])
        self.assertIn("限耗 10 CU", res["stopTxt"])
        self.assertIn("保底 5 CU", res["stopTxt"])

    def test_update_modal_uses_valid_tokens_and_dialog_structure(self):
        """防回归守卫：版本更新弹窗必须使用统一 modal-dialog/modal-header 类与项目设计令牌，禁止未定义 --panel。"""
        html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
        self.assertNotIn('class="modal-panel"', html)
        self.assertNotIn('class="modal-head"', html)
        self.assertNotIn("var(--panel)", html)
        self.assertNotIn("var(--panel-2", html)
        self.assertNotIn("var(--mono)", html)
        self.assertIn('id="updateModal"', html)
        self.assertIn("function formatReleaseNotesHtml", html)


_FRONTEND_SANDBOX_JS = r"""
const fs = require("fs");
const vm = require("vm");
const html = fs.readFileSync(process.argv[1], "utf8");
const scripts = [...html.matchAll(/<script[^>]*>([\s\S]*?)<\/script>/g)].map(m => m[1]);

const elems = new Map();
function makeEl(id) {
  if (elems.has(id)) return elems.get(id);
  const classes = new Set();
  const el = {
    id,
    textContent: "",
    innerHTML: "",
    value: "",
    checked: false,
    disabled: false,
    title: "",
    style: {},
    dataset: {},
    classList: {
      add: (...c) => c.forEach(x => classes.add(x)),
      remove: (...c) => c.forEach(x => classes.delete(x)),
      toggle: (c, f) => (f === undefined ? (classes.has(c) ? classes.delete(c) : classes.add(c)) : (f ? classes.add(c) : classes.delete(c))),
      contains: c => classes.has(c),
    },
    setAttribute: () => {},
    getAttribute: () => "",
    addEventListener: () => {},
    querySelectorAll: () => [],
    querySelector: () => null,
    getBoundingClientRect: () => ({ width: 320, height: 50, left: 0, top: 0 }),
    focus: () => {},
    contains: () => false,
  };
  elems.set(id, el);
  return el;
}

const storage = new Map();
const sandbox = {
  console,
  Math,
  Number,
  String,
  Boolean,
  Array,
  Object,
  Date,
  JSON,
  Set,
  Map,
  RegExp,
  Promise,
  URLSearchParams,
  setTimeout: () => 1,
  clearTimeout: () => {},
  setInterval: () => 1,
  clearInterval: () => {},
  requestAnimationFrame: fn => fn(),
  localStorage: {
    getItem: k => (storage.has(k) ? storage.get(k) : null),
    setItem: (k, v) => storage.set(k, String(v)),
    removeItem: k => storage.delete(k),
  },
  sessionStorage: { getItem: () => "", setItem: () => {} },
  window: {
    location: { hostname: "127.0.0.1", protocol: "http:", port: "18888", host: "127.0.0.1:18888" },
    innerWidth: 1280,
    innerHeight: 800,
    matchMedia: () => ({ matches: false, addEventListener: () => {} }),
    addEventListener: () => {},
  },
  document: {
    title: "Colab",
    hidden: false,
    cookie: "",
    activeElement: null,
    documentElement: { setAttribute: () => {}, getAttribute: () => "auto", removeAttribute: () => {}, offsetHeight: 0 },
    body: { classList: makeEl("body").classList },
    getElementById: id => makeEl(id),
    querySelector: () => null,
    querySelectorAll: () => [],
    addEventListener: () => {},
  },
  navigator: {},
};
sandbox.globalThis = sandbox;
vm.createContext(sandbox);
vm.runInContext(scripts[1], sandbox);

// 1. 独立保活占用识别
const App = vm.runInContext("App", sandbox);
App.online = true;
App.running = false;
App.stopping = false;
App.hasMachine = true;
App.managedMachineNames = ["g4-ninfer"];
App.machineItems = [{ name: "g4-ninfer", orphaned: false, gpu_slug: "g4", gpu_short: "G4 96G" }];
App.keepalive = { process_running: true, count: 15, mode_code: "dual" };
App.publicHealth = { known: true, ok: false, code: 502 };
const standaloneSlot = { slot_id: 1, state: "online", standalone: true, session: "g4-ninfer", running: false };
const idleSlot = { slot_id: 1, state: "stopped", standalone: false, session: "", running: false };
const standaloneActive = sandbox.isLiveSlotActive(standaloneSlot);
const idleActive = sandbox.isLiveSlotActive(idleSlot);

// 2. 灵动胶囊在独立保活态下未手动点开也能按时自动展开
App.orbOpen = false;
App.orbReopenSec = 30;
App.orbDismissedAt = 0;
sandbox.syncStatusOrbLifecycle();
const armedAt = App.orbDismissedAt;
// 模拟过去 31 秒，1s tick 触发自动展开
App.orbDismissedAt = Date.now() - 31000;
sandbox.checkOrbAutoExpandTick();
const expandedAfterTick = App.orbOpen;

// 3. 拖拽视口夹紧与复位
const clampedOut = sandbox.clampOrbPositionValues(9999, -50);
sandbox.applyOrbCustomPosition({ x: 120, y: 200 }, true);
const savedPosRaw = storage.get("colab_console_orb_pos");
sandbox.resetOrbCustomPosition(false);
const clearedPosRaw = storage.get("colab_console_orb_pos") || null;

// 4. stopPolicyText 包含 CU 止损摘要
const stopTxt = sandbox.stopPolicyText({
  stopMode: "at", stopDay: "today", stopHour: "22", stopMinute: "30",
  maxConsumedCu: 10, minRemainingCu: 5,
});

console.log(JSON.stringify({
  standaloneActive,
  idleActive,
  armed: armedAt > 0,
  expandedAfterTick,
  clampedOut,
  savedPosRaw,
  clearedPosRaw,
  stopTxt,
}));
"""


_FRONTEND_ORB_SLOTS_JS = r"""
const fs = require("fs");
const vm = require("vm");
const html = fs.readFileSync(process.argv[1], "utf8");
const scripts = [...html.matchAll(/<script[^>]*>([\s\S]*?)<\/script>/g)].map(m => m[1]);

const elems = new Map();
function makeEl(id) {
  if (elems.has(id)) return elems.get(id);
  const classes = new Set();
  const el = {
    id,
    textContent: "",
    innerHTML: "",
    value: "",
    checked: false,
    disabled: false,
    title: "",
    style: {},
    dataset: {},
    classList: {
      add: (...c) => c.forEach(x => classes.add(x)),
      remove: (...c) => c.forEach(x => classes.delete(x)),
      toggle: (c, f) => (f === undefined ? (classes.has(c) ? classes.delete(c) : classes.add(c)) : (f ? classes.add(c) : classes.delete(c))),
      contains: c => classes.has(c),
    },
    setAttribute: () => {},
    getAttribute: () => "",
    addEventListener: () => {},
    querySelectorAll: () => [],
    querySelector: () => null,
    getBoundingClientRect: () => ({ width: 320, height: 50, left: 0, top: 0 }),
    focus: () => {},
    contains: () => false,
  };
  elems.set(id, el);
  return el;
}

const sandbox = {
  console,
  Math,
  Number,
  String,
  Boolean,
  Array,
  Object,
  Date,
  JSON,
  Set,
  Map,
  RegExp,
  Promise,
  URLSearchParams,
  setTimeout: () => 1,
  clearTimeout: () => {},
  setInterval: () => 1,
  clearInterval: () => {},
  requestAnimationFrame: fn => fn(),
  localStorage: { getItem: () => null, setItem: () => {}, removeItem: () => {} },
  sessionStorage: { getItem: () => "", setItem: () => {} },
  window: {
    location: { hostname: "127.0.0.1", protocol: "http:", port: "18888", host: "127.0.0.1:18888" },
    innerWidth: 1280,
    innerHeight: 800,
    matchMedia: () => ({ matches: false, addEventListener: () => {} }),
    addEventListener: () => {},
  },
  document: {
    title: "Colab",
    hidden: false,
    cookie: "",
    activeElement: null,
    documentElement: { setAttribute: () => {}, getAttribute: () => "auto", removeAttribute: () => {}, offsetHeight: 0 },
    body: { classList: makeEl("body").classList },
    getElementById: id => makeEl(id),
    querySelector: () => null,
    querySelectorAll: () => [],
    addEventListener: () => {},
  },
  navigator: {},
};
sandbox.globalThis = sandbox;
vm.createContext(sandbox);
vm.runInContext(scripts[1], sandbox);

const App = vm.runInContext("App", sandbox);
App.online = true;
App.running = true;
App.acquiring = true;
App.stopping = false;
App.hasMachine = false;
App.hasOrphan = false;
App.machineItems = [];
App.activeMachineItems = [];
App.managedMachineNames = [];
App.orphanItems = [];
App.publicHealth = { known: true, ok: false, code: 502 };
App.keepalive = { process_running: false, count: 0 };
App.endpoint = { base_url: "https://llm.example.com", model_id: "wan", access_mode: "vps_frp" };

const titleEl = makeEl("orbMainTitle");
const nodesEl = makeEl("orbNodesRow");

// 场景 1：仅配置 1 台，后端仍残留已删的 stopped slot #2
App.draftMachines = [{ slot_id: 1, label: "机器 #1", accountId: "default", gpuPool: ["g4", "h100", "a100"] }];
App.cluster = {
  mode: "independent_slots",
  target_machines: 2,
  online_count: 0,
  acquiring_count: 1,
  slots: [
    { slot_id: 1, state: "acquiring", running: true, gpu_pool: ["g4", "h100", "a100"], model_name: "Wan2.2", acquire_started_at: Math.floor(Date.now() / 1000) - 53 },
    { slot_id: 2, state: "stopped", running: false, gpu_pool: ["h100", "a100"], model_name: "Wan2.2" },
  ],
};
App.orbOpen = true;
sandbox.updateStatusOrbContent();
const singleWithStaleOpen = titleEl.textContent;
const singleWithStaleShowNodes = nodesEl.classList.contains("show");
const singleWithStaleNodesHtml = nodesEl.innerHTML;
App.orbOpen = false;
sandbox.updateStatusOrbContent();
const singleWithStaleCompact = titleEl.textContent;

// 场景 2：配置 2 台，仅启动 1 台抢卡（第 2 台待命）
App.draftMachines = [
  { slot_id: 1, label: "机器 #1", accountId: "default", gpuPool: ["g4"] },
  { slot_id: 2, label: "机器 #2", accountId: "acct2", gpuPool: ["a100"] },
];
App.cluster = {
  mode: "independent_slots",
  target_machines: 2,
  online_count: 0,
  acquiring_count: 1,
  slots: [
    { slot_id: 1, state: "acquiring", running: true, gpu_pool: ["g4"], model_name: "Wan2.2" },
    { slot_id: 2, state: "stopped", running: false, gpu_pool: ["a100"], model_name: "Wan2.2" },
  ],
};
App.orbOpen = true;
sandbox.updateStatusOrbContent();
const twoConfiguredOneAcqOpen = titleEl.textContent;
const twoConfiguredOneAcqShowNodes = nodesEl.classList.contains("show");
const twoConfiguredOneAcqNodesHtml = nodesEl.innerHTML;
App.orbOpen = false;
sandbox.updateStatusOrbContent();
const twoConfiguredOneAcqCompact = titleEl.textContent;

// 场景 3：2 台同时抢卡
App.cluster = {
  mode: "independent_slots",
  target_machines: 2,
  online_count: 0,
  acquiring_count: 2,
  slots: [
    { slot_id: 1, state: "acquiring", running: true, gpu_pool: ["g4"], model_name: "Wan2.2" },
    { slot_id: 2, state: "acquiring", running: true, gpu_pool: ["a100"], model_name: "Qwen3" },
  ],
};
App.orbOpen = true;
sandbox.updateStatusOrbContent();
const twoAcqOpen = titleEl.textContent;
App.orbOpen = false;
sandbox.updateStatusOrbContent();
const twoAcqCompact = titleEl.textContent;

// 场景 4：1 台抢卡 + 1 台已暂停
App.cluster = {
  mode: "independent_slots",
  target_machines: 2,
  online_count: 0,
  acquiring_count: 2,
  slots: [
    { slot_id: 1, state: "acquiring", running: true, gpu_pool: ["g4"], model_name: "Wan2.2" },
    { slot_id: 2, state: "paused", running: true, paused: true, gpu_pool: ["a100"], model_name: "Qwen3" },
  ],
};
App.orbOpen = true;
sandbox.updateStatusOrbContent();
const oneAcqOnePausedOpen = titleEl.textContent;
const oneAcqOnePausedNodesHtml = nodesEl.innerHTML;
App.orbOpen = false;
sandbox.updateStatusOrbContent();
const oneAcqOnePausedCompact = titleEl.textContent;

// 场景 5：2 台均已暂停
App.cluster = {
  mode: "independent_slots",
  target_machines: 2,
  online_count: 0,
  acquiring_count: 2,
  slots: [
    { slot_id: 1, state: "paused", running: true, paused: true, gpu_pool: ["g4"], model_name: "Wan2.2" },
    { slot_id: 2, state: "paused", running: true, paused: true, gpu_pool: ["a100"], model_name: "Qwen3" },
  ],
};
App.orbOpen = true;
sandbox.updateStatusOrbContent();
const twoPausedOpen = titleEl.textContent;
App.orbOpen = false;
sandbox.updateStatusOrbContent();
const twoPausedCompact = titleEl.textContent;

// 场景 6：熔断与前置受阻节点行渲染
App.cluster = {
  mode: "independent_slots",
  target_machines: 2,
  online_count: 0,
  acquiring_count: 0,
  slots: [
    { slot_id: 1, state: "circuit_open", running: false, gpu_pool: ["g4"], model_name: "Wan2.2" },
    { slot_id: 2, state: "blocked", running: false, gpu_pool: ["a100"], model_name: "Qwen3" },
  ],
};
App.orbOpen = true;
sandbox.updateStatusOrbContent();
const stalledOpen = titleEl.textContent;
const stalledNodesHtml = nodesEl.innerHTML;

// 场景 7：刚点暂停的过渡态（state 仍是 acquiring 但 paused=true）
App.cluster = {
  mode: "independent_slots",
  target_machines: 2,
  online_count: 0,
  acquiring_count: 2,
  slots: [
    { slot_id: 1, state: "acquiring", running: true, paused: false, gpu_pool: ["g4"], model_name: "Wan2.2" },
    { slot_id: 2, state: "acquiring", running: true, paused: true, gpu_pool: ["a100"], model_name: "Qwen3" },
  ],
};
App.orbOpen = true;
sandbox.updateStatusOrbContent();
const pausedFlagTransitionOpen = titleEl.textContent;
const pausedFlagTransitionNodesHtml = nodesEl.innerHTML;
App.orbOpen = false;
sandbox.updateStatusOrbContent();
const pausedFlagTransitionCompact = titleEl.textContent;

// 场景 8：配置 2 台，仅 #1 启动，#2 从未启动过（slots 中无 #2）
App.draftMachines = [
  { slot_id: 1, label: "机器 #1", accountId: "default", gpuPool: ["g4"], selectedModel: { name: "Wan2.2" } },
  { slot_id: 2, label: "机器 #2", accountId: "acct2", gpuPool: ["a100"], selectedModel: { name: "Qwen3-32B" } },
];
App.cluster = {
  mode: "independent_slots",
  target_machines: 2,
  online_count: 0,
  acquiring_count: 1,
  slots: [
    { slot_id: 1, state: "acquiring", running: true, paused: false, gpu_pool: ["g4"], model_name: "Wan2.2" },
  ],
};
App.orbOpen = true;
sandbox.updateStatusOrbContent();
const unstartedPlannedNodesHtml = nodesEl.innerHTML;

console.log(JSON.stringify({
  singleWithStaleOpen,
  singleWithStaleCompact,
  singleWithStaleShowNodes,
  singleWithStaleNodesHtml,
  twoConfiguredOneAcqOpen,
  twoConfiguredOneAcqCompact,
  twoConfiguredOneAcqShowNodes,
  twoConfiguredOneAcqNodesHtml,
  twoAcqOpen,
  twoAcqCompact,
  oneAcqOnePausedOpen,
  oneAcqOnePausedCompact,
  oneAcqOnePausedNodesHtml,
  twoPausedOpen,
  twoPausedCompact,
  stalledOpen,
  stalledNodesHtml,
  pausedFlagTransitionOpen,
  pausedFlagTransitionCompact,
  pausedFlagTransitionNodesHtml,
  unstartedPlannedNodesHtml,
}));
"""


if __name__ == "__main__":
    unittest.main()
