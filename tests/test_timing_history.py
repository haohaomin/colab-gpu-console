"""抢占阶段耗时与历史持久化模块（app/timing_history.py）离线隔离单元测试。"""

import multiprocessing
import os
import pathlib
import sqlite3
import stat
import sys
import tempfile
import time
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))

import timing_history as th  # noqa: E402


def _mp_worker_upsert(db_path_str, worker_idx):
    """独立子进程并发写测试入口。"""
    for i in range(6):
        ok = th.upsert_run(
            {
                "run_id": f"slot{worker_idx}-176700000{i}-mp{worker_idx}",
                "slot_id": worker_idx,
                "slot_label": f"机器 #{worker_idx}",
                "account_id": f"acct-{worker_idx}",
                "acquired_gpu": "l4" if worker_idx % 2 else "a100",
                "model_name": f"Model-{worker_idx}",
                "started_at": 1767000000 + worker_idx * 100 + i,
                "acquired_at": 1767000030 + worker_idx * 100 + i,
                "online_at": 1767000090 + worker_idx * 100 + i,
                "acquire_duration_s": 30,
                "deploy_duration_s": 60,
                "online_duration_s": 120,
                "status": "stopped",
                "ended_at": 1767000210 + worker_idx * 100 + i,
            },
            db_path=db_path_str,
        )
        if not ok:
            raise RuntimeError(f"worker {worker_idx} iter {i} failed")


class TimingHistoryTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.private_dir = pathlib.Path(self._tmp.name) / "private-isolated"
        self.db_path = self.private_dir / "acquire-history.db"
        self._env_patch = mock.patch.dict(os.environ, {"COLAB_PRIVATE_DIR": str(self.private_dir)})
        self._env_patch.start()
        th._PARSE_CACHE.clear()
        th._PRUNE_THROTTLE_STATE.clear()

    def tearDown(self):
        self._env_patch.stop()
        self._tmp.cleanup()

    def test_single_run_upsert_idempotent_and_permissions_0600(self):
        rid = th.generate_run_id(1, ts=1767001000)
        self.assertTrue(rid.startswith("slot1-1767001000-"))

        # 第 1 次写入：排队抢卡中
        ok1 = th.upsert_run(
            {
                "run_id": rid,
                "slot_id": 1,
                "slot_label": "机器 #1",
                "gpu_pool": ["l4", "a100"],
                "started_at": 1767001000,
                "attempts_count": 2,
                "paused_seconds": 15,
                "status": "running",
                "updated_at": 1767001040,
            }
        )
        self.assertTrue(ok1)

        # 第 2 次写入：同一 run_id 推进到上线终态，不应重复插行
        ok2 = th.upsert_run(
            {
                "run_id": rid,
                "slot_id": 1,
                "slot_label": "机器 #1",
                "acquired_gpu": "l4",
                "session_name": "ninfer-l4-1",
                "model_id": "qwen2.5-14b",
                "model_name": "Qwen2.5-14B",
                "cache_source": "drive_api",
                "started_at": 1767001000,
                "acquired_at": 1767001060,
                "online_at": 1767001180,
                "ended_at": 1767001780,
                "acquire_duration_s": 60,
                "deploy_duration_s": 120,
                "online_duration_s": 600,
                "attempts_count": 4,
                "status": "stopped",
                "end_reason": "用户手动停止（token=secret123456 Bearer my_super_token hf_abcdefghijklm）",
                "updated_at": 1767001780,
            }
        )
        self.assertTrue(ok2)

        res = th.query_history_runs({"limit": 20})
        self.assertEqual(res["total"], 1)
        run = res["runs"][0]
        self.assertEqual(run["run_id"], rid)
        self.assertEqual(run["acquired_gpu"], "l4")
        self.assertEqual(run["attempts_count"], 4)
        self.assertEqual(run["paused_seconds"], 15)
        self.assertEqual(run["cold_start_duration_s"], 180)
        # 确认入库已彻底脱敏
        self.assertNotIn("secret123456", run["end_reason"])
        self.assertNotIn("my_super_token", run["end_reason"])
        self.assertNotIn("hf_abcdefghijklm", run["end_reason"])
        self.assertIn("hf_***", run["end_reason"])
        self.assertIn("Bearer ***", run["end_reason"])

        # 确认文件权限 0600 与目录隔离
        self.assertTrue(self.db_path.is_file())
        mode = stat.S_IMODE(self.db_path.stat().st_mode)
        self.assertEqual(mode, 0o600)

    def test_gpu_stats_excludes_running_from_failure_denominator(self):
        # 1 条 L4 在线成功 + 1 条 L4 曾上线后异常中断（算上线成功） + 1 条 A100 部署中（不计入失败分母） + 1 条 T4 部署失败
        samples = [
            ("r-l4-1", 1, "l4", 1000, 1060, 1180, 0, 60, 120, 300, "online"),
            ("r-l4-2", 1, "l4", 2000, 2080, 2200, 2600, 80, 120, 400, "interrupted"),
            ("r-a100-1", 2, "a100", 3000, 3100, 0, 0, 100, 50, 0, "running"),
            ("r-t4-1", 3, "t4", 4000, 4040, 0, 4120, 40, 80, 0, "deploy_failed"),
        ]
        for rid, sid, gpu, st_at, acq_at, on_at, end_at, acq_d, dep_d, on_d, status in samples:
            th.upsert_run(
                {
                    "run_id": rid,
                    "slot_id": sid,
                    "acquired_gpu": gpu,
                    "started_at": st_at,
                    "acquired_at": acq_at,
                    "online_at": on_at,
                    "ended_at": end_at,
                    "acquire_duration_s": acq_d,
                    "deploy_duration_s": dep_d,
                    "online_duration_s": on_d,
                    "status": status,
                }
            )
        res = th.query_history_runs({})
        by_gpu = {g["gpu"]: g for g in res["gpu_stats"]}
        self.assertEqual(by_gpu["l4"]["online_rate"], 100)
        self.assertEqual(by_gpu["l4"]["avg_acquire_s"], 70)
        self.assertIsNone(by_gpu["a100"]["online_rate"])
        self.assertEqual(by_gpu["a100"]["finished_count"], 0)
        self.assertEqual(by_gpu["t4"]["online_rate"], 0)

    def test_parse_deploy_stage_marks_and_legacy_fallback(self):
        log_file = self.private_dir / "logs" / "deploy-slot-1.log"
        log_file.parent.mkdir(parents=True, exist_ok=True)
        # 1) 标准 STAGE_MARK 埋点 + 明文密钥反例
        log_file.write_text(
            "\n".join([
                "2026-12-30 10:00:00 STAGE_MARK key=upload_config state=start ts=1767060000 detail=开始上传",
                "2026-12-30 10:00:08 STAGE_MARK key=upload_config state=done ts=1767060008 detail=完成",
                "2026-12-30 10:00:09 STAGE_MARK key=env_deps state=start ts=1767060009 detail=检查磁盘与依赖",
                "2026-12-30 10:00:25 STAGE_MARK key=env_deps state=done ts=1767060025 detail=frpc 就绪",
                "2026-12-30 10:00:26 STAGE_MARK key=model_fetch state=start ts=1767060026 source=drive_api detail=拉取权重 Bearer topsecret123",
                "2026-12-30 10:01:36 STAGE_MARK key=model_fetch state=done ts=1767060096 source=drive_api detail=缓存命中",
                "2026-12-30 10:01:37 STAGE_MARK key=engine_setup state=start ts=1767060097 detail=安装 llama-server",
            ]),
            encoding="utf-8",
        )
        parsed = th.parse_deploy_stage_marks(log_file, deploy_started_at=1767060000, now_ts=1767060120)
        self.assertTrue(parsed["has_marks"])
        self.assertEqual(parsed["cache_source"], "drive_api")
        by_key = {s["key"]: s for s in parsed["substages"]}
        self.assertEqual(by_key["upload_config"]["duration_s"], 8)
        self.assertEqual(by_key["env_deps"]["duration_s"], 16)
        self.assertEqual(by_key["model_fetch"]["duration_s"], 70)
        self.assertEqual(by_key["engine_setup"]["state"], "running")
        self.assertEqual(by_key["engine_setup"]["duration_s"], 23)
        self.assertEqual(by_key["service_ready"]["state"], "pending")
        self.assertNotIn("topsecret123", by_key["model_fetch"]["detail"])

        # 2) 旧版无 STAGE_MARK 日志平滑回退
        legacy_log = self.private_dir / "logs" / "deploy-legacy.log"
        legacy_log.write_text(
            "\n".join([
                "2026-12-30 11:00:00 渲染并上传配置（会话 ninfer-l4-1 · 机型 l4）",
                "2026-12-30 11:00:10 启动远程部署（后台，批次 deploy-1）",
                "2026-12-30 11:00:25 CACHE stage=hf asset=model.gguf result=ok seconds=52.4",
                "2026-12-30 11:01:20 预编译 llama-server 就绪",
                "2026-12-30 11:01:45 统一部署完成，本机直连转发健康检查通过",
            ]),
            encoding="utf-8",
        )
        fb = th.parse_deploy_stage_marks(legacy_log, deploy_started_at=0, now_ts=1767064000)
        self.assertFalse(fb["has_marks"])
        self.assertEqual(fb["cache_source"], "hf")
        fb_map = {s["key"]: s for s in fb["substages"]}
        self.assertEqual(fb_map["model_fetch"]["duration_s"], 52)
        self.assertEqual(fb_map["service_ready"]["state"], "done")

    def test_close_stale_active_runs(self):
        th.upsert_run({"run_id": "slot1-alive", "slot_id": 1, "status": "online", "started_at": 1000, "online_at": 1100, "updated_at": 1500})
        th.upsert_run({"run_id": "slot2-zombie", "slot_id": 2, "status": "running", "started_at": 1000, "updated_at": 1300})
        th.upsert_run({"run_id": "slot3-zombie-online", "slot_id": 3, "status": "online", "started_at": 1000, "online_at": 1200, "updated_at": 1600})

        closed = th.close_stale_active_runs(active_slot_run_ids={1: "slot1-alive"}, now_ts=2000)
        self.assertEqual(closed, 2)
        rows = {r["run_id"]: r for r in th.query_history_runs({})["runs"]}
        self.assertEqual(rows["slot1-alive"]["status"], "online")
        self.assertEqual(rows["slot2-zombie"]["status"], "interrupted")
        self.assertEqual(rows["slot2-zombie"]["ended_at"], 1300)
        self.assertEqual(rows["slot3-zombie-online"]["status"], "interrupted")
        self.assertEqual(rows["slot3-zombie-online"]["online_duration_s"], 400)

    def test_retention_prune_dry_run_and_active_protection(self):
        now = 1767100000
        # 2 条活跃记录（即使时间很老也绝对不可删）
        th.upsert_run({"run_id": "active-old-1", "slot_id": 1, "status": "running", "started_at": now - 100 * 86400, "updated_at": now - 90 * 86400})
        th.upsert_run({"run_id": "active-old-2", "slot_id": 2, "status": "online", "started_at": now - 100 * 86400, "updated_at": now - 90 * 86400})
        # 3 条已过期终态
        for i in range(3):
            th.upsert_run({"run_id": f"expired-{i}", "slot_id": 1, "status": "stopped", "started_at": now - 40 * 86400 + i, "ended_at": now - 40 * 86400 + i, "updated_at": now - 40 * 86400 + i})
        # 55 条近期终态（测试 maxRecords=50 兜底截断）
        for i in range(55):
            th.upsert_run({"run_id": f"recent-{i}", "slot_id": 1, "status": "stopped", "started_at": now - 1000 + i, "ended_at": now - 1000 + i, "updated_at": now - 1000 + i})

        ret_cfg = {"retentionDays": 30, "maxRecords": 50, "autoPrune": True}
        # dry_run 预演不改数据
        preview = th.prune_history(mode="expired", retention_cfg=ret_cfg, dry_run=True, now_ts=now)
        self.assertEqual(preview["by_ttl"], 3)
        # 剩余 55 终态 + 2 活跃 = 57，允许终态 = 50 - 2 = 48，应再裁 7 条
        self.assertEqual(preview["by_cap"], 7)
        self.assertEqual(preview["matched"], 10)
        self.assertEqual(preview["deleted"], 0)
        self.assertEqual(preview["active_protected"], 2)
        self.assertEqual(th.query_history_runs({})["storage"]["total_records"], 60)

        # 真实执行
        applied = th.prune_history(mode="expired", retention_cfg=ret_cfg, dry_run=False, now_ts=now)
        self.assertEqual(applied["deleted"], 10)
        after = th.query_history_runs({})
        self.assertEqual(after["storage"]["total_records"], 50)
        self.assertEqual(after["storage"]["active_records"], 2)

        # 尝试单条删除活跃记录应被保护拦截
        single_active = th.prune_history(mode="single", run_id="active-old-1", dry_run=False, now_ts=now)
        self.assertTrue(single_active["protected_active"])
        self.assertEqual(single_active["deleted"], 0)

    def test_lock_error_degrades_gracefully_without_raising(self):
        with mock.patch.object(th, "_connect", side_effect=sqlite3.OperationalError("database is locked")):
            ok = th.upsert_run({"run_id": "slot1-lock-test", "slot_id": 1, "status": "running"})
        self.assertFalse(ok)

    def test_export_history_redacts_secrets(self):
        th.upsert_run(
            {
                "run_id": "slot1-export-1",
                "slot_id": 1,
                "acquired_gpu": "l4",
                "status": "deploy_failed",
                "end_reason": "401 Bearer secret_xyz999 hf_1234567890abcdef",
                "stage_timings": {
                    "deploy": {
                        "substages": [
                            {"key": "model_fetch", "detail": "api_key=sk-1234567890abcdefghij"}
                        ]
                    }
                },
            }
        )
        exported = th.export_history_runs({})
        blob = str(exported)
        self.assertTrue(exported["redacted"])
        self.assertNotIn("secret_xyz999", blob)
        self.assertNotIn("hf_1234567890abcdef", blob)
        self.assertNotIn("sk-1234567890abcdefghij", blob)

    def test_multiprocess_concurrent_upserts(self):
        th.init_db(self.db_path)
        procs = [
            multiprocessing.Process(target=_mp_worker_upsert, args=(str(self.db_path), idx))
            for idx in range(1, 5)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join(timeout=20)
            self.assertEqual(p.exitcode, 0)
        res = th.query_history_runs({"limit": 100}, db_path=self.db_path)
        self.assertEqual(res["total"], 24)


class TimingHistoryServerApiTest(unittest.TestCase):
    """覆盖 app/server.py /api/history/* 真实 HTTP 接缝：鉴权、同源 CSRF、非法参数、保留策略与老状态兼容。"""

    def setUp(self):
        import server  # noqa: E402
        self.server_mod = server
        self._tmp = tempfile.TemporaryDirectory()
        self.private_dir = pathlib.Path(self._tmp.name) / "private-api"
        self.log_dir = self.private_dir / "logs"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.cfg_file = self.private_dir / "console_config.json"
        self.auth_token = "test-console-token-987654"
        self._patches = [
            mock.patch.dict(os.environ, {"COLAB_PRIVATE_DIR": str(self.private_dir), "COLAB_CONSOLE_AUTH_TOKEN": self.auth_token}),
            mock.patch.object(server, "PRIVATE_DIR", self.private_dir),
            mock.patch.object(server, "LOG_DIR", self.log_dir),
            mock.patch.object(server, "CONFIG_FILE", self.cfg_file),
            mock.patch.object(server, "CONSOLE_AUTH_TOKEN", self.auth_token),
        ]
        for p in self._patches:
            p.start()
        server._CONFIG_FILE_CACHE["key"] = None
        server._CONFIG_FILE_CACHE["value"] = None
        self.httpd = server.ReusableThreadingTCPServer(("127.0.0.1", 0), server.ConsoleHandler, max_workers=4)
        self.port = self.httpd.server_address[1]
        self.thread = __import__("threading").Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)
        for p in reversed(self._patches):
            p.stop()
        self._tmp.cleanup()

    def _req(self, method, path, body=None, headers=None, auth=True):
        import http.client
        import json as _json
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        hdrs = dict(headers or {})
        if auth:
            hdrs["Authorization"] = f"Bearer {self.auth_token}"
        raw = None
        if body is not None:
            raw = _json.dumps(body).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
            hdrs.setdefault("Origin", f"http://127.0.0.1:{self.port}")
        conn.request(method, path, body=raw, headers=hdrs)
        resp = conn.getresponse()
        data = resp.read().decode("utf-8", errors="replace")
        conn.close()
        try:
            parsed = _json.loads(data) if data else {}
        except Exception:
            parsed = {"raw": data}
        return resp.status, parsed

    def test_history_api_auth_csrf_validation_retention_prune_and_export(self):
        now = int(time.time())
        db = th.get_db_path(self.private_dir)
        th.upsert_run({"run_id": "slot1-live", "slot_id": 1, "acquired_gpu": "l4", "status": "online", "started_at": now - 300, "online_at": now - 100, "acquire_duration_s": 50, "deploy_duration_s": 150}, db_path=db)
        th.upsert_run({"run_id": "slot1-old", "slot_id": 1, "acquired_gpu": "l4", "status": "stopped", "started_at": now - 40 * 86400, "ended_at": now - 40 * 86400, "updated_at": now - 40 * 86400, "end_reason": "Bearer leak_token_abc"}, db_path=db)

        # 1) 未鉴权拦截 401
        st, _ = self._req("GET", "/api/history/runs", auth=False)
        self.assertEqual(st, 401)

        # 2) 非法筛选参数拦截 400
        st, _ = self._req("GET", "/api/history/runs?slot_id=99")
        self.assertEqual(st, 400)
        st, _ = self._req("GET", "/api/history/runs?status=bad_status")
        self.assertEqual(st, 400)

        # 3) 正常查询返回记录与机型统计
        st, body = self._req("GET", "/api/history/runs?slot_id=1")
        self.assertEqual(st, 200)
        self.assertTrue(body["ok"])
        self.assertEqual(body["total"], 2)

        # 4) 跨站 Origin 写接口拦截 403
        st, _ = self._req("POST", "/api/history/retention", body={"retentionDays": 7, "maxRecords": 200}, headers={"Origin": "https://evil.example"})
        self.assertEqual(st, 403)

        # 5) 合法保存保留策略（0600 落盘并自动清理 40 天前旧终态，保留活跃记录）
        st, body = self._req("POST", "/api/history/retention", body={"retentionDays": 7, "maxRecords": 200, "autoPrune": True})
        self.assertEqual(st, 200)
        self.assertEqual(body["retention"]["retentionDays"], 7)
        self.assertEqual(body["retention"]["maxRecords"], 200)
        self.assertEqual(body["prune"]["deleted"], 1)
        self.assertEqual(stat.S_IMODE(self.cfg_file.stat().st_mode), 0o600)

        # 6) 尝试单条删除活跃记录返回 409 受保护
        st, body = self._req("POST", "/api/history/prune", body={"mode": "single", "run_id": "slot1-live", "dry_run": False})
        self.assertEqual(st, 409)
        self.assertTrue(body["protected_active"])

        # 7) dry_run 预演
        st, body = self._req("POST", "/api/history/prune", body={"mode": "all", "dry_run": True})
        self.assertEqual(st, 200)
        self.assertTrue(body["dry_run"])
        self.assertEqual(body["active_protected"], 1)

        # 8) 脱敏导出无明文令牌
        st, exp = self._req("GET", "/api/history/export")
        self.assertEqual(st, 200)
        self.assertTrue(exp["redacted"])
        self.assertNotIn("leak_token_abc", str(exp))

    def test_enrich_slot_stage_timings_legacy_status_and_marks(self):
        dlog = self.log_dir / "deploy-slot-1.log"
        dlog.write_text(
            "2026-12-30 12:00:00 STAGE_MARK key=upload_config state=start ts=1767067200 detail=start\n"
            "2026-12-30 12:00:05 STAGE_MARK key=upload_config state=done ts=1767067205 detail=done\n"
            "2026-12-30 12:00:06 STAGE_MARK key=model_fetch state=done ts=1767067266 source=drive_api detail=hit\n",
            encoding="utf-8",
        )
        legacy_slot = {
            "slot_id": 1,
            "state": "deploying",
            "acquire_started_at": 1767067100,
            "acquired_at": 1767067200,
            "deploy_log": str(dlog),
        }
        enriched = self.server_mod._enrich_slot_stage_timings(legacy_slot)
        st = enriched["stage_timings"]
        self.assertEqual(st["acquire"]["duration_s"], 100)
        self.assertEqual(st["cache_source"], "drive_api")
        self.assertEqual(len(st["deploy"]["substages"]), 5)

    def test_p1_cross_round_log_isolation_and_housekeep_error_resilience(self):
        # 反例 1：槽位处于 acquiring（dep_start=0）或新一轮刚启动（日志仅含上一轮旧标记）时，绝不可串读上一轮已完成进度
        dlog = self.log_dir / "deploy-slot-1.log"
        dlog.write_text(
            "2026-12-30 10:00:00 STAGE_MARK key=upload_config state=done ts=1767060005 detail=old\n"
            "2026-12-30 10:01:00 STAGE_MARK key=model_fetch state=done ts=1767060065 source=drive_api detail=old\n",
            encoding="utf-8",
        )
        acq_stages = th.build_stage_timings(
            state="acquiring",
            acquire_started_at=1767070000,
            acquired_at=0,
            deploy_started_at=0,
            deploy_log_path=dlog,
            now_ts=1767070030,
        )
        self.assertEqual(acq_stages["cache_source"], "none")
        self.assertTrue(all(s["state"] == "pending" for s in acq_stages["deploy"]["substages"]))

        new_deploy_stages = th.build_stage_timings(
            state="deploying",
            acquire_started_at=1767070000,
            acquired_at=1767070050,
            deploy_started_at=1767070050,
            deploy_log_path=dlog,
            now_ts=1767070060,
        )
        self.assertEqual(new_deploy_stages["cache_source"], "none")
        self.assertTrue(all(s["state"] == "pending" for s in new_deploy_stages["deploy"]["substages"]))

        # 反例 2：ya29. Google OAuth 令牌必须脱敏
        self.assertNotIn("ya29.a0AfB_secretTokenValue", th.redact_text("err ya29.a0AfB_secretTokenValue"))

        # 反例 3：布尔值冒充整数被 400 拒绝
        st, _ = self._req("POST", "/api/history/retention", body={"retentionDays": False})
        self.assertEqual(st, 400)

        # 反例 4：prune_history 抛出 SQLite 异常时，/api/history/prune 返回 503 且后台巡检绝不向外抛异常拖垮 /api/status
        with mock.patch.object(th, "prune_history", side_effect=sqlite3.OperationalError("database is locked")):
            st, body = self._req("POST", "/api/history/prune", body={"mode": "expired", "dry_run": False})
            self.assertEqual(st, 503)
            self.assertFalse(body["ok"])
            self.server_mod._maybe_housekeep_timing_history({}, {"historyRetention": {"autoPrune": True}}, force=True)


class TimingHistoryFrontendSandboxTest(unittest.TestCase):
    """使用 Node vm 沙盒真实执行 web/index.html 中新增的阶段耗时推导、甘特渲染与签名指纹函数。"""

    def test_frontend_stage_timings_helpers_and_xss_escape_in_node_vm(self):
        import json as _json
        import shutil
        import subprocess

        html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
        for marker in (
            'id="timingHistoryModal"',
            'id="btnOpenTimingHistory"',
            'id="btnMobileMenuHistory"',
            "function resolveSlotStageTimings(",
            "function buildStageGanttHtml(",
            "function buildStageTimingsSignature(",
            "function openTimingHistoryModal(",
        ):
            self.assertIn(marker, html)

        # 确认未引入禁止的未定义令牌
        self.assertNotIn("var(--panel)", html)
        self.assertNotIn("var(--mono)", html)

        node = shutil.which("node")
        if not node:
            self.skipTest("当前环境缺少 node，跳过 JS 沙盒执行")

        def extract_fn(src, name):
            start = src.index(f"function {name}(")
            brace = src.index("{", start)
            depth = 0
            for idx in range(brace, len(src)):
                if src[idx] == "{":
                    depth += 1
                elif src[idx] == "}":
                    depth -= 1
                    if depth == 0:
                        return src[start:idx + 1]
            raise AssertionError(f"未找到函数结束括号：{name}")

        const_start = html.index("const MC_STAGE_COLORS = {")
        const_end = html.index("function formatStageShort(", const_start)
        snippet = "\n".join([
            html[const_start:const_end],
            extract_fn(html, "formatStageShort"),
            extract_fn(html, "resolveSlotStageTimings"),
            extract_fn(html, "buildStageGanttHtml"),
            extract_fn(html, "buildStageTimingsSignature"),
        ])

        js_driver = f"""
const vm = require("vm");
const sandbox = {{
  escapeHtml: s => String(s ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;"),
  formatDuration: s => `${{Math.max(0, Math.round(Number(s || 0)))}}秒`,
}};
vm.runInNewContext({snippet!r}, sandbox);

// 1) 老状态文件回退计算
const legacy = sandbox.resolveSlotStageTimings({{ acquire_started_at: 1000, acquired_at: 1075, online_since: 1200 }}, {{ keepaliveOnly: false }}, 1500);
// 2) 含暂停秒数有效抢卡时长
const paused = sandbox.resolveSlotStageTimings({{ acquire_started_at: 1000, acquired_at: 1200, paused_seconds: 45 }}, {{ keepaliveOnly: false }}, 1250);
// 3) 签名指纹变化检测
const sig1 = sandbox.buildStageTimingsSignature({{ stage_timings: {{ acquire: {{ state: "done", duration_s: 60, paused_seconds: 0 }}, deploy: {{ state: "running", duration_s: 20, retries: 0, substages: [{{ key: "model_fetch", state: "running", duration_s: 12, source: "hf" }}] }}, cache_source: "hf" }} }});
const sig2 = sandbox.buildStageTimingsSignature({{ stage_timings: {{ acquire: {{ state: "done", duration_s: 60, paused_seconds: 0 }}, deploy: {{ state: "running", duration_s: 25, retries: 0, substages: [{{ key: "model_fetch", state: "done", duration_s: 17, source: "drive_api" }}] }}, cache_source: "drive_api" }} }});
// 4) 甘特 HTML 渲染与 XSS 转义
const gantt = sandbox.buildStageGanttHtml([{{ key: "model_fetch", name: "模型权重拉取", state: "fail", duration_s: 33, detail: "<img src=x onerror=alert(1)>" }}]);

console.log(JSON.stringify({{
  legacyAcq: legacy.acquire.duration_s,
  legacyDep: legacy.deploy.duration_s,
  pausedEff: paused.acquire.effective_duration_s,
  sigChanged: sig1 !== sig2,
  ganttEscaped: !gantt.includes("<img") && gantt.includes("&lt;img"),
  shortFmt: sandbox.formatStageShort(125),
}}));
"""
        proc = subprocess.run([node, "-e", js_driver], capture_output=True, text=True, timeout=15)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        res = _json.loads(proc.stdout.strip())
        self.assertEqual(res["legacyAcq"], 75)
        self.assertEqual(res["legacyDep"], 125)
        self.assertEqual(res["pausedEff"], 155)
        self.assertTrue(res["sigChanged"])
        self.assertTrue(res["ganttEscaped"])
        self.assertEqual(res["shortFmt"], "2m05s")


if __name__ == "__main__":
    unittest.main()
