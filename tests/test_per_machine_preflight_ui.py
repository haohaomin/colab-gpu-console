"""按机器开抢自检（per-machine-preflight）前端回归测试。

覆盖范围：
- 静态守卫：新锚点存在、旧全局锁定 DOM/文案已删除、无嵌套 @media、无未定义 CSS 令牌、无悬空 getElementById。
- Node vm 真执行：computeSlotReadiness 四态 + 云盘依赖分支 + 后端 slot_gates 优先；
  computeCommandState 主按钮 6 种情况；fix 枚举到修复按钮映射；添加机器前置提示 4 种情况；
  共享云盘卡在无依赖/有依赖下的样式与文案；computeClientPreflight 的 ready 新语义；批量开抢 Toast 文案。
"""

import json
import re
import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HTML_PATH = ROOT / "web" / "index.html"


def _read_html():
    return HTML_PATH.read_text(encoding="utf-8")


def _main_js(html):
    scripts = re.findall(r"<script(?:\s[^>]*)?>(.*?)</script>", html, flags=re.S | re.I)
    return max(scripts, key=len)


def _extract_fn(js, name):
    marker = f"function {name}("
    idx = js.find(marker)
    if idx < 0:
        raise AssertionError(f"未找到函数 {name}")
    # 兼容 async function
    if js[max(0, idx - 6):idx] == "async ":
        idx -= 6
    brace = js.index("{", js.index(")", idx))
    depth = 0
    for pos in range(brace, len(js)):
        ch = js[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return js[idx:pos + 1]
    raise AssertionError(f"无法提取函数 {name}")


def _strip_css_comments(css):
    return re.sub(r"/\*[\s\S]*?\*/", "", css)


NODE = shutil.which("node")

# 计算按机器就绪所需的全部前端函数（定向提取，不加载整页）
READINESS_FNS = (
    "getAccountsPool",
    "getAccountById",
    "getAccountReadiness",
    "getMachineSlotId",
    "getLiveSlotForId",
    "isStandaloneOccupiedSlot",
    "isLiveSlotActive",
    "isPureHfModel",
    "slotHasModel",
    "slotNeedsDrive",
    "classifyAccountBlockerFix",
    "buildClientSlotChecks",
    "computeSlotReadiness",
    "computeFleetReadiness",
)

SANDBOX_STUBS = """
const sandbox = {
  App: {
    maxMachines: 5, maxAccounts: 5, online: true, running: false, draftDirty: false,
    activeMachineIdx: 0, matchPreview: null, accounts: [], draftMachines: [],
    policy: { selectedModel: null }, draftModel: null, draftAutoCache: true,
    cluster: { slots: [] }, preflight: null, driveData: null, driveConfigured: false,
    authHealth: { ok: true }, usage: { known: true, balance: 100 },
    endpoint: { access_mode: "local_forward", base_url: "http://127.0.0.1:18080" },
    vpsTunnel: null,
  },
  gpuShort: id => String(id || "").toUpperCase(),
  formatRoundedCu: v => String(Math.round(Number(v) || 0)),
  computeDraftStorageFit: () => ({ needed: false, sufficient: true, reason: "" }),
  console,
};
vm.createContext(sandbox);
"""


def _run_node(snippet, body):
    harness = (
        'const vm = require("vm");\n'
        + SANDBOX_STUBS
        + f"vm.runInContext({json.dumps(snippet)}, sandbox);\n"
        + body
    )
    proc = subprocess.run([NODE, "-e", harness], capture_output=True, text=True, timeout=20)
    if proc.returncode != 0:
        raise AssertionError(f"Node 执行失败：{proc.stderr}\n{proc.stdout}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


class PerMachinePreflightStaticGuardTest(unittest.TestCase):
    def setUp(self):
        self.html = _read_html()

    def test_new_anchors_exist(self):
        for anchor in (
            'id="clusterCommandBar"',
            'id="cmdStats"',
            'id="cmdHint"',
            'id="sharedResourcesCard"',
            'id="sharedAcctRow"',
            'id="envCardDrive"',
            'id="envCardVps"',
            'id="envCardPublic"',
            'id="fleetAddHint"',
            'id="btnAddMachineSlot"',
            'id="btnStartMain"',
            'id="btnPauseMain"',
            'id="btnStopMain"',
            'id="machineFleetGrid"',
            "function computeSlotReadiness(",
            "function computeFleetReadiness(",
            "function computeCommandState(",
            "function getSlotFixActions(",
            "function computeAddMachineHint(",
            "function computeSharedDriveView(",
            "function formatStartResultToast(",
            ".mc-body",
            ".mc-foot",
            ".chk-act",
            ".add-hint",
            ".btn-fix",
        ):
            self.assertTrue(anchor in self.html, f"缺少新锚点：{anchor}")

    def test_removed_global_lock_dom_and_copy(self):
        for old_id in (
            "actionCockpit",
            "envStripCard",
            "fleetPrereqBar",
            "stepsInline",
            "clusterStageSummary",
            "clusterSlotsBar",
            "systemOverviewBar",
            "systemDetailPanel",
            "btnToggleSystemDetails",
            "btnStartAllIdleSlots",
            "envCardColab",
            "envCardGpu",
            "preflightSummaryPill",
            "mobPillDetails",
        ):
            self.assertFalse(f'id="{old_id}"' in self.html, f"旧 DOM 仍存在：{old_id}")
            self.assertIsNone(re.search(rf"getElementById\(\s*[\"']{old_id}[\"']", self.html), f"仍有旧 ID 引用：{old_id}")
        for copy in ("开抢已锁定", "前置自检未通过", "已锁开抢"):
            self.assertFalse(copy in self.html, f"仍出现全局锁定文案：{copy}")

    def test_css_no_nested_media_and_no_undefined_tokens(self):
        css = "\n".join(re.findall(r"<style[^>]*>([\s\S]*?)</style>", self.html))
        css = _strip_css_comments(css)
        # 1) 不得出现嵌套 @media
        depth = 0
        media_depths = []
        i = 0
        while i < len(css):
            if css.startswith("@media", i):
                media_depths.append(depth)
                self.assertEqual(depth, 0, f"发现嵌套 @media（第 {css[:i].count(chr(10)) + 1} 行附近）")
            ch = css[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            i += 1
        self.assertTrue(media_depths)
        # 2) 所有 var(--x) 均已定义
        defined = set(re.findall(r"(--[\w-]+)\s*:", css))
        used = set(re.findall(r"var\(\s*(--[\w-]+)", self.html))
        undefined = sorted(u for u in used if u not in defined)
        self.assertEqual(undefined, [], f"存在未定义 CSS 令牌：{undefined}")
        for forbidden in ("var(--panel)", "var(--panel-2", "var(--mono)", "var(--surface-2)"):
            self.assertFalse(forbidden in self.html, f"出现禁用令牌：{forbidden}")

    def test_no_dangling_get_element_by_id(self):
        js = _main_js(self.html)
        ids = set(re.findall(r"getElementById\(\s*\"([A-Za-z][\w-]*)\"\s*\)", js))
        defined = set(re.findall(r"\bid=\"([A-Za-z][\w-]*)\"", self.html))
        # 运行期动态创建的元素：模板字符串内 id="..." 已被上面的正则覆盖；选项数组 { id: "..." } 另行收录
        defined |= set(re.findall(r"\{\s*id:\s*\"([A-Za-z][\w-]*)\"", js))
        missing = sorted(i for i in ids if i not in defined)
        self.assertEqual(missing, [], f"存在悬空 getElementById：{missing}")


@unittest.skipUnless(NODE, "需要 Node.js 执行前端真逻辑")
class PerMachinePreflightNodeVmTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = _read_html()
        cls.js = _main_js(cls.html)

    def _snippet(self, names):
        return "\n\n".join(_extract_fn(self.js, n) for n in names)

    def test_compute_slot_readiness_four_states(self):
        body = r"""
const A = sandbox.App;
A.accounts = [
  { id: "default", label: "主账号", email: "main@example.com", authorized: true, known: true, balance: 186, cloud_occupied: true,
    readiness: { ready: false, selectable: true, status: "occupied", blocker_code: "CLOUD_OCCUPIED", blocker_title: "云端已有运行中实例" } },
  { id: "acct-2", label: "研发副账号", email: "dev@example.com", authorized: true, known: true, balance: 92,
    readiness: { ready: true, selectable: true, status: "ready", blocker_code: "", gcp_project: "dev-proj-01" } },
  { id: "acct-3", label: "运维账号", email: "ops@example.com", authorized: true, known: true, balance: 50,
    readiness: { ready: false, selectable: false, status: "blocked", blocker_code: "NO_GCP_PROJECT", blocker_title: "缺少 GCP 工作区项目" } },
];
const hfModel = { id: "qwen-hf", name: "Qwen3.5-35B-A3B（HF）", source: "hf", repo: "Qwen/Qwen3.5" };
A.draftMachines = [
  { slot_id: 1, label: "机器 #1", accountId: "default", gpuPool: ["g4"], selectedModel: hfModel, autoCacheDrive: false },
  { slot_id: 2, label: "机器 #2", accountId: "acct-2", gpuPool: ["g4", "a100"], selectedModel: hfModel, autoCacheDrive: false },
  { slot_id: 3, label: "机器 #3", accountId: "acct-3", gpuPool: ["g4"], selectedModel: null },
];
A.activeMachineIdx = 1;
A.driveData = { available: false };
const fr = sandbox.computeFleetReadiness();
const r3 = fr.rows[2];
// 运行中：机器 #2 正在排队抢卡
A.cluster = { slots: [{ slot_id: 2, running: true, state: "acquiring", acquire_started_at: 1 }] };
const frRun = sandbox.computeFleetReadiness();
A.cluster = { slots: [] };
// 主账号未授权，不误锁副账号机器
A.accounts[0] = { id: "default", label: "主账号", authorized: false, token_present: false, known: false };
A.authHealth = { ok: false, msg: "主账号未登录" };
const frMainOff = sandbox.computeFleetReadiness();
console.log(JSON.stringify({
  statuses: fr.rows.map(r => r.status),
  counts: fr.counts,
  readyIds: fr.readySlotIds,
  r3checks: r3.checks.map(c => [c.id, c.state, c.fix]),
  r3fails: r3.fails,
  r2source: fr.rows[1].source,
  runStatuses: frRun.rows.map(r => r.status),
  runCounts: frRun.counts,
  mainOffStatuses: frMainOff.rows.map(r => r.status),
  mainOffR1Auth: frMainOff.rows[0].checks[0].state,
}));
"""
        out = _run_node(self._snippet(READINESS_FNS), body)
        self.assertEqual(out["statuses"], ["cloud_managed", "ready", "pending"])
        self.assertEqual(out["readyIds"], [2])
        self.assertEqual(out["counts"]["ready"], 1)
        self.assertEqual(out["counts"]["pending"], 1)
        self.assertEqual(out["counts"]["cloud"], 1)
        self.assertEqual(out["r3checks"], [
            ["auth", "ok", ""],
            ["admission", "fail", "gcp_project"],
            ["model", "fail", "model"],
            ["source", "wait", ""],
        ])
        self.assertEqual(out["r3fails"], 2)
        self.assertEqual(out["r2source"], "client")
        self.assertEqual(out["runStatuses"][1], "running")
        self.assertEqual(out["runCounts"]["acquiring"], 1)
        self.assertEqual(out["runCounts"]["ready"], 0)
        # 主账号未授权：机器 #1 待处理，机器 #2 仍可开抢
        self.assertEqual(out["mainOffStatuses"][1], "ready")
        self.assertEqual(out["mainOffStatuses"][0], "pending")
        self.assertEqual(out["mainOffR1Auth"], "fail")

    def test_drive_dependency_branches(self):
        body = r"""
const A = sandbox.App;
A.accounts = [
  { id: "default", label: "主账号", authorized: true, known: true, balance: 1830, readiness: { ready: true, selectable: true, status: "ready" } },
  { id: "acct-2", label: "副账号", authorized: true, known: true, balance: 92, readiness: { ready: true, selectable: true, status: "ready" } },
];
const driveModel = { id: "qwen-drive", name: "Qwen3.5（云盘版）", source: "drive", drive_status: "hit" };
const hfModel = { id: "qwen-hf", name: "Qwen3.5（HF）", source: "hf", repo: "Qwen/Qwen3.5" };
A.draftMachines = [
  { slot_id: 1, accountId: "default", gpuPool: ["g4"], selectedModel: driveModel, autoCacheDrive: true },
  { slot_id: 2, accountId: "acct-2", gpuPool: ["a100"], selectedModel: hfModel, autoCacheDrive: false },
];
A.driveConfigured = true;
A.driveData = { available: false, error: "rclone 失效" };
const dep = sandbox.computeFleetReadiness();
// 场景 2：没有任何机器依赖云盘
A.draftMachines[0] = { slot_id: 1, accountId: "default", gpuPool: ["g4"], selectedModel: hfModel, autoCacheDrive: false };
const noDep = sandbox.computeFleetReadiness();
// 场景 3：云盘已连接但空间不足
A.draftMachines[0] = { slot_id: 1, accountId: "default", gpuPool: ["g4"], selectedModel: hfModel, autoCacheDrive: true };
A.driveData = { available: true, stale: false };
sandbox.computeDraftStorageFit = () => ({ needed: true, sufficient: false, reason: "云盘剩余 1 GB，存不下 20 GB" });
const space = sandbox.computeFleetReadiness();
console.log(JSON.stringify({
  depStatuses: dep.rows.map(r => r.status),
  depSource1: dep.rows[0].checks[3],
  depSource2: dep.rows[1].checks[3].state,
  depDrive: dep.shared.drive,
  noDepStatuses: noDep.rows.map(r => r.status),
  noDepDrive: noDep.shared.drive,
  noDepGlobal: noDep.globalBlocked,
  spaceFix: space.rows[0].checks[3].fix,
  spaceStatus: space.rows[0].status,
}));
"""
        out = _run_node(self._snippet(READINESS_FNS), body)
        self.assertEqual(out["depStatuses"], ["pending", "ready"])
        self.assertEqual(out["depSource1"]["state"], "fail")
        self.assertEqual(out["depSource1"]["fix"], "drive")
        self.assertEqual(out["depSource2"], "ok")
        self.assertEqual(out["depDrive"]["dependents"], [1])
        self.assertEqual(out["depDrive"]["state"], "warn")
        self.assertEqual(out["noDepStatuses"], ["ready", "ready"])
        self.assertEqual(out["noDepDrive"]["dependents"], [])
        self.assertEqual(out["noDepDrive"]["state"], "idle")
        self.assertFalse(out["noDepGlobal"])
        self.assertEqual(out["spaceFix"], "drive_space")
        self.assertEqual(out["spaceStatus"], "pending")

    def test_backend_slot_gates_take_priority(self):
        body = r"""
const A = sandbox.App;
A.accounts = [
  { id: "acct-2", label: "副账号", authorized: true, known: true, balance: 92, readiness: { ready: true, selectable: true, status: "ready" } },
];
const hfModel = { id: "qwen-hf", name: "Qwen3.5（HF）", source: "hf", repo: "Qwen/Qwen3.5" };
A.draftMachines = [{ slot_id: 2, accountId: "acct-2", gpuPool: ["a100"], selectedModel: hfModel, autoCacheDrive: false }];
A.preflight = {
  slot_gates: [{
    slot_id: 2, account_id: "acct-2", status: "pending", ready: false,
    checks: [
      { id: "auth", label: "账号授权", state: "ok", detail: "已授权", fix: "" },
      { id: "admission", label: "账号准入", state: "fail", detail: "低于最低 CU 保底线", fix: "balance" },
      { id: "model", label: "模型与显卡", state: "ok", detail: "兼容 A100", fix: "" },
      { id: "source", label: "模型来源", state: "ok", detail: "HF 直下", fix: "" },
    ],
    first_blocker: "账号准入：低于最低 CU 保底线",
  }],
  shared: { drive: { state: "idle", dependents: [] }, access: { state: "ok" } },
  global_blocked: false,
};
const be = sandbox.computeFleetReadiness();
// 账号不匹配（草稿已换绑）时回退客户端复算
A.preflight.slot_gates[0].account_id = "acct-9";
const mismatch = sandbox.computeFleetReadiness();
A.preflight.slot_gates[0].account_id = "acct-2";
// 草稿已修改、后端未刷新时回退客户端复算
A.draftDirty = true;
const dirty = sandbox.computeFleetReadiness();
A.draftDirty = false;
// 后端判定全局阻断
A.preflight.global_blocked = true;
A.preflight.global_blockers = ["VPS 7000 不可达"];
const gb = sandbox.computeFleetReadiness();
console.log(JSON.stringify({
  beStatus: be.rows[0].status, beSource: be.rows[0].source, beFix: be.rows[0].checks[1].fix,
  beFirst: be.rows[0].first_blocker,
  mismatch: [mismatch.rows[0].source, mismatch.rows[0].status],
  dirty: [dirty.rows[0].source, dirty.rows[0].status],
  gb: [gb.globalBlocked, gb.globalBlockers],
}));
"""
        out = _run_node(self._snippet(READINESS_FNS), body)
        self.assertEqual(out["beStatus"], "pending")
        self.assertEqual(out["beSource"], "backend")
        self.assertEqual(out["beFix"], "balance")
        self.assertEqual(out["beFirst"], "账号准入：低于最低 CU 保底线")
        self.assertEqual(out["mismatch"], ["client", "ready"])
        self.assertEqual(out["dirty"], ["client", "ready"])
        self.assertEqual(out["gb"], [True, ["VPS 7000 不可达"]])

    def test_command_state_six_cases(self):
        body = r"""
const row = (sid, status, fails, firstFail) => ({ slot_id: sid, idx: sid - 1, label: `机器 #${sid}`, status, fails: fails || 0,
  checks: firstFail ? [{ id: "source", label: "模型来源", state: "fail", detail: firstFail, fix: "drive" }] : [] });
const fr = (rows, extra) => {
  const counts = { online: 0, acquiring: 0, running: 0, ready: 0, pending: 0, cloud: 0, total: rows.length };
  rows.forEach(r => {
    if (r.status === "running") { counts.running++; counts.acquiring++; }
    else if (r.status === "ready") counts.ready++;
    else if (r.status === "pending") counts.pending++;
    else counts.cloud++;
  });
  return Object.assign({ rows, counts, readySlotIds: rows.filter(r => r.status === "ready").map(r => r.slot_id), globalBlocked: false, globalBlockers: [] }, extra || {});
};
const env = extra => Object.assign({ online: true, loading: false, extActive: false, stopping: false, stopPending: false,
  schedulerRunning: false, paused: false, hasManagedMachine: false, circuitOpen: false, stale: false, gatewayBase: "http://127.0.0.1:18080" }, extra || {});
const cs = sandbox.computeCommandState;
const mixed = [row(1, "cloud_managed"), row(2, "ready"), row(3, "pending", 2, "x")];
const out = {
  offline: cs(fr(mixed), env({ online: false })),
  global: cs(fr(mixed, { globalBlocked: true, globalBlockers: ["VPS 7000 不可达"] }), env()),
  empty: cs(fr([]), env()),
  running: cs(fr([row(1, "running"), row(2, "pending", 1, "x")]), env({ schedulerRunning: true })),
  runningWithReady: cs(fr([row(1, "running"), row(2, "ready"), row(3, "pending", 1, "x")]), env({ schedulerRunning: true })),
  readyOne: cs(fr(mixed), env()),
  readyTwo: cs(fr([row(1, "ready"), row(2, "ready")]), env()),
  fix: cs(fr([row(1, "pending", 1, "该模型从云盘加载，但共享云盘未连接")]), env()),
};
console.log(JSON.stringify(out));
"""
        out = _run_node(_extract_fn(self.js, "computeCommandState"), body)
        self.assertEqual(out["offline"]["mode"], "offline")
        self.assertEqual(out["offline"]["buttons"][0]["label"], "开抢就绪机器")
        self.assertTrue(out["offline"]["buttons"][0]["disabled"])
        self.assertIn("后端恢复后自动解锁", out["offline"]["hint"])
        self.assertEqual(out["global"]["mode"], "global_blocked")
        self.assertEqual(out["global"]["buttons"][0]["label"], "去修复访问通道")
        self.assertFalse(out["global"]["buttons"][0]["disabled"])
        self.assertEqual(out["empty"]["buttons"][0]["label"], "添加第一台机器")
        self.assertEqual([b["label"] for b in out["running"]["buttons"]], ["暂停调度", "停止全部并释放"])
        self.assertEqual([b["id"] for b in out["running"]["buttons"]], ["btnPauseMain", "btnStopMain"])
        self.assertEqual(out["running"]["hint"], "机器 #2 处理好后可单独追加申请")
        # 运行中仍有就绪机器：保留次级按钮「追加开抢 N 台就绪机器」
        self.assertEqual([b["label"] for b in out["runningWithReady"]["buttons"]], ["暂停调度", "停止全部并释放", "追加开抢 1 台就绪机器"])
        self.assertEqual(out["runningWithReady"]["buttons"][2]["action"], "start")
        self.assertEqual(out["readyOne"]["buttons"][0]["label"], "开抢 1 台就绪机器（#2）")
        self.assertIn("自动跳过", out["readyOne"]["hint"])
        self.assertEqual(out["readyOne"]["headline"], "1 台可开抢 · 1 台待处理 · 1 台云端管理中")
        self.assertEqual(out["readyTwo"]["buttons"][0]["label"], "同时开抢 2 台就绪机器")
        self.assertEqual(out["fix"]["mode"], "fix")
        self.assertEqual(out["fix"]["buttons"][0]["label"], "去处理机器 #1")
        self.assertFalse(out["fix"]["buttons"][0]["disabled"])
        self.assertEqual(out["fix"]["targetSlotId"], 1)
        # 只有离线允许全局置灰
        for key in ("global", "empty", "readyOne", "readyTwo", "fix"):
            self.assertFalse(any(b["disabled"] for b in out[key]["buttons"]), key)
        for key, val in out.items():
            self.assertNotIn("开抢已锁定", json.dumps(val, ensure_ascii=False), key)

    def test_fix_enum_to_button_mapping(self):
        body = r"""
const keys = ["auth", "gcp_project", "balance", "admission", "model", "drive", "drive_or_hf", "drive_space", "", "unknown"];
const out = {};
keys.forEach(k => { out[k || "_empty"] = sandbox.getSlotFixActions(k).map(a => [a.label, a.kind, a.action]); });
const rebind = sandbox.resolveCheckActions({ id: "auth", state: "fail", fix: "" }).map(a => [a.label, a.action]);
const okNone = sandbox.resolveCheckActions({ id: "model", state: "ok", fix: "model" }).length;
const failNoFix = sandbox.resolveCheckActions({ id: "source", state: "fail", fix: "" }).length;
const fixOf = ["NO_AUTH", "AUTH_EXPIRED", "NO_GCP_PROJECT", "ZERO_BALANCE", "BELOW_CU_FLOOR", "BILLING_PENDING", "API_NOT_ENABLED", ""].map(c => sandbox.classifyAccountBlockerFix(c));
console.log(JSON.stringify({ out, fixOf, rebind, okNone, failNoFix }));
"""
        snippet = self._snippet(("getSlotFixActions", "resolveCheckActions", "classifyAccountBlockerFix"))
        out = _run_node(snippet, body)
        m = out["out"]
        self.assertEqual(m["auth"], [["去授权", "fix", "auth"]])
        self.assertEqual(m["gcp_project"], [["填写 Project ID", "fix", "gcp_project"]])
        self.assertEqual(m["balance"][0][1:], ["fix", "balance"])
        self.assertEqual(m["admission"][0][1:], ["fix", "admission"])
        self.assertEqual(m["model"], [["去选模型", "fix", "model"]])
        self.assertEqual(m["drive"], [["连接云盘", "fix", "drive"]])
        self.assertEqual(m["drive_or_hf"], [["连接云盘", "fix", "drive"], ["改用 HF 直下", "plain", "use_hf"]])
        self.assertEqual(m["drive_space"][0][1:], ["fix", "no_cache"])
        self.assertEqual(m["_empty"], [])
        self.assertEqual(m["unknown"], [])
        self.assertEqual(out["rebind"], [["换绑账号", "rebind"]])
        self.assertEqual(out["okNone"], 0)
        self.assertEqual(out["failNoFix"], 0)
        self.assertEqual(out["fixOf"], ["auth", "auth", "gcp_project", "balance", "balance", "balance", "admission", "admission"])

    def test_add_machine_hint_four_cases(self):
        body = r"""
const A = sandbox.App;
A.draftMachines = [{ slot_id: 1, label: "机器 #1", accountId: "default", gpuPool: ["g4"] }];
const main = { id: "default", label: "主账号", authorized: true, known: true, balance: 100 };
A.accounts = [main, { id: "acct-4", label: "测试新账号", authorized: false, token_present: false, known: false }];
const unauth = sandbox.computeAddMachineHint();
A.accounts[1] = { id: "acct-4", label: "测试新账号", authorized: true, token_present: true, known: true, balance: 80,
  readiness: { ready: false, selectable: false, status: "blocked", blocker_code: "NO_GCP_PROJECT", blocker_title: "缺少 GCP 工作区项目" } };
const blocked = sandbox.computeAddMachineHint();
A.accounts[1] = { id: "acct-4", label: "测试新账号", authorized: true, token_present: true, known: true, balance: 80, cloud_occupied: true,
  readiness: { ready: true, selectable: true, status: "ready" } };
const occupied = sandbox.computeAddMachineHint();
A.accounts = [main];
const needNew = sandbox.computeAddMachineHint();
A.accounts = [main, { id: "acct-5", label: "空闲账号", authorized: true, known: true, balance: 50, readiness: { ready: true, selectable: true, status: "ready" } }];
const okHint = sandbox.computeAddMachineHint();
A.draftMachines = [1, 2, 3, 4, 5].map(i => ({ slot_id: i, accountId: i === 1 ? "default" : `acct-${i}` }));
const full = sandbox.computeAddMachineHint();
console.log(JSON.stringify({ unauth, blocked, occupied, needNew, okHint, full }));
"""
        snippet = self._snippet(("getAccountsPool", "getAccountById", "getAccountReadiness", "evaluateAddMachinePrereq", "computeAddMachineHint"))
        out = _run_node(snippet, body)
        self.assertEqual(out["unauth"]["tone"], "warn")
        self.assertEqual(out["unauth"]["text"], "下一台可用账号「测试新账号」尚未授权")
        self.assertEqual(out["unauth"]["actLabel"], "去授权")
        self.assertEqual(out["blocked"]["tone"], "warn")
        self.assertIn("「测试新账号」", out["blocked"]["text"])
        self.assertIn("缺少 GCP 工作区项目", out["blocked"]["text"])
        self.assertEqual(out["blocked"]["actLabel"], "去处理")
        self.assertIn("云端已有实例", out["occupied"]["text"])
        self.assertEqual(out["occupied"]["actLabel"], "去管理云端实例")
        self.assertEqual(out["needNew"]["text"], "账号池已无空闲账号")
        self.assertEqual(out["needNew"]["actLabel"], "新增账号")
        self.assertEqual(out["okHint"]["tone"], "ok")
        self.assertEqual(out["okHint"]["actLabel"], "")
        self.assertIsNone(out["full"])

    def test_shared_drive_view_dependency_copy(self):
        body = r"""
const v = sandbox.computeSharedDriveView;
const out = {
  idle: v({ state: "idle", dependents: [] }, { available: false }, { known: false }, true),
  warn: v({ state: "warn", dependents: [1] }, { available: false }, { known: false }, true),
  ok: v({ state: "ok", dependents: [2] }, { available: true }, { known: true, free_text: "1.2 TB" }, true),
  offline: v({ state: "idle", dependents: [] }, null, { known: false }, false),
};
console.log(JSON.stringify(out));
"""
        out = _run_node(_extract_fn(self.js, "computeSharedDriveView"), body)
        self.assertEqual(out["idle"]["cls"], "")
        self.assertEqual(out["idle"]["scope"], "可选 · 当前没有机器依赖云盘")
        self.assertNotIn("err", out["idle"]["cls"])
        self.assertEqual(out["warn"]["cls"], "warn")
        self.assertEqual(out["warn"]["status"], "● 需要连接")
        self.assertEqual(out["warn"]["scope"], "影响：机器 #1")
        self.assertEqual(out["ok"]["cls"], "ok")
        self.assertEqual(out["ok"]["val"], "已连接 · 剩余 1.2 TB")
        self.assertEqual(out["ok"]["scope"], "影响：机器 #2")
        self.assertEqual(out["offline"]["status"], "● 离线")

    def test_client_preflight_ready_semantics(self):
        body = r"""
const A = sandbox.App;
A.accounts = [
  { id: "default", label: "主账号", authorized: true, known: true, balance: 100, readiness: { ready: true, selectable: true, status: "ready" } },
  { id: "acct-2", label: "副账号", authorized: true, known: true, balance: 92, readiness: { ready: true, selectable: true, status: "ready" } },
];
A.draftMachines = [
  { slot_id: 1, accountId: "default", gpuPool: ["g4"], selectedModel: { id: "d", name: "云盘模型", source: "drive" }, autoCacheDrive: true },
  { slot_id: 2, accountId: "acct-2", gpuPool: ["a100"], selectedModel: { id: "h", name: "HF", source: "hf", repo: "x/y" }, autoCacheDrive: false },
];
A.driveConfigured = true;
A.driveData = { available: false };
sandbox.document = { getElementById: () => null };
sandbox.getDriveQuota = () => ({ known: false });
sandbox.computeFleetReadiness = () => ({ globalBlocked: false, counts: { ready: 1 }, readySlotIds: [2] });
const partial = sandbox.computeClientPreflight();
sandbox.computeFleetReadiness = () => ({ globalBlocked: true, counts: { ready: 1 }, readySlotIds: [2] });
const blocked = sandbox.computeClientPreflight();
sandbox.computeFleetReadiness = () => ({ globalBlocked: false, counts: { ready: 0 }, readySlotIds: [] });
const none = sandbox.computeClientPreflight();
console.log(JSON.stringify({ partial: partial.ready, partialIds: partial.readySlotIds, blocked: blocked.ready, none: none.ready }));
"""
        snippet = self._snippet(("getAccountsPool", "getAccountById", "getAccountReadiness", "getMachineSlotId", "computeClientPreflight"))
        out = _run_node(snippet, body)
        self.assertTrue(out["partial"], "存在 1 台就绪且无全局阻断时 ready 应为 true")
        self.assertEqual(out["partialIds"], [2])
        self.assertFalse(out["blocked"])
        self.assertFalse(out["none"])

    def test_start_result_toast(self):
        body = r"""
const f = sandbox.formatStartResultToast;
console.log(JSON.stringify({
  mixed: f({ ok: true, started: [2], skipped: [{ slot_id: 1, label: "机器 #1", reason: "云端管理中" }, { slot_id: 3, label: "机器 #3", reason: "缺少 GCP 工作区项目" }] }),
  objStarted: f({ ok: true, started: [{ slot_id: 2 }, { slot_id: 4 }], skipped: [] }),
  legacy: f({ ok: true, msg: "已开始自动抢卡" }),
  rejected: f({ ok: false, started: [], skipped: [{ slot_id: 1, reason: "云端管理中" }, { slot_id: 3, reason: "未授权登录", status: "pending" }] }),
  empty: f(null),
}));
"""
        out = _run_node(_extract_fn(self.js, "formatStartResultToast"), body)
        self.assertEqual(out["mixed"], "已启动 #2；跳过 #1（云端管理中）、#3（缺少 GCP 工作区项目）")
        self.assertEqual(out["objStarted"], "已启动 #2、#4")
        self.assertEqual(out["legacy"], "已开始自动抢卡")
        self.assertEqual(out["rejected"], "未启动任何机器：#1（云端管理中）、#3（未授权登录）")
        self.assertEqual(out["empty"], "已开始自动抢卡")


if __name__ == "__main__":
    unittest.main()
