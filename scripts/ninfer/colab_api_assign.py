#!/usr/bin/env python3
"""通过 Google 官方 Colab API (colaboratory.googleapis.com/v1beta) 异步分配运行时，
并注册到 google-colab-cli 本地 StateStore，使既有 colab ssh/upload/exec/stop 全部无缝兼容。

核心优势：
- 老 Tunnel 接口 POST /tun/m/assign 同步等待 30 秒会被 Google 网关强行截断返回 HTTP 503；
- 新官方 Colab API 采用 Long-Running Operation (LRO) 异步轮询，不受 30 秒网关超时限制，
  且缺货/限流返回明确结构化原因（NO_RUNTIMES / RESOURCE_EXHAUSTED）。
"""

import argparse
import json
import os
import re
import shutil
import signal
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

API_BASE = "https://colaboratory.googleapis.com/v1beta"
SERVICE_NAME = "colaboratory.googleapis.com"
ROOT = Path(__file__).resolve().parent.parent.parent
PRIVATE_DIR = Path(os.environ.get("COLAB_PRIVATE_DIR") or (ROOT / "private")).expanduser().resolve()
ACCOUNT_ID = (os.environ.get("COLAB_ACCOUNT_ID") or "default").strip().lower() or "default"
if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,31}", ACCOUNT_ID):
    ACCOUNT_ID = "default"
_DEFAULT_PROJ_CACHE = (
    PRIVATE_DIR / "colab-api-project.txt"
    if ACCOUNT_ID == "default"
    else PRIVATE_DIR / "accounts" / ACCOUNT_ID / "home" / "colab-api-project.txt"
)
PROJECT_CACHE_FILE = Path(
    os.environ.get("COLAB_API_PROJECT_CACHE") or _DEFAULT_PROJ_CACHE
).expanduser().resolve()
ENV_FILE = PRIVATE_DIR / "credentials" / "ninfer.env"

VALID_GPUS = {"T4", "L4", "G4", "A100", "H100"}
VALID_TPUS = {"V5E1", "V6E1"}
HIGH_MEM_SUPPORTED = {"NONE", "T4", "A100"}

_INTERRUPTED = False


def _handle_signal(signum, _frame):
    global _INTERRUPTED
    _INTERRUPTED = True


def _read_env_project() -> str:
    env_proj = (os.environ.get("COLAB_API_PROJECT") or "").strip()
    if env_proj:
        return env_proj
    # 仅主账号读取全局 ninfer.env 中的 COLAB_API_PROJECT，避免非默认账号误用主账号 GCP 项目触发 403
    if ACCOUNT_ID == "default" and ENV_FILE.is_file():
        try:
            for raw in ENV_FILE.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = raw.strip()
                if line.startswith("COLAB_API_PROJECT="):
                    val = line.split("=", 1)[1].strip().strip('"').strip("'")
                    if val:
                        return val
        except OSError:
            pass
    if PROJECT_CACHE_FILE.is_file():
        try:
            val = PROJECT_CACHE_FILE.read_text(encoding="utf-8", errors="ignore").strip()
            if val:
                return val
        except OSError:
            pass
    return ""


def _save_project_cache(project_id: str) -> None:
    try:
        PROJECT_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = PROJECT_CACHE_FILE.with_name(f".{PROJECT_CACHE_FILE.name}.tmp.{os.getpid()}")
        fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(project_id.strip() + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            os.chmod(tmp, 0o600)
            tmp.replace(PROJECT_CACHE_FILE)
        except Exception:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
    except OSError:
        pass


def _ensure_api_enabled(sess, project_id: str) -> bool:
    """确认并按需自动启用项目上的 colaboratory.googleapis.com 服务。"""
    svc_url = f"https://serviceusage.googleapis.com/v1/projects/{project_id}/services/{SERVICE_NAME}"
    r = sess.get(svc_url, timeout=15)
    if r.status_code == 200:
        state = (r.json() or {}).get("state")
        if state == "ENABLED":
            return True
        if state == "DISABLED":
            er = sess.post(f"{svc_url}:enable", timeout=30)
            if not er.ok:
                return False
            op = (er.json() or {}).get("name")
            for _ in range(15):
                if not op:
                    return True
                op_r = sess.get(f"https://serviceusage.googleapis.com/v1/{op}", timeout=15)
                if op_r.ok and (op_r.json() or {}).get("done"):
                    return not bool((op_r.json() or {}).get("error"))
                time.sleep(2)
            return True
    return False


def discover_quota_project(sess) -> str:
    """自动发现可用的 GCP Quota Project（优先已启用 Colab API 或名称含 colab 的项目）。"""
    cached = _read_env_project()
    if cached:
        return cached

    r = sess.get("https://cloudresourcemanager.googleapis.com/v1/projects", timeout=15)
    if not r.ok:
        raise RuntimeError(f"无法列举 GCP 项目（HTTP {r.status_code}），请配置 COLAB_API_PROJECT")
    projects = [
        p.get("projectId", "")
        for p in (r.json() or {}).get("projects", [])
        if p.get("lifecycleState") == "ACTIVE" and p.get("projectId")
    ]
    if not projects:
        raise RuntimeError("当前 Google 账号下没有可用的 ACTIVE GCP 项目，无法调用官方 Colab API")

    # 优先选择名称含 colab 的项目
    projects.sort(key=lambda pid: (0 if "colab" in pid.lower() else 1, pid))

    for pid in projects:
        probe = sess.get(
            f"{API_BASE}/subscription",
            headers={"X-Goog-User-Project": pid, "Accept": "application/json"},
            timeout=10,
        )
        if probe.status_code == 200:
            _save_project_cache(pid)
            return pid

    for pid in projects:
        if _ensure_api_enabled(sess, pid):
            _save_project_cache(pid)
            return pid

    raise RuntimeError(
        f"未能在账号 GCP 项目（{', '.join(projects[:3])}）上启用 {SERVICE_NAME}，请在 Google Cloud 控制台手动启用"
    )


def extract_endpoint(runtime_obj: dict) -> str:
    conn = runtime_obj.get("connectionInfo") or {}
    ep = (conn.get("endpoint") or "").strip()
    if ep:
        return ep
    url = (conn.get("url") or "").strip()
    # 形如 https://8080-gpu-g4-s-usw4a1-example00001-a.us-west4.prod.r.colab.dev
    m = re.search(r"https?://\d+-([a-z0-9-]+?)-[a-z]\.[a-z0-9-]+\.prod\.r\.colab\.dev", url)
    if m:
        return m.group(1)
    name = (runtime_obj.get("name") or "").strip()
    return name.removeprefix("runtimes/")


def format_api_error(prefix: str, err_obj: dict, http_status: Optional[int] = None) -> str:
    if not isinstance(err_obj, dict):
        return f"[colab-api] {prefix}: HTTP {http_status or '-'} {str(err_obj)[:300]}"
    code = err_obj.get("code") or http_status or "-"
    status = err_obj.get("status") or ""
    msg = (err_obj.get("message") or "").strip()
    reasons = []
    for d in err_obj.get("details") or []:
        if isinstance(d, dict) and d.get("reason"):
            reasons.append(str(d["reason"]))
    reason_tag = "/".join(reasons) if reasons else (status or f"CODE_{code}")
    return f"[colab-api] {reason_tag} ({prefix}, code={code}): {msg}"


def delete_runtime_safe(sess, hdrs: dict, runtime_name: str) -> bool:
    if not runtime_name:
        return True
    try:
        r = sess.delete(f"{API_BASE}/{runtime_name}", headers=hdrs, timeout=30)
        return r.status_code in (200, 204, 404)
    except Exception:
        return False


def register_session_state(session_name: str, runtime_obj: dict, gpu: Optional[str], tpu: Optional[str], high_mem: bool) -> str:
    from colab_cli.client import Accelerator, Shape, Variant
    from colab_cli.state import SessionState, StateStore

    conn = runtime_obj.get("connectionInfo") or {}
    token = conn.get("token") or ""
    url = conn.get("url") or ""
    endpoint = extract_endpoint(runtime_obj)
    if not endpoint or not url or not token:
        raise RuntimeError("Colab API 返回的 connectionInfo 缺少 endpoint/url/token")

    expires_at = None
    expire_str = conn.get("expireTime") or ""
    if expire_str:
        try:
            expires_at = datetime.fromisoformat(expire_str.replace("Z", "+00:00"))
        except ValueError:
            expires_at = None

    if tpu:
        variant = Variant.TPU.value
        accel = Accelerator(tpu.upper()).value
    elif gpu:
        variant = Variant.GPU.value
        accel = Accelerator(gpu.upper()).value
    else:
        variant = Variant.DEFAULT.value
        accel = Accelerator.NONE.value

    shape = Shape.HIGH_RAM.name if (high_mem and accel in HIGH_MEM_SUPPORTED) else Shape.STANDARD.name

    st = SessionState(
        name=session_name,
        token=token,
        url=url,
        endpoint=endpoint,
        token_expires_at=expires_at,
        variant=variant,
        accelerator=accel,
        machine_shape=shape,
    )
    StateStore().add(st)
    return endpoint


def _resolve_colab_cli_python() -> str:
    """从 PATH 中的 `colab` 可执行脚本首行 shebang 解析其专属 Python 解释器（兼容 uv tool / pipx / venv）。"""
    colab_bin = shutil.which("colab")
    if not colab_bin:
        return ""
    try:
        with open(colab_bin, "r", encoding="utf-8", errors="ignore") as fh:
            first_line = fh.readline(512).strip()
        if not first_line.startswith("#!"):
            return ""
        parts = first_line[2:].strip().split()
        if not parts:
            return ""
        cand = parts[0]
        if os.path.basename(cand) == "env" and len(parts) >= 2:
            cand = shutil.which(parts[1]) or ""
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    except OSError:
        pass
    return ""


def _ensure_colab_cli_or_reexec() -> tuple[Optional[object], str]:
    """导入 colab_cli.auth；若当前 python3 缺包但 colab CLI 独立 venv 存在则自动 execv 切换一次。"""
    try:
        from colab_cli import auth
        return auth, ""
    except ModuleNotFoundError:
        if os.environ.get("_COLAB_API_REEXEC") != "1":
            alt_py = _resolve_colab_cli_python()
            if alt_py:
                try:
                    if os.path.realpath(alt_py) != os.path.realpath(sys.executable):
                        os.environ["_COLAB_API_REEXEC"] = "1"
                        os.execv(alt_py, [alt_py, *sys.argv])
                except OSError:
                    pass
        return None, (
            "当前 Python 环境缺少 google-colab-cli（colab_cli 模块），"
            "请确认已安装 google-colab-cli 或通过 Docker 容器运行"
        )
    except Exception as exc:
        return None, f"加载 colab_cli 失败：{type(exc).__name__}: {exc}"


def allocate_via_colab_api(
    session_name: str,
    gpu: Optional[str] = None,
    tpu: Optional[str] = None,
    high_mem: bool = False,
    timeout: int = 95,
) -> int:
    auth, import_err = _ensure_colab_cli_or_reexec()
    if auth is None:
        print(f"[colab-api] ENV_ERROR: {import_err}", file=sys.stderr)
        return 1

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    if gpu and tpu:
        print("[colab-api] ERROR: 不能同时指定 --gpu 与 --tpu", file=sys.stderr)
        return 2

    if tpu:
        accel = tpu.strip().upper()
        if accel not in VALID_TPUS:
            print(f"[colab-api] ERROR: 不支持的 TPU 型号 {accel}", file=sys.stderr)
            return 2
        variant = "VARIANT_TPU"
    elif gpu:
        accel = gpu.strip().upper()
        if accel not in VALID_GPUS:
            print(f"[colab-api] ERROR: 不支持的 GPU 型号 {accel}", file=sys.stderr)
            return 2
        variant = "VARIANT_GPU"
    else:
        accel = "NONE"
        variant = "VARIANT_CPU"

    shape = "SHAPE_HIGHMEM" if (high_mem and accel in HIGH_MEM_SUPPORTED) else "SHAPE_STANDARD"

    try:
        sess = auth.get_credentials()
    except Exception as exc:
        print(f"[colab-api] AUTH_ERROR: 读取或刷新 Colab 登录凭据失败（{type(exc).__name__}: {exc}）", file=sys.stderr)
        return 1
    try:
        project_id = discover_quota_project(sess)
    except Exception as exc:
        print(f"[colab-api] PROJECT_ERROR: {exc}", file=sys.stderr)
        return 1

    hdrs = {
        "X-Goog-User-Project": project_id,
        "Accept": "application/json",
        "Content-Type": "application/json",
    }

    print(f"[colab-api] Creating session '{session_name}' ({accel}/{shape}, project={project_id})...", flush=True)
    req_id = str(uuid.uuid4())
    body = {
        "runtimeSpec": {
            "variant": variant,
            "accelerator": accel,
            "shape": shape,
        }
    }

    t0 = time.monotonic()
    try:
        resp = sess.post(
            f"{API_BASE}/runtimes?requestId={req_id}",
            headers=hdrs,
            json=body,
            timeout=30,
        )
    except Exception as exc:
        print(f"[colab-api] NETWORK_ERROR while requesting {accel}: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    try:
        data = resp.json()
    except Exception:
        data = {"message": resp.text[:300]}

    if not resp.ok:
        err = data.get("error") if isinstance(data, dict) and "error" in data else data
        # 若缓存项目失效（被禁用/权限变），清缓存便于下次重探
        if resp.status_code in (403, 404) and PROJECT_CACHE_FILE.is_file():
            try:
                PROJECT_CACHE_FILE.unlink(missing_ok=True)
            except OSError:
                pass
        print(format_api_error(f"allocating {accel}", err, resp.status_code), file=sys.stderr)
        return 1

    runtime_name = ((data.get("metadata") or {}).get("runtime") or "") if isinstance(data, dict) else ""
    op_name = (data.get("name") or "") if isinstance(data, dict) else ""

    if op_name.startswith("operations/"):
        deadline = t0 + max(15, timeout)
        while not data.get("done"):
            if _INTERRUPTED:
                if runtime_name:
                    delete_runtime_safe(sess, hdrs, runtime_name)
                print("[colab-api] INTERRUPTED: 收到停止信号，已尝试清理在途运行时", file=sys.stderr)
                return 130
            if time.monotonic() >= deadline:
                if runtime_name:
                    delete_runtime_safe(sess, hdrs, runtime_name)
                print(f"[colab-api] TIMEOUT while allocating {accel} (>{timeout}s)", file=sys.stderr)
                return 1
            time.sleep(2)
            try:
                op_r = sess.get(f"{API_BASE}/{op_name}", headers=hdrs, timeout=15)
                if op_r.ok:
                    data = op_r.json()
                    rt_new = ((data.get("metadata") or {}).get("runtime") or "") if isinstance(data, dict) else ""
                    if rt_new:
                        runtime_name = rt_new
            except Exception as exc:
                # 短暂网络抖动继续在超时内重试轮询；超时退出时同步清理在途运行时防止孤儿扣费
                if time.monotonic() >= deadline:
                    if runtime_name:
                        delete_runtime_safe(sess, hdrs, runtime_name)
                    print(f"[colab-api] POLL_ERROR while allocating {accel}: {type(exc).__name__}", file=sys.stderr)
                    return 1

        if data.get("error"):
            print(format_api_error(f"allocating {accel}", data["error"]), file=sys.stderr)
            return 1
        runtime_obj = data.get("response") or {}
    elif op_name.startswith("runtimes/"):
        runtime_obj = data
    else:
        print(f"[colab-api] UNEXPECTED_RESPONSE: {json.dumps(data, ensure_ascii=False)[:300]}", file=sys.stderr)
        return 1

    if _INTERRUPTED:
        rname = runtime_obj.get("name") or runtime_name
        delete_runtime_safe(sess, hdrs, rname)
        print("[colab-api] INTERRUPTED: 分配完成瞬间收到停止信号，已立即释放运行时", file=sys.stderr)
        return 130

    try:
        endpoint = register_session_state(session_name, runtime_obj, gpu=gpu, tpu=tpu, high_mem=high_mem)
    except Exception as exc:
        rname = (runtime_obj.get("name") if isinstance(runtime_obj, dict) else "") or runtime_name
        if rname:
            delete_runtime_safe(sess, hdrs, rname)
        print(f"[colab-api] REGISTER_STATE_ERROR: {type(exc).__name__}: {exc}（已释放云端运行时）", file=sys.stderr)
        return 1
    elapsed = round(time.monotonic() - t0, 1)
    print(f"[colab-api] Assigned endpoint={endpoint} in {elapsed}s", flush=True)
    print("[colab] Session READY.", flush=True)
    return 0


def probe_account_readiness(project_override: str = "") -> dict:
    """零扣费探测指定账号的 GCP 工作区项目、Colab API 启用状态与订阅信息（不分配任何运行时）。"""
    auth, import_err = _ensure_colab_cli_or_reexec()
    if auth is None:
        return {
            "ok": False,
            "blocker_code": "ENV_ERROR",
            "detail": import_err,
            "gcp_project": "",
            "api_enabled": False,
            "subscription": {},
        }
    try:
        sess = auth.get_credentials()
    except Exception as exc:
        return {
            "ok": False,
            "blocker_code": "AUTH_EXPIRED",
            "detail": f"读取或刷新 Colab 登录凭据失败：{type(exc).__name__}: {exc}",
            "gcp_project": "",
            "api_enabled": False,
            "subscription": {},
        }

    forced_pid = str(project_override or "").strip()
    project_id = ""
    api_enabled = False
    sub_data = {}

    if forced_pid:
        probe = sess.get(
            f"{API_BASE}/subscription",
            headers={"X-Goog-User-Project": forced_pid, "Accept": "application/json"},
            timeout=12,
        )
        if probe.status_code == 200:
            project_id = forced_pid
            api_enabled = True
            _save_project_cache(forced_pid)
            try:
                sub_data = probe.json() or {}
            except Exception:
                sub_data = {}
        else:
            if _ensure_api_enabled(sess, forced_pid):
                probe2 = sess.get(
                    f"{API_BASE}/subscription",
                    headers={"X-Goog-User-Project": forced_pid, "Accept": "application/json"},
                    timeout=12,
                )
                if probe2.status_code == 200:
                    project_id = forced_pid
                    api_enabled = True
                    _save_project_cache(forced_pid)
                    try:
                        sub_data = probe2.json() or {}
                    except Exception:
                        sub_data = {}
                else:
                    raw_msg = (probe2.text or "")[:240]
                    code = "WORKSPACE_BLOCKED" if "workspace" in raw_msg.lower() else (
                        "BILLING_PENDING" if "billing" in raw_msg.lower() else "API_NOT_ENABLED"
                    )
                    return {
                        "ok": False,
                        "blocker_code": code,
                        "detail": f"项目 {forced_pid} 探测失败（HTTP {probe2.status_code}）：{raw_msg}",
                        "gcp_project": forced_pid,
                        "api_enabled": False,
                        "subscription": {},
                    }
            else:
                raw_msg = (probe.text or "")[:240]
                low_msg = raw_msg.lower()
                if "billing" in low_msg or "payment" in low_msg:
                    code = "BILLING_PENDING"
                elif "workspace" in low_msg or "organization" in low_msg:
                    code = "WORKSPACE_BLOCKED"
                elif probe.status_code == 404:
                    code = "NO_GCP_PROJECT"
                else:
                    code = "API_NOT_ENABLED"
                return {
                    "ok": False,
                    "blocker_code": code,
                    "detail": f"无法在指定项目 {forced_pid} 上验证或启用 {SERVICE_NAME}（HTTP {probe.status_code}）：{raw_msg}",
                    "gcp_project": forced_pid,
                    "api_enabled": False,
                    "subscription": {},
                }
    else:
        try:
            project_id = discover_quota_project(sess)
            api_enabled = True
        except Exception as exc:
            err_txt = str(exc)
            low = err_txt.lower()
            if "未能" in err_txt or "service_disabled" in low or "手动启用" in err_txt:
                code = "API_NOT_ENABLED"
            elif "workspace" in low or "organization" in low:
                code = "WORKSPACE_BLOCKED"
            else:
                code = "NO_GCP_PROJECT"
            return {
                "ok": False,
                "blocker_code": code,
                "detail": err_txt,
                "gcp_project": "",
                "api_enabled": False,
                "subscription": {},
            }
        try:
            probe = sess.get(
                f"{API_BASE}/subscription",
                headers={"X-Goog-User-Project": project_id, "Accept": "application/json"},
                timeout=12,
            )
            if probe.status_code == 200:
                sub_data = probe.json() or {}
            else:
                raw_msg = (probe.text or "")[:240]
                low = raw_msg.lower()
                if probe.status_code in (403, 404) and PROJECT_CACHE_FILE.is_file():
                    try:
                        PROJECT_CACHE_FILE.unlink(missing_ok=True)
                    except OSError:
                        pass
                if probe.status_code == 401:
                    code = "AUTH_EXPIRED"
                elif "billing" in low or "payment" in low:
                    code = "BILLING_PENDING"
                elif "workspace" in low or "organization" in low:
                    code = "WORKSPACE_BLOCKED"
                elif probe.status_code == 404:
                    code = "NO_GCP_PROJECT"
                else:
                    code = "API_NOT_ENABLED"
                return {
                    "ok": False,
                    "blocker_code": code,
                    "detail": f"项目 {project_id} 订阅/API 探测未通过（HTTP {probe.status_code}）：{raw_msg}",
                    "gcp_project": project_id,
                    "api_enabled": False,
                    "subscription": {},
                }
        except Exception as exc:
            return {
                "ok": False,
                "blocker_code": "NETWORK_ERROR",
                "detail": f"探测项目 {project_id} 订阅接口网络异常：{type(exc).__name__}",
                "gcp_project": project_id,
                "api_enabled": False,
                "subscription": {},
            }

    return {
        "ok": True,
        "blocker_code": "",
        "detail": f"GCP 工作区项目 {project_id} 已就绪且已启用 {SERVICE_NAME}",
        "gcp_project": project_id,
        "api_enabled": api_enabled,
        "subscription": sub_data if isinstance(sub_data, dict) else {},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-s", "--session", default="", help="会话名称（如 g4-ninfer / a100-ninfer）")
    parser.add_argument("--gpu", default=None, help="GPU 型号（T4/L4/G4/A100/H100）")
    parser.add_argument("--tpu", default=None, help="TPU 型号（V5E1/V6E1）")
    parser.add_argument("--high-mem", action="store_true", help="请求高内存规格（仅 NONE/T4/A100 生效）")
    parser.add_argument("--timeout", type=int, default=95, help="LRO 等待超时秒数（默认 95）")
    parser.add_argument("--probe-readiness", action="store_true", help="零扣费探测当前账号 GCP 工作区项目与 Colab API 启用状态并输出 JSON")
    parser.add_argument("--project", default="", help="配合 --probe-readiness 手动指定待验证的 GCP Project ID")
    args = parser.parse_args()
    if args.probe_readiness:
        res = probe_account_readiness(project_override=args.project)
        print(json.dumps(res, ensure_ascii=False))
        sys.exit(0 if res.get("ok") else 1)
    if not args.session:
        parser.error("未启用 --probe-readiness 时必须指定 -s/--session")
    sys.exit(
        allocate_via_colab_api(
            session_name=args.session,
            gpu=args.gpu,
            tpu=args.tpu,
            high_mem=args.high_mem,
            timeout=args.timeout,
        )
    )


if __name__ == "__main__":
    main()
