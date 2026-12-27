#!/usr/bin/env python3
"""在 Colab 内核中守护推理服务（ninfer-serve 或 llama-server）与 frpc。

由自愈脚本通过 `colab exec` 或远程部署脚本启动。进程退出会被自动拉起。
每 8 秒打印一次状态，避免 colab exec 因 30 秒无输出而超时。
"""

import json
import os
import re
import subprocess
import time
from pathlib import Path

FRPC = ["frpc", "-c", "/content/frpc.toml"]
LOGDIR = "/content/logs"
_BEARER_RE = re.compile(r"\b(Bearer)\s+[^\s\"',}]+", re.I)
_SECRET_RE = re.compile(
    r"([\"']?(?:api[_-]?key|token|authorization|secret|password)[\"']?(?:\s*[:=]\s*|\s+)[\"']?)[^\s\"',}]+",
    re.I,
)


def redact_secrets(text):
    """对日志文本中的 Bearer 令牌、JSON/KV/CLI 敏感凭据统一脱敏。"""
    if not text:
        return ""
    s = _BEARER_RE.sub(r"\1 ***", text)
    return _SECRET_RE.sub(r"\1***", s)


def write_restart_count(count, logdir=LOGDIR):
    try:
        Path(logdir).mkdir(parents=True, exist_ok=True)
        Path(os.path.join(logdir, "serve.restarts")).write_text(f"{int(count)}\n", encoding="utf-8")
    except OSError:
        pass


def read_log_tail_summary(name, max_lines=3, max_chars=240, logdir=LOGDIR):
    """读取远端服务日志最后若干非空行并脱敏压缩为单行摘要，方便部署轮询即时看到死因。"""
    path = Path(logdir) / f"{name}.log"
    if not path.is_file():
        return ""
    try:
        with path.open("rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - 8192))
            raw = f.read().decode("utf-8", errors="replace")
    except OSError:
        return ""
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    if not lines:
        return ""
    summary = redact_secrets(" | ".join(lines[-max_lines:]))
    summary = re.sub(r"\s+", " ", summary).strip()
    return summary[-max_chars:] if len(summary) > max_chars else summary


def resolve_serve_command():
    spec_path = Path("/content/deploy-spec.json")
    engine = ""
    if spec_path.is_file():
        try:
            engine = (json.loads(spec_path.read_text(encoding="utf-8")).get("engine") or "").strip()
        except Exception:
            engine = ""

    if engine == "llama.cpp" or (not engine and os.path.exists("/content/llama-server.json")):
        cfg = json.loads(Path("/content/llama-server.json").read_text(encoding="utf-8"))
        env = os.environ.copy()
        prev_ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"/content/llama.cpp:{prev_ld}" if prev_ld else "/content/llama.cpp"
        if cfg.get("api_key"):
            env["LLAMA_API_KEY"] = str(cfg["api_key"])
        cmd = [
            "/content/llama.cpp/llama-server",
            "--model", str(cfg["model_path"]),
            "--alias", str(cfg.get("model_id") or "custom-gguf"),
            "--host", str(cfg.get("host") or "127.0.0.1"),
            "--port", str(cfg.get("port") or 18080),
            "-ngl", str(cfg.get("ngl") or 999),
            "-c", str(cfg.get("ctx_size") or 32768),
            "--parallel", str(cfg.get("parallel") or 4),
            "--flash-attn", "auto",
            "--metrics",
        ]
        return cmd, env

    if engine == "ninfer-all" or (not engine and os.path.exists("/content/ninfer-a100.ini")):
        return [
            "/content/ninfer-all/build/apps/ninfer-serve",
            "--config",
            "/content/ninfer-a100.ini",
        ], os.environ.copy()

    return [
        "/content/ninfer/build/rtx5090-release/apps/ninfer-serve",
        "--config",
        "/content/ninfer.local.toml",
    ], os.environ.copy()


def start(name, cmd, env=None):
    os.makedirs(LOGDIR, exist_ok=True)
    with open(os.path.join(LOGDIR, f"{name}.log"), "a", buffering=1) as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=log, env=env, start_new_session=True)
    print(f"{name} pid {proc.pid}", flush=True)
    return proc


def main():
    subprocess.run(["pkill", "-f", "ninfer-serve"], check=False)
    subprocess.run(["pkill", "-f", "llama-server"], check=False)
    subprocess.run(["pkill", "-f", "frpc -c"], check=False)
    time.sleep(2)

    use_frpc = os.path.isfile("/content/frpc.toml")
    serve_restarts = 0
    write_restart_count(serve_restarts)
    serve_cmd, serve_env = resolve_serve_command()
    serve = start("serve", serve_cmd, env=serve_env)
    frpc = start("frpc", FRPC) if use_frpc else None

    deploy_id = (os.environ.get("NINFER_DEPLOY_ID") or "").strip()
    if deploy_id:
        try:
            Path(LOGDIR).mkdir(parents=True, exist_ok=True)
            Path(os.path.join(LOGDIR, "deploy-unified.state")).write_text(
                f"SUPERVISING:{deploy_id}\n",
                encoding="utf-8",
            )
        except OSError:
            pass

    while True:
        time.sleep(8)
        serve_rc = serve.poll()
        serve_alive = serve_rc is None
        frpc_rc = (frpc.poll()) if use_frpc and frpc is not None else None
        frpc_alive = (frpc_rc is None) if use_frpc and frpc is not None else True
        if not serve_alive:
            serve_restarts += 1
            write_restart_count(serve_restarts)
        print(
            time.strftime("%H:%M:%S"),
            "serve", serve_alive,
            "frpc", frpc_alive if use_frpc else "local-forward",
            f"restarts={serve_restarts}",
            flush=True,
        )
        if not serve_alive:
            tail = read_log_tail_summary("serve")
            print(
                f"serve exited rc={serve_rc} restarts={serve_restarts}" + (f" tail={tail}" if tail else ""),
                flush=True,
            )
            serve_cmd, serve_env = resolve_serve_command()
            serve = start("serve", serve_cmd, env=serve_env)
        if use_frpc and not frpc_alive:
            tail = read_log_tail_summary("frpc")
            print(
                f"frpc exited rc={frpc_rc}" + (f" tail={tail}" if tail else ""),
                flush=True,
            )
            frpc = start("frpc", FRPC)


if __name__ == "__main__":
    main()
