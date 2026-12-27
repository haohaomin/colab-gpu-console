#!/usr/bin/env python3
"""根据 deploy-spec.json 与 ninfer.env 渲染统一部署配置（NInfer TOML / NInfer-all INI / llama-server JSON + frpc.toml）。

所有配置值均严格禁止换行注入，TOML 字符串经 JSON 安全转义，全部输出文件设 0600 权限。
"""

import hashlib
import json
import os
import re
import sys
from pathlib import Path

SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]{0,254}\.(gguf|ninfer)$", re.I)
SAFE_SESSION_RE = re.compile(r"^[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,63}$")
SAFE_BUDGET_RE = re.compile(r"^[1-9][0-9]{0,3}(?:MiB|GiB|MB|GB)$")


def no_newlines(val: str, field: str) -> str:
    s = str(val)
    if "\r" in s or "\n" in s or "\x00" in s:
        sys.exit(f"配置字段 {field} 包含非法控制字符")
    return s


def toml_str(val: str, field: str) -> str:
    return json.dumps(no_newlines(val, field), ensure_ascii=False)


def require(name):
    val = os.environ.get(name)
    if not val:
        sys.exit(f"缺少环境变量 {name}")
    return no_newlines(val, name)


def write_secret_file(path: Path, content: str):
    path.write_text(content, encoding="utf-8")
    os.chmod(path, 0o600)


def main():
    if len(sys.argv) < 3:
        sys.exit("用法: render_unified_config.py <deploy-spec.json> <out_dir>")
    spec_path = Path(sys.argv[1])
    out_dir = Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)

    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    api_token = require("API_TOKEN")
    frp_token = no_newlines(os.environ.get("FRP_TOKEN", "").strip(), "FRP_TOKEN")
    vps_host = no_newlines(os.environ.get("VPS_HOST", "").strip(), "VPS_HOST")
    use_vps_frp = bool(vps_host and frp_token)

    engine = no_newlines(spec.get("engine") or "ninfer", "engine")
    model_id = no_newlines(spec.get("model_id") or os.environ.get("MODEL_ID", "qwen4-35b-a3b-uncensored"), "model_id")
    max_context = max(2048, min(524288, int(spec.get("max_context") or 32768)))
    assets = spec.get("assets") or []
    if not assets:
        sys.exit("deploy-spec.json 缺少 assets")

    model_asset = next((a for a in assets if a.get("role") != "ngram"), assets[0])
    ngram_asset = next((a for a in assets if a.get("role") == "ngram"), None)

    model_name = str(model_asset.get("name") or "")
    if not SAFE_NAME_RE.fullmatch(model_name):
        sys.exit(f"非法模型文件名：{model_name!r}")
    model_path = f"/content/models/{model_name}"

    ngram_path = ""
    if ngram_asset:
        ngram_name = str(ngram_asset.get("name") or "")
        if not SAFE_NAME_RE.fullmatch(ngram_name):
            sys.exit(f"非法 ngram 文件名：{ngram_name!r}")
        ngram_path = f"/content/models/{ngram_name}"

    if use_vps_frp:
        session_raw = (os.environ.get("NINFER_SESSION") or "").strip()
        proxy_name = f"ninfer-{session_raw}" if (session_raw and SAFE_SESSION_RE.fullmatch(session_raw)) else "ninfer"
        lb_group = "ninfer-pool"
        lb_key = hashlib.sha256(f"{frp_token}:{lb_group}".encode("utf-8")).hexdigest()[:24]
        try:
            frp_server_port = int(os.environ.get("FRP_SERVER_PORT", "7000") or 7000)
            if not (1 <= frp_server_port <= 65535):
                frp_server_port = 7000
        except ValueError:
            frp_server_port = 7000
        try:
            frp_remote_port = int(os.environ.get("FRP_REMOTE_PORT", "28080") or 28080)
            if not (1 <= frp_remote_port <= 65535):
                frp_remote_port = 28080
        except ValueError:
            frp_remote_port = 28080
        frpc = (
            f"serverAddr = {toml_str(vps_host, 'VPS_HOST')}\n"
            f"serverPort = {frp_server_port}\n"
            'auth.method = "token"\n'
            f"auth.token = {toml_str(frp_token, 'FRP_TOKEN')}\n"
            "transport.tls.enable = true\n"
            "transport.tcpMux = true\n\n"
            "[[proxies]]\n"
            f"name = {toml_str(proxy_name, 'proxy_name')}\n"
            'type = "tcp"\n'
            'localIP = "127.0.0.1"\n'
            "localPort = 18080\n"
            f"remotePort = {frp_remote_port}\n"
            f"loadBalancer.group = {toml_str(lb_group, 'lb_group')}\n"
            f"loadBalancer.groupKey = {toml_str(lb_key, 'lb_key')}\n"
            'healthCheck.type = "http"\n'
            'healthCheck.path = "/health"\n'
            "healthCheck.timeoutSeconds = 3\n"
            "healthCheck.maxFailed = 3\n"
            "healthCheck.intervalSeconds = 10\n"
        )
        write_secret_file(out_dir / "frpc.toml", frpc)
    else:
        print("未配置 VPS_HOST/FRP_TOKEN，跳过 frpc.toml 渲染（使用本机 SSH 端口转发模式）")

    if engine == "ninfer":
        vision_budget = no_newlines(os.environ.get("VISION_MEMORY_BUDGET", "1GiB").strip() or "1GiB", "VISION_MEMORY_BUDGET")
        if not SAFE_BUDGET_RE.fullmatch(vision_budget):
            vision_budget = "1GiB"
        toml = (
            "[model]\n"
            f"path = {toml_str(model_path, 'model_path')}\n"
            "vision = true\n\n"
            "[engine]\n"
            "device = 0\n"
            f"max_context = {max_context}\n"
            "max_concurrency = 8\n"
            'kv_dtype = "fp8"\n'
            'linear_state_dtype = "fp32"\n'
            'ple_placement = "auto"\n'
            'context_capacity = "auto"\n'
            'memory_headroom = "1GiB"\n'
            "prefill_chunk = 4096\n"
            "cuda_graph = true\n\n"
            "[context_cache]\n"
            "prefix_reuse = true\n\n"
            "[speculative]\n"
            'backend = "dflash2"\n'
            "draft_tokens = 7\n"
            'proposal_head = "full"\n\n'
            "[vision]\n"
            f"memory_budget = {toml_str(vision_budget, 'VISION_MEMORY_BUDGET')}\n\n"
            "[generation]\n"
            "max_tokens = 32768\n\n"
            "[server]\n"
            'host = "127.0.0.1"\n'
            "port = 18080\n"
            f"api_key = {toml_str(api_token, 'API_TOKEN')}\n"
            f"model_id = {toml_str(model_id, 'model_id')}\n"
        )
        write_secret_file(out_dir / "ninfer.local.toml", toml)
    elif engine == "ninfer-all":
        lines = [f"model = {model_path}"]
        if ngram_path:
            lines.append(f"ngram-table = {ngram_path}")
        lines += [
            f"model-id = {model_id}",
            "host = 127.0.0.1",
            "port = 18080",
            f"api-key = {api_token}",
            f"max-context = {max_context}",
            "kv-capacity = auto",
            f"max-concurrency = {no_newlines(os.environ.get('CONCURRENCY', '8'), 'CONCURRENCY')}",
            f"kv-dtype = {no_newlines(os.environ.get('KV_DTYPE', 'bf16'), 'KV_DTYPE')}",
            "vision = true",
            "spec = dflash2",
            "draft-tokens = 6",
            "draft-min-p = 0.6",
            "",
        ]
        write_secret_file(out_dir / "ninfer-a100.ini", "\n".join(lines))
    elif engine == "llama.cpp":
        llama_cfg = {
            "model_path": model_path,
            "model_id": model_id,
            "host": "127.0.0.1",
            "port": 18080,
            "api_key": api_token,
            "ctx_size": min(max_context, 65536),
            "ngl": 999,
            "parallel": 4,
        }
        write_secret_file(out_dir / "llama-server.json", json.dumps(llama_cfg, ensure_ascii=False, indent=2))
    else:
        sys.exit(f"不支持的推理引擎：{engine}")

    print(f"已为引擎 {engine} 渲染统一配置到 {out_dir}")


if __name__ == "__main__":
    main()
