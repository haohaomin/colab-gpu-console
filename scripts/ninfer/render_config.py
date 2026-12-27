#!/usr/bin/env python3
"""从环境变量渲染 NInfer 与 frpc 配置，写入指定目录并设为 600。

用法：
    API_TOKEN=... FRP_TOKEN=... VPS_HOST=... python3 render_config.py <输出目录>

环境变量：
    API_TOKEN    NInfer 与 Nginx 共用的 Bearer 令牌（必填）
    FRP_TOKEN    frps/frpc 共用的认证令牌（必填）
    VPS_HOST     VPS 公网地址（必填）
    LLM_SUBDOMAIN  仅用于日志显示（可选）
    MODEL_PATH  权重路径（可选，默认 /content/models/...）
    MODEL_ID    对外模型名（可选）
"""

import os
import sys

TOML_TEMPLATE = """[model]
path = "{model_path}"
vision = true

[engine]
device = 0
max_context = 524288
max_concurrency = 8
kv_dtype = "fp8"
linear_state_dtype = "fp32"
ple_placement = "auto"
context_capacity = "auto"
memory_headroom = "1GiB"
prefill_chunk = 4096
cuda_graph = true

[context_cache]
prefix_reuse = true

[speculative]
backend = "dflash2"
draft_tokens = 7
proposal_head = "full"

[vision]
memory_budget = "1GiB"

[generation]
max_tokens = 32768

[server]
host = "127.0.0.1"
port = 18080
api_key = "{api_token}"
model_id = "{model_id}"
"""

FRPC_TEMPLATE = """serverAddr = "{vps_host}"
serverPort = 7000
auth.method = "token"
auth.token = "{frp_token}"
transport.tls.enable = true
transport.tcpMux = true

[[proxies]]
name = "ninfer"
type = "tcp"
localIP = "127.0.0.1"
localPort = 18080
remotePort = 28080
"""


def require(name):
    value = os.environ.get(name)
    if not value:
        sys.exit(f"缺少环境变量 {name}")
    return value


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "."
    os.makedirs(out_dir, exist_ok=True)

    toml = TOML_TEMPLATE.format(
        model_path=os.environ.get(
            "MODEL_PATH",
            "/content/models/qwen4_35b_a3b_uncensored_allowA4.ninfer",
        ),
        api_token=require("API_TOKEN"),
        model_id=os.environ.get("MODEL_ID", "qwen4-35b-a3b-uncensored"),
    )
    frpc = FRPC_TEMPLATE.format(
        vps_host=require("VPS_HOST"),
        frp_token=require("FRP_TOKEN"),
    )

    for name, body in (("ninfer.local.toml", toml), ("frpc.toml", frpc)):
        path = os.path.join(out_dir, name)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(body)
        os.chmod(path, 0o600)

    print(f"已渲染配置到 {out_dir}")


if __name__ == "__main__":
    main()
