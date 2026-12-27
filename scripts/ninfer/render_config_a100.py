#!/usr/bin/env python3
"""渲染 A100 版 NInfer-all 启动配置（INI）与 frpc 配置。

NInfer-all 的 `--config` 读 llama.cpp 风格的 INI（不是上游 NInfer 的 TOML），
所以 A100 方案单独用这个脚本。

用法：
    API_TOKEN=... FRP_TOKEN=... VPS_HOST=... python3 render_config_a100.py <输出目录>

环境变量：
    API_TOKEN    NInfer 与 Nginx 共用的 Bearer 令牌（必填）
    FRP_TOKEN    frps/frpc 共用的认证令牌（必填）
    VPS_HOST     VPS 公网地址（必填）
    MODEL_ID     对外模型名（可选）
    MAX_CONTEXT  上下文上限（可选，默认 262144）
    KV_DTYPE     KV 缓存格式（可选，默认 bf16）
    CONCURRENCY  并发数（可选，默认 8）
"""

import os
import sys

MODEL = "/content/models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-Uncensored-ninfer-v3.ninfer"
NGRAM = "/content/models/Qwen4-35B-A3B-ngram-table-BF16-ninfer-v3.ninfer"

INI_TEMPLATE = """model = {model}
ngram-table = {ngram}
model-id = {model_id}
host = 127.0.0.1
port = 18080
api-key = {api_token}
max-context = {max_context}
kv-capacity = auto
max-concurrency = {concurrency}
kv-dtype = {kv_dtype}
vision = true
spec = dflash2
draft-tokens = 6
draft-min-p = 0.6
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

    ini = INI_TEMPLATE.format(
        model=MODEL,
        ngram=NGRAM,
        api_token=require("API_TOKEN"),
        model_id=os.environ.get("MODEL_ID", "qwen4-35b-a3b-uncensored"),
        max_context=os.environ.get("MAX_CONTEXT", "262144"),
        concurrency=os.environ.get("CONCURRENCY", "8"),
        kv_dtype=os.environ.get("KV_DTYPE", "bf16"),
    )
    frpc = FRPC_TEMPLATE.format(
        vps_host=require("VPS_HOST"),
        frp_token=require("FRP_TOKEN"),
    )

    for name, body in (("ninfer-a100.ini", ini), ("frpc.toml", frpc)):
        path = os.path.join(out_dir, name)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(body)
        os.chmod(path, 0o600)

    print(f"已渲染 A100 配置到 {out_dir}")


if __name__ == "__main__":
    main()
