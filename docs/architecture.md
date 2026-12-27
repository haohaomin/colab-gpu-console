# 系统架构与运行机制（v6.1）

本文档说明 `colab-gpu-console` 的核心调度流程、原生 Google Drive API v3 缓存机制、双保险保活以及故障快速止损设计。

## 1. 整体分层

1. **Web 控制台与 API 层（`app/server.py` + `web/index.html`）**
   - 基于 Python 标准库提供严格白名单路由（无静态目录暴露），负责配置持久化（`0600` 权限）、模型与 GPU 严格显存匹配、状态探针聚合、多文件日志统一脱敏聚合与前端交互。
   - 支持单机模式（`daily-window.sh`）与多机并行槽位编排（`slot_orchestrator.py`，`1~3` 台）。
2. **抢卡与频率保护层（`acquire-gpu.sh` + `colab_api_assign.py` + `rate_limiter.py`）**
   - 优先使用 Colab API 异步分配，内置进程间限流器与指数退避/熔断策略，降低触发 HTTP `429` 频控的风险。
   - 抢占成功后写入胜者锁并独立记录抢占计时，避免多轮重抢计时污染。
3. **统一部署与缓存加速层（`deploy-unified.sh` + `prepare_drive_token.py` + `deploy-unified-remote.sh` + `restore_cache.py`）**
   - 本地容器通过 `prepare_drive_token.py` 从本地 `rclone.conf` 解析短期有效的 `access_token` 与目标文件夹（默认 `LLM_Models`，可通过 `DRIVE_MODELS_DIR` 自定义）的文件索引，仅上传 `0600` 权限短效清单，**不在 Colab 侧安装或运行 `rclone`**。
   - 远端通过 `restore_cache.py` 优先走原生挂载或原生 HTTPS 直连 Google Drive API v3 拉取缓存，未命中时回退 Hugging Face 公开下载，并在服务就绪返回 `200` 后低优先级后台原子回传缓存。
   - 远端安装 `frpc` 时锁定官方版本并强制核验 SHA-256；如未配置 VPS/域名，自动跳过 `frpc` 并由本机建立 SSH 端口转发。
4. **双保险真保活与守护早停层（`keepalive.sh` + `supervise.py`）**
   - `keepalive.sh` 默认采用 `dual` 模式：定期通过 `colab exec` 刷新内核与代理活跃状态，并按周期以短命子进程执行轻量 Torch CUDA 微计算（退出即释放，不留常驻显存），同时采集剩余显存与 `/health` 状态。
   - `supervise.py` 守护推理引擎与 `frpc`，在进程意外退出时立即脱敏打印退出码与最后 3 行日志摘要，并累计写入 `/content/logs/serve.restarts`。
   - `deploy-unified.sh` 轮询期间若检测到推理进程持续崩溃重启达到阈值（默认 6 次），自动拉回远端 `serve.log`/`frpc.log`/`deploy-unified.log`（全量脱敏）并提前止损退出，防止长时间空耗算力点。

## 2. 访问模式对比

| 模式 | 触发条件 | 入口地址 | 适用场景 |
| --- | --- | --- | --- |
| 免 VPS 本机直连 | 未同时配置 `VPS_HOST`、`FRP_TOKEN`、`LLM_SUBDOMAIN` | `http://127.0.0.1:18080/v1` | 单人本机使用、零运维成本 |
| VPS + FRP 公网 | 三项均已配置 | `https://<LLM_SUBDOMAIN>/v1` | 跨设备固定地址、多机负载均衡 |

## 3. 安全边界设计

- **数据隔离**：全部日志、状态、凭据集中在 `private/` 目录并被 `.gitignore` 严格忽略；OAuth 钥匙串保存在独立 Docker 命名卷中。
- **鉴权与防跨站**：写接口强制校验 `Content-Type: application/json` 与同源 `Origin`/`Referer`；暴露到非回环网络时可开启 `COLAB_CONSOLE_AUTH_TOKEN`。
- **防 SSRF 与脱敏**：Webhook 目标地址禁止回环、私有网段与云元数据地址；所有本地与远端日志输出均经过 `Bearer`、JSON 字段与 KV 敏感词统一脱敏。
