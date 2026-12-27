# Colab GPU Console

> 面向 Google Colab GPU 算力实例的自动化调度、多引擎大模型部署、双保险保活与全链路可观测网页控制台（v6.1）。

> [!WARNING]
> **合规与免责声明（重要）**
> 本项目仅供个人学习、科研测试及在合法合规的计算额度范围内管理自有 Google Colab 算力实例使用。
> 使用本项目前，请确保您已阅读并严格遵守 [Google Colab 服务条款](https://research.google.com/colaboratory/faq.html)、Google Drive 及 Hugging Face 的平台使用规范。自动化资源申请、保活、端口转发等行为可能受平台风控策略限制并产生算力单元（CU）费用，**一切账号状态、额度消耗与合规风险均由使用者自行承担**，项目作者不对任何直接或间接损失负责。

## 核心特性

- **6 机型池与严格显存匹配**：支持 `G4`、`H100`、`A100-80GB`、`A100-40GB`、`L4`、`T4` 多机型并行/单选池，部署前执行显存与格式严格校验，杜绝降级错配与盲目烧卡。
- **双推理引擎 + Hugging Face 检索**：支持 `.gguf`（`llama.cpp` `llama-server`）与 `.ninfer`（`NInfer` / `NInfer-all`），支持从 Hugging Face 公开仓库按需搜索并自动核验兼容机型。
- **零 VPS 开箱即用 & VPS 固定公网双模式**：
  - **免 VPS 本机转发模式（默认）**：无需域名、无需公网服务器，部署完成后自动通过 SSH 隧道在 `http://127.0.0.1:18080/v1` 提供 OpenAI 兼容接口。
  - **自建 VPS + FRP 多机负载均衡模式**：支持 `1~3` 台并行实例接入共享 FRP 负载均衡组并带 HTTP `/health` 探活。
- **原生 Google Drive API v3 缓存加速（零 `rclone` 入 Colab）**：本地容器通过 `rclone.conf` 仅提取短效 `access_token` 与文件清单，远端 Colab 容器纯 `curl` 直连 Drive API v3 极速拉取与后台异步回传模型缓存，避免在 Colab 侧安装或运行 `rclone`。
- **双保险真保活与孤儿实例止损**：支持内核 `colab exec` + 轻量 Torch CUDA 微计算（短命子进程零显存残留）双保险保活；自动识别未纳管 `[?]` 孤儿实例并支持一键认领或释放。
- **底部悬浮灵动状态岛 + 完整全量日志**：上线后在页面底部呈现不锁背景页的 44px 悬浮胶囊（可原地展开查看大表盘计时、余额/显存、多机槽位、快捷复制与实时保活心跳）；动态聚合全部会话与宿主机保活/部署日志，支持条数切换、原文/中文译文切换、完整导出，以及部署崩溃自动脱敏抓回远端 `serve.log`。
- **内置安全纵深防御**：纯白名单路由无目录穿越、写接口同源校验、可选控制台访问令牌（`COLAB_CONSOLE_AUTH_TOKEN`）、Webhook 防内网 SSRF、前后端日志统一脱敏、非 root 容器最小权限运行。

## 快速开始（Docker Compose）

### 1. 克隆并准备凭据（免 VPS 模式可跳过填值）

```bash
git clone https://github.com/panda-z519/colab-gpu-console.git
cd colab-gpu-console

# 可选：仅在使用自建 VPS + FRP 公网域名时复制并填写
cp private/credentials/ninfer.env.example private/credentials/ninfer.env
chmod 600 private/credentials/ninfer.env
```

如需启用 Google Drive 缓存秒启，将已配置 `[gdrive]` 的 `rclone.conf` 放到 `private/credentials/rclone.conf` 并设置 `chmod 600 private/credentials/rclone.conf`（仅在本地容器读取，绝不上传到 Colab）。

### 2. 构建并完成首次 Colab 账号登录

```bash
docker compose build
docker compose run --rm colab-gpu-console colab sessions
```

按照终端提示完成 Google OAuth 授权。令牌会持久化保存在命名卷 `colab-cli-keyring` 中，后续重建容器无需重复登录。

### 3. 启动控制台

```bash
docker compose up -d
```

打开浏览器访问：`http://127.0.0.1:18888/`

- **免 VPS 本机转发模式**：上线后在 AI 客户端填写 `http://127.0.0.1:18080/v1`（自动生成的本机 API Token 位于 `private/credentials/local-api.token`）。
- **自建 VPS 公网穿透模式**：参考通用 Nginx 反向代理模板 [docs/nginx-proxy.conf.example](docs/nginx-proxy.conf.example) 配置 HTTPS 入口。

## 常用环境变量

可在 `.env`（供 Docker Compose 注入）或 `private/credentials/ninfer.env` 中配置：

| 变量名 | 默认值 | 说明 |
| --- | --- | --- |
| `COLAB_CONSOLE_PORT` | `18888` | 宿主机监听的控制台 Web 端口（默认仅绑定 `127.0.0.1`） |
| `COLAB_LOCAL_LLM_PORT` | `18080` | 宿主机监听的免 VPS 本地 OpenAI 接口转发端口 |
| `COLAB_CONSOLE_AUTH_TOKEN` | 空（关闭） | 设置后对所有 `/api/*` 请求强制启用令牌认证（`X-Console-Token` / `Bearer`） |
| `TZ` | `UTC` | 容器时区（如 `Asia/Shanghai`），影响定时启停与日志时间戳 |
| `DRIVE_MODELS_DIR` | `LLM_Models` | Google Drive 根目录下的模型缓存文件夹名 |
| `VPS_HOST` / `LLM_SUBDOMAIN` / `FRP_TOKEN` / `API_TOKEN` | 空 | 仅 VPS + FRP 固定公网模式需要；留空自动切换本机直连转发 |
| `FRP_SERVER_PORT` / `FRP_REMOTE_PORT` | `7000` / `28080` | 自建 `frps` 服务端口与远端转发端口 |
| `LOCAL_FORWARD_BIND` | `127.0.0.1`（容器内 `0.0.0.0`） | SSH 本地端口转发监听地址；宿主机直跑默认仅回环 |
| `VISION_MEMORY_BUDGET` | `1GiB` | NInfer 视觉模块显存预算（支持 `MiB`/`GiB`，高显存卡可按需调大） |
| `COLAB_API_PROJECT` | 空 | 可选，指定 Colab API 分配时使用的 GCP 项目名 |

## 目录结构

```text
colab-gpu-console/
├── app/
│   ├── server.py               纯标准库 HTTP 服务、进程调度、探针与安全防护
│   └── model_catalog.py        6 机型显存匹配、Drive 扫描与 Hugging Face 检索
├── web/
│   └── index.html              单页控制台前端（含底部悬浮灵动状态岛与完整日志区）
├── scripts/ninfer/             抢卡、统一部署、原生 Drive API 缓存、保活与多机编排脚本
├── docs/
│   ├── architecture.md         v6.1 系统架构、缓存与保活机制深度说明
│   └── nginx-proxy.conf.example 通用 VPS Nginx 反代示例模板
├── tests/                      主服务端与端到端回归单元测试
├── Dockerfile                  非 root + tini + 校验版 rclone 镜像构建定义
└── docker-compose.yml          最小权限开箱部署配置
```

## 本地开发与运行测试

需要 Python 3.11+ 与 `requirements.txt` 中的依赖：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 启动本地开发服务（默认仅监听 127.0.0.1:18888）
python3 -B app/server.py
```

运行全套自动化测试：

```bash
# 服务端与核心契约/安全回归测试
python3 -B -m unittest discover -s tests -v

# 底层调度与缓存脚本测试
python3 -B -m unittest discover -s scripts/ninfer/tests -v
```

## 第三方依赖与许可说明

本项目源代码基于 **MIT License** 开源，运行时及远端脚本可能涉及以下第三方组件与模型（均遵循各自原项目许可证）：

- [google-colab-cli](https://pypi.org/project/google-colab-cli/)（Apache-2.0）
- [rclone](https://rclone.org/)（MIT，容器镜像构建时锁定官方版本与 SHA-256）
- [frp / frpc](https://github.com/fatedier/frp)（Apache-2.0，远端部署锁定官方版本与 SHA-256）
- [llama.cpp](https://github.com/ggml-org/llama.cpp)（MIT）与 [NInfer](https://github.com/Neroued/ninfer)（遵循上游仓库协议）
- 所有通过 Hugging Face 检索或预置示例引用的开源大模型权重均归属各自原作者并受对应模型协议约束。

更多架构原理请查阅 [docs/architecture.md](docs/architecture.md)，安全披露规范请查阅 [SECURITY.md](SECURITY.md)。
