# 安全策略（Security Policy）

## 敏感凭据与部署安全须知

本项目在运行期间会处理高敏感度凭据，部署时请务必遵守以下基线：

1. **禁止将任何凭据提交到 Git**：`private/credentials/ninfer.env`、`private/credentials/rclone.conf`、`private/credentials/local-api.token`、`.env` 与所有日志文件均需保持在本地未追踪状态，且凭据文件权限设为 `0600`。
2. **默认仅限回环访问**：`docker-compose.yml` 默认将控制台（`18888`）与本地路由端口（`18080`）仅绑定在 `127.0.0.1`。如确需通过局域网或反向代理对外访问控制台，**必须设置高强度 `COLAB_CONSOLE_AUTH_TOKEN`** 并配合 HTTPS。
3. **同端口 `/v1` 反代与代理头安全**：
   - 使用同域名反代访问控制台与 `/v1/*` 推理接口时，请务必配置强随机 `API_TOKEN`（开启 `COLAB_CONSOLE_AUTH_TOKEN` 后，未配置 `API_TOKEN` 时服务端会对 `/v1/*` 执行 Fail-Closed 拒绝匿名访问）；
   - 仅当控制台前端确实位于受信任的反向代理之后时，才设置 `COLAB_TRUST_PROXY_HEADERS=1`，严禁在无反代直连公网时开启。
4. **保护容器钥匙串卷**：容器使用无界面文件型钥匙串（`PlaintextKeyring`）持久化 Colab OAuth 令牌，请将 Docker 命名卷 `colab-cli-keyring` 与 `colab-ssh` 视为机密数据并限制宿主机访问权限。
5. **公网推理接口鉴权**：采用 VPS + FRP 公网模式时，务必在反代层强制校验强随机 `API_TOKEN` 并启用 TLS。

## 第三方组件与远端拉取信任边界

- **强校验组件**：容器内 `rclone` 与 Colab 远端 `frpc` 均锁定官方版本号并强制执行 SHA-256 完整性校验。
- **远端动态推理引擎**：在 Colab 容器内未命中个人 Google Drive 预编译缓存时，[scripts/ninfer/deploy-unified-remote.sh](scripts/ninfer/deploy-unified-remote.sh) 会按需从 GitHub 官方仓库拉取 `ggml-org/llama.cpp` 最新预编译包（或源码回退编译 `llama.cpp` / `Neroued/ninfer` / `Neroued/ninfer-all`）。如你处于高安全或离线审计要求较高的环境，建议自行审查、预编译并上传固定版本二进制包至个人 Drive 缓存目录。

## 报告安全漏洞

如果您在本项目中发现安全隐患（如命令注入、路径穿越、SSRF、鉴权绕过或密钥泄露）：

- **请勿在公开 Issue 中直接披露可利用细节或真实凭据**；
- 请通过 GitHub 仓库的 **Security Advisories（私密漏洞报告）** 提交详细信息、复现步骤与影响范围；
- 维护者通常会在 72 小时内确认响应并协调修复发布。
