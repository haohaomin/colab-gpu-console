# 安全策略（Security Policy）

## 敏感凭据与部署安全须知

本项目在运行期间会处理高敏感度凭据，部署时请务必遵守以下基线：

1. **禁止将任何凭据提交到 Git**：`private/credentials/ninfer.env`、`private/credentials/rclone.conf`、`private/credentials/local-api.token` 与所有日志文件均需保持在本地未追踪状态，且权限设为 `0600`。
2. **默认仅限回环访问**：`docker-compose.yml` 默认将控制台（`18888`）与本地转发端口（`18080`）仅绑定在 `127.0.0.1`。如确需通过局域网或反向代理对外访问控制台，**必须设置高强度 `COLAB_CONSOLE_AUTH_TOKEN`** 并配合 HTTPS。
3. **保护容器钥匙串卷**：容器使用无界面文件型钥匙串（`PlaintextKeyring`）持久化 Colab OAuth 令牌，请将 Docker 命名卷 `colab-cli-keyring` 与 `colab-ssh` 视为机密数据并限制宿主机访问权限。
4. **公网推理接口鉴权**：采用 VPS + FRP 公网模式时，务必在反代层强制校验强随机 `API_TOKEN` 并启用 TLS。

## 报告安全漏洞

如果您在本项目中发现安全隐患（如命令注入、路径穿越、SSRF、鉴权绕过或密钥泄露）：

- **请勿在公开 Issue 中直接披露可利用细节或真实凭据**；
- 请通过 GitHub 仓库的 **Security Advisories（私密漏洞报告）** 提交详细信息、复现步骤与影响范围；
- 维护者通常会在 72 小时内确认响应并协调修复发布。
