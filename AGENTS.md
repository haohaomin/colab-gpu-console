# AGENTS.md — `colab-gpu-console` 开发契约速查

本文件是面向 AI 编程助手与人类开发者的**项目级开发契约主入口**。所有改动必须先遵守下方硬红线；涉及具体模块的边界协议、数据结构、反例与测试映射，请按需查阅详版契约 **[`docs/dev-contracts.md`](docs/dev-contracts.md)**。

> 相关文档：[`docs/dev-contracts.md`](docs/dev-contracts.md)（完整契约）｜[`docs/architecture.md`](docs/architecture.md)（系统架构）｜[`SECURITY.md`](SECURITY.md)（安全基线）｜[`CONTRIBUTING.md`](CONTRIBUTING.md)（贡献流程）

## 1. 仓库地图

| 路径 | 职责与核心约束 |
| --- | --- |
| `app/server.py` | 主控台 HTTP 服务、向导 API、同端口 `/v1/*` 代理、CU 止损与保活续抢（纯标准库，版本号 `APP_VERSION`） |
| `app/gateway.py` | 统一多模态路由网关（`:18080`，支持 JSON / `multipart/form-data` 与异步视频任务路由） |
| `app/account_pool.py` | 多账号 HOME 沙箱隔离引擎（上限 5 账号 = 5 台机器，严格 `1 账号 1 机`） |
| `app/model_catalog.py` | Drive 索引、Hugging Face 模态分类、严格显存匹配与陷阱仓识别 |
| `app/updater.py` | GitHub Releases 版本检测与安全热更新（受管路径白名单 + 预检 + 回滚） |
| `web/index.html` | 单文件原生前端（HTML/CSS/JS，无构建工具、无外部前端框架） |
| `scripts/ninfer/` | 调度编排、抢卡、部署、缓存与保活脚本（主链路收敛于 `slot_orchestrator.py` / `slot_worker.py` / `deploy-unified*.sh` / `keepalive.sh`） |
| `scripts/dev-local.sh` | 本地宿主机隔离测试入口（默认 `18889`/`18081` + `./private-dev` + 禁热更新） |
| `tests/` & `scripts/ninfer/tests/` | 隔离单元测试与静态/沙盒防回归守卫（`unittest`） |
| `private/` | 运行时日志、状态、配置与凭据目录（`.gitignore` 忽略，**严禁提交或测试污染**） |

> `scripts/ninfer/` 中保留的早期单机型脚本（`deploy-g4*.sh`、`deploy-a100*.sh`、`probe-a100.sh`、`cache-a100-to-drive.sh`、`render_config*.py`、`colab-selfheal.sh`）仅维持历史测试兼容，新特性只落在统一主链路。

## 2. 不可违背的硬红线

1. **零框架与严格依赖边界**：`app/` 全部模块仅允许使用 Python 标准库；未经明确批准禁止向 `requirements.txt`（当前仅 3 个包）新增依赖，禁止在 `web/index.html` 引入打包链或外部前端框架；任何新增外部二进制下载必须锁定官方版本与 SHA-256。
2. **本地调试强制环境隔离**：本地跑服务必须使用 `bash scripts/dev-local.sh` 或 `docker compose -f docker-compose.dev.yml`（默认 `18889` / `18081` + `./private-dev` + `COLAB_DEV_TEST_MODE=1`），严禁触碰正式端口 `18888` / `18080` 与正式 `private/`；所有代码与脚本必须尊重 `COLAB_PRIVATE_DIR`，不得写死 `./private`。
3. **凭据与隐私零泄露**：严禁硬编码个人域名、公网 IP、本地绝对路径、邮箱或真实令牌；凭据/配置文件必须以 `0600`（目录 `0700`）原子落盘；所有面向前端或本地日志的输出须经 `redact_secrets` 脱敏；远端临时凭据（`.drive-api.json` / `.hf-token`）必须用完即焚。
4. **严禁在 Colab 容器内安装或运行 `rclone`**：Colab 侧只能接收本地 `prepare_drive_token.py` 生成的短效清单，由 `restore_cache.py` 通过原生挂载或原生 HTTPS 直连 Google Drive API v3 拉取与回传缓存。
5. **多账号隔离与「1 账号 1 机」铁律**：账号上限 `5`（`MAX_ACCOUNTS = MAX_MACHINES = 5`）；`parse_account_id` 遇到非空非法 ID 绝不静默回退 `default`；非默认账号的保活/转发/FRP/限流状态必须按 `<account_id>--<session>` 隔离；账号云端已有运行中或未认领 `[?]` 实例时必须占坑拦截并优雅停抢，**绝不误杀外部机器**。
6. **只读探针与状态机保守原则**：`colab_state.py` 永不从命令异常或输出不一致推断 `OFFLINE`；保活遇 `UNKNOWN` 不误杀；CU 止损命中后必须二次强制实时复核余额；人工停机/释放/CU 止损/登出/CLI `stop` 必须同步撤防保活自动续抢，并在慢探针前后防 TOCTOU。
7. **模型严格不降级与磁盘水位前置拦截**：只运行用户选定模型，严禁自动降级换小模型；非内置模型体积须由后端权威校验；远端拉权重前必须通过 `restore_cache.py --check-disk` 核验 `/content` 可用空间 `>= 缺失资产 + 8 GiB`；`vLLM-Omni` 必须装在独立虚拟环境并自检，禁止污染系统 Python。
8. **安全边界 Fail-Closed**：写接口强制校验 `Content-Type: application/json`、体积上限与同源 `Origin`/`Referer`；开启 `COLAB_CONSOLE_AUTH_TOKEN` 但未配 `API_TOKEN` 时，同端口 `/v1/*` 代理必须 Fail-Closed 返回 `401`；`COLAB_TRUST_PROXY_HEADERS` 默认关闭；所有代理路径做双重解码防穿越；Webhook 禁内网/回环/元数据地址与 3xx 重定向。
9. **前端单文件与移动端防回归**：`web/index.html` 严禁出现 CSS 嵌套 `@media`（防旧版 iOS Safari / WebView 样式失效）；网格布局用 `minmax(0, 1fr)` 防止 320px~390px 窄屏溢出；弹窗统一走 `.modal-dialog` / `.modal-header` 与项目设计令牌（禁未定义 `--panel` / `--mono`）；使用渲染指纹（如 `instancesRenderSig`）时必须覆盖全部影响 UI 的状态位。
10. **热更新与发版联动**：新增顶层代码/文档文件或可执行脚本时，须评估同步 `app/updater.py` 托管白名单（`MANAGED_ROOT_FILES` / `MANAGED_DIR_PREFIXES` / `EXECUTABLE_REL_PATHS`，绝不托管 `private/`）与 `Dockerfile`；修改版本时须同步 `app/server.py` 的 `APP_VERSION` 与 `CHANGELOG.md`。

## 3. 按改动领域查阅详细契约

| 如果你要修改…… | 先读 `docs/dev-contracts.md` 对应章节 |
| --- | --- |
| 依赖、目录、外部工具或遗留脚本 | 第 2 节（架构与依赖边界） |
| 本地调试脚本、测试夹具或私有目录路径 | 第 3 节（本地隔离开发与测试） |
| 多账号池、登录态清理或槽位绑定 | 第 4 节（多账号池与 1 账号 1 机） |
| 抢卡、退避、保活、续抢、CU 止损或 Drive 扫描 | 第 5 节（Colab 调度、保活与止损状态机） |
| 远端部署脚本、缓存恢复、模型目录或 `/v1` 多模态网关 | 第 6 节（远端部署、缓存与多模态网关） |
| 控制台鉴权、反代头、CSRF、Webhook 或日志脱敏 | 第 7 节（安全、鉴权与脱敏） |
| `web/index.html` 样式、弹窗、移动端或交互状态 | 第 8 节（前端单文件与移动端兼容） |
| 在线更新、Docker 镜像或版本号发布 | 第 9 节（在线热更新、容器与发版联动） |

## 4. 提交前必跑校验（与 `.github/workflows/ci.yml` 对齐）

修改代码、脚本或前端后，提交前必须全部执行并通过（纯文档改动可跳过与代码无关的测试，但须确保未触碰代码文件）：

```bash
# 1. Shell 脚本语法检查
for f in colab.sh scripts/dev-local.sh scripts/ninfer/*.sh; do bash -n "$f"; done

# 2. Python 编译检查
python3 -m py_compile app/*.py scripts/ninfer/*.py tests/*.py scripts/ninfer/tests/*.py

# 3. web/index.html 内联 JavaScript 语法检查
python3 - <<'PY'
import pathlib, re, subprocess, tempfile
html = pathlib.Path("web/index.html").read_text(encoding="utf-8")
blocks = re.findall(r"<script[^>]*>(.*?)</script>", html, flags=re.S | re.I)
assert blocks, "No <script> block found in web/index.html"
for idx, code in enumerate(blocks, 1):
    if not code.strip():
        continue
    with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=False) as fh:
        fh.write(code)
        tmp = pathlib.Path(fh.name)
    res = subprocess.run(["node", "--check", str(tmp)], capture_output=True, text=True)
    tmp.unlink(missing_ok=True)
    if res.returncode != 0:
        raise SystemExit(f"JS syntax error in script #{idx}:\n{res.stderr}")
print(f"Verified {len(blocks)} script blocks successfully")
PY

# 4. 全量隔离单元测试
python3 -B -m unittest discover -s tests -v
python3 -B -m unittest discover -s scripts/ninfer/tests -v
```
