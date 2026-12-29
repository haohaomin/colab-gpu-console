# 贡献指南（Contributing Guide）

欢迎为 `colab-gpu-console` 提交缺陷修复、文档完善与功能改进！

动手前请先阅读项目开发契约：
- **速查红线与校验清单**：[`AGENTS.md`](AGENTS.md)
- **完整工程契约细则**：[`docs/dev-contracts.md`](docs/dev-contracts.md)
- **系统架构与安全基线**：[`docs/architecture.md`](docs/architecture.md)、[`SECURITY.md`](SECURITY.md)

## 开发环境准备

```bash
git clone https://github.com/panda-z519/colab-gpu-console.git
cd colab-gpu-console
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

本地调试控制台请务必使用隔离环境入口（严禁触碰正式端口 `18888`/`18080` 与正式 `private/`）：

```bash
bash scripts/dev-local.sh start
```

## 提交前必检清单

1. **全量运行单元测试**：
   ```bash
   python3 -B -m unittest discover -s tests -v
   python3 -B -m unittest discover -s scripts/ninfer/tests -v
   ```
2. **校验脚本、Python 编译与前端内联 JS 语法**（与 `.github/workflows/ci.yml` 保持一致）：
   ```bash
   for f in colab.sh scripts/dev-local.sh scripts/ninfer/*.sh; do bash -n "$f"; done
   python3 -m py_compile app/*.py scripts/ninfer/*.py tests/*.py scripts/ninfer/tests/*.py
   ```
   修改 `web/index.html` 时请同步运行 [`AGENTS.md`](AGENTS.md) 第 4 节中的 Node 内联 `<script>` 语法检查。
3. **安全与隐私底线**：
   - 严禁硬编码个人域名、公网 IP、本地绝对路径、邮箱或真实令牌；
   - 新增外部工具下载必须锁定官方版本与 SHA-256 校验；
   - 新增或修改核心行为必须附带隔离单元测试。

## 分支与 PR 规范

- 从 `main` 切出清晰语义分支（如 `feat/<name>`、`fix/<name>`、`docs/<name>`）；
- 提交信息简明描述改动动机与影响范围；
- PR 描述中说明改动背景、测试命令与验证结果。
