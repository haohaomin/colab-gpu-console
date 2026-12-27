#!/bin/bash
# 在 Colab A100 会话里执行的部署脚本（由 deploy-a100.sh 上传并后台启动）。
#
# 流程：环境检测 -> 依赖 -> 编译 NInfer-all (sm_80) -> 下载权重与 n-gram 表
#       -> 启动 supervise.py（serve + frpc）。
#
# 所有输出写到 /content/logs/deploy-a100.log，本地脚本轮询该文件判断进度。

set -uo pipefail

LOG=/content/logs/deploy-a100.log
mkdir -p /content/logs /content/models

log() { printf '%s %s\n' "$(date '+%F %T')" "$*"; }
fail() { log "失败：$*"; log "DEPLOY_FAILED"; exit 1; }

log "=== A100 部署开始 ==="

# ---------- 1. 环境检测 ----------
log "GPU: $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | head -1)"
NVCC_OUT="$(nvcc --version 2>/dev/null | grep -i release || true)"
log "nvcc: ${NVCC_OUT:-未安装}"
log "CPU 核数: $(nproc)"

# ---------- 2. 基础依赖 ----------
log "安装基础依赖"
# 依赖清单来自 ninfer-all 官方文档 docs/build-linux.md；缺 meson/nasm/gcc-13 会让 CMake 配置失败
if ! (apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
    build-essential gcc-13 g++-13 cmake ninja-build pkg-config meson nasm zlib1g-dev \
    git ffmpeg curl zstd unzip ca-certificates \
    libjpeg-dev libavformat-dev libavcodec-dev libavutil-dev libswscale-dev \
    libhwloc-dev liburing-dev libcurl4-openssl-dev >/dev/null 2>&1); then
  fail "apt 安装依赖"
fi

python3 -m pip install -q -U huggingface_hub hf_transfer >/dev/null 2>&1 || true

# 缺少 frpc 时安装
command -v frpc >/dev/null || {
  FRP_VER="${FRP_VERSION:-0.72.1}"
  FRP_SHA="${FRP_SHA256:-2cd1ea94ad059d457d52a74a5346fa7807ed196187405e834f5547df20ee4394}"
  rm -rf /tmp/frpc.tgz "/tmp/frp_${FRP_VER}_linux_amd64"
  curl -fsSL --retry 3 -o /tmp/frpc.tgz \
    "https://github.com/fatedier/frp/releases/download/v${FRP_VER}/frp_${FRP_VER}_linux_amd64.tar.gz" || fail "下载 frpc"
  if [ -n "$FRP_SHA" ]; then
    echo "${FRP_SHA}  /tmp/frpc.tgz" | sha256sum -c - >/dev/null 2>&1 || fail "frpc SHA256 校验失败"
  fi
  tar -xzf /tmp/frpc.tgz -C /tmp &&
    install -m 0755 "/tmp/frp_${FRP_VER}_linux_amd64/frpc" /usr/local/bin/frpc &&
    rm -rf /tmp/frpc.tgz "/tmp/frp_${FRP_VER}_linux_amd64" || fail "安装 frpc"
}

# ---------- 3. 并行恢复运行时、权重与 n-gram 表 ----------
rc=0
python3 /content/restore_cache.py a100 || rc=$?
if [ "$rc" -eq 10 ]; then
  started=$SECONDS
  if [ ! -d /content/ninfer-all/.git ]; then
    if [ -d /content/ninfer-all ]; then
      backup=$(mktemp -d /content/ninfer-all-backup.XXXXXX) || fail "创建备份目录"
      mv /content/ninfer-all "$backup/" || fail "保留旧产物"
    fi
    git clone --depth 1 https://github.com/Neroued/ninfer-all.git /content/ninfer-all || fail "克隆仓库"
  fi
  cd /content/ninfer-all || fail "进入仓库目录"
  scripts/fetch-media-sources.sh >/dev/null 2>&1 || fail "fetch-media-sources"
  cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES=80 >/dev/null || fail "CMake 配置"
  cmake --build build --target ninfer-serve -j"$(nproc)" || fail "编译"
  log "CACHE stage=compile asset=a100 result=ok seconds=$((SECONDS-started))"
elif [ "$rc" -ne 0 ]; then
  fail "权重恢复或校验失败 rc=$rc"
fi
cd /content/ninfer-all || fail "进入运行时目录"
[ -x build/apps/ninfer-serve ] || fail "编译产物不存在"
log "运行时及权重已就绪"

# ---------- 5. 启动 ----------
[ -f /content/ninfer-a100.ini ] || fail "缺少 /content/ninfer-a100.ini"
chmod 600 /content/ninfer-a100.ini /content/frpc.toml 2>/dev/null

log "启动 supervise.py"
exec python3 /content/supervise.py
