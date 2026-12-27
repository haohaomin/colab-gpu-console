#!/bin/bash
# 在 Colab G4 容器内部执行的完整部署脚本
# 解耦本地 SSH 连接，避免网络抖动导致进程中断
set -euo pipefail
umask 077

LOG="/content/logs/deploy-g4.log"
mkdir -p /content/logs
exec >>"$LOG" 2>&1

stamp() { date '+%F %T'; }
log() { printf '%s %s\n' "$(stamp)" "$*"; }
fail() { log "DEPLOY_FAILED: $*"; exit 1; }

log "开始 G4 远端自动部署流程"

# 1. 基础依赖（严禁在 Colab 容器内安装 rclone）
command -v zstd >/dev/null || {
  log "安装 zstd 与必要依赖"
  apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
    build-essential cmake ninja-build pkg-config libjpeg-dev libavformat-dev \
    libavcodec-dev libavutil-dev libswscale-dev libhwloc-dev liburing-dev \
    libcurl4-openssl-dev git ffmpeg unzip curl zstd >/dev/null 2>&1 || fail "安装系统依赖"
}

command -v frpc >/dev/null || {
  FRP_VER="${FRP_VERSION:-0.72.1}"
  FRP_SHA="${FRP_SHA256:-2cd1ea94ad059d457d52a74a5346fa7807ed196187405e834f5547df20ee4394}"
  log "安装并校验官方 frpc v${FRP_VER}"
  rm -rf /tmp/frpc.tgz "/tmp/frp_${FRP_VER}_linux_amd64"
  curl -fsSL --retry 3 -o /tmp/frpc.tgz "https://github.com/fatedier/frp/releases/download/v${FRP_VER}/frp_${FRP_VER}_linux_amd64.tar.gz" || fail "下载 frpc"
  if [ -n "$FRP_SHA" ]; then
    echo "${FRP_SHA}  /tmp/frpc.tgz" | sha256sum -c - >/dev/null 2>&1 || fail "frpc SHA256 校验失败"
  fi
  tar -xzf /tmp/frpc.tgz -C /tmp &&
    install -m 0755 "/tmp/frp_${FRP_VER}_linux_amd64/frpc" /usr/local/bin/frpc &&
    rm -rf /tmp/frpc.tgz "/tmp/frp_${FRP_VER}_linux_amd64" || fail "安装 frpc"
}

# 2. 缓存恢复与预编译运行时解压
log "开始恢复 G4 预编译运行时与权重"
rc=0
python3 /content/restore_cache.py g4 || rc=$?
if [ "$rc" -eq 0 ]; then
  log "G4 预编译运行时与权重已成功就绪"
elif [ "$rc" -eq 10 ]; then
  log "未找到预编译二进制，回退源码编译"
  started=$SECONDS
  if [ ! -d /content/ninfer/.git ]; then
    if [ -d /content/ninfer ]; then
      backup=$(mktemp -d /content/ninfer-backup.XXXXXX) || fail "备份旧目录"
      mv /content/ninfer "$backup/" || fail "移动旧目录"
    fi
    git clone --depth 1 https://github.com/Neroued/ninfer.git /content/ninfer || fail "克隆仓库"
  fi
  cd /content/ninfer || fail "进入目录"
  cmake --preset rtx5090-release || fail "CMake 配置"
  cmake --build build/rtx5090-release -j"$(nproc)" || fail "编译"
  log "CACHE stage=compile asset=g4 result=ok seconds=$((SECONDS-started))"
else
  fail "缓存恢复失败 rc=$rc"
fi

[ -x /content/ninfer/build/rtx5090-release/apps/ninfer-serve ] || fail "缺少 ninfer-serve 可执行文件"
[ -f /content/ninfer.local.toml ] || fail "缺少 ninfer.local.toml"
chmod 600 /content/ninfer.local.toml /content/frpc.toml 2>/dev/null || true

# 3. 启动后台守护
log "启动 supervise.py 守护服务"
exec python3 /content/supervise.py
