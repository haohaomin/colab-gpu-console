#!/bin/bash
# 在 Colab 容器内部执行的统一部署脚本（支持 NInfer / NInfer-all / llama.cpp）
# 推理服务健康上线后，如开启 auto_cache_drive 则低优先级后台原子回传新模型到 Google Drive。
set -euo pipefail
umask 077

export PATH="/usr/local/bin:/usr/bin:/bin:${PATH:-}"

LOG="/content/logs/deploy-unified.log"
STATE_FILE="/content/logs/deploy-unified.state"
DEPLOY_ID="${NINFER_DEPLOY_ID:-deploy-manual}"
HANDOFF_SUPERVISE=0
FAILED_WRITTEN=0
mkdir -p /content/logs /content/models
exec >>"$LOG" 2>&1

stamp() { date '+%F %T'; }
log() { printf '%s %s\n' "$(stamp)" "$*"; }
write_state() { printf '%s\n' "$1" > "$STATE_FILE"; }
fail() { FAILED_WRITTEN=1; write_state "FAILED:${DEPLOY_ID}:$*"; log "DEPLOY_FAILED(${DEPLOY_ID}): $*"; exit 1; }
on_exit() {
  local rc=$?
  rm -f /content/.drive-api.json /content/.rclone.conf /root/.config/colab-drive/api.json /root/.config/rclone/rclone.conf 2>/dev/null || true
  if [ "$HANDOFF_SUPERVISE" -eq 0 ] && [ "$FAILED_WRITTEN" -eq 0 ]; then
    write_state "FAILED:${DEPLOY_ID}:unexpected-exit(rc=${rc})"
    log "DEPLOY_FAILED(${DEPLOY_ID}): unexpected-exit(rc=${rc})"
  fi
}
trap on_exit EXIT

write_state "RUNNING:${DEPLOY_ID}"
[ -f /content/deploy-spec.json ] || fail "缺少 /content/deploy-spec.json"

# 彻底清理任何旧版 rclone 凭据残留（严禁在 Colab 容器内安装或运行 rclone，否则会触发平台 18~60s 秒杀回收）
rm -f /content/.rclone.conf /root/.config/rclone/rclone.conf 2>/dev/null || true

# 若部署脚本直传了短效 Google Drive API v3 清单 /content/.drive-api.json，立即原子移入 700/600 受限目录
DRIVE_API_FILE="/root/.config/colab-drive/api.json"
if [ -f /content/.drive-api.json ]; then
  mkdir -p /root/.config/colab-drive && chmod 700 /root/.config/colab-drive
  mv -f /content/.drive-api.json "$DRIVE_API_FILE"
  chmod 600 "$DRIVE_API_FILE"
  log "已安全安装短效云盘直连凭据到 ${DRIVE_API_FILE}（权限 600，零 rclone 原生 HTTPS 秒启）"
fi

ENGINE="$(python3 -c 'import json; print(json.load(open("/content/deploy-spec.json")).get("engine","ninfer"))')"
AUTO_CACHE="$(python3 -c 'import json; print("true" if json.load(open("/content/deploy-spec.json")).get("auto_cache_drive", True) else "false")')"
DRIVE_MODELS_DIR="$(python3 -c 'import json; d = str(json.load(open("/content/deploy-spec.json")).get("drive_models_dir") or "").strip(); print(d if (d and "/" not in d and "\\" not in d and ".." not in d) else "LLM_Models")')"
export DRIVE_MODELS_DIR
log "开始远端统一部署流程（批次：${DEPLOY_ID}，引擎：${ENGINE}，自动回传 Drive：${AUTO_CACHE}，云盘目录：${DRIVE_MODELS_DIR}）"

# 1. 基础依赖（curl / git / unzip / zstd；严禁在 Colab 容器内安装 rclone）
# NInfer 预编译包动态链接 liburing.so.2（及可选 libhwloc），命中云盘预编译缓存时跳过源码编译也必须补齐运行时库
(command -v zstd >/dev/null && command -v curl >/dev/null && command -v unzip >/dev/null && ldconfig -p 2>/dev/null | grep -q 'liburing\.so\.2') || {
  log "安装 zstd、unzip、liburing2 与必要系统运行库"
  apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
    curl git unzip zstd liburing2 >/dev/null 2>&1 || fail "安装基础系统依赖"
}

if [ -f /content/frpc.toml ]; then
  command -v frpc >/dev/null || {
    FRP_VER="${FRP_VERSION:-0.72.1}"
    FRP_SHA="${FRP_SHA256:-2cd1ea94ad059d457d52a74a5346fa7807ed196187405e834f5547df20ee4394}"
    log "安装并校验官方 frpc v${FRP_VER}"
    rm -rf /tmp/frpc.tgz "/tmp/frp_${FRP_VER}_linux_amd64"
    curl -fsSL --retry 3 -o /tmp/frpc.tgz "https://github.com/fatedier/frp/releases/download/v${FRP_VER}/frp_${FRP_VER}_linux_amd64.tar.gz" || fail "下载 frpc v${FRP_VER}"
    if [ -n "$FRP_SHA" ]; then
      echo "${FRP_SHA}  /tmp/frpc.tgz" | sha256sum -c - >/dev/null 2>&1 || fail "frpc v${FRP_VER} SHA256 校验失败"
    fi
    tar -xzf /tmp/frpc.tgz -C /tmp &&
      install -m 0755 "/tmp/frp_${FRP_VER}_linux_amd64/frpc" /usr/local/bin/frpc &&
      rm -rf /tmp/frpc.tgz "/tmp/frp_${FRP_VER}_linux_amd64" || fail "安装 frpc"
  }
else
  log "未检测到 /content/frpc.toml，跳过 frpc 安装（本机 SSH 端口转发模式）"
fi

install_llama_server() {
  if [ -x /content/llama.cpp/llama-server ]; then
    log "检测到本地已有 llama-server"
    return 0
  fi
  mkdir -p /content/llama.cpp
  log "准备下载 llama-server 预编译 CUDA 版本"
  if [ -f "$DRIVE_API_FILE" ]; then
    local llama_fid=""
    llama_fid="$(python3 - "$DRIVE_API_FILE" <<'PY' 2>/dev/null || true
import json, sys
d = json.load(open(sys.argv[1]))
it = (d.get("files") or {}).get("llama-server-ubuntu-x64-cuda.tar.gz")
if isinstance(it, dict) and it.get("id"):
    print(it["id"])
PY
)"
    if [ -n "$llama_fid" ]; then
      local hdr_tmp
      hdr_tmp="$(mktemp /tmp/.llama-drv.XXXXXX)"
      chmod 600 "$hdr_tmp"
      python3 - "$DRIVE_API_FILE" "$hdr_tmp" <<'PY' 2>/dev/null || true
import json, sys
d = json.load(open(sys.argv[1]))
open(sys.argv[2], "w").write("Authorization: Bearer " + str(d.get("access_token", "")) + "\n")
PY
      if curl -fsSL --connect-timeout 20 -H "@${hdr_tmp}" -o /tmp/llama-cuda.tar.gz \
        "https://www.googleapis.com/drive/v3/files/${llama_fid}?alt=media&acknowledgeAbuse=true" 2>/dev/null; then
        rm -f "$hdr_tmp"
        tar -xzf /tmp/llama-cuda.tar.gz -C /content/llama.cpp && rm -f /tmp/llama-cuda.tar.gz && chmod +x /content/llama.cpp/llama-server 2>/dev/null &&
          LD_LIBRARY_PATH="/content/llama.cpp:${LD_LIBRARY_PATH:-}" /content/llama.cpp/llama-server --version >/dev/null 2>&1 && return 0
        rm -f /tmp/llama-cuda.tar.gz
      else
        rm -f "$hdr_tmp"
      fi
    fi
  fi

  local dl_url=""
  dl_url="$(python3 - <<'PY'
import json, urllib.request
try:
    req = urllib.request.Request(
        "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest",
        headers={"User-Agent": "colab-console/5.0"},
    )
    with urllib.request.urlopen(req, timeout=15) as r:
        data = json.loads(r.read().decode("utf-8", errors="ignore"))
    assets = data.get("assets") or []
    prefix = "https://github.com/ggml-org/llama.cpp/releases/download/"
    for kw_list in (["ubuntu", "x64", "cuda"], ["linux", "x64", "cuda"], ["ubuntu", "x64"]):
        for a in assets:
            name = (a.get("name") or "").lower()
            url = a.get("browser_download_url") or ""
            if url.startswith(prefix) and name.endswith((".tar.gz", ".zip")) and all(k in name for k in kw_list):
                print(url)
                raise SystemExit(0)
except Exception:
    pass
PY
)"
  if [[ "$dl_url" == https://github.com/ggml-org/llama.cpp/releases/download/* ]]; then
    log "下载预编译包：$dl_url"
    rm -rf /tmp/llama-extract /tmp/llama-bin.zip /tmp/llama-bin.tgz
    mkdir -p /tmp/llama-extract
    if [[ "$dl_url" == *.zip ]]; then
      curl -fL --retry 3 -o /tmp/llama-bin.zip "$dl_url" && unzip -qo /tmp/llama-bin.zip -d /tmp/llama-extract || true
    else
      curl -fL --retry 3 -o /tmp/llama-bin.tgz "$dl_url" && tar -xzf /tmp/llama-bin.tgz -C /tmp/llama-extract || true
    fi
    local found_bin
    found_bin="$(find /tmp/llama-extract -type f -name 'llama-server' 2>/dev/null | head -n 1 || true)"
    if [ -n "$found_bin" ]; then
      local found_dir
      found_dir="$(dirname "$found_bin")"
      cp -a "$found_dir"/. /content/llama.cpp/
      chmod +x /content/llama.cpp/llama-server
      rm -rf /tmp/llama-extract /tmp/llama-bin.zip /tmp/llama-bin.tgz
      if LD_LIBRARY_PATH="/content/llama.cpp:${LD_LIBRARY_PATH:-}" /content/llama.cpp/llama-server --version >/dev/null 2>&1; then
        log "预编译 llama-server 就绪"
        return 0
      fi
    fi
    rm -rf /tmp/llama-extract /tmp/llama-bin.zip /tmp/llama-bin.tgz
  fi

  # 回退：本地 CUDA 快速编译 llama-server
  log "预编译包不可用，回退源码编译 llama-server (GGML_CUDA=ON)"
  apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
    build-essential cmake ninja-build libcurl4-openssl-dev >/dev/null 2>&1 || fail "安装 llama.cpp 编译依赖"
  if [ ! -d /tmp/llama-src/.git ]; then
    git clone --depth 1 https://github.com/ggml-org/llama.cpp.git /tmp/llama-src || fail "克隆 llama.cpp 仓库"
  fi
  cmake -S /tmp/llama-src -B /tmp/llama-src/build -G Ninja \
    -DGGML_CUDA=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON || fail "llama.cpp CMake 配置"
  cmake --build /tmp/llama-src/build --target llama-server -j"$(nproc)" || fail "编译 llama-server"
  cp -a /tmp/llama-src/build/bin/. /content/llama.cpp/
  chmod +x /content/llama.cpp/llama-server
  [ -x /content/llama.cpp/llama-server ] || fail "缺少 llama-server 可执行文件"
}

# 2. 按引擎恢复运行时与模型权重
log "开始恢复运行时与模型权重（Drive 优先，未命中自动走 Hugging Face 公开下载）"
rc=0
python3 /content/restore_cache.py --spec /content/deploy-spec.json || rc=$?

if [ "$ENGINE" = "llama.cpp" ]; then
  [ "$rc" -eq 0 ] || fail "GGUF 权重恢复失败 rc=$rc"
  install_llama_server
elif [ "$ENGINE" = "ninfer" ]; then
  if [ "$rc" -eq 10 ]; then
    log "未找到预编译 NInfer 二进制，回退源码编译"
    apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
      build-essential cmake ninja-build pkg-config libjpeg-dev libavformat-dev \
      libavcodec-dev libavutil-dev libswscale-dev libhwloc-dev liburing-dev \
      libcurl4-openssl-dev ffmpeg >/dev/null 2>&1 || fail "安装 NInfer 编译依赖"
    [ -d /content/ninfer/.git ] || git clone --depth 1 https://github.com/Neroued/ninfer.git /content/ninfer || fail "克隆 ninfer"
    cd /content/ninfer
    cmake --preset rtx5090-release || fail "CMake 配置"
    cmake --build build/rtx5090-release -j"$(nproc)" || fail "编译 ninfer"
  elif [ "$rc" -ne 0 ]; then
    fail "NInfer 缓存恢复失败 rc=$rc"
  fi
  [ -x /content/ninfer/build/rtx5090-release/apps/ninfer-serve ] || fail "缺少 ninfer-serve"
elif [ "$ENGINE" = "ninfer-all" ]; then
  if [ "$rc" -eq 10 ]; then
    log "未找到预编译 NInfer-all 二进制，回退源码编译"
    apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
      build-essential cmake ninja-build pkg-config libjpeg-dev libavformat-dev \
      libavcodec-dev libavutil-dev libswscale-dev libhwloc-dev liburing-dev \
      libcurl4-openssl-dev ffmpeg >/dev/null 2>&1 || fail "安装 NInfer-all 编译依赖"
    [ -d /content/ninfer-all/.git ] || git clone --depth 1 https://github.com/Neroued/ninfer-all.git /content/ninfer-all || fail "克隆 ninfer-all"
    cd /content/ninfer-all
    cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release || fail "CMake 配置"
    cmake --build build -j"$(nproc)" || fail "编译 ninfer-all"
  elif [ "$rc" -ne 0 ]; then
    fail "NInfer-all 缓存恢复失败 rc=$rc"
  fi
  [ -x /content/ninfer-all/build/apps/ninfer-serve ] || fail "缺少 ninfer-all ninfer-serve"
else
  fail "未知引擎：$ENGINE"
fi

chmod 600 /content/frpc.toml /content/ninfer.local.toml /content/ninfer-a100.ini /content/llama-server.json "$DRIVE_API_FILE" 2>/dev/null || true

# 3. 如启用自动回传 Drive，先拷贝本次快照并在 /health 200 后低优先级后台原子回传（绝不阻塞上线），随后立即销毁主凭据
if [ "$AUTO_CACHE" = "true" ]; then
  SNAP_SPEC="$(mktemp /tmp/upload-spec.XXXXXX.json)"
  SNAP_REPORT="$(mktemp /tmp/upload-report.XXXXXX.json)"
  SNAP_API="$(mktemp /tmp/upload-drive-api.XXXXXX.json)"
  chmod 600 "$SNAP_SPEC" "$SNAP_REPORT" "$SNAP_API" 2>/dev/null || true
  cp -f /content/deploy-spec.json "$SNAP_SPEC" 2>/dev/null || true
  [ -f /content/cache-fetch-report.json ] && cp -f /content/cache-fetch-report.json "$SNAP_REPORT" 2>/dev/null || true
  if [ -f "$DRIVE_API_FILE" ]; then
    cp -f "$DRIVE_API_FILE" "$SNAP_API" 2>/dev/null && chmod 600 "$SNAP_API" 2>/dev/null || true
  fi
  rm -f "$DRIVE_API_FILE" 2>/dev/null || true
  (
    trap 'rm -f "$SNAP_SPEC" "$SNAP_REPORT" "$SNAP_API"' EXIT
    for _ in $(seq 1 60); do
      if curl -sf -m 5 http://127.0.0.1:18080/health >/dev/null 2>&1; then
        log "服务健康 200，启动低优先级后台回传 Drive 任务（原生 Drive API v3，零 rclone）"
        nice -n 15 python3 /content/restore_cache.py --upload-missing "$SNAP_SPEC" --report "$SNAP_REPORT" --drive-api "$SNAP_API" >>"$LOG" 2>&1 || true
        break
      fi
      sleep 10
    done
  ) &
else
  rm -f "$DRIVE_API_FILE" 2>/dev/null || true
fi

# 4. 启动后台守护（等待残留旧进程彻底退出，再交由 supervise.py 拉起新服务并写入本批次 SUPERVISING 状态）
pkill -f '[p]ython3 /content/supervise\.py' 2>/dev/null || true
pkill -x ninfer-serve 2>/dev/null || true
pkill -x llama-server 2>/dev/null || true
pkill -x frpc 2>/dev/null || true
for _i in 1 2 3 4 5 6 7 8 9 10; do
  if ! pgrep -x ninfer-serve >/dev/null 2>&1 && ! pgrep -x llama-server >/dev/null 2>&1 && ! pgrep -x frpc >/dev/null 2>&1; then
    break
  fi
  [ "$_i" -eq 8 ] && { pkill -9 -x ninfer-serve 2>/dev/null || true; pkill -9 -x llama-server 2>/dev/null || true; pkill -9 -x frpc 2>/dev/null || true; }
  sleep 1
done
log "启动 supervise.py 守护服务（批次：${DEPLOY_ID}，引擎：${ENGINE}）"
HANDOFF_SUPERVISE=1
export NINFER_DEPLOY_ID="$DEPLOY_ID"
exec python3 /content/supervise.py
