#!/usr/bin/env python3
"""在本地宿主机/容器内通过 rclone 刷新短效 OAuth access_token 并解析 gdrive:LLM_Models 清单。

设计目的（防 Colab 反滥用秒杀）：
- Google Colab 反滥用系统会精准识别并秒杀在 Colab 容器内运行的 rclone 进程（18~60 秒整机回收）；
- 在本地容器内运行 rclone 完全安全；本脚本仅在本地提取短效 access_token（不上传永久 refresh_token）
  及 LLM_Models 目录文件 ID/大小清单，供远端 restore_cache.py 使用原生 curl/urllib 直连 Google Drive API v3。
"""

import configparser
import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
PRIVATE_DIR = Path(os.environ.get("COLAB_PRIVATE_DIR") or (ROOT / "private")).expanduser().resolve()
DEFAULT_RCLONE_CONF = PRIVATE_DIR / "credentials" / "rclone.conf"
MIN_TTL_SECONDS = 1500  # 剩余不足 25 分钟则主动强制刷新为完整 60 分钟


def _parse_iso_dt(raw: str):
    s = (raw or "").strip()
    if not s:
        return None
    try:
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        # Python <3.11 或 rclone 9 位纳秒精度兼容：截断小数秒至最多 6 位
        if "." in s:
            head, tail = s.split(".", 1)
            tz_pos = -1
            for ch in ("+", "-"):
                idx = tail.find(ch)
                if idx != -1 and (tz_pos == -1 or idx < tz_pos):
                    tz_pos = idx
            if tz_pos != -1:
                frac, tz = tail[:tz_pos], tail[tz_pos:]
                s = f"{head}.{frac[:6]}{tz}"
            else:
                s = f"{head}.{tail[:6]}"
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return None


def _needs_force_refresh(tok_obj: dict) -> bool:
    exp = _parse_iso_dt(str(tok_obj.get("expiry") or ""))
    if exp is None:
        return True
    remaining = (exp - datetime.now(timezone.utc)).total_seconds()
    return remaining < MIN_TTL_SECONDS


def prepare_drive_api_manifest(
    out_path: Path,
    rclone_conf: Path = DEFAULT_RCLONE_CONF,
    rclone_bin: str = "",
    folder_name: str = "LLM_Models",
) -> dict:
    """在本地生成 0600 权限的 Drive API v3 短效凭据与文件清单（绝不含 refresh_token）。"""
    rclone_exe = rclone_bin or shutil.which("rclone") or ""
    if not rclone_exe:
        raise RuntimeError("本地环境缺少 rclone，无法预解析云盘文件清单")
    if not rclone_conf.is_file():
        raise RuntimeError(f"缺少本地 rclone 配置：{rclone_conf}")

    cp = configparser.ConfigParser(interpolation=None)
    cp.read(rclone_conf, encoding="utf-8")
    if "gdrive" not in cp:
        raise RuntimeError("rclone.conf 中缺少 [gdrive] 配置段")

    raw_tok = (cp["gdrive"].get("token") or "").strip()
    if not raw_tok:
        raise RuntimeError("rclone.conf [gdrive] 缺少 token 字段")
    tok_obj = json.loads(raw_tok)
    if not isinstance(tok_obj, dict) or not tok_obj.get("access_token"):
        raise RuntimeError("rclone.conf [gdrive] token 结构无效")

    with tempfile.TemporaryDirectory(prefix="drive-prep-") as td:
        os.chmod(td, 0o700)
        tmp_conf = Path(td) / "rclone.conf"
        shutil.copyfile(rclone_conf, tmp_conf)
        os.chmod(tmp_conf, 0o600)

        need_refresh = _needs_force_refresh(tok_obj) and bool(tok_obj.get("refresh_token"))
        if need_refresh:
            # 仅改临时副本的 expiry，迫使本地 rclone 换取完整 60 分钟新 access_token，不污染主配置
            tok_copy = dict(tok_obj)
            tok_copy["expiry"] = "2000-01-01T00:00:00Z"
            cp["gdrive"]["token"] = json.dumps(tok_copy)
            with tmp_conf.open("w", encoding="utf-8") as fh:
                cp.write(fh)
            os.chmod(tmp_conf, 0o600)

        # 1. 查询配额并触发 token 刷新
        free_bytes = None
        about_proc = subprocess.run(
            [rclone_exe, "about", "gdrive:", "--config", str(tmp_conf), "--json"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if about_proc.returncode == 0:
            try:
                about_data = json.loads(about_proc.stdout or "{}")
                if isinstance(about_data, dict):
                    if about_data.get("free") is not None:
                        free_bytes = int(about_data["free"])
                    else:
                        total = int(about_data.get("total") or 0)
                        used = int(about_data.get("used") or 0)
                        if total > 0:
                            free_bytes = max(0, total - used)
            except Exception:
                free_bytes = None

        # 2. 查询 LLM_Models 目录 ID
        folder_id = ""
        dir_proc = subprocess.run(
            [rclone_exe, "lsjson", "--config", str(tmp_conf), "--dirs-only", "--no-mimetype", "--no-modtime", "gdrive:"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if dir_proc.returncode == 0:
            try:
                for item in json.loads(dir_proc.stdout or "[]"):
                    if isinstance(item, dict) and item.get("Name") == folder_name and item.get("ID"):
                        folder_id = str(item["ID"])
                        break
            except Exception:
                folder_id = ""

        # 3. 查询 LLM_Models 下所有文件 ID 与字节大小
        files_map = {}
        ls_proc = subprocess.run(
            [
                rclone_exe,
                "lsjson",
                "--config",
                str(tmp_conf),
                "--files-only",
                "--no-mimetype",
                "--no-modtime",
                f"gdrive:{folder_name}",
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=45,
        )
        if ls_proc.returncode == 0:
            try:
                for item in json.loads(ls_proc.stdout or "[]"):
                    if not isinstance(item, dict):
                        continue
                    name = str(item.get("Name") or "").strip()
                    fid = str(item.get("ID") or "").strip()
                    size = int(item.get("Size") or 0)
                    if name and fid:
                        files_map[name] = {"id": fid, "size": size}
            except Exception:
                files_map = {}

        if about_proc.returncode != 0 and dir_proc.returncode != 0 and ls_proc.returncode != 0:
            err_hint = (about_proc.stderr or dir_proc.stderr or ls_proc.stderr or "").strip().splitlines()
            raise RuntimeError(f"rclone 刷新与目录探测全部失败：{err_hint[-1][:160] if err_hint else '请检查网络与 rclone 授权'}")

        # 4. 读取刷新后的短效 access_token（严禁导出 refresh_token / client_secret）
        cp_refreshed = configparser.ConfigParser(interpolation=None)
        cp_refreshed.read(tmp_conf, encoding="utf-8")
        refreshed_tok = json.loads(cp_refreshed["gdrive"]["token"])
        access_token = str(refreshed_tok.get("access_token") or "").strip()
        expires_at = str(refreshed_tok.get("expiry") or "").strip()
        if not access_token:
            raise RuntimeError("刷新后未能读取到有效的 access_token")
        if need_refresh and (expires_at.startswith("2000-01-01") or _needs_force_refresh(refreshed_tok)):
            raise RuntimeError("rclone 令牌刷新未生效（refresh_token 可能已失效），请重新授权 Google Drive")

    manifest = {
        "schema_version": 1,
        "access_token": access_token,
        "expires_at": expires_at,
        "folder_name": folder_name,
        "folder_id": folder_id,
        "free_bytes": free_bytes,
        "files": files_map,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}")
    fd = os.open(str(tmp_out), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, ensure_ascii=False, indent=2)
    except Exception:
        tmp_out.unlink(missing_ok=True)
        raise
    os.chmod(tmp_out, 0o600)
    os.replace(tmp_out, out_path)
    os.chmod(out_path, 0o600)
    return manifest


def main() -> int:
    if len(sys.argv) < 2:
        print("用法：prepare_drive_token.py <输出json路径> [rclone.conf路径]", file=sys.stderr)
        return 2
    out_path = Path(sys.argv[1])
    conf_path = Path(sys.argv[2]) if len(sys.argv) >= 3 else DEFAULT_RCLONE_CONF
    folder_name = (os.environ.get("DRIVE_MODELS_DIR") or "LLM_Models").strip()
    if not folder_name or "/" in folder_name or "\\" in folder_name or ".." in folder_name:
        folder_name = "LLM_Models"
    try:
        manifest = prepare_drive_api_manifest(out_path, rclone_conf=conf_path, folder_name=folder_name)
    except Exception as exc:
        print(f"预解析云盘直连凭据失败：{exc}", file=sys.stderr)
        return 1
    free_gb = (
        f"{manifest['free_bytes'] / (1024 ** 3):.1f} GiB"
        if isinstance(manifest.get("free_bytes"), int)
        else "未知"
    )
    print(
        f"已生成云盘直连凭据（{folder_name} 文件数={len(manifest['files'])}，剩余空间={free_gb}，零 rclone 入 Colab）",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
