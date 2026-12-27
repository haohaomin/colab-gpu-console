"""Restore NInfer/llama.cpp runtimes and weights on a Colab VM, with optional async Drive backfill.

Anti-abuse architecture (v6.1):
- NEVER invokes the `rclone` binary inside Colab runtimes (Google Colab terminates runtimes
  within 18-60s when `rclone` runs inside a VM).
- Instead, uses native `curl` and Python `urllib.request` directly against Google Drive API v3
  using a short-lived OAuth access_token and file manifest prepared locally by `prepare_drive_token.py`.
"""
import argparse
import fcntl
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Asset:
    name: str
    size: int
    sha256: str
    repo: str = ''
    remote_path: str = ''


SAFE_NAME_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._+-]{0,254}$')
HF_REPO_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,127}$')
DRIVE_ID_RE = re.compile(r'^[A-Za-z0-9_-]{8,128}$')

# Drive metadata, 2026-12-14. Refresh explicitly when changing model or build.
RUNTIME = {
    'g4': Asset('ninfer-runtime-ubuntu2404-cuda13.0-driver580.tar.zst', 1065322581,
                '3a33891e124620811ccc069ddc56bde56c18ebc416f1919afb24da78db611fcb'),
    'a100': Asset('ninfer-all-build-ubuntu2404-cuda13.0-sm80.tar.gz', 783431006,
                  '95ca5d7f5f006ac41352b9c87776dda1863780b74780f56bf8acda4e0a63ee27'),
}
MODELS = {
    'g4': [Asset('qwen4_35b_a3b_uncensored_allowA4.ninfer', 34205650948,
                 'c5b3cd1dabd7f2e57b185aa5a918f9b3c6e1f3b35b175df7161ccc26915e6b5c',
                 'tuolaku/qwen4_35b_a3b_uncensored_allowA4.ninfer')],
    'a100': [Asset('Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-Uncensored-ninfer-v3.ninfer', 17282912512,
                   'bbcb5eb33261278e528545b193057efe8d8e542eda5c921015bea70895c9176a',
                   'WaveCut/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-Uncensored-NInfer-v3'),
             Asset('Qwen4-35B-A3B-ngram-table-BF16-ninfer-v3.ninfer', 40960921600,
                   '2dae82829102881527d4f8401146638d121c784cdbd622dd7661d9a6ae3d5c7b',
                   'WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-v3')],
}
BUILD = {'g4': Path('build/rtx5090-release'), 'a100': Path('build')}
SERVER = Path('apps/ninfer-serve')
MOUNT = Path('/content/drive')
_DRIVE_DIR_NAME = (os.environ.get("DRIVE_MODELS_DIR") or "LLM_Models").strip()
if not _DRIVE_DIR_NAME or "/" in _DRIVE_DIR_NAME or "\\" in _DRIVE_DIR_NAME or ".." in _DRIVE_DIR_NAME:
    _DRIVE_DIR_NAME = "LLM_Models"
DRIVE = MOUNT / 'MyDrive' / _DRIVE_DIR_NAME
FETCH_REPORT = Path('/content/cache-fetch-report.json')
UPLOAD_LOCK = Path('/tmp/colab-drive-upload.lock')
DRIVE_API_CONF = Path('/root/.config/colab-drive/api.json')
DRIVE_API_BASE = 'https://www.googleapis.com/drive/v3'
DRIVE_UPLOAD_BASE = 'https://www.googleapis.com/upload/drive/v3'


def log(stage, name, started, result):
    print(f'CACHE stage={stage} asset={name} result={result} seconds={time.monotonic()-started:.2f}',
          flush=True)


def assert_safe_asset(asset):
    if not asset.name or not SAFE_NAME_RE.fullmatch(asset.name) or '/' in asset.name or '\\' in asset.name:
        raise ValueError(f'unsafe asset name: {asset.name!r}')
    if asset.repo and not HF_REPO_RE.fullmatch(asset.repo):
        raise ValueError(f'unsafe HF repo: {asset.repo!r}')
    rel = (asset.remote_path or asset.name).lstrip('/')
    parts = rel.split('/')
    if not parts or len(parts) > 8 or any(not p or p in ('.', '..') or not SAFE_NAME_RE.fullmatch(p) for p in parts):
        raise ValueError(f'unsafe remote_path: {asset.remote_path!r}')


def safe_child(base: Path, rel: str) -> Path:
    resolved_base = base.resolve()
    target = (resolved_base / rel).resolve()
    if not target.is_relative_to(resolved_base):
        raise ValueError(f'path escape blocked: {rel!r}')
    return target


def valid(path, asset):
    if not path.is_file() or path.is_symlink():
        return False
    actual_size = path.stat().st_size
    if actual_size <= 0:
        return False
    if asset.size > 0 and actual_size != asset.size:
        return False
    if not asset.sha256:
        return True
    start = time.monotonic()
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    ok = digest.hexdigest() == asset.sha256
    log('sha256', asset.name, start, 'ok' if ok else 'mismatch')
    return ok


def load_drive_api_config(conf_path=None):
    """读取本地预解析并上传的短效 Drive API v3 清单与 access_token。"""
    path = Path(conf_path) if conf_path else DRIVE_API_CONF
    try:
        if not path.is_file():
            return None
        data = json.loads(path.read_text(encoding='utf-8'))
        if isinstance(data, dict) and str(data.get('access_token') or '').strip():
            return data
    except OSError:
        return None
    except Exception:
        pass
    return None


def _drive_api_request_json(token: str, url: str, method: str = 'GET', payload=None, timeout: int = 25):
    headers = {'Authorization': f'Bearer {token}', 'Accept': 'application/json'}
    data = None
    if payload is not None:
        data = json.dumps(payload).encode('utf-8')
        headers['Content-Type'] = 'application/json; charset=utf-8'
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode('utf-8', errors='replace')
        return json.loads(raw) if raw.strip() else {}


def _write_auth_header_file(tmp_dir: Path, token: str) -> Path:
    hdr = tmp_dir / '.auth.hdr'
    fd = os.open(str(hdr), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, 'w', encoding='utf-8') as fh:
        fh.write(f'Authorization: Bearer {token}\n')
    os.chmod(hdr, 0o600)
    return hdr


def _escape_drive_q(text: str) -> str:
    return text.replace('\\', '\\\\').replace("'", "\\'")


def drive_api_lookup_file(api_cfg: dict, name: str, prefer_live: bool = False):
    """返回 (file_id, size_int) 或 (None, None)；查询异常返回 (None, -1)。"""
    if not api_cfg:
        return None, None
    files = api_cfg.get('files') if isinstance(api_cfg.get('files'), dict) else {}
    if not prefer_live and name in files and isinstance(files[name], dict):
        fid = str(files[name].get('id') or '').strip()
        sz = int(files[name].get('size') or 0)
        if fid and DRIVE_ID_RE.fullmatch(fid):
            return fid, sz

    token = str(api_cfg.get('access_token') or '').strip()
    folder_id = str(api_cfg.get('folder_id') or '').strip()
    if not token or not folder_id or not DRIVE_ID_RE.fullmatch(folder_id):
        return None, None
    q = f"name = '{_escape_drive_q(name)}' and '{folder_id}' in parents and trashed = false"
    url = f"{DRIVE_API_BASE}/files?{urllib.parse.urlencode({'q': q, 'fields': 'files(id,size)', 'pageSize': '5'})}"
    try:
        res = _drive_api_request_json(token, url, timeout=25)
        items = res.get('files') or []
        if items:
            best = max(items, key=lambda it: int(it.get('size') or 0))
            fid = str(best.get('id') or '').strip()
            sz = int(best.get('size') or 0)
            if fid and DRIVE_ID_RE.fullmatch(fid):
                return fid, sz
        return None, None
    except Exception:
        return None, -1


def drive_api_remote_size(name: str, api_cfg=None):
    """查询 Google Drive LLM_Models/<name> 字节大小；不存在返回 None，查询失败返回 -1。"""
    cfg = api_cfg if api_cfg is not None else load_drive_api_config()
    if not cfg:
        return -1
    _fid, sz = drive_api_lookup_file(cfg, name, prefer_live=True)
    return sz


def drive_api_remote_free_bytes(api_cfg=None):
    """通过 Drive API v3 about 查询云盘剩余可用字节；失败时回退清单缓存值。"""
    cfg = api_cfg if api_cfg is not None else load_drive_api_config()
    if not cfg:
        return None
    token = str(cfg.get('access_token') or '').strip()
    if token:
        try:
            data = _drive_api_request_json(token, f'{DRIVE_API_BASE}/about?fields=storageQuota', timeout=20)
            quota = data.get('storageQuota') if isinstance(data, dict) else None
            if isinstance(quota, dict):
                limit = int(quota.get('limit') or 0)
                usage = int(quota.get('usage') or 0)
                if limit > 0:
                    return max(0, limit - usage)
        except Exception:
            pass
    cached = cfg.get('free_bytes')
    return int(cached) if isinstance(cached, (int, float)) and cached >= 0 else None


def _drive_api_resumable_upload(api_cfg: dict, local_file: Path, final_name: str):
    """零 rclone：使用 Google Drive API v3 Resumable Upload 原子上传并重命名。"""
    token = str(api_cfg.get('access_token') or '').strip()
    folder_id = str(api_cfg.get('folder_id') or '').strip()
    if not token or not folder_id or not DRIVE_ID_RE.fullmatch(folder_id):
        raise RuntimeError('drive_api 缺少有效的 token 或 folder_id')
    if not shutil.which('curl'):
        raise RuntimeError('缺少 curl')

    tmp_remote_name = f'.{final_name}.uploading.{os.getpid()}'
    meta_bytes = json.dumps({'name': tmp_remote_name, 'parents': [folder_id]}).encode('utf-8')
    init_req = urllib.request.Request(
        f'{DRIVE_UPLOAD_BASE}/files?uploadType=resumable',
        data=meta_bytes,
        headers={
            'Authorization': f'Bearer {token}',
            'Content-Type': 'application/json; charset=UTF-8',
            'X-Upload-Content-Type': 'application/octet-stream',
            'X-Upload-Content-Length': str(local_file.stat().st_size),
        },
        method='POST',
    )
    with urllib.request.urlopen(init_req, timeout=30) as resp:
        upload_url = resp.headers.get('Location') or ''
    if not upload_url.startswith('https://www.googleapis.com/upload/drive/v3/files'):
        raise RuntimeError('Drive Resumable Upload 未返回合法上传会话地址')

    uploaded_id = ''
    try:
        with tempfile.TemporaryDirectory() as td:
            hdr_file = _write_auth_header_file(Path(td), token)
            proc = subprocess.run(
                [
                    'curl', '-fsSL', '--connect-timeout', '20',
                    '-X', 'PUT',
                    '-H', f'@{hdr_file}',
                    '-H', 'Content-Type: application/octet-stream',
                    '-T', str(local_file),
                    upload_url,
                ],
                stdin=subprocess.DEVNULL,
                text=True,
                capture_output=True,
                timeout=3600,
            )
            if proc.returncode != 0:
                raise RuntimeError(f'curl upload rc={proc.returncode}')
            res = json.loads(proc.stdout or '{}')
            uploaded_id = str(res.get('id') or '').strip()
            if not uploaded_id or not DRIVE_ID_RE.fullmatch(uploaded_id):
                raise RuntimeError('Drive 上传响应缺少文件 ID')

        _drive_api_request_json(
            token,
            f'{DRIVE_API_BASE}/files/{uploaded_id}',
            method='PATCH',
            payload={'name': final_name},
            timeout=60,
        )
    except Exception:
        if uploaded_id and DRIVE_ID_RE.fullmatch(uploaded_id):
            try:
                req = urllib.request.Request(
                    f'{DRIVE_API_BASE}/files/{uploaded_id}',
                    headers={'Authorization': f'Bearer {token}'},
                    method='DELETE',
                )
                urllib.request.urlopen(req, timeout=20).read()
            except Exception:
                pass
        raise


def _hf_download_cmd(asset, tmp_dir, candidate):
    remote_rel = (asset.remote_path or asset.name).lstrip('/')
    out_file = safe_child(Path(tmp_dir), remote_rel)
    if shutil.which('hf'):
        return ['hf', 'download', '--local-dir', tmp_dir, '--', asset.repo, remote_rel], out_file
    encoded_path = '/'.join(urllib.parse.quote(p, safe='') for p in remote_rel.split('/'))
    url = f'https://huggingface.co/{asset.repo}/resolve/main/{encoded_path}'
    return ['curl', '-fL', '--retry', '3', '--retry-delay', '5', '-o', str(candidate), '--', url], candidate


def fetch_with_source(asset, folder, drive, api_cfg=None):
    assert_safe_asset(asset)
    folder.mkdir(parents=True, exist_ok=True)
    target = safe_child(folder, asset.name)
    start = time.monotonic()
    if valid(target, asset):
        log('local', asset.name, start, 'hit')
        return target, 'local'

    cfg = api_cfg if api_cfg is not None else load_drive_api_config()
    drive_api_ready = bool(cfg and shutil.which('curl'))
    print(
        f'CACHE source_plan asset={asset.name} drive={"yes" if drive else "no"} '
        f'drive_api={"yes" if drive_api_ready else "no"}',
        flush=True,
    )
    for source in ('drive', 'drive_api', 'hf'):
        if (source == 'drive' and not drive) or \
           (source == 'drive_api' and not drive_api_ready) or \
           (source == 'hf' and not asset.repo):
            continue
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            tmp_path = Path(tmp)
            candidate = safe_child(tmp_path, asset.name)
            if source == 'drive':
                src_path = safe_child(drive, asset.name)
                if not src_path.is_file():
                    continue
                if asset.size > 0 and src_path.stat().st_size != asset.size:
                    log('drive', asset.name, time.monotonic(), 'size-mismatch-skip')
                    continue
                cmd = ['cp', '--', str(src_path), str(candidate)]
                out_file = candidate
            elif source == 'drive_api':
                fid, remote_sz = drive_api_lookup_file(cfg, asset.name)
                if not fid:
                    continue
                if asset.size > 0 and isinstance(remote_sz, int) and remote_sz >= 0 and remote_sz != asset.size:
                    log('drive_api', asset.name, time.monotonic(), 'size-mismatch-skip')
                    continue
                hdr_file = _write_auth_header_file(tmp_path, str(cfg['access_token']))
                dl_url = f'{DRIVE_API_BASE}/files/{fid}?alt=media&acknowledgeAbuse=true'
                cmd = [
                    'curl', '-sSL',
                    '--connect-timeout', '20',
                    '--speed-limit', '10240', '--speed-time', '60',
                    '-H', f'@{hdr_file}',
                    '-o', str(candidate),
                    '-w', '%{http_code}',
                    '--', dl_url,
                ]
                out_file = candidate
            else:
                cmd, out_file = _hf_download_cmd(asset, tmp, candidate)
            start = time.monotonic()
            try:
                if source == 'drive_api':
                    dl_ok = False
                    last_err = 'error'
                    for attempt_idx in range(10):
                        if candidate.exists():
                            candidate.unlink(missing_ok=True)
                        proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, text=True, capture_output=True, timeout=1800)
                        http_code = (proc.stdout or '').strip()
                        if proc.returncode == 0 and http_code in ('200', '206'):
                            dl_ok = True
                            break
                        reason_tag = ''
                        if candidate.is_file() and candidate.stat().st_size <= 16384:
                            try:
                                body_txt = candidate.read_text(encoding='utf-8', errors='replace')
                                err_json = json.loads(body_txt)
                                errs = ((err_json.get('error') or {}).get('errors') or [])
                                if errs and isinstance(errs[0], dict):
                                    reason_tag = str(errs[0].get('reason') or '')
                                if not reason_tag:
                                    reason_tag = str((err_json.get('error') or {}).get('message') or '')[:80]
                            except Exception:
                                reason_tag = ''
                        err_stderr = ' '.join((proc.stderr or '').split())[:120]
                        err_stderr = re.sub(r'Bearer\s+\S+', 'Bearer <REDACTED>', err_stderr, flags=re.I)
                        last_err = f'http={http_code or "-"}:rc={proc.returncode}:{reason_tag or err_stderr or "error"}'
                        retryable = (
                            http_code in ('429', '500', '502', '503', '504')
                            or (http_code == '403' and any(
                                k in (reason_tag or '').lower()
                                for k in ('ratelimit', 'backend', 'quota', '')
                            ) and 'downloadquotaexceeded' not in (reason_tag or '').lower())
                            or proc.returncode in (18, 28, 35, 52, 56)
                        )
                        if not retryable or attempt_idx >= 9:
                            break
                        base_wait = min(20.0, 2.0 * (2 ** min(attempt_idx, 4)))
                        backoff = round(base_wait * random.uniform(0.75, 1.3), 1)
                        log(source, asset.name, start, f'retry{attempt_idx + 1}-{last_err}-sleep{backoff}s')
                        time.sleep(backoff)
                    if not dl_ok:
                        log(source, asset.name, start, last_err)
                        continue
                else:
                    subprocess.run(cmd, check=True, timeout=3600 if source == 'hf' else 600)
            except (OSError, subprocess.SubprocessError) as exc:
                log(source, asset.name, start, type(exc).__name__)
                continue
            log(source, asset.name, start, 'downloaded')
            if valid(out_file, asset):
                out_file.replace(target)
                return target, source
            log(source, asset.name, start, 'invalid')
    raise RuntimeError(f'no verified copy of {asset.name}')


def fetch(asset, folder, drive, api_cfg=None):
    target, _ = fetch_with_source(asset, folder, drive, api_cfg=api_cfg)
    return target


def publish(source, folder, asset):
    assert_safe_asset(asset)
    target = safe_child(folder, asset.name)
    if target.exists():
        if valid(target, asset):
            return
        raise FileExistsError(f'conflicting Drive file: {target.name}')
    if not valid(source, asset):
        raise ValueError(f'unverified local file: {source.name}')
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        staged = safe_child(Path(tmp), asset.name)
        shutil.copyfile(source, staged)
        if not valid(staged, asset):
            raise ValueError(f'incomplete Drive write: {asset.name}')
        if target.exists():
            raise FileExistsError(target.name)
        staged.rename(target)


def upload_missing_to_drive(root, spec_path, drive, report_path=None, drive_api_path=None):
    """推理服务健康上线后，加 flock 互斥锁通过原生 Drive API v3（零 rclone）后台原子回传新模型。"""
    spec = json.loads(Path(spec_path).read_text(encoding='utf-8'))
    if not spec.get('auto_cache_drive', True):
        return 0

    rep_file = Path(report_path) if report_path else FETCH_REPORT
    report = {}
    if rep_file.is_file():
        try:
            report = json.loads(rep_file.read_text(encoding='utf-8'))
        except Exception:
            report = {}

    api_cfg = load_drive_api_config(drive_api_path)
    drive_api_ready = bool(api_cfg and api_cfg.get('folder_id') and shutil.which('curl'))
    if not drive and not drive_api_ready:
        print('CACHE stage=upload asset=all result=skipped-no-drive seconds=0.00', flush=True)
        return 0

    with open(UPLOAD_LOCK, 'a+', encoding='utf-8') as lf:
        try:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print('CACHE stage=upload asset=all result=skipped-locked seconds=0.00', flush=True)
            return 0
        try:
            for raw in spec.get('assets') or []:
                name = str(raw.get('name') or '')
                if not name:
                    continue
                src_kind = report.get(name, '')
                if src_kind in ('drive', 'drive_api', 'rclone'):
                    continue
                asset = Asset(
                    name=name,
                    size=int(raw.get('size') or 0),
                    sha256=str(raw.get('sha256') or ''),
                    repo=str(raw.get('repo') or ''),
                    remote_path=str(raw.get('remote_path') or name),
                )
                assert_safe_asset(asset)
                local_file = safe_child(root / 'models', name)
                if not valid(local_file, asset):
                    continue
                expected_size = asset.size or local_file.stat().st_size
                start = time.monotonic()
                if drive_api_ready:
                    remote_sz = drive_api_remote_size(name, api_cfg=api_cfg)
                    if remote_sz == -1:
                        time.sleep(3)
                        remote_sz = drive_api_remote_size(name, api_cfg=api_cfg)
                    if remote_sz == -1:
                        log('upload', name, start, 'skipped-probe-error')
                        continue
                    if remote_sz is not None and remote_sz == expected_size:
                        log('upload', name, start, 'skipped-exists')
                        continue
                    free_bytes = drive_api_remote_free_bytes(api_cfg=api_cfg)
                    if free_bytes is not None and free_bytes < expected_size + 256 * 1024 * 1024:
                        log('upload', name, start, 'skipped-quota-full')
                        continue
                    try:
                        _drive_api_resumable_upload(api_cfg, local_file, name)
                        log('upload', name, start, 'ok')
                    except Exception as exc:
                        log('upload', name, start, f'warn-{type(exc).__name__}')
                elif drive:
                    try:
                        drive.mkdir(parents=True, exist_ok=True)
                        target = safe_child(drive, name)
                        if target.exists() and target.stat().st_size == expected_size:
                            log('upload', name, start, 'skipped-exists')
                            continue
                        if target.exists() and not valid(target, asset):
                            target.unlink()
                        publish(local_file, drive, asset)
                        log('upload', name, start, 'ok')
                    except Exception as exc:
                        log('upload', name, start, f'warn-{type(exc).__name__}')
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
    return 0


def backup_a100(root, drive):
    if not drive:
        raise RuntimeError('Drive is not mounted')
    drive.mkdir(exist_ok=True)
    asset = RUNTIME['a100']
    if (drive / asset.name).exists():
        if not valid(drive / asset.name, asset):
            raise FileExistsError(asset.name)
    else:
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            packed = Path(tmp) / asset.name
            subprocess.run(['tar', '-czf', str(packed), '-C', str(root / 'ninfer-all'), 'build'], check=True)
            digest = hashlib.sha256()
            with packed.open('rb') as stream:
                for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                    digest.update(block)
            new = Asset(asset.name, packed.stat().st_size, digest.hexdigest())
            publish(packed, drive, new)
            print('Update the pinned build before restoring:', new, flush=True)
    for weight in MODELS['a100']:
        publish(root / 'models' / weight.name, drive, weight)


def unpack(archive, dest, gpu):
    start = time.monotonic()
    dest.mkdir(parents=True, exist_ok=True)
    final = dest / BUILD[gpu]
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        stage = Path(tmp)
        if gpu == 'g4':
            with subprocess.Popen(['zstd', '-dc', str(archive)], stdout=subprocess.PIPE) as zstd:
                subprocess.run(['tar', '-xf', '-', '-C', tmp], stdin=zstd.stdout, check=True)
                if zstd.wait():
                    raise ValueError('invalid zstd archive')
        else:
            subprocess.run(['tar', '-xzf', str(archive), '-C', tmp], check=True)
        build = stage / BUILD[gpu]
        binary = build / SERVER
        if not binary.is_file() or not os.access(binary, os.X_OK):
            raise ValueError(f'missing executable {BUILD[gpu] / SERVER}')
        final.parent.mkdir(parents=True, exist_ok=True)
        old = stage / 'previous'
        if final.exists():
            final.rename(old)
        try:
            build.rename(final)
        except OSError:
            if old.exists():
                old.rename(final)
            raise
    log('unpack', archive.name, start, 'ok')


def runtime(root, gpu, drive, api_cfg=None):
    dest = root / ('ninfer' if gpu == 'g4' else 'ninfer-all')
    binary = dest / BUILD[gpu] / SERVER
    start = time.monotonic()
    if binary.is_file() and os.access(binary, os.X_OK):
        log('runtime', gpu, start, 'local')
        return True
    try:
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            archive = fetch(RUNTIME[gpu], Path(tmp), drive, api_cfg=api_cfg)
            unpack(archive, dest, gpu)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        log('runtime', gpu, start, f'fallback-{type(exc).__name__}')
        return False
    return True


def restore(root, gpu, drive):
    start = time.monotonic()
    api_cfg = load_drive_api_config()
    with ThreadPoolExecutor(max_workers=2) as pool:
        build = pool.submit(runtime, root, gpu, drive, api_cfg)
        weights = [pool.submit(fetch, asset, root / 'models', drive, api_cfg) for asset in MODELS[gpu]]
        for weight in weights:
            weight.result()
        ready = build.result()
    log('total', gpu, start, 'ready' if ready else 'compile-required')
    return ready


def restore_from_spec(root, spec_path, drive):
    """按 deploy-spec.json 动态恢复运行时与指定模型权重，并记录每件资产来源。"""
    spec = json.loads(Path(spec_path).read_text(encoding='utf-8'))
    engine = spec.get('engine') or 'ninfer'
    assets = [
        Asset(
            name=str(a['name']),
            size=int(a.get('size') or 0),
            sha256=str(a.get('sha256') or ''),
            repo=str(a.get('repo') or ''),
            remote_path=str(a.get('remote_path') or a['name']),
        )
        for a in (spec.get('assets') or [])
        if a.get('name')
    ]
    if not assets:
        raise RuntimeError('deploy-spec.json 缺少模型资产定义')
    for a in assets:
        assert_safe_asset(a)

    start = time.monotonic()
    sources = {}
    runtime_ready = True
    api_cfg = load_drive_api_config()
    with ThreadPoolExecutor(max_workers=2) as pool:
        build_future = None
        if engine == 'ninfer':
            build_future = pool.submit(runtime, root, 'g4', drive, api_cfg)
        elif engine == 'ninfer-all':
            build_future = pool.submit(runtime, root, 'a100', drive, api_cfg)

        weight_futures = [
            (asset.name, pool.submit(fetch_with_source, asset, root / 'models', drive, api_cfg))
            for asset in assets
        ]
        for aname, fut in weight_futures:
            _, src = fut.result()
            sources[aname] = src
        if build_future is not None:
            runtime_ready = build_future.result()

    try:
        FETCH_REPORT.write_text(json.dumps(sources, ensure_ascii=False, indent=2), encoding='utf-8')
    except OSError:
        pass
    log('total', engine, start, 'ready' if runtime_ready else 'compile-required')
    return runtime_ready


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('gpu', nargs='?', choices=RUNTIME)
    parser.add_argument('--backup', action='store_true')
    parser.add_argument('--spec', default='')
    parser.add_argument('--upload-missing', dest='upload_missing', default='')
    parser.add_argument('--report', default='')
    parser.add_argument('--drive-api', dest='drive_api', default='')
    args = parser.parse_args()
    drive = DRIVE if MOUNT.is_mount() and DRIVE.parent.is_dir() else None

    if args.upload_missing:
        raise SystemExit(upload_missing_to_drive(
            Path('/content'),
            args.upload_missing,
            drive,
            report_path=args.report or None,
            drive_api_path=args.drive_api or None,
        ))
    if args.spec:
        raise SystemExit(0 if restore_from_spec(Path('/content'), args.spec, drive) else 10)
    if not args.gpu:
        parser.error('请指定 gpu (g4/a100) 或 --spec / --upload-missing')
    if args.backup:
        if args.gpu != 'a100':
            parser.error('only a100 supports backup')
        backup_a100(Path('/content'), drive)
        print('A100 backup verified', flush=True)
        raise SystemExit(0)
    raise SystemExit(0 if restore(Path('/content'), args.gpu, drive) else 10)
