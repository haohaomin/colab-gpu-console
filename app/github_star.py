#!/usr/bin/env python3
"""GitHub 开源项目极简无弹窗 Star 模块（纯标准库）。

核心设计：
1. 公开 Star 总数查询：通过 `GET /repos/{owner}/{repo}` + ETag 零配额缓存拉取，无需登录即可展示；
2. 本机无感极速通道：若宿主机已配置有效 `GITHUB_TOKEN` 或已登录 `gh` CLI（`gh auth status` 通过），
   前端点击 Star 按钮时可 1 下直接后台静默调用 `PUT /user/starred/{owner}/{repo}`（显式 `Content-Length: 0`）；
3. 普通环境零弹窗降级：未检测到本机凭据时，前端直接同步打开 GitHub 仓库页，零验证码、零弹窗打扰；
4. 零敏感令牌落盘：本地 `github-star.json` 仅按 `0600` 原子记录非敏感元数据，绝不保存任何 Token。
"""

import hashlib
import json
import os
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

import updater

ALLOWED_GITHUB_HOSTS = frozenset({"api.github.com", "github.com"})
COUNT_CACHE_TTL_SEC = 600.0
COUNT_FAIL_RETRY_SEC = 60.0
FORCE_COUNT_COOLDOWN_SEC = 10.0
GH_AUTH_CACHE_TTL_SEC = 60.0
ENV_TOKEN_DENY_TTL_SEC = 600.0
GITHUB_API_VERSION = "2022-11-28"
USER_AGENT = "colab-gpu-console-star"


class _SafeGitHubApiRedirectHandler(urllib.request.HTTPRedirectHandler):
    """仅允许跟随 GitHub 官方 HTTPS 443 重定向，跨主机重定向时剥离 Authorization 头。"""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parsed = urllib.parse.urlparse(str(newurl or "").strip())
        host = (parsed.hostname or "").lower()
        try:
            port = parsed.port
        except ValueError:
            port = -1
        if (
            parsed.scheme != "https"
            or host not in ALLOWED_GITHUB_HOSTS
            or port not in (None, 443)
            or parsed.username is not None
            or parsed.password is not None
        ):
            raise urllib.error.HTTPError(
                req.full_url,
                code,
                f"Blocked redirect to untrusted host: {host or 'unknown'}",
                headers,
                fp,
            )
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None:
            old_host = (urllib.parse.urlparse(req.full_url).hostname or "").lower()
            if old_host != host:
                for key in list(new_req.headers.keys()):
                    if key.lower() == "authorization":
                        del new_req.headers[key]
                for key in list(new_req.unredirected_hdrs.keys()):
                    if key.lower() == "authorization":
                        del new_req.unredirected_hdrs[key]
        return new_req


def _now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def resolve_private_dir(private_dir=None):
    """尊重 COLAB_PRIVATE_DIR 环境变量覆盖私有目录。"""
    if private_dir is not None:
        return Path(private_dir)
    raw = (os.environ.get("COLAB_PRIVATE_DIR") or "").strip()
    if raw:
        return Path(raw).expanduser()
    return Path(__file__).resolve().parent.parent / "private"


def get_star_repo():
    """与更新模块共用仓库配置（默认 panda-z519/colab-gpu-console，支持 COLAB_UPDATE_REPO）。"""
    return updater.get_update_repo()


def _write_json_0600(path: Path, payload: dict):
    """锁内按目录 0700、文件 0600 原子写入 JSON，确保不产生半写文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path.parent, 0o700)
    except OSError:
        pass
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}"
    data = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(str(tmp), str(path))
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _build_opener():
    return urllib.request.build_opener(_SafeGitHubApiRedirectHandler())


def _http_json(url, method="GET", headers=None, body=None, timeout=12):
    """执行受控 GitHub HTTPS 请求，返回 (status_code, resp_headers_lower, parsed_json_or_none, raw_text)。"""
    req_headers = {
        "User-Agent": USER_AGENT,
        "Accept": "application/vnd.github+json",
    }
    if headers:
        req_headers.update(headers)
    data = None
    if body is not None:
        if isinstance(body, bytes):
            data = body
        elif isinstance(body, str):
            data = body.encode("utf-8")
        else:
            data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    if method.upper() == "PUT" and data is None and "Content-Length" not in req_headers:
        req.add_header("Content-Length", "0")

    opener = _build_opener()
    try:
        with opener.open(req, timeout=timeout) as resp:
            status = int(getattr(resp, "status", 200) or 200)
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            raw = resp.read(256 * 1024).decode("utf-8", errors="replace")
            parsed = None
            if raw.strip():
                try:
                    parsed = json.loads(raw)
                except ValueError:
                    parsed = None
            return status, hdrs, parsed, raw
    except urllib.error.HTTPError as e:
        try:
            status = int(getattr(e, "code", 500) or 500)
            hdrs = {k.lower(): v for k, v in (e.headers.items() if e.headers else [])}
            try:
                raw = e.read(64 * 1024).decode("utf-8", errors="replace")
            except Exception:
                raw = ""
            parsed = None
            if raw.strip():
                try:
                    parsed = json.loads(raw)
                except ValueError:
                    parsed = None
            return status, hdrs, parsed, raw
        finally:
            try:
                e.close()
            except Exception:
                pass


def _star_repo_with_token(repo, token, timeout=12):
    """使用指定令牌调用 GitHub REST API 给仓库点 Star（带 Content-Length: 0）。"""
    tok = str(token or "").strip()
    if not tok:
        return False, 401, "缺少有效 GitHub 访问令牌"
    owner, name = repo.split("/", 1)
    url = f"https://api.github.com/user/starred/{urllib.parse.quote(owner)}/{urllib.parse.quote(name)}"
    headers = {
        "Authorization": f"Bearer {tok}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": GITHUB_API_VERSION,
        "Content-Length": "0",
    }
    try:
        status, _, parsed, _ = _http_json(url, method="PUT", headers=headers, body=b"", timeout=timeout)
    except urllib.error.URLError as e:
        return False, 502, f"连接 GitHub 失败：{getattr(e, 'reason', e)}"
    except Exception as e:
        return False, 502, f"请求 GitHub 失败：{e}"

    if status == 204:
        return True, 204, "已成功点 Star"
    msg = str(parsed.get("message") or "").strip() if isinstance(parsed, dict) else ""
    if status == 401:
        return False, 401, msg or "GitHub 令牌无效或已过期"
    if status == 403:
        return False, 403, msg or "当前 GitHub 令牌缺少星标写权限"
    if status == 404:
        return False, 404, msg or f"仓库 {repo} 不存在或无权访问"
    return False, status, msg or f"GitHub API 返回异常状态 HTTP {status}"


def _fetch_viewer_login(token, timeout=8):
    """尽力读取当前令牌对应的 GitHub 用户名（失败不影响点 Star 主流程）。"""
    tok = str(token or "").strip()
    if not tok:
        return ""
    headers = {
        "Authorization": f"Bearer {tok}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": GITHUB_API_VERSION,
    }
    try:
        status, _, parsed, _ = _http_json("https://api.github.com/user", method="GET", headers=headers, timeout=timeout)
        if status == 200 and isinstance(parsed, dict):
            return str(parsed.get("login") or "").strip()[:64]
    except Exception:
        pass
    return ""


def _is_gh_cli_disabled():
    return (os.environ.get("COLAB_GITHUB_DISABLE_GH_CLI") or "").strip().lower() in ("1", "true", "yes")


def _probe_gh_cli_logged_in(timeout=4):
    """轻量探测宿主机 gh CLI 是否已安装且处于已登录状态。"""
    if _is_gh_cli_disabled():
        return False
    gh_bin = shutil.which("gh")
    if not gh_bin:
        return False
    try:
        res = subprocess.run(
            [gh_bin, "auth", "status"],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return res.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _try_gh_cli_star(repo, timeout=12):
    """尝试使用宿主机已登录的 gh CLI 直接无感点 Star。"""
    if _is_gh_cli_disabled():
        return False, "", "gh_disabled"
    gh_bin = shutil.which("gh")
    if not gh_bin:
        return False, "", "gh_not_found"
    owner, name = repo.split("/", 1)
    endpoint = f"user/starred/{owner}/{name}"
    try:
        res = subprocess.run(
            [
                gh_bin,
                "api",
                "--method",
                "PUT",
                "-H",
                "Accept: application/vnd.github+json",
                "-H",
                f"X-GitHub-Api-Version: {GITHUB_API_VERSION}",
                endpoint,
            ],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False, "", "gh_exec_failed"

    if res.returncode != 0:
        return False, "", "gh_unauthenticated_or_denied"

    login = ""
    try:
        who = subprocess.run(
            [gh_bin, "api", "user", "--jq", ".login"],
            capture_output=True,
            text=True,
            timeout=6,
            check=False,
        )
        if who.returncode == 0:
            login = (who.stdout or "").strip()[:64]
    except (OSError, subprocess.TimeoutExpired):
        pass
    return True, login, "ok"


class GitHubStarManager:
    """管理开源仓库公开 Star 数缓存与本机无感一键点 Star。"""

    def __init__(self, private_dir=None):
        self.private_dir = resolve_private_dir(private_dir)
        self.state_file = self.private_dir / "github-star.json"
        self._lock = threading.Lock()
        self._state = self._load_state_unlocked()
        self._last_count_mono = 0.0
        self._last_force_mono = 0.0
        self._gh_auth_ok = False
        self._gh_auth_checked_mono = 0.0
        self._denied_env_token_digest = ""
        self._denied_env_token_until_mono = 0.0

    @staticmethod
    def _token_digest(token):
        return hashlib.sha256(str(token).encode("utf-8")).hexdigest()

    def _load_state_unlocked(self):
        base = {
            "repo": get_star_repo(),
            "starred": False,
            "starred_at": "",
            "github_login": "",
            "mode": "",
            "stargazers_count": None,
            "count_etag": "",
            "count_checked_at": "",
        }
        try:
            if self.state_file.is_file():
                raw = json.loads(self.state_file.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    cur_repo = get_star_repo()
                    if str(raw.get("repo") or "").strip().lower() == cur_repo.lower():
                        base["starred"] = bool(raw.get("starred", False))
                        base["starred_at"] = str(raw.get("starred_at") or "")[:40]
                        base["github_login"] = str(raw.get("github_login") or "")[:64]
                        base["mode"] = str(raw.get("mode") or "")[:32]
                        cnt = raw.get("stargazers_count")
                        if isinstance(cnt, int) and cnt >= 0:
                            base["stargazers_count"] = cnt
                        base["count_etag"] = str(raw.get("count_etag") or "")[:120]
                        base["count_checked_at"] = str(raw.get("count_checked_at") or "")[:40]
        except Exception:
            pass
        return base

    def _save_state_unlocked(self):
        payload = {
            "repo": str(self._state.get("repo") or get_star_repo()),
            "starred": bool(self._state.get("starred", False)),
            "starred_at": str(self._state.get("starred_at") or ""),
            "github_login": str(self._state.get("github_login") or ""),
            "mode": str(self._state.get("mode") or ""),
            "stargazers_count": self._state.get("stargazers_count"),
            "count_etag": str(self._state.get("count_etag") or ""),
            "count_checked_at": str(self._state.get("count_checked_at") or ""),
        }
        try:
            _write_json_0600(self.state_file, payload)
        except OSError:
            pass

    def _check_instant_channels(self, force=False):
        env_token = (os.environ.get("GITHUB_TOKEN") or "").strip()
        now_m = time.monotonic()
        with self._lock:
            if env_token:
                digest = self._token_digest(env_token)
                env_denied = bool(
                    self._denied_env_token_digest
                    and digest == self._denied_env_token_digest
                    and now_m < self._denied_env_token_until_mono
                )
                has_env = not env_denied
            else:
                has_env = False
            cached_gh = self._gh_auth_ok
            need_probe = force or self._gh_auth_checked_mono <= 0 or (now_m - self._gh_auth_checked_mono) >= GH_AUTH_CACHE_TTL_SEC
        if _is_gh_cli_disabled():
            has_gh = False
            with self._lock:
                self._gh_auth_ok = False
                self._gh_auth_checked_mono = now_m
        elif need_probe:
            has_gh = _probe_gh_cli_logged_in()
            with self._lock:
                self._gh_auth_ok = has_gh
                self._gh_auth_checked_mono = now_m
        else:
            has_gh = cached_gh
        return has_env, has_gh

    def _refresh_repo_count(self, force=False, allow_network=True):
        """使用 ETag 缓存查询公开仓库 Star 总数（绝不抛异常阻塞前端）。"""
        repo = get_star_repo()
        now_m = time.monotonic()
        with self._lock:
            if self._state.get("repo") != repo:
                self._state["repo"] = repo
                self._state["starred"] = False
                self._state["stargazers_count"] = None
                self._state["count_etag"] = ""
            if not allow_network:
                return
            if not force and self._last_count_mono > 0 and (now_m - self._last_count_mono) < COUNT_CACHE_TTL_SEC:
                return
            if force and self._last_force_mono > 0 and (now_m - self._last_force_mono) < FORCE_COUNT_COOLDOWN_SEC:
                return
            etag = str(self._state.get("count_etag") or "").strip()
            self._last_count_mono = now_m
            if force:
                self._last_force_mono = now_m

        owner, name = repo.split("/", 1)
        url = f"https://api.github.com/repos/{urllib.parse.quote(owner)}/{urllib.parse.quote(name)}"
        headers = {"X-GitHub-Api-Version": GITHUB_API_VERSION}
        if etag:
            headers["If-None-Match"] = etag
        gh_token = (os.environ.get("GITHUB_TOKEN") or "").strip()
        if gh_token:
            headers["Authorization"] = f"Bearer {gh_token}"

        try:
            status, resp_hdrs, parsed, _ = _http_json(url, method="GET", headers=headers, timeout=8)
        except Exception:
            # 网络异常回退为较短重试冷却，避免首次断网后锁死 10 分钟不重试
            with self._lock:
                self._last_count_mono = max(0.0, now_m - (COUNT_CACHE_TTL_SEC - COUNT_FAIL_RETRY_SEC))
            return

        with self._lock:
            if status == 304:
                self._state["count_checked_at"] = _now_str()
                self._save_state_unlocked()
                return
            if status == 200 and isinstance(parsed, dict):
                cnt = parsed.get("stargazers_count")
                if isinstance(cnt, int) and cnt >= 0:
                    self._state["stargazers_count"] = cnt
                new_etag = str(resp_hdrs.get("etag") or "").strip()
                if new_etag:
                    self._state["count_etag"] = new_etag[:120]
                self._state["count_checked_at"] = _now_str()
                self._save_state_unlocked()

    def _record_starred(self, repo, mode, login="", refreshed_count=None):
        with self._lock:
            was_starred = bool(self._state.get("starred"))
            prev_cnt = self._state.get("stargazers_count")
            self._state["repo"] = repo
            self._state["starred"] = True
            self._state["starred_at"] = _now_str()
            if login:
                self._state["github_login"] = str(login)[:64]
            self._state["mode"] = str(mode or "")[:32]
            if isinstance(refreshed_count, int) and refreshed_count >= 0:
                self._state["stargazers_count"] = refreshed_count
            elif isinstance(prev_cnt, int) and not was_starred:
                self._state["stargazers_count"] = prev_cnt + 1
            self._save_state_unlocked()

    def get_status(self, force=False, allow_network=True):
        self._refresh_repo_count(force=force, allow_network=allow_network)
        repo = get_star_repo()
        has_env, has_gh = self._check_instant_channels(force=force)
        with self._lock:
            return {
                "repo": repo,
                "repo_url": f"https://github.com/{repo}",
                "stargazers_count": self._state.get("stargazers_count"),
                "count_checked_at": str(self._state.get("count_checked_at") or ""),
                "starred": bool(self._state.get("starred", False)),
                "starred_at": str(self._state.get("starred_at") or ""),
                "github_login": str(self._state.get("github_login") or ""),
                "mode": str(self._state.get("mode") or ""),
                "has_env_token": has_env,
                "has_gh_cli": has_gh,
                "can_instant_star": bool(has_env or has_gh),
            }

    def instant_star(self):
        """尝试通过本机 GITHUB_TOKEN 或已登录 gh CLI 一步无感点 Star；不可用时告知前端直跳仓库页。"""
        repo = get_star_repo()
        repo_url = f"https://github.com/{repo}"

        env_token = (os.environ.get("GITHUB_TOKEN") or "").strip()
        if env_token:
            ok, st_code, _ = _star_repo_with_token(repo, env_token)
            if ok:
                with self._lock:
                    self._denied_env_token_digest = ""
                    self._denied_env_token_until_mono = 0.0
                login = _fetch_viewer_login(env_token)
                self._record_starred(repo, mode="env_token", login=login)
                self._refresh_repo_count(force=True, allow_network=True)
                who = f"（@{login}）" if login else ""
                return {
                    "ok": True,
                    "status": "starred",
                    "mode": "env_token",
                    "msg": f"已自动点亮 Star ⭐{who}",
                    "star": self.get_status(force=False, allow_network=False),
                }
            if st_code in (401, 403):
                with self._lock:
                    self._denied_env_token_digest = self._token_digest(env_token)
                    self._denied_env_token_until_mono = time.monotonic() + ENV_TOKEN_DENY_TTL_SEC

        gh_ok, gh_login, _ = _try_gh_cli_star(repo)
        if gh_ok:
            self._record_starred(repo, mode="gh_cli", login=gh_login)
            self._refresh_repo_count(force=True, allow_network=True)
            who = f"（@{gh_login}）" if gh_login else ""
            return {
                "ok": True,
                "status": "starred",
                "mode": "gh_cli",
                "msg": f"已自动点亮 Star ⭐{who}",
                "star": self.get_status(force=False, allow_network=False),
            }

        with self._lock:
            self._gh_auth_ok = False
            self._gh_auth_checked_mono = time.monotonic()

        return {
            "ok": True,
            "status": "open_repo",
            "mode": "open_repo",
            "repo_url": repo_url,
            "msg": "已打开 GitHub 仓库页，欢迎顺手点个 Star ⭐",
            "star": self.get_status(force=False, allow_network=False),
        }
