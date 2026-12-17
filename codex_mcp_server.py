# FastMCP server wrapping Codex and Lite Codex CLI tools.
# Designed to be launched as a Slurm job on behalf of a user and registered
# with the JLab LQCD MCP proxy server.
#
# Features:
#   - Stateful in-memory configuration & session caching across tool invocations.
#   - Generic extra_env dictionary to pass provider secrets and endpoints
#     (e.g., LITELLM_*, OPENAI_*, OPENROUTER_*) in memory without exposing them
#     to sbatch, sacct, or Slurm logs.
#   - Simple workflow: slurm_codex_configure / slurm_codex_start -> slurm_codex_run (multi-turn) -> slurm_codex_status / slurm_codex_cancel.
#   - File retrieval workflow: slurm_codex_list_files -> slurm_codex_read_file (small text/code) or
#     slurm_codex_prepare_download -> streaming HTTP GET /mcp/download/{token} (large/binary/directories).

import argparse
import asyncio
import atexit
import base64
import fnmatch
import hashlib
import json
import mimetypes
import os
import re
import secrets
import shlex
import shutil
import tarfile
import tempfile
import time
import tomllib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Union
from urllib.parse import urlparse

import uvicorn
from fastmcp import Context, FastMCP
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse

from lqcd_logger import lqcd_logger
from server_util import get_hostname_and_ip_address, register_mcp_slurm_server

# Default max seconds slurm_codex_start/slurm_codex_run will wait before returning
# control to the caller while letting Codex continue in the background.
DEFAULT_WAIT_TIMEOUT: float = float(os.getenv("CODEX_RUN_WAIT_TIMEOUT", "30"))
BRIDGE_TOKEN_HEADER: str = "X-JLab-Bridge-Token"

# File transfer configuration defaults
DEFAULT_READ_MAX_BYTES: int = int(os.getenv("CODEX_FILE_READ_MAX_BYTES", str(128 * 1024)))
MAX_READ_BYTES_CAP: int = 5 * 1024 * 1024  # 5 MiB hard cap per MCP read call
ENABLE_HTTP_DOWNLOAD: bool = (
    os.getenv("CODEX_ENABLE_HTTP_DOWNLOAD", "false").lower() == "true"
)
DEFAULT_DOWNLOAD_TTL: int = int(os.getenv("CODEX_DOWNLOAD_TTL", "600"))  # 10 minutes
MAX_DOWNLOAD_TTL: int = 3600  # 1 hour max
DEFAULT_MAX_DOWNLOAD_BYTES: int = int(
    os.getenv("CODEX_MAX_DOWNLOAD_BYTES", str(2 * 1024 * 1024 * 1024))
)  # 2 GiB safety limit (0 = unlimited)
DOWNLOAD_CHUNK_SIZE: int = 64 * 1024  # 64 KiB streaming chunks
STRICT_WORKDIR: bool = os.getenv("CODEX_STRICT_WORKDIR", "false").lower() == "true"

# Initialize FastMCP Server
codex_mcp = FastMCP("LQCD Codex Slurm Server")


def normalize_extra_env(extra_env: Any) -> dict[str, str]:
    """Parse extra_env whether passed as a dict, JSON string, or KEY=VAL lines."""
    if not extra_env:
        return {}
    if isinstance(extra_env, dict):
        return {str(k): str(v) for k, v in extra_env.items()}
    if isinstance(extra_env, str):
        text = extra_env.strip()
        if not text:
            return {}
        # Try JSON first
        if (text.startswith("{") and text.endswith("}")) or (text.startswith("[") and text.endswith("]")):
            try:
                parsed = json.loads(text)
                if isinstance(parsed, dict):
                    return {str(k): str(v) for k, v in parsed.items()}
            except Exception:
                pass
        # Fallback: parse KEY=VAL (delimited by newline, semicolon, or comma)
        env_map = {}
        delimiter = "\n" if "\n" in text else (";" if ";" in text else ",")
        for line in text.split(delimiter):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" in line:
                k, v = line.split("=", 1)
                env_map[k.strip()] = v.strip().strip("'\"")
        return env_map
    return {}


# ===========================================================================
# Stateful Session & Configuration Cache
# ===========================================================================
@dataclass
class DownloadTokenEntry:
    """Metadata for a staged file or archive available via one-time/short-lived HTTP download."""

    token: str
    file_path: Path
    filename: str
    media_type: str
    size_bytes: int
    sha256: str
    source_paths: list[str]
    is_temp_archive: bool
    created_at: float
    expires_at: float
    max_downloads: int = 1
    downloads_used: int = 0
    in_flight: int = 0


def _cleanup_temp_archive(file_path: Path) -> None:
    """Remove a temporary archive file and its staging parent directory if empty."""
    try:
        if file_path.exists():
            file_path.unlink()
    except OSError:
        pass
    try:
        parent = file_path.parent
        if parent.name.startswith("codex_dl_") and parent.is_dir():
            parent.rmdir()
    except OSError:
        pass


@dataclass
class CodexState:
    """In-memory cache for user configuration and active session context."""

    cli_command: str = "lite codex"
    profile: Optional[str] = None
    workdir: Optional[str] = None
    model: Optional[str] = None
    config_overrides: list[str] = field(default_factory=list)
    extra_env: dict[str, str] = field(default_factory=dict)
    current_session_id: Optional[str] = None
    active_process: Optional[asyncio.subprocess.Process] = None
    active_task: Optional[asyncio.Task] = None
    task_status: str = "idle"  # idle | running | completed | failed | cancelled
    task_started_at: Optional[float] = None
    task_finished_at: Optional[float] = None
    task_prompt: Optional[str] = None
    live_messages: list[str] = field(default_factory=list)
    live_events_count: int = 0
    last_result: Optional[dict[str, Any]] = None
    proxy_url: Optional[str] = None
    mcp_name: Optional[str] = None
    listen_port: int = 8080
    bridge_token: Optional[str] = None
    download_tokens: dict[str, DownloadTokenEntry] = field(default_factory=dict)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    def is_task_running(self) -> bool:
        """Return True if a background Codex task or subprocess is currently active."""
        if self.active_task is not None and not self.active_task.done():
            return True
        if self.active_process is not None and self.active_process.returncode is None:
            return True
        return False

    async def update_config(
        self,
        cli_command: Optional[str] = None,
        profile: Optional[str] = None,
        workdir: Optional[str] = None,
        model: Optional[str] = None,
        config_overrides: Optional[list[str]] = None,
        extra_env: Optional[Union[dict[str, str], str]] = None,
        session_id: Optional[str] = None,
        proxy_url: Optional[str] = None,
    ):
        async with self._lock:
            if cli_command is not None:
                self.cli_command = cli_command
            if profile is not None:
                self.profile = profile
            if workdir is not None:
                self.workdir = workdir
            if model is not None:
                self.model = model
            if config_overrides is not None:
                self.config_overrides = config_overrides
            if session_id is not None:
                self.current_session_id = session_id or None
            if proxy_url is not None:
                self.proxy_url = proxy_url
            if extra_env is not None:
                parsed_env = normalize_extra_env(extra_env)
                if parsed_env:
                    self.extra_env.update(parsed_env)

    async def set_active_process(
        self,
        proc: Optional[asyncio.subprocess.Process],
        session_id: Optional[str] = None,
    ):
        async with self._lock:
            self.active_process = proc
            if session_id:
                self.current_session_id = session_id

    async def cancel_active(self, reset_session: bool = False) -> bool:
        async with self._lock:
            proc = self.active_process
            task = self.active_task
            if reset_session:
                self.current_session_id = None

        cancelled = False
        if proc and proc.returncode is None:
            lqcd_logger.info(f"Terminating active Codex process (pid={proc.pid})")
            proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=3.0)
            except asyncio.TimeoutError:
                proc.kill()
            cancelled = True

        if task and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
            cancelled = True

        if cancelled:
            async with self._lock:
                self.active_process = None
                self.active_task = None
                self.task_status = "cancelled"
                self.task_finished_at = time.monotonic()

        return cancelled

    async def get_summary(self) -> dict[str, Any]:
        async with self._lock:
            is_running = self.is_task_running()
            configured_env_keys = list(self.extra_env.keys())
            elapsed: Optional[float] = None
            if self.task_started_at is not None:
                end_time = (
                    time.monotonic()
                    if is_running or self.task_finished_at is None
                    else self.task_finished_at
                )
                elapsed = round(max(0.0, end_time - self.task_started_at), 2)

            summary: dict[str, Any] = {
                "cli_command": self.cli_command,
                "current_session_id": self.current_session_id,
                "is_running": is_running,
                "task_status": "running" if is_running else self.task_status,
                "elapsed_seconds": elapsed,
                "events_count": self.live_events_count,
                "profile": self.profile,
                "model": self.model,
                "workdir": self.workdir or os.getcwd(),
                "proxy_url": self.proxy_url,
                "mcp_name": self.mcp_name,
                "has_bridge_token": bool(self.bridge_token),
                "config_overrides": self.config_overrides,
                "configured_env_vars": configured_env_keys,
                "staged_downloads_count": len(self.download_tokens),
            }

            if is_running:
                summary["partial_output"] = "\n".join(
                    [m for m in self.live_messages if m]
                ).strip()
                summary["message"] = (
                    f"Codex is still running on the remote Slurm node (session_id={self.current_session_id}, "
                    f"elapsed={elapsed}s). Call 'slurm_codex_status' again later to retrieve the final output."
                )
            elif self.last_result is not None:
                summary["last_result"] = self.last_result
                summary["output"] = self.last_result.get("output", "")
                summary["returncode"] = self.last_result.get("returncode")
                summary["success"] = self.last_result.get("success")
                summary["stderr"] = self.last_result.get("stderr")
                if self.task_status == "completed":
                    summary["message"] = "Last Codex task completed successfully."
                elif self.task_status == "failed":
                    summary["message"] = "Last Codex task finished with an error."
                elif self.task_status == "cancelled":
                    summary["message"] = "Last Codex task was cancelled."

            return summary


# Global state singleton for this server instance
state = CodexState()


def _cleanup_all_staged_downloads() -> None:
    """Best-effort cleanup of any remaining temporary download archives on exit."""
    for entry in list(state.download_tokens.values()):
        if entry.is_temp_archive:
            _cleanup_temp_archive(entry.file_path)
    state.download_tokens.clear()


atexit.register(_cleanup_all_staged_downloads)


def _purge_expired_downloads_unlocked(now: Optional[float] = None) -> None:
    """Remove expired or exhausted download entries that have no active transfers. Caller must hold state._lock."""
    current = time.time() if now is None else now
    to_remove: list[str] = []
    for tok, entry in state.download_tokens.items():
        if entry.in_flight > 0:
            continue
        if current >= entry.expires_at or entry.downloads_used >= entry.max_downloads:
            to_remove.append(tok)
    for tok in to_remove:
        entry = state.download_tokens.pop(tok, None)
        if entry and entry.is_temp_archive:
            _cleanup_temp_archive(entry.file_path)


def _sanitize_filename(name: str, fallback: str = "download") -> str:
    """Return a safe filename suitable for Content-Disposition headers."""
    base = Path(name).name.strip()
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")
    return safe or fallback


# Hard deny-list of sensitive credential, key, history, and system paths that
# slurm_codex_read_file / slurm_codex_list_files will NEVER access (even when
# allow_outside_workdir=True or via symlinks).
_DENIED_PATH_COMPONENTS: frozenset[str] = frozenset(
    {
        ".ssh",
        ".gnupg",
        ".aws",
        ".kube",
        ".globus",
        ".globusonline",
        ".docker",
        ".codex",
        ".litellm",
    }
)

_DENIED_RELATIVE_SUBPATHS: tuple[tuple[str, ...], ...] = (
    (".config", "gh"),
    (".config", "gcloud"),
    (".config", "codex"),
    (".local", "share", "keyrings"),
)

_DENIED_FILENAMES: frozenset[str] = frozenset(
    {
        ".netrc",
        ".git-credentials",
        ".pgpass",
        ".my.cnf",
        ".npmrc",
        ".pypirc",
        ".vault-token",
        ".k5login",
        ".xauthority",
        ".bash_history",
        ".zsh_history",
        ".history",
        ".python_history",
        ".mysql_history",
        ".server_env",
        ".server_env.prod",
        ".server_env.test",
        "privkey.pem",
        "id_rsa",
        "id_ed25519",
        "id_ecdsa",
        "id_dsa",
        "munge.key",
        "jwt_hs256.key",
        "slurmdbd.conf",
        "shadow",
        "gshadow",
        "sudoers",
    }
)

_DENIED_FILENAME_PREFIXES: tuple[str, ...] = (
    "krb5cc_",
    "lqcd_oidc_settings_",
    "jlab_iri_mcp_proxy_secrets",
)

_DENIED_SYSTEM_PREFIXES: tuple[Path, ...] = tuple(
    Path(p).resolve()
    for p in (
        "/proc",
        "/sys",
        "/root",
        "/etc/shadow",
        "/etc/gshadow",
        "/etc/sudoers",
        "/etc/sudoers.d",
        "/etc/munge",
        "/usr/local/lqcd_proxy",
        "/run/credentials",
        "/etc/credstore.encrypted",
    )
)


def _is_denied_sensitive_path(resolved: Path) -> Optional[str]:
    """Return a reason string if `resolved` matches the sensitive-file deny-list, else None."""
    # 1. Protected system / proxy prefixes
    for sys_prefix in _DENIED_SYSTEM_PREFIXES:
        if resolved == sys_prefix or sys_prefix in resolved.parents:
            return f"protected system/proxy path '{sys_prefix}'"

    parts_lower = tuple(p.lower() for p in resolved.parts)

    # 2. Sensitive credential directories anywhere in the path
    for comp in parts_lower:
        if comp in _DENIED_PATH_COMPONENTS:
            return f"sensitive credential directory '{comp}'"

    # 3. Multi-component sensitive subpaths (e.g. .config/gh, .local/share/keyrings)
    for sub in _DENIED_RELATIVE_SUBPATHS:
        n = len(sub)
        for i in range(len(parts_lower) - n + 1):
            if parts_lower[i : i + n] == sub:
                return f"sensitive credential directory '{'/'.join(sub)}'"

    # 4. Sensitive filenames & prefixes
    name_lower = resolved.name.lower()
    if name_lower in _DENIED_FILENAMES:
        return f"sensitive credential/history file '{resolved.name}'"
    for prefix in _DENIED_FILENAME_PREFIXES:
        if name_lower.startswith(prefix):
            return f"sensitive credential file matching '{prefix}*'"

    return None


def _resolve_remote_path(
    path: str, allow_outside_workdir: bool = False
) -> tuple[Path, Path]:
    """
    Resolve a user-supplied remote path relative to active workdir and enforce containment
    unless allow_outside_workdir=True (and CODEX_STRICT_WORKDIR is not enabled).
    Always blocks sensitive credential, key, history, and protected system paths.
    """
    base_dir = Path(state.workdir or os.getcwd()).resolve()
    raw_str = (path or ".").strip() or "."
    raw_path = Path(raw_str).expanduser()
    resolved = (base_dir / raw_path).resolve() if not raw_path.is_absolute() else raw_path.resolve()

    deny_reason = _is_denied_sensitive_path(resolved)
    if deny_reason is not None:
        lqcd_logger.warning(
            f"SECURITY ALERT: Blocked Codex file access to '{resolved}' ({deny_reason})."
        )
        raise PermissionError(
            f"Access denied: '{resolved}' is blocked by the sensitive-file deny-list ({deny_reason})."
        )

    is_within = resolved == base_dir or base_dir in resolved.parents
    if not is_within:
        if STRICT_WORKDIR:
            raise PermissionError(
                f"Path '{resolved}' is outside active workdir '{base_dir}', and CODEX_STRICT_WORKDIR=true."
            )
        if not allow_outside_workdir:
            raise PermissionError(
                f"Path '{resolved}' is outside active workdir '{base_dir}'. "
                "Pass allow_outside_workdir=True if you intentionally want to access files outside workdir."
            )
    return resolved, base_dir


def _relative_display_path(target: Path, base_dir: Path) -> str:
    """Return path relative to base_dir when possible, otherwise absolute POSIX path."""
    try:
        return str(target.relative_to(base_dir))
    except ValueError:
        return str(target)


def _sha256_file(file_path: Path) -> tuple[int, str]:
    """Compute (size_bytes, sha256_hex) for a file on disk."""
    hasher = hashlib.sha256()
    total = 0
    with open(file_path, "rb") as f:
        while True:
            chunk = f.read(DOWNLOAD_CHUNK_SIZE)
            if not chunk:
                break
            total += len(chunk)
            hasher.update(chunk)
    return total, hasher.hexdigest()


def _normalize_path_list(paths: Union[str, list[str]]) -> list[str]:
    """Normalize paths parameter passed as a single string, JSON list string, or list of strings."""
    if isinstance(paths, list):
        return [str(p).strip() for p in paths if str(p).strip()]
    if isinstance(paths, str):
        text = paths.strip()
        if not text:
            return []
        if text.startswith("[") and text.endswith("]"):
            try:
                parsed = json.loads(text)
                if isinstance(parsed, list):
                    return [str(p).strip() for p in parsed if str(p).strip()]
            except Exception:
                pass
        return [text]
    return []


def _list_files_sync(
    target_dir: Path,
    base_dir: Path,
    pattern: str,
    recursive: bool,
    include_hidden: bool,
    max_entries: int,
    sort_by: str,
) -> dict[str, Any]:
    """Synchronous filesystem listing helper run in a worker thread."""
    entries: list[dict[str, Any]] = []
    truncated = False

    def _make_entry(p: Path) -> Optional[dict[str, Any]]:
        try:
            if _is_denied_sensitive_path(p.resolve()) is not None:
                return None
            st = p.lstat()
        except OSError:
            return None
        if p.is_symlink():
            kind = "symlink"
        elif p.is_dir():
            kind = "dir"
        else:
            kind = "file"
        return {
            "path": str(p),
            "relative_path": _relative_display_path(p, base_dir),
            "name": p.name,
            "type": kind,
            "size_bytes": st.st_size if kind != "dir" else None,
            "mtime": st.st_mtime,
            "mtime_iso": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat(),
        }

    if target_dir.is_file():
        item = _make_entry(target_dir)
        if item:
            entries.append(item)
    elif not recursive:
        try:
            children = list(target_dir.iterdir())
        except OSError as e:
            raise OSError(f"Failed to list directory '{target_dir}': {e}") from e
        for child in children:
            if not include_hidden and child.name.startswith("."):
                continue
            if pattern and pattern != "*" and not fnmatch.fnmatch(child.name, pattern):
                continue
            item = _make_entry(child)
            if item:
                entries.append(item)
    else:
        for root, dirs, files in os.walk(target_dir, followlinks=False):
            if not include_hidden:
                dirs[:] = [d for d in dirs if not d.startswith(".")]
            root_path = Path(root)
            for name in dirs + files:
                if not include_hidden and name.startswith("."):
                    continue
                child = root_path / name
                rel_to_target = str(child.relative_to(target_dir))
                if pattern and pattern not in ("*", "**", "**/*"):
                    if not (
                        fnmatch.fnmatch(name, pattern)
                        or fnmatch.fnmatch(rel_to_target, pattern)
                    ):
                        continue
                item = _make_entry(child)
                if item:
                    entries.append(item)
                    if len(entries) >= max_entries * 5:
                        # Bound memory on huge directory trees before sorting/slicing
                        truncated = True
                        break
            if truncated:
                break

    if sort_by == "mtime":
        entries.sort(key=lambda e: (e["mtime"] or 0.0, e["relative_path"]), reverse=True)
    elif sort_by == "size":
        entries.sort(key=lambda e: (e["size_bytes"] or -1, e["relative_path"]), reverse=True)
    else:
        entries.sort(key=lambda e: (e["type"] != "dir", e["relative_path"]))

    if len(entries) > max_entries:
        entries = entries[:max_entries]
        truncated = True

    for e in entries:
        e.pop("mtime", None)

    return {
        "workdir": str(base_dir),
        "base_path": str(target_dir),
        "pattern": pattern,
        "recursive": recursive,
        "count": len(entries),
        "truncated": truncated,
        "entries": entries,
    }


def _read_file_chunk_sync(
    target: Path,
    base_dir: Path,
    offset: int,
    max_bytes: int,
    encoding: str,
) -> dict[str, Any]:
    """Synchronous file chunk reader run in a worker thread."""
    st = target.stat()
    size_bytes = st.st_size
    with open(target, "rb") as f:
        if offset > 0:
            f.seek(offset)
        raw = f.read(max_bytes)

    bytes_read = len(raw)
    next_offset = offset + bytes_read
    eof = next_offset >= size_bytes

    enc_mode = (encoding or "auto").lower().strip()
    if enc_mode == "base64":
        used_encoding = "base64"
        content = base64.b64encode(raw).decode("ascii")
    elif enc_mode in ("utf-8", "utf8", "text"):
        used_encoding = "utf-8"
        content = raw.decode("utf-8", errors="replace")
    else:
        # auto: prefer strict UTF-8 text when no NUL bytes are present, else base64
        if b"\x00" in raw:
            used_encoding = "base64"
            content = base64.b64encode(raw).decode("ascii")
        else:
            try:
                content = raw.decode("utf-8")
                used_encoding = "utf-8"
            except UnicodeDecodeError:
                used_encoding = "base64"
                content = base64.b64encode(raw).decode("ascii")

    return {
        "path": str(target),
        "relative_path": _relative_display_path(target, base_dir),
        "filename": target.name,
        "size_bytes": size_bytes,
        "offset": offset,
        "bytes_read": bytes_read,
        "next_offset": next_offset,
        "eof": eof,
        "truncated": not eof,
        "encoding": used_encoding,
        "chunk_sha256": hashlib.sha256(raw).hexdigest(),
        "content": content,
    }


def _build_tar_gz_sync(
    resolved_paths: list[Path],
    base_dir: Path,
    archive_filename: str,
    max_bytes: int,
) -> tuple[Path, int, str]:
    """Create a temporary .tar.gz archive from one or more files/directories and return (path, size, sha256)."""
    staging_dir = Path(tempfile.mkdtemp(prefix="codex_dl_"))
    archive_path = staging_dir / archive_filename
    seen_arcnames: set[str] = set()

    def _unique_arcname(candidate: str) -> str:
        clean = candidate.lstrip("/").replace("\\", "/")
        if not clean or clean == ".":
            clean = "files"
        if clean not in seen_arcnames:
            seen_arcnames.add(clean)
            return clean
        stem = Path(clean).stem
        suffix = Path(clean).suffix
        parent = str(Path(clean).parent)
        idx = 2
        while True:
            alt_name = f"{stem}_{idx}{suffix}"
            alt = f"{parent}/{alt_name}" if parent != "." else alt_name
            if alt not in seen_arcnames:
                seen_arcnames.add(alt)
                return alt
            idx += 1

    try:
        # Pre-check uncompressed size budget when max_bytes is configured
        if max_bytes > 0:
            total_src = 0
            for p in resolved_paths:
                if p.is_file():
                    total_src += p.stat().st_size
                elif p.is_dir():
                    for root, _, files in os.walk(p, followlinks=False):
                        for fn in files:
                            fp = Path(root) / fn
                            try:
                                total_src += fp.lstat().st_size
                            except OSError:
                                pass
                            if total_src > max_bytes * 4:
                                raise ValueError(
                                    f"Requested files exceed size safety limit (>{max_bytes * 4} bytes uncompressed)."
                                )

        with tarfile.open(archive_path, "w:gz") as tar:
            for p in resolved_paths:
                try:
                    rel = str(p.relative_to(base_dir))
                    arcname = p.name if rel == "." else rel
                except ValueError:
                    arcname = p.name
                tar.add(p, arcname=_unique_arcname(arcname))

        size_bytes, sha256_hex = _sha256_file(archive_path)
        if max_bytes > 0 and size_bytes > max_bytes:
            raise ValueError(
                f"Archive size ({size_bytes} bytes) exceeds CODEX_MAX_DOWNLOAD_BYTES ({max_bytes} bytes)."
            )
        return archive_path, size_bytes, sha256_hex
    except Exception:
        _cleanup_temp_archive(archive_path)
        raise


def _extract_bridge_token(ctx: Optional[Context] = None) -> Optional[str]:
    """Read X-JLab-Bridge-Token from the incoming FastMCP HTTP request headers, if present."""
    target_lower = BRIDGE_TOKEN_HEADER.lower()
    # 1. Try FastMCP Context request headers
    try:
        req_ctx = getattr(ctx, "request_context", None) if ctx is not None else None
        req = getattr(req_ctx, "request", None) if req_ctx is not None else None
        headers = getattr(req, "headers", None) if req is not None else None
        if headers:
            for k, v in headers.items():
                if str(k).lower() == target_lower and str(v).strip():
                    return str(v).strip()
    except Exception:
        pass

    # 2. Fallback to FastMCP dependency helper (works across FastMCP 3.x)
    try:
        from fastmcp.server.dependencies import get_http_headers

        hdrs = get_http_headers(include_all=True)
        if hdrs:
            for k, v in hdrs.items():
                if str(k).lower() == target_lower and str(v).strip():
                    return str(v).strip()
    except Exception:
        pass

    return None


def _find_unauthenticated_proxy_mcp_servers(
    proxy_url: str, env: dict[str, str]
) -> list[str]:
    """
    Inspect ~/.codex/config.toml (read-only) and return any `[mcp_servers.<name>]`
    entries pointing at `proxy_url/jlab` that have NO static Bearer/Authorization token
    configured (i.e. OAuth-only desktop entries that would fail with 401 inside a headless
    Slurm job). Entries with a manually configured Authorization header or active
    bearer_token_env_var are left untouched.
    """
    codex_home = Path(env.get("CODEX_HOME") or os.getenv("CODEX_HOME") or (Path.home() / ".codex"))
    config_file = codex_home / "config.toml"
    if not config_file.is_file():
        return []

    try:
        data = tomllib.loads(config_file.read_text(encoding="utf-8"))
    except Exception:
        return []

    mcp_servers = data.get("mcp_servers")
    if not isinstance(mcp_servers, dict):
        return []

    p_ref = urlparse(proxy_url.rstrip("/"))
    ref_netloc = p_ref.netloc.lower()
    ref_scheme = p_ref.scheme.lower()
    if not ref_netloc:
        return []

    to_disable: list[str] = []
    for name, cfg in mcp_servers.items():
        if not isinstance(cfg, dict) or name == "jlab_proxy":
            continue
        if cfg.get("enabled") is False:
            continue
        raw_url = str(cfg.get("url") or "").strip()
        if not raw_url:
            continue
        parsed = urlparse(raw_url.rstrip("/"))
        if (
            parsed.scheme.lower() != ref_scheme
            or parsed.netloc.lower() != ref_netloc
            or not parsed.path.rstrip("/").startswith("/jlab")
        ):
            continue

        # Respect any manually configured static Bearer/Authorization credentials
        http_headers = cfg.get("http_headers")
        if isinstance(http_headers, dict) and any(
            str(k).lower() == "authorization" and str(v).strip()
            for k, v in http_headers.items()
        ):
            continue
        env_http_headers = cfg.get("env_http_headers")
        if isinstance(env_http_headers, dict) and any(
            str(k).lower() == "authorization" and bool(env.get(str(v).strip()))
            for k, v in env_http_headers.items()
        ):
            continue
        bearer_var = str(cfg.get("bearer_token_env_var") or "").strip()
        if bearer_var and env.get(bearer_var):
            continue

        to_disable.append(str(name))

    return to_disable


def _format_toml_key(key: str) -> str:
    """Format a TOML key segment safely for `codex -c mcp_servers.<key>....`."""
    if re.fullmatch(r"[A-Za-z0-9_-]+", key):
        return key
    return json.dumps(key)


def resolve_cli_command(cli_command: str) -> list[str]:
    """
    Parse and validate the executable command tokens.
    Supports single binaries ('codex', 'lite-codex') and multi-token commands ('lite codex').
    """
    tokens = shlex.split(cli_command.strip())
    if not tokens:
        tokens = ["codex"]

    primary_bin = tokens[0]

    # Look for the executable in PATH or via CODEX_CLI_PATH
    if primary_bin == "codex" and os.getenv("CODEX_CLI_PATH"):
        tokens[0] = os.getenv("CODEX_CLI_PATH", "codex")
    elif not shutil.which(primary_bin):
        # Fallback attempts for common variants
        if primary_bin in ("lite-codex", "lite_codex"):
            for alt in ("lite-codex", "lite_codex", "litecodex", "codex"):
                if shutil.which(alt):
                    tokens[0] = alt
                    break
        elif primary_bin == "lite" and len(tokens) > 1 and tokens[1] == "codex":
            # If 'lite codex' is requested but 'lite' binary doesn't exist, check 'lite-codex' or 'codex'
            for alt in ("lite-codex", "lite_codex", "codex"):
                if shutil.which(alt):
                    tokens = [alt]
                    break

    # Final check
    resolved = shutil.which(tokens[0])
    if not resolved:
        raise FileNotFoundError(
            f"Could not resolve CLI executable '{tokens[0]}' in PATH. "
            "Please ensure the tool is installed or set CODEX_CLI_PATH."
        )

    tokens[0] = resolved
    return tokens


async def run_codex_process(
    prompt: str,
    cli_command: Optional[str] = None,
    profile: Optional[str] = None,
    config_overrides: Optional[list[str]] = None,
    session_id: Optional[str] = None,
    workdir: Optional[str] = None,
    model: Optional[str] = None,
    bypass_sandbox: bool = True,
    wait_timeout: Optional[float] = None,
    ctx: Optional[Context] = None,
) -> dict[str, Any]:
    """
    Execute Codex CLI via subprocess using cached configuration and active session context.

    Waits up to `wait_timeout` seconds (default: DEFAULT_WAIT_TIMEOUT = 30s). If the Codex
    process finishes within that window, returns the complete result immediately. Otherwise,
    lets Codex continue running in the background and returns `status="running"` with the
    `session_id` so the caller can poll `slurm_codex_status` later for the final output.
    """
    effective_wait_timeout = (
        DEFAULT_WAIT_TIMEOUT if wait_timeout is None else max(0.0, float(wait_timeout))
    )

    # Prevent launching overlapping Codex runs on the same server
    async with state._lock:
        if state.is_task_running():
            elapsed = (
                round(max(0.0, time.monotonic() - state.task_started_at), 2)
                if state.task_started_at is not None
                else None
            )
            return {
                "status": "running",
                "completed": False,
                "already_running": True,
                "session_id": state.current_session_id,
                "cli_command": state.cli_command,
                "profile": state.profile,
                "model": state.model,
                "elapsed_seconds": elapsed,
                "events_count": state.live_events_count,
                "partial_output": "\n".join(
                    [m for m in state.live_messages if m]
                ).strip(),
                "message": (
                    f"A remote Codex task is already running on the Slurm node (session_id={state.current_session_id}). "
                    "Call 'slurm_codex_status' to check progress and retrieve the final output, "
                    "or call 'slurm_codex_cancel' before starting a new task."
                ),
            }

    # Merge overrides with cached state
    active_cli = cli_command or state.cli_command
    active_profile = profile if profile is not None else state.profile
    active_workdir = workdir or state.workdir or os.getcwd()
    active_model = model if model is not None else state.model
    active_session_id = session_id if session_id is not None else state.current_session_id
    active_overrides = config_overrides if config_overrides is not None else state.config_overrides

    cmd_tokens = resolve_cli_command(active_cli)

    # Base command: place top-level options like -p <profile> and -C <workdir>
    # before the subcommand (e.g. `codex -C /path -p openrouter exec resume ...`)
    args = list(cmd_tokens)
    if os.path.isdir(active_workdir):
        args.extend(["-C", active_workdir])

    if active_profile:
        args.extend(["-p", active_profile])

    args.append("exec")

    # If an active session exists (either passed or cached), resume it
    if active_session_id:
        args.extend(["resume", active_session_id])

    # Enforce JSON output for programmatic parsing
    args.append("--json")
    args.append("--skip-git-repo-check")

    if active_model:
        args.extend(["-m", active_model])

    for override in active_overrides:
        args.extend(["-c", override])

    # Capture any fresh short-lived bridge token forwarded by the proxy on this request
    incoming_bridge_token = _extract_bridge_token(ctx)
    if incoming_bridge_token:
        async with state._lock:
            state.bridge_token = incoming_bridge_token

    # Prepare subprocess environment early so we can detect active token env vars
    env = os.environ.copy()
    if state.extra_env:
        env.update(state.extra_env)

    # Prefer explicit user-provided JLAB_MCP_TOKEN, falling back to proxy-issued bridge token
    effective_jlab_token = (
        (env.get("JLAB_MCP_TOKEN") or "").strip()
        or incoming_bridge_token
        or state.bridge_token
        or ""
    )
    if effective_jlab_token and not env.get("JLAB_MCP_TOKEN"):
        env["JLAB_MCP_TOKEN"] = effective_jlab_token

    # If proxy_url is configured, automatically inject the proxy's MCP endpoint
    # so Codex can use the proxy's web_search, web_fetch, and GitHub tools!
    if state.proxy_url:
        base_proxy = state.proxy_url.rstrip("/")
        # The main LQCD proxy mounts FastMCP under /jlab/
        proxy_mcp_endpoint = f"{base_proxy}/jlab/"
        args.extend(["-c", f'mcp_servers.jlab_proxy.url="{proxy_mcp_endpoint}"'])
        args.extend(["-c", "mcp_servers.jlab_proxy.required=false"])
        if effective_jlab_token:
            args.extend(
                ["-c", 'mcp_servers.jlab_proxy.bearer_token_env_var="JLAB_MCP_TOKEN"']
            )
        # Suppress unauthenticated OAuth-only proxy duplicates inherited from shared ~/.codex/config.toml
        # (manually configured static Bearer token entries in config.toml are preserved untouched).
        for dup_name in _find_unauthenticated_proxy_mcp_servers(state.proxy_url, env):
            args.extend(
                ["-c", f"mcp_servers.{_format_toml_key(dup_name)}.enabled=false"]
            )

    if bypass_sandbox:
        args.append("--dangerously-bypass-approvals-and-sandbox")

    args.append(prompt)

    lqcd_logger.info(
        f"Spawning: {' '.join(shlex.quote(a) for a in args[:6])}... [resume={active_session_id is not None}, wait_timeout={effective_wait_timeout:g}s] in {active_workdir}"
    )

    proc = await asyncio.create_subprocess_exec(
        *args,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        cwd=active_workdir,
        env=env,
        limit=16 * 1024 * 1024,  # 16 MB buffer to handle large tool outputs and search payloads
    )

    started_at = time.monotonic()
    tracked_session_id = active_session_id or f"codex-proc-{proc.pid}"
    caller_attached = True

    async with state._lock:
        state.active_process = proc
        state.current_session_id = tracked_session_id
        state.task_status = "running"
        state.task_started_at = started_at
        state.task_finished_at = None
        state.task_prompt = prompt
        state.live_messages = []
        state.live_events_count = 0
        state.last_result = None

    async def _run_and_collect() -> dict[str, Any]:
        nonlocal tracked_session_id, caller_attached
        messages: list[str] = []
        events_count = 0
        stderr_data = b""

        assert proc.stdout is not None
        assert proc.stderr is not None
        stderr_task = asyncio.create_task(proc.stderr.read())

        try:
            while True:
                line = await proc.stdout.readline()
                if not line:
                    break
                line_str = line.decode("utf-8", errors="replace").strip()
                if not line_str:
                    continue

                try:
                    event_data = json.loads(line_str)
                    events_count += 1
                    state.live_events_count = events_count

                    # Capture session / thread ID emitted by Codex runtime
                    if isinstance(event_data, dict):
                        sid = (
                            event_data.get("thread_id")
                            or event_data.get("session_id")
                            or (
                                event_data.get("id")
                                if event_data.get("type") in ("session_started", "thread.started")
                                else None
                            )
                        )
                        if sid:
                            tracked_session_id = str(sid)
                            state.current_session_id = tracked_session_id

                        # Extract assistant message contents (supports item.completed, item_created, agent_message)
                        ev_type = event_data.get("type", "")
                        if ev_type in ("item.completed", "item_created", "item_completed"):
                            item = event_data.get("item", {})
                            if isinstance(item, dict):
                                item_type = item.get("type", "")
                                if item_type in ("agent_message", "message"):
                                    content = item.get("text") or item.get("content") or ""
                                    if content:
                                        messages.append(content)
                                        state.live_messages.append(content)

                        # Stream text delta back to the MCP caller while still attached
                        if caller_attached and ctx and ev_type in ("item_delta", "item.delta"):
                            delta_text = (
                                event_data.get("delta", {}).get("text", "")
                                if isinstance(event_data.get("delta"), dict)
                                else ""
                            )
                            if delta_text:
                                try:
                                    await ctx.info(delta_text)
                                except Exception:
                                    caller_attached = False
                except json.JSONDecodeError:
                    messages.append(line_str)
                    state.live_messages.append(line_str)

            await proc.wait()
            stderr_data = await stderr_task
        except asyncio.CancelledError:
            if not stderr_task.done():
                stderr_task.cancel()
            if proc.returncode is None:
                proc.terminate()
                try:
                    await asyncio.wait_for(proc.wait(), timeout=3.0)
                except asyncio.TimeoutError:
                    proc.kill()
            async with state._lock:
                state.active_process = None
                state.task_status = "cancelled"
                state.task_finished_at = time.monotonic()
            raise
        except Exception as e:
            if not stderr_task.done():
                stderr_task.cancel()
            lqcd_logger.error(f"Error while running Codex process: {e}")
            finished_at = time.monotonic()
            err_result = {
                "status": "failed",
                "completed": True,
                "session_id": tracked_session_id,
                "cli_command": active_cli,
                "profile": active_profile,
                "model": active_model,
                "returncode": proc.returncode,
                "success": False,
                "output": "\n".join([m for m in messages if m]).strip(),
                "stderr": str(e),
                "events_count": events_count,
                "elapsed_seconds": round(max(0.0, finished_at - started_at), 2),
            }
            async with state._lock:
                state.active_process = None
                state.task_status = "failed"
                state.task_finished_at = finished_at
                state.last_result = err_result
            return err_result

        # Clean up harmless informational stderr lines from Codex CLI
        filtered_stderr = []
        if stderr_data:
            raw_stderr = stderr_data.decode("utf-8", errors="replace").strip()
            for line in raw_stderr.splitlines():
                line_s = line.strip()
                # Ignore non-error CLI status messages
                if line_s == "Reading additional input from stdin...":
                    continue
                if line_s:
                    filtered_stderr.append(line_s)
        stderr_text = "\n".join(filtered_stderr).strip() if filtered_stderr else None

        finished_at = time.monotonic()
        succeeded = proc.returncode == 0
        result = {
            "status": "completed" if succeeded else "failed",
            "completed": True,
            "session_id": tracked_session_id,
            "cli_command": active_cli,
            "profile": active_profile,
            "model": active_model,
            "returncode": proc.returncode,
            "success": succeeded,
            "output": "\n".join([m for m in messages if m]).strip(),
            "stderr": stderr_text,
            "events_count": events_count,
            "elapsed_seconds": round(max(0.0, finished_at - started_at), 2),
        }

        async with state._lock:
            state.active_process = None
            state.current_session_id = tracked_session_id
            state.task_status = "completed" if succeeded else "failed"
            state.task_finished_at = finished_at
            state.last_result = result

        lqcd_logger.info(
            f"Codex process finished (session_id={tracked_session_id}, rc={proc.returncode}, elapsed={result['elapsed_seconds']}s)"
        )
        return result

    bg_task = asyncio.create_task(_run_and_collect())
    async with state._lock:
        state.active_task = bg_task

    try:
        if effective_wait_timeout > 0:
            done, _ = await asyncio.wait({bg_task}, timeout=effective_wait_timeout)
            if bg_task in done:
                return bg_task.result()
    finally:
        # Caller is returning now; stop trying to stream ctx.info deltas to a closed request
        caller_attached = False

    # Still running after wait_timeout -> let background task continue and notify caller
    async with state._lock:
        elapsed = round(max(0.0, time.monotonic() - started_at), 2)
        current_sid = state.current_session_id or tracked_session_id
        partial_output = "\n".join([m for m in state.live_messages if m]).strip()
        ev_count = state.live_events_count

    lqcd_logger.info(
        f"Codex still running after {effective_wait_timeout:g}s (session_id={current_sid}); continuing in background."
    )
    return {
        "status": "running",
        "completed": False,
        "session_id": current_sid,
        "cli_command": active_cli,
        "profile": active_profile,
        "model": active_model,
        "elapsed_seconds": elapsed,
        "events_count": ev_count,
        "partial_output": partial_output,
        "message": (
            f"Remote Codex did not finish within {effective_wait_timeout:g}s and is continuing in the background "
            f"on the Slurm node (session_id={current_sid}). Call 'slurm_codex_status' later to check progress and retrieve "
            "the final output, or 'slurm_codex_cancel' to stop it."
        ),
    }


# ===========================================================================
# MCP Prompts & Tools
# ===========================================================================
@codex_mcp.prompt()
async def slurm_codex_usage_guide() -> str:
    """Instructions and workflow for using the remote Codex runner on Slurm."""
    return (
        "Interactive remote Codex runner on a Slurm compute node:\n"
        "1. (Optional) Call 'slurm_codex_profiles' to see available ~/.codex profiles on the remote node, "
        "or call 'slurm_codex_start' / 'slurm_codex_configure' to set custom extra_env (e.g. for LiteLLM, "
        "OpenRouter, OpenAI), profile, or default working directory on the Slurm node.\n"
        "2. Call 'slurm_codex_run' with your prompt. The session ID is automatically cached and reused "
        "for subsequent calls (multi-turn conversation).\n"
        "3. By default, 'slurm_codex_start'/'slurm_codex_run' wait up to 30 seconds. If the task is still running, "
        "they return status='running' with the session_id while Codex continues in the background.\n"
        "4. Call 'slurm_codex_status' (optionally with wait_seconds) to poll progress and retrieve the final output once done, "
        "or 'slurm_codex_cancel' to stop/reset.\n"
        "5. To retrieve files produced on the compute node back to your local machine:\n"
        "   - Call 'slurm_codex_list_files' to browse files in the remote workdir.\n"
        "   - For small text/code/log files (< ~100 KB), call 'slurm_codex_read_file' and write the returned content locally.\n"
        "   - For large files, binaries, plots, or directories, call 'slurm_codex_prepare_download' and fetch the returned "
        "download_url locally with curl (file bytes stream over HTTP and never enter the LLM context)."
    )


@codex_mcp.tool(
    description=(
        "Initialize or update the remote Codex runner settings on the Slurm compute node. Allows setting extra_env "
        "(as a dict, JSON string, or KEY=VAL lines, e.g. 'LITELLM_PROXY_URL=...\\nLITELLM_PROXY_API_KEY=...'), "
        "CLI command (e.g. 'lite codex' or 'codex'), profile, model, and remote working directory. "
        "All provided settings are cached in memory on the Slurm node for subsequent 'slurm_codex_run' calls."
    )
)
async def slurm_codex_configure(
    cli_command: Optional[str] = None,
    profile: Optional[str] = None,
    workdir: Optional[str] = None,
    model: Optional[str] = None,
    proxy_url: Optional[str] = None,
    config_overrides: Optional[list[str]] = None,
    reset_session_id: bool = False,
    extra_env: Optional[Union[dict[str, str], str]] = None,
    ctx: Optional[Context] = None,
) -> dict[str, Any]:
    """Configure remote Codex settings, proxy URL, and environment variables in memory on the Slurm node."""
    incoming_bridge_token = _extract_bridge_token(ctx)
    if incoming_bridge_token:
        async with state._lock:
            state.bridge_token = incoming_bridge_token
    new_session_id = "" if reset_session_id else None
    await state.update_config(
        cli_command=cli_command,
        profile=profile,
        workdir=workdir,
        model=model,
        proxy_url=proxy_url,
        config_overrides=config_overrides,
        extra_env=extra_env,
        session_id=new_session_id,
    )
    summary = await state.get_summary()
    return {"status": "configured", "current_state": summary}


@codex_mcp.tool(
    description=(
        "Send a prompt to the remote Codex CLI running on the Slurm compute node. Automatically reuses the cached "
        "session ID, remote working directory, and environment variables from prior calls. Waits up to wait_timeout "
        "seconds (default 30s); if Codex is still running, returns status='running' with the session_id and continues "
        "in the background — call 'slurm_codex_status' later to check progress and retrieve the final result."
    )
)
async def slurm_codex_run(
    prompt: str,
    session_id: Optional[str] = None,
    model: Optional[str] = None,
    workdir: Optional[str] = None,
    bypass_sandbox: bool = True,
    wait_timeout: Optional[float] = None,
    ctx: Optional[Context] = None,
) -> dict[str, Any]:
    """Run remote Codex on the Slurm compute node using cached session state."""
    return await run_codex_process(
        prompt=prompt,
        cli_command=state.cli_command,
        profile=state.profile,
        config_overrides=state.config_overrides,
        session_id=session_id,  # if None, run_codex_process uses state.current_session_id
        workdir=workdir,
        model=model,
        bypass_sandbox=bypass_sandbox,
        wait_timeout=wait_timeout,
        ctx=ctx,
    )


@codex_mcp.tool(
    description=(
        "Check current status of the remote Codex runner on the Slurm compute node, including active session ID, "
        "partial output while running, and the final output/result once completed. Optionally pass wait_seconds "
        "(up to 60s) to wait briefly for an active task to finish before returning."
    )
)
async def slurm_codex_status(wait_seconds: float = 0.0) -> dict[str, Any]:
    """Get the current state, live progress, and final result of the latest remote Codex task."""
    task = state.active_task
    if wait_seconds and wait_seconds > 0 and task is not None and not task.done():
        await asyncio.wait({task}, timeout=min(float(wait_seconds), 60.0))
    return await state.get_summary()


@codex_mcp.tool(
    description=(
        "Cancel the active running Codex process on the remote Slurm compute node. Optionally reset the cached "
        "session ID so the next call starts a fresh conversation."
    )
)
async def slurm_codex_cancel(reset_session: bool = False) -> dict[str, Any]:
    """Cancel in-flight remote Codex task and optionally clear session ID."""
    was_running = await state.cancel_active(reset_session=reset_session)
    summary = await state.get_summary()
    return {
        "cancelled": was_running,
        "session_reset": reset_session,
        "current_state": summary,
    }


@codex_mcp.tool(
    description="List available Codex configuration profiles found in ~/.codex on the remote Slurm compute node."
)
async def slurm_codex_profiles() -> dict[str, Any]:
    """Discover available profile config files in ~/.codex on the remote Slurm node."""
    codex_home = Path(os.getenv("CODEX_HOME", Path.home() / ".codex"))
    profiles = []
    has_base_config = (codex_home / "config.toml").is_file()

    if codex_home.is_dir():
        for f in codex_home.glob("*.config.toml"):
            profile_name = f.name[:-12]  # strip '.config.toml'
            profiles.append(profile_name)

    return {
        "codex_home": str(codex_home),
        "has_base_config": has_base_config,
        "profiles": sorted(profiles),
    }


@codex_mcp.tool(
    description=(
        "Start a new Codex session on the remote Slurm compute node (or initialize settings) and immediately run the "
        "first prompt. Waits up to wait_timeout seconds (default 30s); if still running, returns status='running' "
        "and session_id while continuing in the background — call 'slurm_codex_status' later to get the result."
    )
)
async def slurm_codex_start(
    prompt: str,
    cli_command: str = "lite codex",
    profile: Optional[str] = None,
    workdir: Optional[str] = None,
    model: Optional[str] = None,
    proxy_url: Optional[str] = None,
    config_overrides: Optional[list[str]] = None,
    bypass_sandbox: bool = True,
    extra_env: Optional[Union[dict[str, str], str]] = None,
    wait_timeout: Optional[float] = None,
    ctx: Optional[Context] = None,
) -> dict[str, Any]:
    """Start a fresh remote Codex session on the Slurm node with optional environment variable configuration."""
    # Do not clobber active session state if a task is already running
    if state.is_task_running():
        return await run_codex_process(
            prompt=prompt,
            wait_timeout=wait_timeout,
            ctx=ctx,
        )

    # Reset existing session ID to force a new session
    await state.update_config(
        cli_command=cli_command,
        profile=profile,
        workdir=workdir,
        model=model,
        proxy_url=proxy_url,
        config_overrides=config_overrides,
        extra_env=extra_env,
        session_id="",
    )

    return await run_codex_process(
        prompt=prompt,
        cli_command=state.cli_command,
        profile=state.profile,
        config_overrides=state.config_overrides,
        session_id=None,  # start fresh
        workdir=state.workdir,
        model=state.model,
        bypass_sandbox=bypass_sandbox,
        wait_timeout=wait_timeout,
        ctx=ctx,
    )


# ===========================================================================
# Remote File Retrieval Tools & Streaming HTTP Download Endpoint
# ===========================================================================
@codex_mcp.tool(
    description=(
        "List files and directories on the remote Slurm compute node (defaulting to the active workdir) "
        "without invoking the Codex LLM. Supports glob filtering, recursive traversal, and sorting by 'name', "
        "'mtime' (newest first), or 'size' (largest first). Use this to discover artifacts before reading or downloading."
    )
)
async def slurm_codex_list_files(
    path: str = ".",
    pattern: str = "*",
    recursive: bool = False,
    include_hidden: bool = False,
    max_entries: int = 200,
    sort_by: str = "name",
    allow_outside_workdir: bool = False,
) -> dict[str, Any]:
    """List files on the remote Slurm compute node."""
    target, base_dir = _resolve_remote_path(path, allow_outside_workdir=allow_outside_workdir)
    if not target.exists():
        raise FileNotFoundError(f"Remote path does not exist: {target}")

    clamped_max = max(1, min(int(max_entries), 2000))
    sort_mode = sort_by if sort_by in ("name", "mtime", "size") else "name"
    return await asyncio.to_thread(
        _list_files_sync,
        target,
        base_dir,
        pattern,
        recursive,
        include_hidden,
        clamped_max,
        sort_mode,
    )


@codex_mcp.tool(
    description=(
        "Read a file directly from the remote Slurm compute node without invoking the Codex LLM. "
        "Best for text/code/log files or inspecting file chunks; supports 'auto' (UTF-8 for text, "
        "base64 for binary), 'utf-8', or 'base64' encoding, plus offset/max_bytes chunking (up to 5 MiB per call). "
        "For larger files or directories, use Globus Transfer."
    )
)
async def slurm_codex_read_file(
    path: str,
    offset: int = 0,
    max_bytes: int = DEFAULT_READ_MAX_BYTES,
    encoding: str = "auto",
    allow_outside_workdir: bool = False,
) -> dict[str, Any]:
    """Read a file (or byte range) from the remote Slurm compute node."""
    target, base_dir = _resolve_remote_path(path, allow_outside_workdir=allow_outside_workdir)
    if not target.exists():
        raise FileNotFoundError(f"Remote file does not exist: {target}")
    if not target.is_file():
        raise IsADirectoryError(
            f"Remote path '{target}' is not a regular file. Use 'slurm_codex_list_files' to inspect directories."
        )

    clamped_offset = max(0, int(offset))
    clamped_max = max(1, min(int(max_bytes), MAX_READ_BYTES_CAP))
    return await asyncio.to_thread(
        _read_file_chunk_sync,
        target,
        base_dir,
        clamped_offset,
        clamped_max,
        encoding,
    )


async def slurm_codex_prepare_download(
    paths: Union[str, list[str]],
    archive_name: Optional[str] = None,
    compress: bool = False,
    ttl_seconds: int = DEFAULT_DOWNLOAD_TTL,
    max_downloads: int = 1,
    allow_outside_workdir: bool = False,
) -> dict[str, Any]:
    """Prepare a short-lived, token-protected streaming HTTP download for remote files or directories."""
    if not ENABLE_HTTP_DOWNLOAD:
        raise RuntimeError(
            "slurm_codex_prepare_download is currently disabled. "
            "Use slurm_codex_read_file (up to 5 MiB) or Globus Transfer for large files."
        )
    raw_paths = _normalize_path_list(paths)
    if not raw_paths:
        raise ValueError("At least one remote file or directory path must be provided.")

    resolved_paths: list[Path] = []
    base_dir: Optional[Path] = None
    for p_str in raw_paths:
        resolved, bdir = _resolve_remote_path(
            p_str, allow_outside_workdir=allow_outside_workdir
        )
        if not resolved.exists():
            raise FileNotFoundError(f"Remote path does not exist: {resolved}")
        resolved_paths.append(resolved)
        base_dir = bdir

    assert base_dir is not None

    clamped_ttl = max(30, min(int(ttl_seconds), MAX_DOWNLOAD_TTL))
    clamped_max_dl = max(1, min(int(max_downloads), 10))

    needs_archive = compress or len(resolved_paths) > 1 or any(
        p.is_dir() for p in resolved_paths
    )

    if needs_archive:
        if archive_name:
            fname = _sanitize_filename(archive_name, fallback="codex_files.tar.gz")
            if not (fname.endswith(".tar.gz") or fname.endswith(".tgz")):
                fname = f"{fname}.tar.gz"
        elif len(resolved_paths) == 1:
            fname = f"{_sanitize_filename(resolved_paths[0].name, fallback='codex_files')}.tar.gz"
        else:
            fname = f"codex_bundle_{int(time.time())}.tar.gz"

        file_path, size_bytes, sha256_hex = await asyncio.to_thread(
            _build_tar_gz_sync,
            resolved_paths,
            base_dir,
            fname,
            DEFAULT_MAX_DOWNLOAD_BYTES,
        )
        media_type = "application/gzip"
        is_temp_archive = True
    else:
        file_path = resolved_paths[0]
        fname = _sanitize_filename(archive_name or file_path.name, fallback="download")
        size_bytes, sha256_hex = await asyncio.to_thread(_sha256_file, file_path)
        if DEFAULT_MAX_DOWNLOAD_BYTES > 0 and size_bytes > DEFAULT_MAX_DOWNLOAD_BYTES:
            raise ValueError(
                f"File size ({size_bytes} bytes) exceeds CODEX_MAX_DOWNLOAD_BYTES ({DEFAULT_MAX_DOWNLOAD_BYTES} bytes)."
            )
        guessed_type, _ = mimetypes.guess_type(fname)
        media_type = guessed_type or "application/octet-stream"
        is_temp_archive = False

    token = secrets.token_urlsafe(32)
    now = time.time()
    entry = DownloadTokenEntry(
        token=token,
        file_path=file_path,
        filename=fname,
        media_type=media_type,
        size_bytes=size_bytes,
        sha256=sha256_hex,
        source_paths=[str(p) for p in resolved_paths],
        is_temp_archive=is_temp_archive,
        created_at=now,
        expires_at=now + clamped_ttl,
        max_downloads=clamped_max_dl,
    )

    async with state._lock:
        _purge_expired_downloads_unlocked(now)
        state.download_tokens[token] = entry
        proxy_url = state.proxy_url
        mcp_name = state.mcp_name
        listen_port = state.listen_port

    backend_download_path = f"/mcp/download/{token}"
    proxied_download_path = (
        f"/cloud/{mcp_name}/download/{token}" if mcp_name else None
    )
    if proxy_url and proxied_download_path:
        download_url = f"{proxy_url.rstrip('/')}{proxied_download_path}"
    else:
        download_url = f"http://127.0.0.1:{listen_port}{backend_download_path}"

    curl_command = f"curl -fSL -o {shlex.quote(fname)} {shlex.quote(download_url)}"
    lqcd_logger.info(
        f"Staged download '{fname}' ({size_bytes} bytes, archive={is_temp_archive}, ttl={clamped_ttl}s, max_downloads={clamped_max_dl})"
    )

    return {
        "status": "ready",
        "token": token,
        "filename": fname,
        "media_type": media_type,
        "size_bytes": size_bytes,
        "sha256": sha256_hex,
        "is_archive": is_temp_archive,
        "source_paths": entry.source_paths,
        "ttl_seconds": clamped_ttl,
        "expires_at_iso": datetime.fromtimestamp(
            entry.expires_at, tz=timezone.utc
        ).isoformat(),
        "max_downloads": clamped_max_dl,
        "download_url": download_url,
        "proxied_download_path": proxied_download_path,
        "backend_download_path": backend_download_path,
        "curl_command": curl_command,
        "note": (
            "Run curl_command on your local machine to download directly to disk without placing file bytes in LLM context. "
            "If your external proxy base URL differs from proxy_url, prepend your proxy base URL to proxied_download_path. "
            "Add -k to curl only if your proxy uses a self-signed TLS certificate."
        ),
    }


if ENABLE_HTTP_DOWNLOAD:
    codex_mcp.tool(
        description=(
            "Stage one or more files or directories on the remote Slurm compute node for direct streaming HTTP download "
            "to the user's local machine (e.g., via curl), keeping file bytes completely out of the LLM context window. "
            "A single regular file is streamed directly unless compress=True; multiple paths or directories are bundled "
            "into a temporary .tar.gz archive. Returns a short-lived, token-protected download URL through the LQCD MCP "
            "proxy, SHA-256 checksum, and a ready-to-run curl command."
        )
    )(slurm_codex_prepare_download)


@codex_mcp.custom_route("/mcp/download/{token}", methods=["GET"])
async def download_staged_file(request: Request) -> Response:
    """Stream a staged file or archive prepared by slurm_codex_prepare_download."""
    if not ENABLE_HTTP_DOWNLOAD:
        return JSONResponse(
            {
                "error": "Direct HTTP file downloads are currently disabled. Use Globus Transfer for large files."
            },
            status_code=403,
        )
    token = request.path_params.get("token", "")
    now = time.time()

    async with state._lock:
        _purge_expired_downloads_unlocked(now)
        entry = state.download_tokens.get(token)
        if entry is None:
            return JSONResponse(
                {"error": "Download token not found, expired, or already used."},
                status_code=404,
            )
        if now >= entry.expires_at:
            if entry.in_flight == 0:
                state.download_tokens.pop(token, None)
                if entry.is_temp_archive:
                    _cleanup_temp_archive(entry.file_path)
            return JSONResponse(
                {"error": "Download token has expired."}, status_code=410
            )
        if entry.downloads_used >= entry.max_downloads:
            return JSONResponse(
                {"error": "Download token has reached its maximum download count."},
                status_code=410,
            )
        if not entry.file_path.is_file():
            if entry.in_flight == 0:
                state.download_tokens.pop(token, None)
            return JSONResponse(
                {"error": "Staged file no longer exists on the compute node."},
                status_code=404,
            )
        try:
            actual_size = entry.file_path.stat().st_size
        except OSError:
            return JSONResponse(
                {"error": "Unable to access staged file on the compute node."},
                status_code=404,
            )
        entry.downloads_used += 1
        entry.in_flight += 1

    async def _stream_file():
        f = None
        try:
            f = await asyncio.to_thread(open, entry.file_path, "rb")
            while True:
                chunk = await asyncio.to_thread(f.read, DOWNLOAD_CHUNK_SIZE)
                if not chunk:
                    break
                yield chunk
        finally:
            if f is not None:
                await asyncio.to_thread(f.close)
            async with state._lock:
                entry.in_flight = max(0, entry.in_flight - 1)
                if entry.in_flight == 0 and (
                    entry.downloads_used >= entry.max_downloads
                    or time.time() >= entry.expires_at
                ):
                    removed = state.download_tokens.pop(token, None)
                    if removed and removed.is_temp_archive:
                        _cleanup_temp_archive(removed.file_path)

    headers = {
        "Content-Disposition": f'attachment; filename="{entry.filename}"',
        "Content-Length": str(actual_size),
        "X-Content-SHA256": entry.sha256,
        "Cache-Control": "no-store",
    }
    return StreamingResponse(
        _stream_file(),
        media_type=entry.media_type,
        headers=headers,
    )


# ===========================================================================
# Server Startup & Slurm Proxy Registration
# ===========================================================================
codex_mcp_app = codex_mcp.http_app(
    path="/mcp", json_response=False, stateless_http=False, transport="http"
)


async def setup_run(proxy_url: str, port: int) -> str:
    """Register this Slurm-launched MCP server with the central MCP proxy."""
    job_id = os.getenv("SLURM_JOB_ID")
    mcp_name = os.getenv("SLURM_JOB_NAME")
    if mcp_name is None:
        raise ValueError("SLURM_JOB_NAME environment variable is not set.")

    state.listen_port = port

    if job_id is not None:
        state.proxy_url = proxy_url
        state.mcp_name = mcp_name
        hostname, ip_address = get_hostname_and_ip_address()
        mcp_url = f"http://{ip_address}:{port}/mcp"
        lqcd_logger.info(
            f"Registering Codex Slurm server '{mcp_name}' to proxy '{proxy_url}' at {mcp_url}"
        )
        status = await register_mcp_slurm_server(proxy_url, mcp_name, mcp_url)
        num_tries = 0
        while status is None and num_tries < 10:
            await asyncio.sleep(5)
            lqcd_logger.info(
                f"Retrying registration of '{mcp_name}' to proxy '{proxy_url}' (attempt {num_tries + 1}/10)"
            )
            status = await register_mcp_slurm_server(proxy_url, mcp_name, mcp_url)
            num_tries += 1
        if status is None:
            lqcd_logger.error("Failed to register Codex Slurm server with proxy.")
            exit(1)
    else:
        lqcd_logger.warning("SLURM_JOB_ID not found; running in standalone/test mode.")

    return mcp_name


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="JLab LQCD Codex Slurm MCP Server")
    parser.add_argument(
        "--port", type=int, default=8080, help="Port to listen on (default: 8080)"
    )
    parser.add_argument(
        "--proxy-url",
        type=str,
        default="http://127.0.0.1:8000",
        help="LQCD MCP Proxy Server URL",
    )
    parser.add_argument(
        "--wait-timeout",
        type=float,
        default=DEFAULT_WAIT_TIMEOUT,
        help="Default seconds to wait before slurm_codex_run/slurm_codex_start returns running status (env: CODEX_RUN_WAIT_TIMEOUT, default: 30)",
    )
    args = parser.parse_args()
    DEFAULT_WAIT_TIMEOUT = max(0.0, float(args.wait_timeout))

    mcp_name = asyncio.run(setup_run(args.proxy_url, args.port))
    lqcd_logger.info(
        f"Codex Slurm MCP server '{mcp_name}' ready on port {args.port} (wait_timeout={DEFAULT_WAIT_TIMEOUT:g}s)."
    )

    uvicorn.run(codex_mcp_app, host="0.0.0.0", port=args.port)
