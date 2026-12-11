# Structured security event logging (JSON Lines for Splunk) and in-memory
# sliding-window rate limiting / burst detection for JLab LQCD MCP Proxy.

from __future__ import annotations

from collections import deque
from contextvars import ContextVar
from datetime import datetime
import json
import logging
from logging.handlers import RotatingFileHandler
import os
import socket
import threading
import time
from typing import Any

from lqcd_logger import lqcd_logger

# Per-request context automatically attached to deep tool/helper security events
_req_client_ip: ContextVar[str] = ContextVar("sec_client_ip", default="")
_req_method: ContextVar[str] = ContextVar("sec_method", default="")
_req_path: ContextVar[str] = ContextVar("sec_path", default="")

_SERVICE_NAME = "lqcd-mcp-proxy"
_HOSTNAME = socket.gethostname()

_security_file_logger: logging.Logger | None = None
_security_log_path: str | None = None
_init_lock = threading.Lock()


def set_request_context(client_ip: str, method: str, path: str) -> tuple:
    """Bind current HTTP request metadata to contextvars for downstream security logs."""
    t1 = _req_client_ip.set(client_ip or "")
    t2 = _req_method.set(method or "")
    t3 = _req_path.set(path or "")
    return (t1, t2, t3)


def reset_request_context(tokens: tuple) -> None:
    """Restore previous request contextvars."""
    try:
        _req_client_ip.reset(tokens[0])
        _req_method.reset(tokens[1])
        _req_path.reset(tokens[2])
    except Exception:
        pass


def _resolve_security_log_path(explicit_path: str | None = None) -> str | None:
    """Resolve target path for security.log from explicit arg, SECURITY_LOG_FILE, or PROXY_LOG_FILE."""
    candidate = (explicit_path or os.getenv("SECURITY_LOG_FILE") or "").strip()
    if candidate:
        return candidate
    proxy_log = (os.getenv("PROXY_LOG_FILE") or "").strip()
    if proxy_log:
        return os.path.join(os.path.dirname(os.path.abspath(proxy_log)), "security.log")
    return None


def setup_security_logger(file_path: str | None = None) -> str | None:
    """
    Initialize the dedicated JSON Lines RotatingFileHandler for security.log.
    Safe to call multiple times; reconfigures if file_path changes.
    """
    global _security_file_logger, _security_log_path

    target = _resolve_security_log_path(file_path)
    with _init_lock:
        if _security_file_logger is not None and _security_log_path == target:
            return _security_log_path

        sec_logger = logging.getLogger("lqcd.security")
        sec_logger.handlers.clear()
        sec_logger.setLevel(logging.INFO)
        sec_logger.propagate = False  # Never duplicate JSON lines into root/server.log

        if target:
            try:
                parent = os.path.dirname(os.path.abspath(target))
                if parent:
                    os.makedirs(parent, exist_ok=True)
                max_bytes = int(
                    os.getenv("SECURITY_LOG_MAX_BYTES", str(10 * 1024 * 1024))
                )
                backup_count = int(os.getenv("SECURITY_LOG_BACKUP_COUNT", "10"))
                handler = RotatingFileHandler(
                    target,
                    maxBytes=max(1024 * 1024, max_bytes),
                    backupCount=max(1, backup_count),
                    encoding="utf-8",
                )
                handler.setLevel(logging.INFO)
                handler.setFormatter(logging.Formatter("%(message)s"))
                sec_logger.addHandler(handler)
                _security_log_path = target
                _security_file_logger = sec_logger
                lqcd_logger.info(f"Security event logger initialized: {target}")
                return target
            except OSError as e:
                lqcd_logger.error(
                    f"Failed to initialize security.log at '{target}': {e}"
                )

        # Fallback: no dedicated file configured (local dev without PROXY_LOG_FILE)
        sec_logger.addHandler(logging.NullHandler())
        _security_log_path = None
        _security_file_logger = sec_logger
        return None


def get_security_log_path() -> str | None:
    """Return active security.log file path, or None if not logging to file."""
    return _security_log_path


def log_security_event(
    event_type: str,
    detail: str,
    *,
    severity: str = "HIGH",
    action: str = "blocked",
    client_ip: str | None = None,
    user: str | None = None,
    method: str | None = None,
    path: str | None = None,
    status_code: int | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Emit a structured JSON Lines security event to security.log (Splunk-ready)
    and mirror a concise warning to lqcd_logger.
    Never pass raw tokens, secrets, cookies, or file contents into detail/metadata.
    """
    if _security_file_logger is None:
        setup_security_logger()

    resolved_ip = client_ip if client_ip is not None else _req_client_ip.get()
    resolved_method = method if method is not None else _req_method.get()
    resolved_path = path if path is not None else _req_path.get()

    record: dict[str, Any] = {
        "timestamp": datetime.now().astimezone().isoformat(timespec="milliseconds"),
        "host": _HOSTNAME,
        "service": _SERVICE_NAME,
        "severity": (severity or "HIGH").upper(),
        "event_type": event_type,
        "action": action,
        "client_ip": resolved_ip or "",
        "user": user or "",
        "method": resolved_method or "",
        "path": resolved_path or "",
        "status_code": status_code,
        "detail": detail,
    }
    if metadata:
        record["metadata"] = metadata

    line = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
    if _security_file_logger is not None:
        _security_file_logger.info(line)

    return record


# ===========================================================================
# Sliding-Window Rate Limiter & Anomaly / Burst Detectors
# ===========================================================================
def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


class SecurityRateLimiter:
    """
    Thread-safe in-memory sliding-window rate limiter and burst detector:
      1. Global per-IP HTTP request rate limit -> HTTP 429 + security.log.
      2. Per-IP HTTP 401/403 burst detector -> temporary IP block (429) + HIGH alert.
      3. Per-user Slurm job submission rate limit -> blocks flood + HIGH alert.

    Periodically prunes stale keys so unbounded unique attacker IPs cannot exhaust memory.
    Also throttles repeated rate-limit log entries per IP so security.log cannot be disk-flooded.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._http_hits: dict[str, deque[float]] = {}
        self._auth_fails: dict[str, deque[float]] = {}
        self._temp_blocked_until: dict[str, float] = {}
        self._slurm_submits: dict[str, deque[float]] = {}
        self._log_cooldown: dict[tuple[str, str], tuple[float, int]] = {}
        self._last_prune: float = time.monotonic()
        self.reload_config()

    def reload_config(self) -> None:
        """Read rate-limit thresholds from environment variables."""
        self.http_max_requests = _env_int("SECURITY_RATE_LIMIT_REQUESTS", 120)
        self.http_window_seconds = max(1, _env_int("SECURITY_RATE_LIMIT_WINDOW_SECONDS", 60))

        self.auth_fail_max = _env_int("SECURITY_AUTH_FAIL_MAX", 15)
        self.auth_fail_window_seconds = max(1, _env_int("SECURITY_AUTH_FAIL_WINDOW_SECONDS", 60))
        self.auth_fail_block_seconds = max(10, _env_int("SECURITY_AUTH_FAIL_BLOCK_SECONDS", 300))

        self.slurm_max_submissions = _env_int("SECURITY_SLURM_MAX_SUBMISSIONS", 20)
        self.slurm_window_seconds = max(1, _env_int("SECURITY_SLURM_WINDOW_SECONDS", 300))

        self.log_throttle_seconds = max(5, _env_int("SECURITY_LOG_THROTTLE_SECONDS", 30))

    def _maybe_prune_locked(self, now: float) -> None:
        if now - self._last_prune < 60.0:
            return
        self._last_prune = now

        for store, window in (
            (self._http_hits, float(self.http_window_seconds)),
            (self._auth_fails, float(self.auth_fail_window_seconds)),
            (self._slurm_submits, float(self.slurm_window_seconds)),
        ):
            stale_keys = []
            for k, dq in store.items():
                while dq and now - dq[0] > window:
                    dq.popleft()
                if not dq:
                    stale_keys.append(k)
            for k in stale_keys:
                store.pop(k, None)

        expired_blocks = [ip for ip, until in self._temp_blocked_until.items() if now >= until]
        for ip in expired_blocks:
            self._temp_blocked_until.pop(ip, None)

        stale_cd = [
            key
            for key, (last_ts, _) in self._log_cooldown.items()
            if now - last_ts > max(300.0, float(self.log_throttle_seconds) * 2)
        ]
        for key in stale_cd:
            self._log_cooldown.pop(key, None)

    def _should_log_throttled_locked(
        self, category: str, key: str, now: float
    ) -> tuple[bool, int]:
        """Return (should_log, suppressed_count_since_last_log)."""
        cd_key = (category, key)
        entry = self._log_cooldown.get(cd_key)
        if entry is None:
            self._log_cooldown[cd_key] = (now, 0)
            return True, 0
        last_ts, suppressed = entry
        if now - last_ts >= self.log_throttle_seconds:
            self._log_cooldown[cd_key] = (now, 0)
            return True, suppressed
        self._log_cooldown[cd_key] = (last_ts, suppressed + 1)
        return False, 0

    def check_http_request(
        self, client_ip: str, method: str, path: str
    ) -> tuple[bool, int, str]:
        """
        Check whether an incoming HTTP request from `client_ip` is allowed.
        Returns (allowed, retry_after_seconds, reason).
        """
        ip = (client_ip or "unknown").strip()
        now = time.monotonic()

        log_payload: dict[str, Any] | None = None
        with self._lock:
            self._maybe_prune_locked(now)

            # 1. Check active temporary block from prior auth-failure burst
            blocked_until = self._temp_blocked_until.get(ip, 0.0)
            if blocked_until > now:
                retry_after = max(1, int(blocked_until - now))
                should_log, suppressed = self._should_log_throttled_locked(
                    "temp_block", ip, now
                )
                if should_log:
                    log_payload = {
                        "event_type": "rate_limit_blocked_ip",
                        "severity": "HIGH",
                        "detail": f"Rejected request from temporarily blocked IP '{ip}' ({retry_after}s remaining).",
                        "metadata": {
                            "retry_after_seconds": retry_after,
                            "suppressed_events": suppressed,
                        },
                    }
                allowed = False
                reason = "Too many authentication/authorization failures. Try again later."
            elif self.http_max_requests <= 0:
                return True, 0, ""
            else:
                dq = self._http_hits.setdefault(ip, deque())
                cutoff = now - self.http_window_seconds
                while dq and dq[0] <= cutoff:
                    dq.popleft()
                if len(dq) >= self.http_max_requests:
                    retry_after = max(1, int(self.http_window_seconds - (now - dq[0])))
                    should_log, suppressed = self._should_log_throttled_locked(
                        "http_rate_limit", ip, now
                    )
                    if should_log:
                        log_payload = {
                            "event_type": "rate_limit_exceeded",
                            "severity": "HIGH",
                            "detail": (
                                f"IP '{ip}' exceeded HTTP rate limit "
                                f"({self.http_max_requests} req/{self.http_window_seconds}s)."
                            ),
                            "metadata": {
                                "limit": self.http_max_requests,
                                "window_seconds": self.http_window_seconds,
                                "retry_after_seconds": retry_after,
                                "suppressed_events": suppressed,
                            },
                        }
                    allowed = False
                    reason = "Rate limit exceeded. Please slow down."
                else:
                    dq.append(now)
                    return True, 0, ""

        if log_payload is not None:
            lqcd_logger.warning(f"SECURITY ALERT: {log_payload['detail']}")
            log_security_event(
                log_payload["event_type"],
                log_payload["detail"],
                severity=log_payload["severity"],
                action="rate_limited",
                client_ip=ip,
                method=method,
                path=path,
                status_code=429,
                metadata=log_payload["metadata"],
            )

        return allowed, retry_after, reason

    def record_auth_failure(
        self,
        client_ip: str,
        method: str,
        path: str,
        status_code: int,
    ) -> bool:
        """
        Record an HTTP 401/403 response from `client_ip`.
        Returns True if the IP crossed the burst threshold and was temporarily blocked.
        """
        if self.auth_fail_max <= 0:
            return False
        ip = (client_ip or "unknown").strip()
        now = time.monotonic()
        triggered_block = False
        fail_count = 0

        with self._lock:
            self._maybe_prune_locked(now)
            dq = self._auth_fails.setdefault(ip, deque())
            cutoff = now - self.auth_fail_window_seconds
            while dq and dq[0] <= cutoff:
                dq.popleft()
            dq.append(now)
            fail_count = len(dq)

            if fail_count >= self.auth_fail_max:
                already_blocked = self._temp_blocked_until.get(ip, 0.0) > now
                self._temp_blocked_until[ip] = now + self.auth_fail_block_seconds
                dq.clear()
                if not already_blocked:
                    triggered_block = True

        if triggered_block:
            detail = (
                f"IP '{ip}' triggered auth failure burst ({fail_count} HTTP 401/403 responses in "
                f"{self.auth_fail_window_seconds}s); temporarily blocked for {self.auth_fail_block_seconds}s."
            )
            lqcd_logger.warning(f"SECURITY ALERT: {detail}")
            log_security_event(
                "auth_failure_burst",
                detail,
                severity="HIGH",
                action="temp_blocked",
                client_ip=ip,
                method=method,
                path=path,
                status_code=status_code,
                metadata={
                    "failure_count": fail_count,
                    "window_seconds": self.auth_fail_window_seconds,
                    "block_seconds": self.auth_fail_block_seconds,
                },
            )
        return triggered_block

    def check_slurm_submission(self, user: str, job_name: str) -> tuple[bool, int]:
        """
        Enforce per-user Slurm job submission rate limit.
        Returns (allowed, retry_after_seconds).
        """
        if self.slurm_max_submissions <= 0:
            return True, 0
        key = (user or "unknown").strip()
        now = time.monotonic()

        with self._lock:
            self._maybe_prune_locked(now)
            dq = self._slurm_submits.setdefault(key, deque())
            cutoff = now - self.slurm_window_seconds
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= self.slurm_max_submissions:
                retry_after = max(1, int(self.slurm_window_seconds - (now - dq[0])))
                count = len(dq)
                allowed = False
            else:
                dq.append(now)
                return True, 0

        detail = (
            f"User '{key}' exceeded Slurm submission rate limit "
            f"({count}/{self.slurm_max_submissions} jobs in {self.slurm_window_seconds}s) "
            f"attempting job '{job_name}'."
        )
        lqcd_logger.warning(f"SECURITY ALERT: {detail}")
        log_security_event(
            "slurm_submission_burst",
            detail,
            severity="HIGH",
            action="rate_limited",
            user=key,
            metadata={
                "job_name": job_name,
                "limit": self.slurm_max_submissions,
                "window_seconds": self.slurm_window_seconds,
                "retry_after_seconds": retry_after,
            },
        )
        return allowed, retry_after


# Global singleton rate limiter
security_rate_limiter = SecurityRateLimiter()


# Suspicious probe path patterns commonly hit by external scanners
_SUSPICIOUS_PATH_MARKERS: tuple[str, ...] = (
    "/.env",
    "/.git",
    "/.svn",
    "/wp-login",
    "/wp-admin",
    "/phpmyadmin",
    "/cgi-bin/",
    "/etc/passwd",
    "/proc/self",
    "..",
)


def is_suspicious_path(path: str, query: str = "") -> bool:
    """Detect obvious web vulnerability scanner probes in request path or query."""
    combined = f"{path}?{query}".lower() if query else path.lower()
    return any(marker in combined for marker in _SUSPICIOUS_PATH_MARKERS)
