# registration_tokens.py
# Per-job single-use pre-registration handshake tokens for Slurm MCP servers.
#
# Only MCP jobs launched through the proxy's authorized launch endpoints
# (slurm_mcp_server.py / dashboard_router.py) receive an injected
# MCP_REGISTRATION_TOKEN. Regular Slurm batch jobs or rogue processes running
# on compute nodes never receive a token and are rejected by POST /server.

from __future__ import annotations

import asyncio
import hashlib
import os
import secrets
import time
from typing import Optional

from lqcd_logger import lqcd_logger

REGISTRATION_TOKEN_ENV: str = "MCP_REGISTRATION_TOKEN"
REGISTRATION_TOKEN_HEADER: str = "X-MCP-Registration-Token"
# Generous default TTL (24h) so jobs waiting in a busy Slurm queue can still register
# once scheduled; tokens are strictly single-use and revoked immediately on registration or cancel.
DEFAULT_REGISTRATION_TOKEN_TTL_SECONDS: int = int(
    os.getenv("MCP_REGISTRATION_TOKEN_TTL", "86400")
)


def inject_registration_token_into_script(script: str, token: str) -> str:
    """
    Inject MCP_REGISTRATION_TOKEN into a Slurm batch script right after the shebang
    and all leading comment / #SBATCH / blank lines so Slurm still parses every
    #SBATCH directive before the first executable statement.
    Supports POSIX shells (bash/sh/zsh) and csh/tcsh.
    """
    if not script:
        script = "#!/bin/bash\n"
    elif not script.startswith("#!"):
        script = "#!/bin/bash\n" + script

    lines = script.splitlines(keepends=True)
    if not lines:
        return f"#!/bin/bash\nexport {REGISTRATION_TOKEN_ENV}='{token}'\n"

    shebang = lines[0].strip().lower()
    is_csh = any(tok in shebang for tok in ("/csh", "/tcsh", " csh", " tcsh"))
    if is_csh:
        inject_line = f"setenv {REGISTRATION_TOKEN_ENV} '{token}'\n"
    else:
        inject_line = f"export {REGISTRATION_TOKEN_ENV}='{token}'\n"

    # Insert immediately after the shebang and all leading comment/#SBATCH/blank lines
    insert_idx = 1
    while insert_idx < len(lines):
        stripped = lines[insert_idx].strip()
        if stripped == "" or stripped.startswith("#"):
            insert_idx += 1
        else:
            break

    # Ensure previous line ends with newline before inserting
    if insert_idx > 0 and not lines[insert_idx - 1].endswith(("\n", "\r")):
        lines[insert_idx - 1] = lines[insert_idx - 1] + "\n"

    lines.insert(insert_idx, inject_line)
    return "".join(lines)


class RegistrationTokenManager:
    """Manages in-memory single-use per-job registration tokens (stored hashed)."""

    def __init__(
        self, default_ttl_seconds: int = DEFAULT_REGISTRATION_TOKEN_TTL_SECONDS
    ):
        self._pending: dict[str, dict] = {}
        self._lock = asyncio.Lock()
        self.default_ttl_seconds = max(60, int(default_ttl_seconds))

    @staticmethod
    def _hash_token(token: str) -> str:
        return hashlib.sha256(token.strip().encode("utf-8")).hexdigest()

    def _purge_expired_locked(self, now: float) -> None:
        expired = [k for k, v in self._pending.items() if now > v["expires_at"]]
        for k in expired:
            del self._pending[k]

    async def create_pending_token(
        self,
        mcp_name: str,
        owner: str,
        ttl_seconds: Optional[int] = None,
    ) -> str:
        """Mint a fresh 256-bit one-time registration token bound to (mcp_name, owner)."""
        token = secrets.token_urlsafe(32)
        token_hash = self._hash_token(token)
        now = time.time()
        ttl = ttl_seconds or self.default_ttl_seconds

        async with self._lock:
            self._purge_expired_locked(now)
            self._pending[token_hash] = {
                "mcp_name": mcp_name,
                "owner": owner,
                "job_id": None,
                "created_at": now,
                "expires_at": now + ttl,
            }

        lqcd_logger.debug(
            f"Minted one-time MCP registration token for '{mcp_name}' (owner='{owner}', ttl={ttl}s)."
        )
        return token

    async def bind_job_id(self, token: str, job_id: int) -> None:
        """Bind the Slurm job_id returned by sbatch to an existing pending registration token."""
        if not token:
            return
        token_hash = self._hash_token(token)
        async with self._lock:
            rec = self._pending.get(token_hash)
            if rec is not None:
                rec["job_id"] = int(job_id)

    async def revoke_token(self, token: str) -> bool:
        """Revoke a pending registration token (e.g., if sbatch submission fails)."""
        if not token:
            return False
        token_hash = self._hash_token(token)
        async with self._lock:
            return self._pending.pop(token_hash, None) is not None

    async def revoke_for_job(self, job_id: int) -> int:
        """Revoke any pending registration token(s) associated with a cancelled/ended Slurm job."""
        removed = 0
        async with self._lock:
            to_remove = [
                k for k, v in self._pending.items() if v.get("job_id") == int(job_id)
            ]
            for k in to_remove:
                del self._pending[k]
                removed += 1
        return removed

    def _check_record_match(
        self, rec: dict, *, mcp_name: str, owner: str, job_id: int
    ) -> tuple[bool, str]:
        if rec["owner"] != owner:
            return (
                False,
                f"Registration token owner mismatch (expected '{rec['owner']}', got '{owner}').",
            )
        if rec["mcp_name"] != mcp_name:
            return (
                False,
                f"Registration token mcp_name mismatch (expected '{rec['mcp_name']}', got '{mcp_name}').",
            )
        if rec["job_id"] is not None and rec["job_id"] != int(job_id):
            return (
                False,
                f"Registration token job_id mismatch (expected {rec['job_id']}, got {job_id}).",
            )
        return True, "ok"

    async def validate_token(
        self,
        token: str,
        *,
        mcp_name: str,
        owner: str,
        job_id: int,
    ) -> tuple[bool, str]:
        """Validate a registration token without consuming it yet."""
        if not token or not token.strip():
            return False, "Missing X-MCP-Registration-Token header."

        token_hash = self._hash_token(token)
        now = time.time()
        async with self._lock:
            self._purge_expired_locked(now)
            rec = self._pending.get(token_hash)
            if rec is None:
                return (
                    False,
                    "Invalid, expired, or already-used X-MCP-Registration-Token.",
                )
            return self._check_record_match(
                rec, mcp_name=mcp_name, owner=owner, job_id=job_id
            )

    async def consume_token(
        self,
        token: str,
        *,
        mcp_name: str,
        owner: str,
        job_id: int,
    ) -> tuple[bool, str]:
        """Atomically validate and burn a one-time registration token."""
        if not token or not token.strip():
            return False, "Missing X-MCP-Registration-Token header."

        token_hash = self._hash_token(token)
        now = time.time()
        async with self._lock:
            self._purge_expired_locked(now)
            rec = self._pending.get(token_hash)
            if rec is None:
                return (
                    False,
                    "Invalid, expired, or already-used X-MCP-Registration-Token.",
                )
            ok, reason = self._check_record_match(
                rec, mcp_name=mcp_name, owner=owner, job_id=job_id
            )
            if not ok:
                return False, reason
            del self._pending[token_hash]
            return True, "ok"


_registration_token_manager = RegistrationTokenManager()


def get_registration_token_manager() -> RegistrationTokenManager:
    return _registration_token_manager
