# dashboard_auth.py
# Authentication and short-lived ticket management for the Slurm Web Dashboard
import asyncio
import hashlib
import os
import secrets
import time
from typing import Any, Optional
from fastapi import Request, HTTPException, Security
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from lqcd_logger import lqcd_logger

security_bearer = HTTPBearer(auto_error=False)

# Cache validated Globus/OIDC tokens for 300s (10 x 30s dashboard refreshes) by default
DEFAULT_OIDC_CACHE_TTL_SECONDS: int = int(os.getenv("DASHBOARD_TOKEN_CACHE_TTL", "300"))


class DashboardAuthManager:
    """Manages short-lived authentication tickets and bounded OIDC token cache for the web dashboard."""

    def __init__(
        self,
        default_ttl_seconds: int = 1800,
        oidc_cache_ttl_seconds: int = DEFAULT_OIDC_CACHE_TTL_SECONDS,
    ):
        self._tickets: dict[str, dict] = {}
        self._oidc_cache: dict[str, dict] = {}
        self._oidc_inflight_locks: dict[str, asyncio.Lock] = {}
        self._lock = asyncio.Lock()
        self.default_ttl_seconds = default_ttl_seconds
        self.oidc_cache_ttl_seconds = max(0, int(oidc_cache_ttl_seconds))

    @staticmethod
    def _hash_token(token: str) -> str:
        return hashlib.sha256(token.strip().encode("utf-8")).hexdigest()

    async def create_ticket(
        self, username: str, session_id: str = "", ttl_seconds: Optional[int] = None
    ) -> str:
        """Create a secure short-lived ticket associated with an authenticated username."""
        ttl = ttl_seconds or self.default_ttl_seconds
        ticket = secrets.token_urlsafe(32)
        now = time.time()

        async with self._lock:
            # Clean up expired tickets periodically
            self._purge_expired_locked(now)
            self._tickets[ticket] = {
                "username": username,
                "session_id": session_id,
                "created_at": now,
                "expires_at": now + ttl,
            }

        lqcd_logger.info(
            f"Created dashboard ticket for user '{username}', expires in {ttl}s."
        )
        return ticket

    async def validate_ticket(self, ticket: str) -> Optional[dict]:
        """Validate a ticket and return user info if valid, else None."""
        if not ticket:
            return None

        now = time.time()
        async with self._lock:
            data = self._tickets.get(ticket)
            if data is None:
                return None
            if now > data["expires_at"]:
                del self._tickets[ticket]
                lqcd_logger.warning(f"Dashboard ticket {ticket[:8]}... expired.")
                return None
            return data

    async def get_cached_oidc_user(self, token: str) -> Optional[str]:
        """Return cached local username for a validated OIDC/Globus token if still fresh."""
        if not token or self.oidc_cache_ttl_seconds <= 0:
            return None
        token_key = self._hash_token(token)
        now = time.time()
        async with self._lock:
            entry = self._oidc_cache.get(token_key)
            if entry is None:
                return None
            if now >= entry["expires_at"]:
                del self._oidc_cache[token_key]
                return None
            return entry["username"]

    async def cache_oidc_user(
        self,
        token: str,
        username: str,
        token_exp: Any = None,
    ) -> None:
        """Cache a validated OIDC/Globus token -> local username mapping for up to oidc_cache_ttl_seconds."""
        if not token or not username or self.oidc_cache_ttl_seconds <= 0:
            return
        now = time.time()
        expires_at = now + self.oidc_cache_ttl_seconds
        if isinstance(token_exp, (int, float, str)) and not isinstance(token_exp, bool):
            try:
                exp_val = float(token_exp)
                if exp_val > 0:
                    expires_at = min(expires_at, exp_val)
            except ValueError:
                pass
        if expires_at <= now:
            return

        token_key = self._hash_token(token)
        async with self._lock:
            self._purge_expired_locked(now)
            self._oidc_cache[token_key] = {
                "username": username,
                "cached_at": now,
                "expires_at": expires_at,
            }
        ttl_effective = round(expires_at - now, 1)
        lqcd_logger.debug(
            f"Cached validated Globus/OIDC token for user '{username}' for {ttl_effective}s."
        )

    async def get_oidc_validation_lock(self, token: str) -> asyncio.Lock:
        """Return a per-token asyncio.Lock so simultaneous dashboard refreshes trigger only one Globus call."""
        token_key = self._hash_token(token)
        async with self._lock:
            lock = self._oidc_inflight_locks.get(token_key)
            if lock is None:
                lock = asyncio.Lock()
                self._oidc_inflight_locks[token_key] = lock
            return lock

    async def revoke_ticket(self, ticket: str):
        """Revoke an active ticket or cached OIDC token."""
        token_key = self._hash_token(ticket) if ticket else ""
        async with self._lock:
            if ticket in self._tickets:
                del self._tickets[ticket]
            if token_key in self._oidc_cache:
                del self._oidc_cache[token_key]

    def _purge_expired_locked(self, now: float):
        expired_tickets = [k for k, v in self._tickets.items() if now > v["expires_at"]]
        for k in expired_tickets:
            del self._tickets[k]
        expired_oidc = [k for k, v in self._oidc_cache.items() if now >= v["expires_at"]]
        for k in expired_oidc:
            del self._oidc_cache[k]
        stale_locks = [
            k
            for k, lock in self._oidc_inflight_locks.items()
            if k not in self._oidc_cache and not lock.locked()
        ]
        for k in stale_locks:
            del self._oidc_inflight_locks[k]


# Global singleton instance
_dashboard_auth_manager = DashboardAuthManager()


def get_dashboard_auth_manager() -> DashboardAuthManager:
    return _dashboard_auth_manager


async def get_dashboard_user(
    request: Request,
    auth_credentials: Optional[HTTPAuthorizationCredentials] = Security(security_bearer),
) -> str:
    """
    FastAPI dependency to extract and validate dashboard user identity.
    Accepts token via Bearer header, query parameter (?token=...), or cookie.
    """
    token = None

    # 1. Check Bearer Authorization Header
    if auth_credentials and auth_credentials.credentials:
        token = auth_credentials.credentials

    # 2. Check query parameter 'token'
    if not token:
        token = request.query_params.get("token")

    # 3. Check cookie
    if not token:
        token = request.cookies.get("mcp_dashboard_token")

    # If no token provided
    if not token:
        # Check if local test user is allowed when debug mode is enabled
        debug_mode = os.getenv("DEBUG", "false").lower() == "true"
        allow_anonymous = os.getenv("MCP_ALLOW_ANONYMOUS_DASHBOARD", "false").lower() == "true"
        if debug_mode and allow_anonymous:
            return "test_user"

        raise HTTPException(
            status_code=401,
            detail="Missing dashboard authorization ticket. Please launch the dashboard via your MCP client.",
        )

    # 1. Validate against dashboard auth manager tickets
    mgr = get_dashboard_auth_manager()
    ticket_data = await mgr.validate_ticket(token)
    if ticket_data and ticket_data.get("username"):
        return ticket_data["username"]

    # 2. Fast-path check: recently validated OIDC/Globus token cache (default TTL: 300s)
    cached_account = await mgr.get_cached_oidc_user(token)
    if cached_account:
        lqcd_logger.debug(
            f"Using cached Globus/OIDC auth for local account '{cached_account}'."
        )
        return cached_account

    # 3. Validate via Globus/OIDC (coalesced per token so concurrent dashboard polls only call Globus once)
    token_lock = await mgr.get_oidc_validation_lock(token)
    async with token_lock:
        # Re-check cache in case another concurrent request just validated this token
        cached_account = await mgr.get_cached_oidc_user(token)
        if cached_account:
            lqcd_logger.debug(
                f"Using freshly cached Globus/OIDC auth for local account '{cached_account}'."
            )
            return cached_account

        try:
            from lqcd_oidc_auth import validate_authorized_token, map_user_info_to_account

            valid, user_info = await asyncio.to_thread(validate_authorized_token, token)
            if valid and isinstance(user_info, dict):
                local_account = map_user_info_to_account(user_info)
                if local_account:
                    await mgr.cache_oidc_user(
                        token,
                        local_account,
                        token_exp=user_info.get("exp"),
                    )
                    lqcd_logger.info(
                        f"OIDC token validated and mapped to local account '{local_account}' "
                        f"(cached for up to {mgr.oidc_cache_ttl_seconds}s)."
                    )
                    return local_account

                user_identity = (
                    user_info.get("username")
                    or user_info.get("email")
                    or user_info.get("preferred_username")
                    or user_info.get("sub")
                    or "unknown"
                )
                lqcd_logger.warning(
                    f"User '{user_identity}' authenticated via Globus/OIDC but has no local account."
                )
                raise HTTPException(
                    status_code=403,
                    detail=f"You do not have a local account on this system. User identity '{user_identity}' is authenticated via Globus, but is not registered in the cluster user mapping. Please contact the administrator.",
                )
        except HTTPException:
            raise
        except Exception as e:
            lqcd_logger.debug(f"Direct OIDC validation error for dashboard: {e}")

    raise HTTPException(
        status_code=401,
        detail="Invalid or expired dashboard authorization ticket. Please sign in with Globus or re-open the dashboard from your MCP client.",
    )
