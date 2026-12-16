# Native MCP OAuth 2.1 (RFC 9728 / RFC 8414 / RFC 7591 DCR) support for the JLab LQCD MCP Proxy.
#
# Bridges MCP desktop/IDE clients (Codex Desktop, VS Code, Claude Desktop, Cursor, Antigravity)
# to non-DCR upstream identity providers (Globus Auth, CILogon, GitHub) using FastMCP's
# OAuthProxy + MultiAuth, while keeping static Bearer tokens (get_globus_token.sh,
# lqcd_auth_ui.py, and Web Dashboard) working simultaneously.

from __future__ import annotations

import asyncio
import hashlib
import os
import secrets
import threading
import time
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI
from fastmcp.server.auth import AccessToken, MultiAuth, TokenVerifier
from fastmcp.server.auth.oauth_proxy import OAuthProxy
from fastmcp.server.dependencies import get_access_token
from fastmcp.server.middleware import Middleware, MiddlewareContext
from mcp.server.auth.provider import AuthorizationCode
from mcp.shared.auth import OAuthClientInformationFull, OAuthToken
from starlette.routing import Route

from lqcd_logger import lqcd_logger
from lqcd_oidc_auth import (
    can_user_launch_mcp,
    get_oidc_auth_info,
    map_user_info_to_account,
    validate_authorized_token,
)
from session_manager import lqcd_session_manager

DEFAULT_OAUTH_CACHE_TTL_SECONDS: int = int(
    os.getenv("DASHBOARD_TOKEN_CACHE_TTL", "300")
)
BRIDGE_TOKEN_HEADER: str = "X-JLab-Bridge-Token"
DEFAULT_BRIDGE_TOKEN_TTL_SECONDS: int = int(
    os.getenv("MCP_BRIDGE_TOKEN_TTL", "3600")
)


class InternalBridgeTokenManager:
    """
    In-memory manager for short-lived, job-scoped internal bearer tokens issued by
    the proxy to Slurm backend MCP servers (e.g., codex_mcp_server.py) so remote
    Codex subprocesses can authenticate back to `/jlab/` for bridged tools
    (`web_search`, `web_fetch`, `github_*`) when MCP OAuth 2.1 is enabled.

    Tokens are least-privilege (`allow_mcp=False`), expire automatically after
    `ttl_seconds`, and are revoked when the corresponding Slurm MCP server stops.
    """

    def __init__(self, default_ttl_seconds: int = DEFAULT_BRIDGE_TOKEN_TTL_SECONDS):
        self.default_ttl_seconds = max(60, int(default_ttl_seconds))
        self._tokens: dict[str, dict[str, Any]] = {}
        self._server_tokens: dict[str, list[str]] = {}
        self._lock = threading.Lock()

    def _purge_expired_locked(self, now: float) -> None:
        expired = [tok for tok, info in self._tokens.items() if now >= info["expires_at"]]
        for tok in expired:
            info = self._tokens.pop(tok, None)
            if info:
                srv = info.get("mcp_name")
                if srv and srv in self._server_tokens:
                    self._server_tokens[srv] = [
                        t for t in self._server_tokens[srv] if t != tok
                    ]
                    if not self._server_tokens[srv]:
                        self._server_tokens.pop(srv, None)

    def issue_token(
        self,
        mcp_name: str,
        owner: str,
        ttl_seconds: Optional[int] = None,
    ) -> str:
        """Issue (or reuse a fresh) short-lived internal bridge token for a running Slurm server."""
        ttl = max(60, int(ttl_seconds or self.default_ttl_seconds))
        now = time.time()
        with self._lock:
            self._purge_expired_locked(now)
            # Reuse the newest active token for (mcp_name, owner) if more than half its TTL remains
            existing_list = self._server_tokens.get(mcp_name, [])
            for tok in reversed(existing_list):
                info = self._tokens.get(tok)
                if (
                    info
                    and info.get("owner") == owner
                    and (info["expires_at"] - now) > (ttl / 2.0)
                ):
                    return tok

            token = f"jlab_bridge_{secrets.token_urlsafe(32)}"
            self._tokens[token] = {
                "mcp_name": mcp_name,
                "owner": owner,
                "created_at": now,
                "expires_at": now + ttl,
            }
            tok_list = self._server_tokens.setdefault(mcp_name, [])
            tok_list.append(token)
            # Keep at most 2 overlapping tokens per backend so an in-flight background Codex run isn't disrupted
            while len(tok_list) > 2:
                old_tok = tok_list.pop(0)
                self._tokens.pop(old_tok, None)

        lqcd_logger.debug(
            "Issued short-lived bridge token for backend '%s' (owner=%s, ttl=%ds).",
            mcp_name,
            owner,
            ttl,
        )
        return token

    def verify(self, token: str) -> Optional[dict[str, Any]]:
        """Validate a bridge token and return its metadata dict if active, else None."""
        raw = (token or "").strip()
        if not raw.startswith("jlab_bridge_"):
            return None
        now = time.time()
        with self._lock:
            info = self._tokens.get(raw)
            if info is None:
                return None
            if now >= info["expires_at"]:
                self._purge_expired_locked(now)
                return None
            return dict(info)

    def revoke_for_server(self, mcp_name: str) -> int:
        """Revoke all active bridge tokens associated with a Slurm MCP server."""
        removed = 0
        with self._lock:
            tok_list = self._server_tokens.pop(mcp_name, [])
            for tok in tok_list:
                if self._tokens.pop(tok, None) is not None:
                    removed += 1
        if removed:
            lqcd_logger.info(
                "Revoked %d internal bridge token(s) for stopped backend '%s'.",
                removed,
                mcp_name,
            )
        return removed


_bridge_token_manager = InternalBridgeTokenManager()


def get_bridge_token_manager() -> InternalBridgeTokenManager:
    """Return the global InternalBridgeTokenManager singleton."""
    return _bridge_token_manager


class InternalBridgeTokenVerifier(TokenVerifier):
    """FastMCP TokenVerifier for proxy-issued short-lived Slurm bridge tokens."""

    def __init__(self, base_url: Optional[str] = None):
        super().__init__(base_url=base_url)

    async def verify_token(self, token: str) -> Optional[AccessToken]:
        raw = (token or "").strip()
        if raw.startswith("Bearer "):
            raw = raw[len("Bearer ") :].strip()
        info = get_bridge_token_manager().verify(raw)
        if not info:
            return None

        owner = str(info["owner"])
        mcp_name = str(info["mcp_name"])
        return AccessToken(
            token=raw,
            client_id=f"bridge:{mcp_name}",
            scopes=["bridge"],
            expires_at=int(info["expires_at"]),
            claims={
                "local_account": owner,
                "user_id": f"{owner}@bridge:{mcp_name}",
                "allow_mcp": False,  # Least privilege: remote Codex cannot recursively spawn Slurm MCP servers
                "is_bridge_token": True,
                "bridge_mcp_name": mcp_name,
            },
        )


def extract_globus_target_token(
    idp_tokens: dict[str, Any],
    globus_rs_id: Optional[str] = None,
    scope_suffix: Optional[str] = None,
) -> dict[str, Any]:
    """
    Normalize a Globus Auth token response so the target Resource Server token
    (e.g. iri_api from `other_tokens`) becomes the primary `access_token` when present.

    If `other_tokens` is absent or does not contain a matching RS token (e.g. CILogon,
    GitHub, or plain Globus OpenID), returns `idp_tokens` unchanged.
    """
    if not isinstance(idp_tokens, dict):
        return idp_tokens

    other_tokens = idp_tokens.get("other_tokens")
    if not isinstance(other_tokens, list) or not other_tokens:
        return idp_tokens

    rs_id = (globus_rs_id or "").strip()
    suffix = (scope_suffix or "iri_api").strip()
    expected_scope = f"https://auth.globus.org/scopes/{rs_id}/{suffix}" if rs_id else ""

    matched: Optional[dict[str, Any]] = None
    for item in other_tokens:
        if not isinstance(item, dict) or not item.get("access_token"):
            continue
        item_rs = str(item.get("resource_server") or "").strip()
        item_scopes = str(item.get("scope") or "").split()
        if rs_id and item_rs == rs_id:
            matched = item
            break
        if expected_scope and expected_scope in item_scopes:
            matched = item
            break
        if not rs_id and suffix and any(s.endswith(f"/{suffix}") for s in item_scopes):
            matched = item
            break

    if not matched:
        return idp_tokens

    normalized = dict(idp_tokens)
    normalized["_globus_raw_tokens"] = dict(idp_tokens)
    normalized["access_token"] = matched["access_token"]
    if matched.get("refresh_token"):
        normalized["refresh_token"] = matched["refresh_token"]
    elif idp_tokens.get("refresh_token"):
        normalized["refresh_token"] = idp_tokens["refresh_token"]
    if matched.get("expires_in") is not None:
        normalized["expires_in"] = matched["expires_in"]
    if matched.get("scope"):
        normalized["scope"] = matched["scope"]
    if matched.get("token_type"):
        normalized["token_type"] = matched["token_type"]

    lqcd_logger.debug(
        "Extracted Globus RS token from other_tokens (resource_server=%s).",
        matched.get("resource_server"),
    )
    return normalized


class LQCDTokenVerifier(TokenVerifier):
    """
    FastMCP TokenVerifier backed by JLab LQCD Globus RS / OIDC validation and
    local account mapping, with bounded in-memory caching and lock coalescing.
    """

    def __init__(
        self,
        cache_ttl_seconds: int = DEFAULT_OAUTH_CACHE_TTL_SECONDS,
        base_url: Optional[str] = None,
    ):
        super().__init__(base_url=base_url)
        self.cache_ttl_seconds = max(0, int(cache_ttl_seconds))
        self._cache: dict[str, dict[str, Any]] = {}
        self._inflight_locks: dict[str, asyncio.Lock] = {}
        self._lock = asyncio.Lock()

    @staticmethod
    def _hash_token(token: str) -> str:
        return hashlib.sha256(token.strip().encode("utf-8")).hexdigest()

    async def _get_cached(self, token_key: str) -> Optional[dict[str, Any]]:
        if self.cache_ttl_seconds <= 0:
            return None
        now = time.time()
        async with self._lock:
            entry = self._cache.get(token_key)
            if entry is None:
                return None
            if now >= entry["cache_expires_at"]:
                self._cache.pop(token_key, None)
                return None
            return entry

    async def _set_cached(
        self, token_key: str, data: dict[str, Any], token_exp: Optional[int]
    ) -> None:
        if self.cache_ttl_seconds <= 0:
            return
        now = time.time()
        cache_expires_at = now + self.cache_ttl_seconds
        if token_exp and token_exp > 0:
            cache_expires_at = min(cache_expires_at, float(token_exp))
        if cache_expires_at <= now:
            return
        entry = dict(data)
        entry["cache_expires_at"] = cache_expires_at
        async with self._lock:
            # Periodic purge of stale entries
            stale = [
                k for k, v in self._cache.items() if now >= v["cache_expires_at"]
            ]
            for k in stale:
                self._cache.pop(k, None)
            self._cache[token_key] = entry

    async def _get_token_lock(self, token_key: str) -> asyncio.Lock:
        async with self._lock:
            lock = self._inflight_locks.get(token_key)
            if lock is None:
                lock = asyncio.Lock()
                self._inflight_locks[token_key] = lock
            return lock

    async def verify_token(self, token: str) -> Optional[AccessToken]:
        raw = (token or "").strip()
        if raw.startswith("Bearer "):
            raw = raw[len("Bearer ") :].strip()
        if not raw:
            return None

        token_key = self._hash_token(raw)
        cached = await self._get_cached(token_key)
        if cached is not None:
            return AccessToken(
                token=raw,
                client_id=cached["client_id"],
                scopes=cached["scopes"],
                expires_at=cached["expires_at"],
                claims=dict(cached["claims"]),
            )

        token_lock = await self._get_token_lock(token_key)
        async with token_lock:
            cached = await self._get_cached(token_key)
            if cached is not None:
                return AccessToken(
                    token=raw,
                    client_id=cached["client_id"],
                    scopes=cached["scopes"],
                    expires_at=cached["expires_at"],
                    claims=dict(cached["claims"]),
                )

            try:
                valid, user_info = await asyncio.to_thread(
                    validate_authorized_token, raw
                )
            except Exception as e:
                lqcd_logger.debug(f"LQCDTokenVerifier validation exception: {e}")
                return None

            if not valid or not isinstance(user_info, dict):
                return None

            local_account = map_user_info_to_account(user_info)
            user_login = (
                user_info.get("email")
                or user_info.get("username")
                or user_info.get("preferred_username")
                or user_info.get("sub")
                or user_info.get("login")
                or "unknown"
            )

            if not local_account:
                lqcd_logger.warning(
                    "MCP OAuth token is valid for '%s' but has no local account mapping.",
                    user_login,
                )
                return None

            allow_mcp = can_user_launch_mcp(user_login) or can_user_launch_mcp(
                local_account
            )

            introspect = user_info.get("globus_introspect")
            if not isinstance(introspect, dict) and hasattr(introspect, "data"):
                introspect = getattr(introspect, "data", {})
            if not isinstance(introspect, dict):
                introspect = {}

            exp_raw = user_info.get("exp") or introspect.get("exp")
            expires_at: Optional[int] = None
            if isinstance(exp_raw, (int, float)) and exp_raw > 0:
                expires_at = int(exp_raw)

            scope_str = str(
                user_info.get("scope") or introspect.get("scope") or ""
            ).strip()
            scopes = scope_str.split() if scope_str else []
            client_id = str(
                introspect.get("client_id") or user_info.get("sub") or local_account
            )

            claims = {
                "local_account": local_account,
                "user_id": user_login,
                "allow_mcp": allow_mcp,
                "sub": user_info.get("sub") or user_login,
            }

            await self._set_cached(
                token_key,
                {
                    "client_id": client_id,
                    "scopes": scopes,
                    "expires_at": expires_at,
                    "claims": claims,
                },
                token_exp=expires_at,
            )

            lqcd_logger.info(
                "MCP bearer token verified for '%s' -> local account '%s' (allow_mcp=%s).",
                user_login,
                local_account,
                allow_mcp,
            )
            return AccessToken(
                token=raw,
                client_id=client_id,
                scopes=scopes,
                expires_at=expires_at,
                claims=claims,
            )


class GlobusOAuthProxy(OAuthProxy):
    """
    FastMCP OAuthProxy subclass that extracts Globus Resource Server tokens from
    Globus's `other_tokens` array during authorization-code exchange.
    """

    def __init__(
        self,
        *,
        globus_rs_id: Optional[str] = None,
        globus_rs_scope_suffix: Optional[str] = None,
        **kwargs: Any,
    ):
        self._globus_rs_id = globus_rs_id
        self._globus_rs_scope_suffix = globus_rs_scope_suffix
        super().__init__(**kwargs)

    async def exchange_authorization_code(
        self,
        client: OAuthClientInformationFull,
        authorization_code: AuthorizationCode,
    ) -> OAuthToken:
        code_model = await self._code_store.get(key=authorization_code.code)
        if code_model is not None and isinstance(code_model.idp_tokens, dict):
            normalized_tokens = extract_globus_target_token(
                code_model.idp_tokens,
                globus_rs_id=self._globus_rs_id,
                scope_suffix=self._globus_rs_scope_suffix,
            )
            if normalized_tokens is not code_model.idp_tokens:
                code_model.idp_tokens = normalized_tokens
                ttl = max(1, int(code_model.expires_at - time.time()))
                await self._code_store.put(
                    key=authorization_code.code, value=code_model, ttl=ttl
                )

        return await super().exchange_authorization_code(client, authorization_code)


class SessionIdentityMiddleware(Middleware):
    """
    Automatically binds the verified FastMCP AccessToken identity (`local_account`,
    `allow_mcp`) into `lqcd_session_manager()` so OAuth / Bearer clients can call
    Slurm tools immediately without manually invoking `validate_user`.
    """

    async def on_request(self, context: MiddlewareContext, call_next):
        # Skip during "initialize": the HTTP request has no mcp-session-id header yet,
        # and reading fastmcp_ctx.session_id during initialize would permanently cache a
        # synthetic UUID on the session instead of the real StreamableHTTP mcp-session-id.
        if context.method != "initialize":
            try:
                access_token = get_access_token()
                fastmcp_ctx = context.fastmcp_context
                if access_token is not None and fastmcp_ctx is not None:
                    sid = fastmcp_ctx.session_id
                    claims = access_token.claims or {}
                    local_account = claims.get("local_account")
                    allow_mcp = bool(claims.get("allow_mcp", False))
                    if sid and local_account:
                        existing = await lqcd_session_manager().get_resource(
                            sid, "username"
                        )
                        if existing != local_account:
                            await lqcd_session_manager().register(
                                sid, "username", local_account
                            )
                            await lqcd_session_manager().register(
                                sid, "allow_mcp", allow_mcp
                            )
                            lqcd_logger.info(
                                "Auto-bound MCP session '%s' to local account '%s' (allow_mcp=%s).",
                                sid,
                                local_account,
                                allow_mcp,
                            )
            except Exception as e:
                lqcd_logger.debug(f"SessionIdentityMiddleware sync skipped: {e}")

        return await call_next(context)


def _resolve_oauth_storage(storage_dir: Optional[str]):
    """Create a persistent FileTreeStore for OAuth DCR clients/tokens when possible."""
    if not storage_dir:
        store_file = os.getenv("LQCDMCP_MCP_SERVERS_STORE")
        if store_file:
            storage_dir = str(Path(store_file).resolve().parent / "oauth_store")
        else:
            storage_dir = str(Path(__file__).resolve().parent / ".oauth_store")

    try:
        from key_value.aio.stores.filetree import (
            FileTreeStore,
            FileTreeV1CollectionSanitizationStrategy,
            FileTreeV1KeySanitizationStrategy,
        )

        target = Path(storage_dir)
        target.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(target, 0o700)
        except OSError:
            pass
        return (
            FileTreeStore(
                data_directory=target,
                key_sanitization_strategy=FileTreeV1KeySanitizationStrategy(target),
                collection_sanitization_strategy=FileTreeV1CollectionSanitizationStrategy(
                    target
                ),
                auto_create=True,
            ),
            target,
        )
    except Exception as e:
        lqcd_logger.warning(
            f"Persistent OAuth FileTreeStore unavailable ({e}); using in-memory OAuth storage."
        )
        return None, None


def _resolve_jwt_signing_key(
    storage_path: Optional[Path],
    client_secret: Optional[str],
    globus_rs_secret: Optional[str],
) -> str:
    """
    Obtain a stable JWT signing key so FastMCP OAuth tokens remain valid across
    proxy restarts (especially when upstream Globus client_secret is empty for PKCE apps).
    """
    env_key = (os.getenv("MCP_OAUTH_JWT_SIGNING_KEY") or "").strip()
    if env_key:
        return env_key

    # Derive deterministically from configured server-side secret if available
    seed_secret = (client_secret or globus_rs_secret or "").strip()
    if seed_secret:
        return hashlib.sha256(
            f"jlab-lqcd-mcp-oauth-jwt:{seed_secret}".encode("utf-8")
        ).hexdigest()

    # Otherwise persist a generated key in storage_path (0600)
    if storage_path is not None:
        key_file = storage_path / ".jwt_signing_key"
        try:
            if key_file.is_file():
                existing = key_file.read_text(encoding="utf-8").strip()
                if existing:
                    return existing
            generated = secrets.token_urlsafe(48)
            key_file.write_text(generated + "\n", encoding="utf-8")
            try:
                os.chmod(key_file, 0o600)
            except OSError:
                pass
            return generated
        except OSError as e:
            lqcd_logger.warning(f"Could not persist OAuth JWT signing key: {e}")

    return secrets.token_urlsafe(48)


def build_mcp_oauth_provider(mount_path: str = "/jlab") -> Optional[MultiAuth]:
    """
    Build the MultiAuth provider (GlobusOAuthProxy + raw LQCDTokenVerifier) when
    `MCP_OAUTH_ENABLED=true`. Returns None when MCP OAuth is disabled.
    """
    enabled = os.getenv("MCP_OAUTH_ENABLED", "false").lower() == "true"
    if not enabled:
        return None

    base_origin = (os.getenv("MCP_OAUTH_BASE_URL") or "").strip().rstrip("/")
    if not base_origin:
        msg = (
            "MCP_OAUTH_ENABLED=true but MCP_OAUTH_BASE_URL is not set "
            "(e.g. https://<proxy-host>:8000). Refusing to start /jlab/ unauthenticated."
        )
        lqcd_logger.error(msg)
        raise RuntimeError(msg)

    oidc_info = get_oidc_auth_info()
    if oidc_info is None:
        msg = (
            "MCP_OAUTH_ENABLED=true but OIDC auth info is not loaded. "
            "Refusing to start /jlab/ unauthenticated."
        )
        lqcd_logger.error(msg)
        raise RuntimeError(msg)

    if not oidc_info.client_id:
        msg = (
            "MCP_OAUTH_ENABLED=true but OIDC client_id is empty. "
            "Refusing to start /jlab/ unauthenticated."
        )
        lqcd_logger.error(msg)
        raise RuntimeError(msg)

    clean_mount = "/" + mount_path.strip("/") if mount_path.strip("/") else ""
    proxy_base_url = f"{base_origin}{clean_mount}"

    redirect_path = (os.getenv("MCP_OAUTH_REDIRECT_PATH") or "/oauth/callback").strip()
    if not redirect_path.startswith("/"):
        redirect_path = "/" + redirect_path

    require_consent = (
        os.getenv("MCP_OAUTH_REQUIRE_CONSENT", "true").lower() == "true"
    )
    storage_dir_env = (os.getenv("MCP_OAUTH_STORAGE_DIR") or "").strip() or None
    client_storage, storage_path = _resolve_oauth_storage(storage_dir_env)

    upstream_client_secret = (oidc_info.client_secret or "").strip() or None
    jwt_signing_key = _resolve_jwt_signing_key(
        storage_path, upstream_client_secret, oidc_info.globus_rs_secret
    )

    provider_name = (oidc_info.provider or "").lower().strip()
    extra_authorize_params: dict[str, str] = {}
    if oidc_info.scope:
        extra_authorize_params["scope"] = oidc_info.scope
    if provider_name == "globus":
        # Request refresh tokens from Globus Auth so Codex Desktop stays signed in
        extra_authorize_params["access_type"] = "offline"
        request_mfa = (
            os.getenv("GLOBUS_REQUEST_MFA", "").strip().lower() == "true"
            or os.getenv("GLOBUS_REQUIRE_MFA", "false").strip().lower() == "true"
        )
        required_domain = (
            os.getenv("GLOBUS_SESSION_REQUIRED_DOMAIN", "").strip()
            or os.getenv("GLOBUS_ALLOWED_IDP_DOMAINS", "").strip()
        )
        if required_domain:
            extra_authorize_params["session_required_single_domain"] = required_domain
        if request_mfa:
            if required_domain:
                extra_authorize_params["session_required_mfa"] = "true"
                lqcd_logger.info(
                    f"Globus OAuth 2.1 proxy configured to request MFA (session_required_mfa=true, session_required_single_domain={required_domain})."
                )
            else:
                lqcd_logger.warning(
                    "GLOBUS_REQUEST_MFA=true requires GLOBUS_SESSION_REQUIRED_DOMAIN (e.g. 'jlab.org') for Globus Auth; skipping session_required_mfa."
                )

    token_verifier = LQCDTokenVerifier(base_url=proxy_base_url)

    oauth_proxy = GlobusOAuthProxy(
        upstream_authorization_endpoint=oidc_info.authorization_url,
        upstream_token_endpoint=oidc_info.token_url,
        upstream_client_id=oidc_info.client_id,
        upstream_client_secret=upstream_client_secret,
        token_verifier=token_verifier,
        base_url=proxy_base_url,
        redirect_path=redirect_path,
        forward_pkce=True,
        forward_resource=False,  # Globus/GitHub reject unknown RFC 8707 resource params
        token_endpoint_auth_method="none" if not upstream_client_secret else None,
        extra_authorize_params=extra_authorize_params or None,
        client_storage=client_storage,
        jwt_signing_key=jwt_signing_key,
        require_authorization_consent=require_consent,
        globus_rs_id=oidc_info.globus_rs_id,
        globus_rs_scope_suffix=oidc_info.globus_rs_scope_suffix,
    )

    # MultiAuth accepts:
    # 1) FastMCP OAuth 2.1 JWTs issued to Codex Desktop / VS Code / Claude Desktop / Cursor
    # 2) Direct Globus RS / OIDC Bearer tokens from get_globus_token.sh, lqcd_auth_ui.py, or Dashboard
    # 3) Short-lived proxy-issued internal bridge tokens for remote Slurm backend Codex sessions
    bridge_verifier = InternalBridgeTokenVerifier(base_url=proxy_base_url)
    multi_auth = MultiAuth(
        server=oauth_proxy,
        verifiers=[token_verifier, bridge_verifier],
        base_url=proxy_base_url,
    )

    full_callback_url = f"{proxy_base_url}{redirect_path}"
    lqcd_logger.info(
        "MCP OAuth 2.1 enabled (provider=%s, resource=%s/, callback=%s, consent=%s).",
        oidc_info.provider,
        proxy_base_url,
        full_callback_url,
        require_consent,
    )
    return multi_auth


def mount_oauth_well_known_routes(
    app: FastAPI, auth_provider: MultiAuth, mount_path: str = "/jlab"
) -> None:
    """
    Register RFC 9728 / RFC 8414 `/.well-known/*` discovery routes at the root of `proxy_app`
    (MUST be called before mounting any catch-all root app such as IRI at `/`).
    """
    wk_routes = auth_provider.get_well_known_routes(mcp_path="/")
    existing_paths: set[str] = set()
    authz_endpoint = None
    resource_endpoint = None

    for route in wk_routes:
        app.router.routes.append(route)
        path = getattr(route, "path", "")
        existing_paths.add(path)
        if path.startswith("/.well-known/oauth-authorization-server"):
            authz_endpoint = route.endpoint
        elif path.startswith("/.well-known/oauth-protected-resource"):
            resource_endpoint = route.endpoint

    clean_mount = "/" + mount_path.strip("/") if mount_path.strip("/") else ""

    # Compatibility aliases for clients that omit trailing slash or probe root well-known paths
    if resource_endpoint is not None:
        for alias in (
            f"/.well-known/oauth-protected-resource{clean_mount}",
            "/.well-known/oauth-protected-resource",
        ):
            if alias and alias not in existing_paths:
                app.router.routes.append(
                    Route(
                        alias,
                        endpoint=resource_endpoint,
                        methods=["GET", "HEAD", "OPTIONS"],
                    )
                )
                existing_paths.add(alias)

    if authz_endpoint is not None:
        if "/.well-known/oauth-authorization-server" not in existing_paths:
            app.router.routes.append(
                Route(
                    "/.well-known/oauth-authorization-server",
                    endpoint=authz_endpoint,
                    methods=["GET", "HEAD", "OPTIONS"],
                )
            )
            existing_paths.add("/.well-known/oauth-authorization-server")

    lqcd_logger.info(
        "Registered MCP OAuth discovery routes on proxy root: %s",
        sorted(existing_paths),
    )
