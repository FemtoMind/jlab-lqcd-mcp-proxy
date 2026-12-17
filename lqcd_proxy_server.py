# This is the top level mcp server for lqcd ananlysis tasks.
# This server uses FastAPI to route http requests to different mcp servers.
# This implementation is better than the FastMCP Proxy implementation.
# In addtion, a client can directly connect to a backend server once the
# the client specify the backend server in the request. This is very useful
# to launch mcp severs on remote cluster using slurm.
# Furthermore, this proxy server keeps the session state of connected pairs.
import argparse
import asyncio
import ipaddress
import socket
import time
import json
import os
import sys
from urllib.parse import urlparse
from fastapi.security import HTTPBearer
import httpx
from fastapi import Depends, FastAPI, Request, Response, HTTPException
from fastapi.responses import Response, HTMLResponse, JSONResponse
from fastmcp import FastMCP, Context
from fastmcp.utilities.logging import configure_logging as fastmcp_configure_logging
from fastmcp.server.middleware import MiddlewareContext
from starlette.types import Message
import uvicorn
import importlib.metadata
from packaging import version
from uvicorn.config import LOGGING_CONFIG

# Our own logger
import logging
from lqcd_logger import lqcd_logger, setup_lqcd_file_logger, is_logging_to_file
from security_logger import (
    is_suspicious_path,
    log_security_event,
    reset_request_context,
    security_rate_limiter,
    set_request_context,
    setup_security_logger,
)

# Global settings
import lqcd_mcp_settings
from lqcd_mcp_settings import load_server_env

# load .server_env file
_env_file_path = load_server_env(override=True)


def _apply_systemd_credentials() -> None:
    """
    When launched by systemd with LoadCredentialEncrypted=, override secret paths
    and GLOBUS_RS_SECRET from the private in-memory $CREDENTIALS_DIRECTORY so
    plaintext secrets never need to exist on disk under /usr/local/lqcd_proxy/.
    """
    cred_dir = (os.getenv("CREDENTIALS_DIRECTORY") or "").strip()
    if not cred_dir or not os.path.isdir(cred_dir):
        return

    privkey_cred = os.path.join(cred_dir, "privkey")
    if os.path.isfile(privkey_cred):
        os.environ["PROXY_KEY_FILE"] = privkey_cred
        lqcd_logger.info(
            "Loaded TLS private key path from systemd encrypted credential (in-memory)."
        )

    oidc_cred = os.path.join(cred_dir, "oidc")
    if os.path.isfile(oidc_cred):
        os.environ["LQCDMCP_OIDC_INFO_FILE"] = oidc_cred
        lqcd_logger.info(
            "Loaded OIDC config path from systemd encrypted credential (in-memory)."
        )

    rs_secret_cred = os.path.join(cred_dir, "globus_rs_secret")
    if os.path.isfile(rs_secret_cred):
        try:
            with open(rs_secret_cred, "r", encoding="utf-8") as f:
                rs_secret_val = f.read().strip()
            if rs_secret_val:
                os.environ["GLOBUS_RS_SECRET"] = rs_secret_val
                lqcd_logger.info(
                    "Loaded GLOBUS_RS_SECRET from systemd encrypted credential (in-memory)."
                )
        except OSError as e:
            lqcd_logger.error(
                f"Failed reading globus_rs_secret from systemd credentials: {e}"
            )


# check log file name
log_file_name = os.getenv("PROXY_LOG_FILE")
if log_file_name:
    setup_lqcd_file_logger(log_file_name)

# Apply systemd encrypted credentials AFTER load_server_env(override=True) and logger init
_apply_systemd_credentials()

# initialize dedicated security.log (JSON Lines for Splunk) and reload rate limits from .server_env
setup_security_logger()
security_rate_limiter.reload_config()

if _env_file_path:
    lqcd_logger.info(f"Loaded .server_env from: {_env_file_path}")
else:
    lqcd_logger.error("No .server_env file found.")
    sys.exit(1)
# Check whether we are running inside jlab network
_jlab_slurm = os.getenv("MCP_USE_JLAB_SLURM", "true").lower() == "true"

# check debug mode
_debug = os.getenv("DEBUG", "false").lower() == "true"

if _jlab_slurm:
    lqcd_logger.info("Our server uses Jlab slurm system.")
else:
    lqcd_logger.info("Our server uses local test slurm system.")

if _debug:
    lqcd_logger.setLevel(logging.DEBUG)
    if is_logging_to_file():
        logging.getLogger("fastmcp").setLevel(logging.DEBUG)
        logging.getLogger("mcp").setLevel(logging.DEBUG)
    else:
        fastmcp_configure_logging(level=logging.DEBUG)
    lqcd_logger.debug("Debug mode is enabled.")
else:
    lqcd_logger.setLevel(logging.INFO)
    if is_logging_to_file():
        logging.getLogger("fastmcp").setLevel(logging.INFO)
        logging.getLogger("mcp").setLevel(logging.INFO)
    else:
        fastmcp_configure_logging(level=logging.INFO)
    lqcd_logger.info("Debug mode is disabled.")

# check whether we are integrated inside IRI
_iri_integration = os.getenv("IRI_INTEGRATION", "true").lower() == "true"
if _iri_integration:
    lqcd_logger.info("Our server is integrated with IRI.")
else:
    lqcd_logger.info("Our server is not integrated with IRI.")

# get IRI path from .server_env
if _iri_integration:
    _iri_path = os.getenv("IRI_DIR")
    if not _iri_path:
        lqcd_logger.error("IRI_DIR is not set")
        sys.exit(1)
    lqcd_logger.info(f"IRI directory: {_iri_path}")


lqcd_logger.info("Loading .server_env file... done.")


# check whether fastmcp is version 3.0.0 or higher
def fastmcp_version_3() -> bool:
    """Check whether fastmcp is version 3.0.0 or higher."""
    try:
        fastmcp_version = importlib.metadata.version("fastmcp")
        return version.parse(fastmcp_version) >= version.parse("3.0.0")
    except importlib.metadata.PackageNotFoundError:
        return False


if fastmcp_version_3() == True:
    lqcd_mcp_settings.is_fastmcp_version_3 = True

# Load OIDC config and user mapping before building MCP app so native MCP OAuth 2.1 can configure routes
from lqcd_oidc_auth import (
    auth_router,
    can_user_launch_mcp,
    read_oidc_auth_info,
    load_user_account_mapping,
)
read_oidc_auth_info()
load_user_account_mapping()

from lqcd_mcp_main import lqcd_mcp_main, create_lqcd_mcp_main_app, setup_mcp_servers
from mcp_oauth import (
    BRIDGE_TOKEN_HEADER,
    SessionIdentityMiddleware,
    build_mcp_oauth_provider,
    get_bridge_token_manager,
    mount_oauth_well_known_routes,
)

try:
    mcp_oauth_provider = build_mcp_oauth_provider(mount_path="/jlab")
except RuntimeError as e:
    lqcd_logger.critical(f"Fatal OAuth configuration error: {e}")
    log_security_event(
        "oauth_startup_failure",
        f"Fatal OAuth configuration error: {e}",
        severity="CRITICAL",
        action="startup_aborted",
    )
    sys.exit(1)
_protect_cloud_routes = (
    os.getenv("MCP_OAUTH_PROTECT_CLOUD", "true").lower() == "true"
)
lqcd_mcp_main_app = create_lqcd_mcp_main_app(
    auth_provider=mcp_oauth_provider,
    extra_middleware=[SessionIdentityMiddleware()] if mcp_oauth_provider else None,
)

# our own session manager
from session_manager import lqcd_session_manager

# Data class to define backend serve url
from common_data import SlurmMcpServer

from contextlib import asynccontextmanager
from slurm_mcp_server import lqcd_mcp_servers, lqcd_slurm_manager, run_slurm_command


# Scan slurm jobs every 60 seconds
async def scan_slurm_jobs():
    """Background task running every 60 seconds to scan slurm jobs."""
    # Add any setup before the loop if needed
    lqcd_logger.info(
        "Starting periodic background task (every 60 seconds) to scan slurm jobs."
    )
    # Run initial scan on startup to verify any live jobs loaded from store
    try:
        await lqcd_slurm_manager.scan_slurm_jobs()
    except Exception as e:
        lqcd_logger.error(f"Error in initial slurm job scanning: {e}")

    while True:
        try:
            await asyncio.sleep(60)
            # scan all available slurm jobs to see whether they are still running
            # if not running, remove them from the map
            lqcd_logger.debug("Scanning slurm jobs...")
            await lqcd_slurm_manager.scan_slurm_jobs()
        except asyncio.CancelledError:
            lqcd_logger.info("Slurm job scanning task cancelled during shutdown.")
            break
        except Exception as e:
            lqcd_logger.error(f"Error in slurm job scanning task: {e}")
            await asyncio.sleep(60)


# Eventual task to check idel clients and close them
async def check_idle_clients():
    """Another background task running every 10 seconds."""
    lqcd_logger.info("Starting background task to check idel clients.")
    while True:
        try:
            # Your 10s logic here
            await asyncio.sleep(300)
        except asyncio.CancelledError:
            lqcd_logger.info("Idle client checking task cancelled during shutdown.")
            break
        except Exception as e:
            lqcd_logger.error(f"Error in idle client checking task: {e}")
            await asyncio.sleep(300)


@asynccontextmanager
async def proxy_app_lifespan(app):
    """Custom lifespan to attach our background tasks alongside FastMCP's."""
    # Initialize session manager
    lqcd_session_manager()

    # Read OIDC authentication configuration from file
    read_oidc_auth_info()
    # Load user account mapping from file
    load_user_account_mapping()

    # Setup MCP servers
    await setup_mcp_servers()

    # Load persistent slurm mcp servers from storage file
    lqcd_mcp_servers.load_from_store()

    # Log all routes to diagnose routing precedence
    lqcd_logger.info("Registered routes:")
    for r in app.routes:
        lqcd_logger.info(f"Route: {getattr(r, 'path', 'N/A')} ({type(r).__name__})")

    async with lqcd_mcp_main_app.router.lifespan_context(app):
        # Now the event loop is ready; launch periodic background task
        scan_slurm_task = asyncio.create_task(scan_slurm_jobs())
        # check_idle_clients_task = asyncio.create_task(check_idle_clients())
        try:
            yield
        finally:
            scan_slurm_task.cancel()
            # check_idle_clients_task.cancel()

            try:
                await asyncio.gather(
                    scan_slurm_task,
                    # check_idle_clients_task,
                    return_exceptions=True,
                )
            except asyncio.CancelledError:
                pass


# Initialize FastAPI app (always disable public Swagger/ReDoc/OpenAPI endpoints)
proxy_app = FastAPI(
    title="Jefferson Lab LQCD MCP FastAPI Dynamic Proxy Server",
    lifespan=proxy_app_lifespan,
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)
security = HTTPBearer()


# Add a backend server to the map (this is called when the mcp server is started)
async def register_cloud_server(
    mcp_name: str, server_url: str, owner: str, job_id: int, job_name: str
):
    server = SlurmMcpServer(
        mcp_name=mcp_name,
        url=server_url,
        owner=owner,
        slurm_job_id=job_id,
        slurm_job_name=job_name,
        slurm_job_state="RUNNING",
        error_message="",
        valid=True,
    )
    await lqcd_mcp_servers.add_slurm_mcp_server(server)
    lqcd_logger.info(f"Added backend server: {server}")


# Remove a backend server from the map
async def delete_cloud_server(mcp_name: str):
    done = await lqcd_mcp_servers.remove_slurm_mcp_server(mcp_name)
    if done:
        lqcd_logger.info(f"Removed backend server: {mcp_name}")
    else:
        lqcd_logger.warning(f"Backend server not found: {mcp_name}")


# Get a backend server from the map
async def get_cloud_server(mcp_name: str) -> SlurmMcpServer | None:
    server = await lqcd_mcp_servers.get_slurm_mcp_server(mcp_name)
    if server:
        return server
    else:
        lqcd_logger.warning(f"Backend server not found: {mcp_name}")
        return None


# Patch the server's listing brain
# We override the instance method to filter tools based on tags
if lqcd_mcp_settings.is_fastmcp_version_3 == False:
    _original_list = lqcd_mcp_main._list_tools


async def filtered_list_tools():
    all_tools = await _original_list()
    # Return only tools that DON'T have the 'hidden' tag
    return [t for t in all_tools if "internal" not in (t.tags or [])]


if lqcd_mcp_settings.is_fastmcp_version_3 == False:
    lqcd_mcp_main._list_tools = filtered_list_tools

# Include the Slurm MCP Web Dashboard router before mounting /jlab
from dashboard_auth import get_dashboard_user
from dashboard_router import dashboard_router, STATIC_GUIDE_HTML_PATH
proxy_app.include_router(dashboard_router)


@proxy_app.get("/guide", response_class=HTMLResponse)
@proxy_app.get("/guide.html", response_class=HTMLResponse)
@proxy_app.get("/help", response_class=HTMLResponse)
@proxy_app.get("/help.html", response_class=HTMLResponse)
@proxy_app.get("/howto", response_class=HTMLResponse)
@proxy_app.get("/howto.html", response_class=HTMLResponse)
async def proxy_serve_guide_page(
    request: Request,
    current_user: str = Depends(get_dashboard_user),
):
    """Serve user documentation guide HTML (authenticated users only)."""
    if not os.path.isfile(STATIC_GUIDE_HTML_PATH):
        raise HTTPException(
            status_code=404,
            detail=f"Guide static asset not found at {STATIC_GUIDE_HTML_PATH}",
        )
    with open(STATIC_GUIDE_HTML_PATH, "r", encoding="utf-8") as f:
        html_content = f.read()
    return HTMLResponse(
        content=html_content,
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate",
            "Pragma": "no-cache",
        },
    )


# Mount the main mcp server
# Something needs to be decided on the path
if mcp_oauth_provider is not None:
    mount_oauth_well_known_routes(proxy_app, mcp_oauth_provider, mount_path="/jlab")
proxy_app.mount("/jlab", lqcd_mcp_main_app)


# Network allowlists for internal /server management endpoints.
# - GET/DELETE /server* are restricted strictly to loopback (localhost).
# - POST /server (Slurm compute-node registration) is restricted to
#   MCP_REGISTRATION_ALLOWED_CIDRS (defaults to loopback-only when unset).
_LOOPBACK_NETWORKS: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...] = (
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("::1/128"),
)


def _parse_cidr_list(
    raw_value: str | None,
    fallback: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...],
) -> tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...]:
    if not raw_value or not raw_value.strip():
        return fallback
    networks: list[ipaddress.IPv4Network | ipaddress.IPv6Network] = []
    for item in raw_value.split(","):
        token = item.strip()
        if not token:
            continue
        try:
            networks.append(ipaddress.ip_network(token, strict=False))
        except ValueError as e:
            lqcd_logger.warning(
                f"Ignoring invalid CIDR '{token}' in MCP_REGISTRATION_ALLOWED_CIDRS: {e}"
            )
    if not networks:
        lqcd_logger.warning(
            "No valid CIDRs parsed from MCP_REGISTRATION_ALLOWED_CIDRS; falling back to loopback only."
        )
        return fallback
    return tuple(networks)


def _normalize_ip(
    raw_ip: str | None,
) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    if not raw_ip:
        return None
    cleaned = raw_ip.strip().strip("[]")
    if "%" in cleaned:
        cleaned = cleaned.split("%", 1)[0]
    try:
        addr = ipaddress.ip_address(cleaned)
    except ValueError:
        return None
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        return addr.ipv4_mapped
    return addr


def _is_ip_allowed(
    raw_ip: str | None,
    networks: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...],
) -> bool:
    addr = _normalize_ip(raw_ip)
    if addr is None:
        return False
    return any(addr in net for net in networks)


_parsed_registration_networks = _parse_cidr_list(
    os.getenv("MCP_REGISTRATION_ALLOWED_CIDRS"),
    _LOOPBACK_NETWORKS,
)
# Always allow local loopback (127.0.0.0/8, ::1/128) in addition to configured subnets
_registration_allowed_networks: tuple[
    ipaddress.IPv4Network | ipaddress.IPv6Network, ...
] = tuple(dict.fromkeys((*_LOOPBACK_NETWORKS, *_parsed_registration_networks)))
lqcd_logger.info(
    "Allowed CIDRs for POST /server registration: %s",
    ", ".join(str(net) for net in _registration_allowed_networks),
)


def require_localhost(request: Request) -> str:
    """Restrict internal diagnostic/management endpoints to localhost only."""
    client_host = request.client.host if request.client else ""
    if not _is_ip_allowed(client_host, _LOOPBACK_NETWORKS):
        detail = f"Blocked {request.method} {request.url.path} from non-localhost IP '{client_host}'."
        lqcd_logger.warning(f"SECURITY ALERT: {detail}")
        log_security_event(
            "unauthorized_server_mgmt",
            detail,
            severity="MEDIUM",
            action="blocked",
            client_ip=client_host,
            method=request.method,
            path=request.url.path,
            status_code=403,
        )
        raise HTTPException(
            status_code=403,
            detail="Forbidden: endpoint is only accessible from localhost.",
        )
    return client_host


def require_registration_subnet(request: Request) -> str:
    """Restrict POST /server registration to configured internal subnets."""
    client_host = request.client.host if request.client else ""
    if not _is_ip_allowed(client_host, _registration_allowed_networks):
        detail = f"Blocked {request.method} {request.url.path} registration from unauthorized IP '{client_host}'."
        lqcd_logger.warning(f"SECURITY ALERT: {detail}")
        log_security_event(
            "unauthorized_server_registration",
            detail,
            severity="HIGH",
            action="blocked",
            client_ip=client_host,
            method=request.method,
            path=request.url.path,
            status_code=403,
        )
        raise HTTPException(
            status_code=403,
            detail="Forbidden: server registration is only allowed from authorized subnets.",
        )
    return client_host


_registration_port_min: int = int(os.getenv("MCP_REGISTRATION_PORT_MIN", "8000"))
_registration_port_max: int = int(os.getenv("MCP_REGISTRATION_PORT_MAX", "8100"))
if _registration_port_min > _registration_port_max:
    _registration_port_min, _registration_port_max = (
        _registration_port_max,
        _registration_port_min,
    )


async def _validate_registration_server_url(server_url: str) -> list[str]:
    """Ensure registered backend server_url uses http(s), an allowed port range
    (default 8000-8100), and points to an allowed subnet.
    Returns normalized resolved IP strings."""
    parsed = urlparse(server_url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise HTTPException(
            status_code=400,
            detail="Invalid server_url: must be a valid http or https URL with a host.",
        )

    try:
        effective_port = parsed.port
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Invalid server_url: malformed port number.",
        )
    if effective_port is None:
        effective_port = 443 if parsed.scheme == "https" else 80

    if not (_registration_port_min <= effective_port <= _registration_port_max):
        detail = (
            f"Rejected server_url '{server_url}': port {effective_port} is outside "
            f"allowed registration port range {_registration_port_min}-{_registration_port_max}."
        )
        lqcd_logger.warning(f"SECURITY ALERT: {detail}")
        log_security_event(
            "unauthorized_server_registration",
            detail,
            severity="HIGH",
            action="blocked",
            status_code=403,
            metadata={
                "server_url": server_url,
                "port": effective_port,
                "allowed_port_range": f"{_registration_port_min}-{_registration_port_max}",
            },
        )
        raise HTTPException(
            status_code=403,
            detail=(
                f"Forbidden: server_url port {effective_port} is outside allowed range "
                f"{_registration_port_min}-{_registration_port_max}."
            ),
        )

    host = parsed.hostname
    resolved_ips: list[str]
    if _normalize_ip(host) is not None:
        resolved_ips = [host]
    else:
        try:
            addr_infos = await asyncio.to_thread(socket.getaddrinfo, host, None)
            resolved_ips = list(
                {
                    info[4][0]
                    for info in addr_infos
                    if info[4] and isinstance(info[4][0], str)
                }
            )
        except socket.gaierror as e:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid server_url: could not resolve host '{host}': {e}",
            )

    if not resolved_ips or not all(
        _is_ip_allowed(ip, _registration_allowed_networks) for ip in resolved_ips
    ):
        detail = f"Rejected server_url '{server_url}' (resolved IPs: {resolved_ips}) outside allowed subnets."
        lqcd_logger.warning(f"SECURITY ALERT: {detail}")
        log_security_event(
            "unauthorized_server_registration",
            detail,
            severity="HIGH",
            action="blocked",
            status_code=403,
            metadata={"server_url": server_url, "resolved_ips": resolved_ips},
        )
        raise HTTPException(
            status_code=403,
            detail="Forbidden: server_url host must be within the allowed registration subnets.",
        )
    normalized: list[str] = []
    for ip in resolved_ips:
        addr = _normalize_ip(ip)
        if addr is not None:
            normalized.append(str(addr))
    return normalized


_verify_registration_slurm = (
    os.getenv("MCP_REGISTRATION_VERIFY_SLURM", "true").lower() == "true"
)
_require_registration_token = (
    os.getenv("MCP_REGISTRATION_REQUIRE_TOKEN", "true").lower() == "true"
)


async def _verify_registration_with_slurm(
    request: Request,
    mcp_name: str,
    server_url: str,
    resolved_server_ips: list[str],
    owner: str,
    parsed_job_id: int,
    job_name: str,
) -> None:
    """
    Verify a POST /server registration directly against Slurm and existing server state
    to prevent inside-subnet spoofing, owner impersonation, and route hijacking.
    """
    client_host = request.client.host if request.client else ""
    norm_client_ip = str(_normalize_ip(client_host) or client_host)

    def _reject(status_code: int, detail: str, metadata: dict | None = None) -> None:
        lqcd_logger.warning(f"SECURITY ALERT: {detail}")
        log_security_event(
            "unauthorized_server_registration",
            detail,
            severity="HIGH",
            action="blocked",
            client_ip=client_host,
            user=owner,
            method=request.method,
            path=request.url.path,
            status_code=status_code,
            metadata=metadata,
        )
        raise HTTPException(status_code=status_code, detail=detail)

    if parsed_job_id <= 0:
        _reject(400, f"Invalid job_id '{parsed_job_id}': must be a positive Slurm job ID.")

    if job_name != mcp_name:
        _reject(
            403,
            f"Registration mismatch: job_name '{job_name}' does not match mcp_name '{mcp_name}'.",
            {"mcp_name": mcp_name, "job_name": job_name, "job_id": parsed_job_id},
        )

    # Reject overwriting an active server owned by a different user
    existing = await lqcd_mcp_servers.get_slurm_mcp_server(mcp_name)
    if (
        existing is not None
        and existing.slurm_job_state in ("RUNNING", "PENDING")
        and existing.owner
        and existing.owner != owner
    ):
        _reject(
            409,
            f"Cannot overwrite active MCP server '{mcp_name}' owned by '{existing.owner}' (attempted by '{owner}').",
            {"mcp_name": mcp_name, "existing_owner": existing.owner, "attempted_owner": owner},
        )

    if not can_user_launch_mcp(owner):
        _reject(
            403,
            f"User '{owner}' is not authorized to register interactive MCP servers.",
            {"mcp_name": mcp_name, "owner": owner, "job_id": parsed_job_id},
        )

    # Pre-registration handshake check (before invoking squeue, so bogus/rogue calls fail fast)
    reg_token = ""
    reg_mgr = None
    if _require_registration_token:
        from registration_tokens import (
            REGISTRATION_TOKEN_HEADER,
            get_registration_token_manager,
        )

        reg_mgr = get_registration_token_manager()
        reg_token = (request.headers.get(REGISTRATION_TOKEN_HEADER) or "").strip()
        tok_ok, tok_reason = await reg_mgr.validate_token(
            reg_token, mcp_name=mcp_name, owner=owner, job_id=parsed_job_id
        )
        if not tok_ok:
            _reject(
                403,
                f"Registration token rejected for '{mcp_name}' (job {parsed_job_id}, owner '{owner}'): {tok_reason}",
                {"mcp_name": mcp_name, "owner": owner, "job_id": parsed_job_id, "reason": tok_reason},
            )

    if _verify_registration_slurm:
        # Query Slurm directly to verify job exists, is RUNNING, matches owner/name, and node IP matches
        try:
            squeue_out = await run_slurm_command(
                ["squeue", f"--job={parsed_job_id}", "--format=%u|%j|%T|%N", "-h"]
            )
        except Exception as e:
            _reject(
                403,
                f"Failed to verify Slurm job {parsed_job_id} during registration: {e}",
                {"mcp_name": mcp_name, "job_id": parsed_job_id},
            )

        lines = [ln.strip() for ln in squeue_out.splitlines() if ln.strip()]
        if not lines:
            _reject(
                403,
                f"Slurm job {parsed_job_id} is not active in squeue; rejecting registration for '{mcp_name}'.",
                {"mcp_name": mcp_name, "job_id": parsed_job_id},
            )

        parts = lines[0].split("|")
        if len(parts) < 4:
            _reject(
                403,
                f"Unexpected squeue output while verifying job {parsed_job_id}.",
                {"mcp_name": mcp_name, "job_id": parsed_job_id},
            )

        slurm_user, slurm_job_name, slurm_state, slurm_nodelist = (
            parts[0].strip(),
            parts[1].strip(),
            parts[2].strip(),
            parts[3].strip(),
        )

        if slurm_state != "RUNNING":
            _reject(
                403,
                f"Slurm job {parsed_job_id} is in state '{slurm_state}' (must be RUNNING) to register '{mcp_name}'.",
                {"mcp_name": mcp_name, "job_id": parsed_job_id, "slurm_state": slurm_state},
            )

        if slurm_user != owner:
            _reject(
                403,
                f"Owner spoof detected: registration claimed owner '{owner}' for Slurm job {parsed_job_id}, actual owner is '{slurm_user}'.",
                {"mcp_name": mcp_name, "job_id": parsed_job_id, "claimed_owner": owner, "slurm_user": slurm_user},
            )

        if slurm_job_name != mcp_name:
            _reject(
                403,
                f"Job name mismatch: registration claimed '{mcp_name}' for Slurm job {parsed_job_id}, actual Slurm JobName is '{slurm_job_name}'.",
                {"mcp_name": mcp_name, "job_id": parsed_job_id, "slurm_job_name": slurm_job_name},
            )

        # Expand allocated Slurm compute node hostnames and verify server_url/client IPs match
        if slurm_nodelist and not slurm_nodelist.startswith("("):
            node_names: list[str] = []
            if any(ch in slurm_nodelist for ch in ("[", ",")):
                try:
                    expanded_out = await run_slurm_command(
                        ["scontrol", "show", "hostnames", slurm_nodelist]
                    )
                    node_names = [n.strip() for n in expanded_out.splitlines() if n.strip()]
                except Exception as e:
                    lqcd_logger.warning(f"Could not expand Slurm nodelist '{slurm_nodelist}': {e}")
            else:
                node_names = [slurm_nodelist]

            allocated_ips: set[str] = set()
            for node in node_names:
                try:
                    infos = await asyncio.to_thread(socket.getaddrinfo, node, None)
                    for info in infos:
                        if info[4] and isinstance(info[4][0], str):
                            addr = _normalize_ip(info[4][0])
                            if addr is not None:
                                allocated_ips.add(str(addr))
                except socket.gaierror:
                    pass

            if allocated_ips:
                # In single-node local test mode, loopback IPs also match the local host
                def _matches_allocated(ip_str: str) -> bool:
                    if ip_str in allocated_ips:
                        return True
                    if not _jlab_slurm and _is_ip_allowed(ip_str, _LOOPBACK_NETWORKS):
                        return True
                    return False

                if not all(_matches_allocated(ip) for ip in resolved_server_ips):
                    _reject(
                        403,
                        f"server_url '{server_url}' (IPs: {resolved_server_ips}) does not match Slurm job {parsed_job_id} allocated nodes {node_names} (IPs: {sorted(allocated_ips)}).",
                        {
                            "mcp_name": mcp_name,
                            "job_id": parsed_job_id,
                            "server_ips": resolved_server_ips,
                            "allocated_ips": sorted(allocated_ips),
                        },
                    )
                if norm_client_ip and not _matches_allocated(norm_client_ip):
                    _reject(
                        403,
                        f"Registration client IP '{norm_client_ip}' does not match Slurm job {parsed_job_id} allocated nodes {node_names} (IPs: {sorted(allocated_ips)}).",
                        {
                            "mcp_name": mcp_name,
                            "job_id": parsed_job_id,
                            "client_ip": norm_client_ip,
                            "allocated_ips": sorted(allocated_ips),
                        },
                    )

    # Atomically consume (burn) the one-time registration token once all checks pass
    if _require_registration_token and reg_mgr is not None:
        tok_ok, tok_reason = await reg_mgr.consume_token(
            reg_token, mcp_name=mcp_name, owner=owner, job_id=parsed_job_id
        )
        if not tok_ok:
            _reject(
                403,
                f"Registration token rejected on commit for '{mcp_name}' (job {parsed_job_id}, owner '{owner}'): {tok_reason}",
                {"mcp_name": mcp_name, "owner": owner, "job_id": parsed_job_id, "reason": tok_reason},
            )


# Add some endpoints to the proxy server
# curl -X 'GET' \
#   'http://127.0.0.1:8000/server' \
#   -H 'accept: application/json'
# Get all backend servers (localhost only)
@proxy_app.get("/server", dependencies=[Depends(require_localhost)])
async def get_cloud_servers():
    return await lqcd_mcp_servers.get_all_slurm_mcp_servers()


# curl -X 'POST' \
#   'http://127.0.0.1:8000/server?mcp_name=test&server_url=http%3A%2F%2F127.0.0.1%3A8123%2Fmcp&owner=chen' \
#   -H 'accept: application/json' \
#   -d ''
# Add a backend server (restricted to MCP_REGISTRATION_ALLOWED_CIDRS + verified against Slurm)
@proxy_app.post("/server", dependencies=[Depends(require_registration_subnet)])
async def add_cloud_server(
    request: Request,
    mcp_name: str,
    server_url: str,
    owner: str,
    job_id: str,
    job_name: str,
):
    resolved_server_ips = await _validate_registration_server_url(server_url)
    try:
        parsed_job_id = int(job_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid job_id: must be an integer.")
    await _verify_registration_with_slurm(
        request,
        mcp_name=mcp_name,
        server_url=server_url,
        resolved_server_ips=resolved_server_ips,
        owner=owner,
        parsed_job_id=parsed_job_id,
        job_name=job_name,
    )
    lqcd_logger.info("Adding cloud server: {}".format(mcp_name))
    await register_cloud_server(mcp_name, server_url, owner, parsed_job_id, job_name)
    return {"status": "success"}


# curl -X 'DELETE' \
#   'http://127.0.0.1:8000/server/test' \
#   -H 'accept: application/json'
# Delete a backend server (localhost only)
@proxy_app.delete("/server/{mcp_name}", dependencies=[Depends(require_localhost)])
async def remove_cloud_server(mcp_name: str):
    await delete_cloud_server(mcp_name)
    return {"status": "success"}


# curl -X 'GET' \
#   'http://127.0.0.1:8000/server/test' \
#   -H 'accept: application/json'
# Get a backend server (localhost only)
@proxy_app.get("/server/{mcp_name}", dependencies=[Depends(require_localhost)])
async def get_cloud_server_url(mcp_name: str):
    server = await get_cloud_server(mcp_name)
    if server:
        return server
    else:
        raise HTTPException(status_code=404, detail="Backend server not found")


# Health check
@proxy_app.get("/")
async def root():
    return {"message": "Server is healthy."}


# include the auth router
proxy_app.include_router(auth_router, prefix="", tags=["auth"])


# Get session id from a request
def get_session_id_from_request(request: Request) -> str | None:
    """Extract session id from the request headers or query parameters."""
    # 1. Try to get ID from Custom Header (Best for internal services)
    # mcp-session-id header is set by FastMCP clients ?
    session_id = request.headers.get("mcp-session-id")

    # 2. If not found, try Authorization Header (Standard for APIs)
    # Format usually: "Bearer session_123"
    if not session_id:
        auth = request.headers.get("authorization")
        if auth and auth.startswith("Bearer "):
            session_id = auth.split(" ")[1]

    # 3. Fallback to Query Params (e.g. DELETE /url?session_id=123)
    if not session_id:
        session_id = request.query_params.get("session_id")

    # 4. Final Fallback: Cookies (for when you do have browsers)
    if not session_id:
        session_id = request.cookies.get("session_id")

    return session_id


# Add custom  middleware
@proxy_app.middleware("http")
async def request_middleware(request: Request, call_next):
    # Redirect exactly /jlab to /jlab/ (using 307 to preserve POST method and body)
    # to prevent the root mount "/" from hijacking the request.
    if request.url.path == "/jlab":
        lqcd_logger.info("Redirecting /jlab to /jlab/ to prevent root mount hijack")
        from fastapi.responses import RedirectResponse

        return RedirectResponse(url="/jlab/", status_code=307)

    start_time = time.time()

    # Log request details
    client_host = request.client.host if request.client else "unknown"
    lqcd_logger.debug(
        f"-> Request: {request.method} {request.url.path} from {client_host}"
    )

    # Bind request context for downstream security event logging
    req_ctx_tokens = set_request_context(
        client_host, request.method, request.url.path
    )
    try:
        # Enforce per-IP HTTP rate limiting & active auth-burst cooldown blocks
        if request.url.path != "/metrics":
            allowed, retry_after, limit_reason = security_rate_limiter.check_http_request(
                client_host, request.method, request.url.path
            )
            if not allowed:
                return JSONResponse(
                    status_code=429,
                    content={"error": "Too Many Requests", "detail": limit_reason},
                    headers={"Retry-After": str(retry_after)},
                )

            if is_suspicious_path(request.url.path, str(request.url.query)):
                log_security_event(
                    "suspicious_path_probe",
                    f"Suspicious scanner/probe path requested: {request.method} {request.url.path}",
                    severity="MEDIUM",
                    action="detected",
                    client_ip=client_host,
                    method=request.method,
                    path=request.url.path,
                )

        if request.method == "DELETE":
            lqcd_logger.info(
                f"-> DELETE Request: {request.method} {request.url.path} from {client_host}"
            )

            lqcd_logger.debug(f"Headers: {dict(request.headers)}")
            lqcd_logger.debug(f"Query Params: {dict(request.query_params)}")
            lqcd_logger.debug(f"Cookies: {request.cookies}")

            session_id = get_session_id_from_request(request)
            lqcd_logger.info(f"session id from request: {session_id}")

            # Client disconnects from cloud server
            if request.url.path.startswith("/cloud"):
                lqcd_logger.info(f"Client disconnects from backend server")
                if session_id:
                    lqcd_logger.info(
                        f"Cleaning up cloud server data for session id: {session_id}"
                    )
                    await lqcd_session_manager().cleanup(session_id)
            elif request.url.path.startswith("/jlab"):
                lqcd_logger.info(f"Client disconnects from jlab proxy server")
                if session_id and await lqcd_session_manager().session_exists(session_id):
                    lqcd_logger.info(
                        f"Cleaning up jlab proxy server data for session id: {session_id}"
                    )
                    await lqcd_session_manager().cleanup(session_id)

        # Process the request
        has_error = False
        try:
            response = await call_next(request)
        except asyncio.CancelledError:
            lqcd_logger.error("Request cancelled")
            response = Response("Request cancelled", status_code=499)
            has_error = True
        except Exception as e:
            lqcd_logger.error("Request failed: {}".format(e))
            response = Response("Request failed", status_code=500)
            has_error = True

        process_time = time.time() - start_time

        # Track 401/403 authentication & authorization failures for Splunk + burst blocking
        if response.status_code in (401, 403):
            if response.status_code == 401:
                log_security_event(
                    "auth_failure",
                    f"Unauthorized request ({response.status_code}) to {request.method} {request.url.path}",
                    severity="LOW",
                    action="rejected",
                    client_ip=client_host,
                    method=request.method,
                    path=request.url.path,
                    status_code=401,
                )
            security_rate_limiter.record_auth_failure(
                client_host, request.method, request.url.path, response.status_code
            )

        # Log response details
        lqcd_logger.info(
            f"<- Response: {request.method} {request.url.path} returned {response.status_code} in {process_time:.4f}s"
        )

        if has_error:
            session_id = get_session_id_from_request(request)
            if session_id and await lqcd_session_manager().session_exists(session_id):
                lqcd_logger.info(
                    f"Cleaning up jlab proxy server data for session id: {session_id}"
                )
                await lqcd_session_manager().cleanup(session_id)

        return response
    finally:
        reset_request_context(req_ctx_tokens)


# generate a error reporting stream used to construct StreamingResponse
async def _proxy_error_stream(error: str, message: str):
    """Generate a stream of error messages."""
    yield json.dumps({"error": error, "message": message})


# Routing to backend servers.
# DYNAMIC ROUTING & INJECTION LOGIC
@proxy_app.api_route("/cloud/{mcp_name}/{path:path}", methods=["GET", "POST", "DELETE"])
async def mcp_proxy_route(mcp_name: str, path: str, request: Request):
    """
    Catch-all route to forward requests to a specific backend
    while injecting user information into the MCP protocol.
    """

    from starlette.background import BackgroundTask
    from fastapi.responses import StreamingResponse

    # Authenticate BEFORE looking up backend_server so unauthenticated callers
    # always receive 401 and cannot enumerate running backend names (401 vs 404).
    user_context = {"connection_id": f"id_{mcp_name}", "authenticated_by": "jlab-proxy"}
    verified_account: str | None = None
    if _protect_cloud_routes:
        auth_header = request.headers.get("authorization", "")
        bearer_token = (
            auth_header[len("Bearer ") :].strip()
            if auth_header.startswith("Bearer ")
            else ""
        )
        if bearer_token:
            if mcp_oauth_provider is not None:
                access_tok = await mcp_oauth_provider.verify_token(bearer_token)
                if access_tok and isinstance(access_tok.claims, dict):
                    verified_account = access_tok.claims.get("local_account")
            else:
                from dashboard_auth import get_dashboard_user
                from fastapi.security import HTTPAuthorizationCredentials

                try:
                    verified_account = await get_dashboard_user(
                        request,
                        HTTPAuthorizationCredentials(
                            scheme="Bearer", credentials=bearer_token
                        ),
                    )
                except HTTPException:
                    verified_account = None

        if not verified_account:
            headers_401 = {"Content-Type": "application/json"}
            if mcp_oauth_provider is not None:
                base_origin = (os.getenv("MCP_OAUTH_BASE_URL") or "").strip().rstrip("/")
                if base_origin:
                    headers_401["WWW-Authenticate"] = (
                        f'Bearer resource_metadata="{base_origin}/.well-known/oauth-protected-resource/jlab/"'
                    )
            return StreamingResponse(
                _proxy_error_stream(
                    "Unauthorized",
                    "Valid Bearer token required to access backend MCP server.",
                ),
                status_code=401,
                headers=headers_401,
            )

    # Resolve backend endpoint
    lqcd_logger.debug(f"Resolving backend endpoint for {mcp_name}")
    backend_server: SlurmMcpServer | None = await get_cloud_server(mcp_name)
    if not backend_server:
        lqcd_logger.error(f"Backend '{mcp_name}' not found")
        return StreamingResponse(
            _proxy_error_stream("Backend not found", "Backend not found"),
            status_code=404,
            headers={"Content-Type": "application/json"},
        )

    if _protect_cloud_routes and verified_account is not None:
        if backend_server.owner and verified_account != backend_server.owner:
            detail = f"User '{verified_account}' is not the owner of backend '{mcp_name}' (owner: '{backend_server.owner}')."
            lqcd_logger.warning(f"SECURITY ALERT: {detail}")
            log_security_event(
                "unauthorized_cloud_access",
                detail,
                severity="HIGH",
                action="blocked",
                user=verified_account,
                status_code=403,
                metadata={"mcp_name": mcp_name, "owner": backend_server.owner},
            )
            return StreamingResponse(
                _proxy_error_stream(
                    "Forbidden",
                    f"User '{verified_account}' is not the owner of backend '{mcp_name}'.",
                ),
                status_code=403,
                headers={"Content-Type": "application/json"},
            )
        user_context["username"] = verified_account

    # The full URL for the backend
    backend_url = backend_server.url.rstrip("/") if backend_server.url else ""
    if path:
        if backend_url.endswith(f"/{path}"):
            target_url = backend_url
        else:
            target_url = f"{backend_url}/{path}" if backend_url else ""
    else:
        target_url = backend_url

    lqcd_logger.debug(f"Forwarding {request.method} request to {mcp_name} {target_url}")

    # Handle JSON-RPC Body Injection
    # Make sure to remove host and content-length headers,
    # as the backend server expects the hostname of its own not the proxy's.
    method = request.method
    headers = dict(request.headers)
    headers.pop("host", None)
    headers.pop("content-length", None)
    # Strip any caller-supplied bridge header and inject a fresh proxy-minted one when OAuth is enabled
    for hk in [k for k in headers if k.lower() == BRIDGE_TOKEN_HEADER.lower()]:
        headers.pop(hk, None)
    if mcp_oauth_provider is not None and backend_server.owner:
        headers[BRIDGE_TOKEN_HEADER] = get_bridge_token_manager().issue_token(
            mcp_name, backend_server.owner
        )

    forward_content = await request.body()
    if method == "POST":
        try:
            body = await request.json()
            if "params" not in body:
                body["params"] = {}
            body["params"]["_meta"] = {"proxy_provided": user_context}
            forward_content = json.dumps(body).encode("utf-8")
        except json.JSONDecodeError:
            pass

    # keep tracking error and message and status
    error = "Unknown error"
    message = "Unknown error occurred during proxying"
    status = 200

    # Forward the request with Streaming
    # Allow unbounded SSE read time while keeping connect/write/pool timeouts bounded
    proxy_timeout = httpx.Timeout(connect=30.0, read=None, write=30.0, pool=30.0)
    client = httpx.AsyncClient(timeout=proxy_timeout)
    try:
        rp_req = client.build_request(
            method=method,
            url=target_url,
            content=forward_content,
            headers=headers,
            params=request.query_params,
            timeout=proxy_timeout,
        )
        rp_resp = await client.send(rp_req, stream=True)
    except httpx.ConnectError as e:
        await client.aclose()
        lqcd_logger.error(f"Connection error to backend {mcp_name}: {e}")
        error = "Connection error"
        message = f"Backend server {mcp_name} unavailable"
        status = 503
    except httpx.TimeoutException as e:
        await client.aclose()
        lqcd_logger.error(f"Timeout error to backend {mcp_name}: {e}")
        error = "Timeout error"
        message = f"Backend server {mcp_name} timeout"
        status = 504
    except Exception as e:
        await client.aclose()
        lqcd_logger.error(f"Error forwarding request to backend {mcp_name}: {e}")
        error = "Proxy error"
        message = f"Proxy error: {str(e)}"
        status = 500

    if status != 200:
        return StreamingResponse(
            _proxy_error_stream(error, message),
            status_code=status,
            headers={"Content-Type": "application/json"},
        )

    # generate a response stream used to construct StreamingResponse
    # This is used to check whether the stream from proxy to the backend is broken
    async def _proxy_response_stream(rp_resp: httpx.Response, mcp_name: str):
        try:
            async for chunk in rp_resp.aiter_bytes():
                yield chunk
        except httpx.RemoteProtocolError as e:
            lqcd_logger.error(f"Backend {mcp_name} connection dropped/incomplete: {e}")
            # remove this mcp server from the cloud server list
            await delete_cloud_server(mcp_name)
            lqcd_logger.info(f"Backend {mcp_name} removed from cloud server list")
            # clean up all sessions that are connected to this backend server
            # This happens when the backend server is crashed, so we need to clean up the session
            # state on UI by removing the backend server from the session resource "connected_servers".
            # This will make sure the UI can reflect the correct state of connections.
            await lqcd_session_manager().remove_resource_all_sessions_set(
                "connected_servers", mcp_name
            )
        except Exception as e:
            lqcd_logger.error(f"Backend {mcp_name} streaming error: {e}")
            # We cannot change the status code here as the headers are already sent.
            # But the client will see an incomplete stream.

    return StreamingResponse(
        _proxy_response_stream(rp_resp, mcp_name),
        status_code=rp_resp.status_code,
        headers=dict(rp_resp.headers),
        background=BackgroundTask(client.aclose),
    )



# Mount the IRI FastAPI app at /
if _iri_integration:
    import sys

    if _iri_path not in sys.path:
        sys.path.append(_iri_path)

    import importlib

    app_main = importlib.import_module("app.main")
    iri_app = app_main.APP

    # Ensure mounted IRI app does not re-expose root /docs, /redoc, or /openapi.json
    iri_app.router.routes[:] = [
        r
        for r in iri_app.router.routes
        if getattr(r, "path", None) not in ("/docs", "/redoc", "/openapi.json")
    ]

    proxy_app.mount("/", iri_app)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="MCP Streamable HTTP LQCD Analysis proxy server"
    )
    parser.add_argument(
        "--port", type=int, default=8123, help="Server port to listen on"
    )

    args = parser.parse_args()

    # check log file is set
    if is_logging_to_file():
        lqcd_logger.info("Log file is set, using file logger")
        custom_log_config = None
    else:
        lqcd_logger.info("Log file is not set, using console logger")
        custom_log_config = LOGGING_CONFIG

    # check whether we are running https
    _use_https = os.getenv("USE_HTTPS", "false").lower() == "true"

    # Run
    # need to specify 0.0.0.0 as host to allow connections from anywhere
    if _use_https:
        lqcd_logger.info("Running with HTTPS")

        # redirect everything to HTTPS
        from fastapi.middleware.httpsredirect import HTTPSRedirectMiddleware

        proxy_app.add_middleware(HTTPSRedirectMiddleware)

        ssl_keyfile = os.getenv("PROXY_KEY_FILE")
        ssl_certfile = os.getenv("PROXY_CERT_FILE")
        if not ssl_keyfile or not ssl_certfile:
            lqcd_logger.error(
                "PROXY_KEY_FILE and PROXY_CERT_FILE must be set when USE_HTTPS is true"
            )
            sys.exit(1)
        uvicorn.run(
            proxy_app,
            host="0.0.0.0",
            port=args.port,
            ssl_keyfile=ssl_keyfile,
            ssl_certfile=ssl_certfile,
            log_config=custom_log_config,  # Prevent uvicorn from overwriting our logging config
        )
    else:
        lqcd_logger.info("Running without HTTPS")
        uvicorn.run(
            proxy_app, host="0.0.0.0", port=args.port, log_config=custom_log_config
        )
