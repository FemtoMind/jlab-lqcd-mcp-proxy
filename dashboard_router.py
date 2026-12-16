# dashboard_router.py
# FastAPI router providing web dashboard endpoints and tool introspection under /jlab/lqcd/mcp/dashboard
import asyncio
import glob
import json
import os
import pwd
import subprocess
from typing import Any, Optional
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from pydantic import BaseModel, Field

from lqcd_logger import lqcd_logger
from security_logger import log_security_event
from dashboard_auth import (
    DASHBOARD_SESSION_COOKIE_NAME,
    get_dashboard_user,
    get_dashboard_auth_manager,
    security_bearer,
)
from fastapi.security import HTTPAuthorizationCredentials
from fastapi import Security
import common_data as cdata
from session_manager import lqcd_session_manager

dashboard_router = APIRouter(prefix="/jlab/lqcd/mcp/dashboard", tags=["Slurm MCP Dashboard"])

STATIC_INDEX_HTML_PATH = os.path.join(
    os.path.dirname(__file__), "static", "slurm_dashboard", "index.html"
)
STATIC_GUIDE_HTML_PATH = os.path.join(
    os.path.dirname(__file__), "static", "slurm_dashboard", "guide.html"
)


async def get_optional_dashboard_user(
    request: Request,
    auth_credentials: Optional[HTTPAuthorizationCredentials] = Security(security_bearer),
) -> Optional[str]:
    """Helper to return username if valid ticket/token is present, otherwise None without 401."""
    try:
        return await get_dashboard_user(request, auth_credentials)
    except HTTPException:
        return None


async def get_user_slurm_project_details(user: str) -> dict[str, Any]:
    """Retrieve Slurm default account and associated project accounts for a user."""
    default_account = ""
    accounts = []
    try:
        cmd_user = ["sacctmgr", "show", "user", user, "format=DefaultAccount", "-P", "-n"]
        proc = subprocess.Popen(cmd_user, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        proc.wait()
        if proc.stdout:
            out = proc.stdout.read().strip()
            if out:
                default_account = out.split("\n")[0].strip()
    except Exception as e:
        lqcd_logger.debug(f"Error checking default Slurm account for {user}: {e}")

    try:
        cmd_assoc = ["sacctmgr", "show", "associations", "where", f"user={user}", "format=Account", "-P", "-n"]
        proc = subprocess.Popen(cmd_assoc, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        proc.wait()
        if proc.stdout:
            for line in proc.stdout:
                ac = line.strip()
                if ac and ac not in accounts:
                    accounts.append(ac)
    except Exception as e:
        lqcd_logger.debug(f"Error checking Slurm project associations for {user}: {e}")

    if not default_account and accounts:
        default_account = accounts[0]

    return {
        "user": user,
        "default_account": default_account,
        "accounts": accounts,
    }


# Request Models
class LaunchServerRequest(BaseModel):
    mcp_name: str = Field(..., description="Unique name for the MCP server")
    run_script: Optional[str] = Field(None, description="Path to existing local slurm batch script file on server")
    custom_script_content: Optional[str] = Field(None, description="Slurm batch script text content")


class CancelServerRequest(BaseModel):
    job_id: Optional[int] = Field(None, description="Slurm job ID")
    mcp_name: Optional[str] = Field(None, description="MCP server name")


class SubmitRegularJobRequest(BaseModel):
    job_name: str = Field(..., description="Name for the Slurm job")
    submission_script: Optional[str] = Field(
        None, description="Slurm batch script text content"
    )
    script_file: Optional[str] = Field(
        None, description="Path to existing script file on server"
    )


class CancelRegularJobRequest(BaseModel):
    job_id: int = Field(..., description="Slurm job ID to cancel")


class ExecuteToolRequest(BaseModel):
    arguments: Optional[dict[str, Any]] = Field(
        default_factory=dict, description="Tool execution arguments dictionary"
    )


DASHBOARD_COOKIE_PATH = "/jlab/lqcd/mcp/dashboard"


def _should_set_secure_cookie(request: Request) -> bool:
    """Return True when the dashboard session cookie must carry the Secure flag."""
    override = (os.getenv("DASHBOARD_COOKIE_SECURE") or "").strip().lower()
    if override in ("true", "1", "yes"):
        return True
    if override in ("false", "0", "no"):
        return False
    forwarded_proto = (
        request.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower()
    )
    return request.url.scheme == "https" or forwarded_proto == "https"


# --- HTML Dashboard View ---
@dashboard_router.get("", response_class=HTMLResponse)
@dashboard_router.get("/", response_class=HTMLResponse)
async def serve_dashboard_page(request: Request):
    """
    Serve the static Single Page Dashboard HTML.
    When opened with a one-time `?token=<ticket>` launch link, immediately consume
    the ticket, mint an HttpOnly session cookie, and 302-redirect to the clean URL
    so the ticket never stays in the address bar, browser history, or Referer headers.
    """
    launch_ticket = (request.query_params.get("token") or "").strip()
    if launch_ticket:
        mgr = get_dashboard_auth_manager()
        exchanged = await mgr.exchange_ticket_for_session(launch_ticket)
        resp = RedirectResponse(url=DASHBOARD_COOKIE_PATH, status_code=302)
        resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
        resp.headers["Pragma"] = "no-cache"
        resp.headers["Referrer-Policy"] = "no-referrer"
        if exchanged is not None:
            session_token, _session_data = exchanged
            resp.set_cookie(
                key=DASHBOARD_SESSION_COOKIE_NAME,
                value=session_token,
                max_age=mgr.default_ttl_seconds,
                path=DASHBOARD_COOKIE_PATH,
                httponly=True,
                secure=_should_set_secure_cookie(request),
                samesite="lax",
            )
        else:
            log_security_event(
                "dashboard_ticket_rejected",
                "Rejected invalid, expired, or already-used dashboard launch ticket.",
                severity="MEDIUM",
                action="blocked",
                status_code=302,
            )
        return resp

    if not os.path.isfile(STATIC_INDEX_HTML_PATH):
        raise HTTPException(
            status_code=404,
            detail=f"Dashboard static asset not found at {STATIC_INDEX_HTML_PATH}",
        )
    with open(STATIC_INDEX_HTML_PATH, "r", encoding="utf-8") as f:
        html_content = f.read()
    return HTMLResponse(
        content=html_content,
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate",
            "Pragma": "no-cache",
            "Referrer-Policy": "no-referrer",
        },
    )


@dashboard_router.post("/logout")
async def logout_dashboard_session(
    request: Request,
    response: Response,
    auth_credentials: Optional[HTTPAuthorizationCredentials] = Security(security_bearer),
) -> dict[str, Any]:
    """Revoke the active HttpOnly dashboard session cookie and clear cached Bearer token."""
    mgr = get_dashboard_auth_manager()
    session_cookie = request.cookies.get(DASHBOARD_SESSION_COOKIE_NAME)
    if session_cookie:
        await mgr.revoke_session(session_cookie)
    if auth_credentials and auth_credentials.credentials:
        await mgr.revoke_ticket(auth_credentials.credentials)

    response.delete_cookie(
        key=DASHBOARD_SESSION_COOKIE_NAME,
        path=DASHBOARD_COOKIE_PATH,
        httponly=True,
        secure=_should_set_secure_cookie(request),
        samesite="lax",
    )
    return {"status": "success", "message": "Signed out."}


@dashboard_router.get("/guide", response_class=HTMLResponse)
@dashboard_router.get("/guide.html", response_class=HTMLResponse)
@dashboard_router.get("/help", response_class=HTMLResponse)
@dashboard_router.get("/help.html", response_class=HTMLResponse)
@dashboard_router.get("/howto", response_class=HTMLResponse)
@dashboard_router.get("/howto.html", response_class=HTMLResponse)
async def serve_guide_page(
    request: Request,
    current_user: str = Depends(get_dashboard_user),
):
    """Serve the documentation guide HTML (authenticated users only)."""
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


# --- REST API Endpoints ---
@dashboard_router.get("/status")
async def get_dashboard_status(
    request: Request, current_user: str = Depends(get_dashboard_user)
) -> dict[str, Any]:
    """Get Slurm cluster capacity, idle nodes, partitions, and user accounts."""
    try:
        from slurm_mcp_server import lqcd_slurm_manager

        # Query system computing info
        system_info: cdata.FullSystemResource = await lqcd_slurm_manager.get_slurm_info()
        
        # Calculate idle nodes
        idle_nodes = 0
        partitions_data = []
        if system_info and system_info.partitions:
            for p in system_info.partitions:
                idle_nodes += getattr(p, "num_free_nodes", 0)
                partitions_data.append({
                    "partition_name": getattr(p, "partition_name", ""),
                    "type": getattr(p, "type", "CPU"),
                    "total_nodes": getattr(p, "num_nodes", 0),
                    "num_free_nodes": getattr(p, "num_free_nodes", 0),
                    "num_busy_nodes": getattr(p, "num_busy_nodes", 0),
                    "cpus_per_node": getattr(p, "num_cpus_per_node", 0),
                    "memory": f"{getattr(p, 'memory_per_node_gb', 0)}G" if getattr(p, "memory_per_node_gb", None) else "N/A",
                    "gres": getattr(p, "generic_resource", ""),
                    "time_limit": getattr(p, "wall_time_limit", ""),
                })

        # Get accounts & project info for this user
        from lqcd_oidc_auth import can_user_launch_mcp
        allow_mcp = can_user_launch_mcp(current_user)
        project_details = await get_user_slurm_project_details(current_user)
        accounts = project_details.get("accounts", [])
        default_account = project_details.get("default_account", "")

        return {
            "status": "success",
            "user": current_user,
            "allow_mcp": allow_mcp,
            "idle_nodes": idle_nodes,
            "cluster_name": "Jefferson Lab LQCD Cluster",
            "partitions": partitions_data,
            "accounts": accounts,
            "default_account": default_account,
            "project_info": {
                "user": current_user,
                "default_account": default_account,
                "accounts": accounts,
                "allow_mcp": allow_mcp,
            },
        }
    except Exception as e:
        lqcd_logger.error(f"Error fetching dashboard status: {e}")
        return {
            "status": "error",
            "user": current_user,
            "idle_nodes": 0,
            "cluster_name": "Unknown",
            "partitions": [],
            "accounts": [],
            "error": str(e),
        }


@dashboard_router.get("/servers")
async def list_dashboard_servers(
    current_user: str = Depends(get_dashboard_user),
) -> dict[str, Any]:
    """List all Slurm MCP servers and current job states."""
    try:
        from slurm_mcp_server import lqcd_mcp_servers, lqcd_slurm_manager

        all_servers: list[cdata.SlurmMcpServer] = (
            await lqcd_mcp_servers.get_all_slurm_mcp_servers()
        )

        servers_data = []
        for s in all_servers:
            # Sync / verify job state if job_id is valid
            state = s.slurm_job_state
            if s.slurm_job_id and s.slurm_job_id > 0:
                try:
                    checked_state = await lqcd_slurm_manager.check_slurm_job_state(
                        str(s.slurm_job_id)
                    )
                    if checked_state:
                        state = checked_state
                        s.slurm_job_state = checked_state
                except Exception:
                    pass

            node = getattr(s, "assigned_node", "")
            port = getattr(s, "assigned_port", "")
            if (not node or not port) and s.url:
                try:
                    from urllib.parse import urlparse
                    u = urlparse(s.url)
                    if not node:
                        node = u.hostname or ""
                    if not port and u.port:
                        port = str(u.port)
                except Exception:
                    pass

            servers_data.append({
                "mcp_name": s.mcp_name,
                "job_id": s.slurm_job_id,
                "job_name": s.slurm_job_name,
                "owner": s.owner,
                "state": state,
                "node": node or "Pending",
                "port": port or "Pending",
                "url": s.url,
                "is_owner": (s.owner == current_user),
                "error_message": s.error_message,
                "valid": s.valid,
            })

        return {"status": "success", "servers": servers_data}
    except Exception as e:
        lqcd_logger.error(f"Error listing dashboard servers: {e}")
        return {"status": "error", "servers": [], "error": str(e)}


@dashboard_router.get("/proxy-tools")
async def get_proxy_server_tools(
    current_user: str = Depends(get_dashboard_user),
) -> dict[str, Any]:
    """
    Introspect all tools hosted directly on the central LQCD MCP Proxy Server (/jlab/).
    Returns names, descriptions, tags, and parameters for each tool.
    """
    try:
        from slurm_mcp_server import slurm_mcp

        tools = await slurm_mcp.list_tools()
        tools_list = []
        for t in tools:
            tool_name = getattr(t, "name", "")
            tool_desc = (
                getattr(t, "description", None)
                or (t.get("description") if isinstance(t, dict) else None)
                or "No description provided."
            )
            tool_tags = list(getattr(t, "tags", []) or [])

            params = (
                getattr(t, "inputSchema", None)
                or getattr(t, "input_schema", None)
                or getattr(t, "parameters", None)
            )
            if hasattr(params, "model_dump"):
                if params is not None:
                    params = params.model_dump()
            elif hasattr(params, "dict"):
                if params is not None:
                    params = params.dict()

            tools_list.append({
                "name": str(tool_name),
                "description": str(tool_desc),
                "tags": tool_tags,
                "parameters": params or {},
            })

        # Sort alphabetically by tool name
        tools_list.sort(key=lambda x: x["name"])

        return {
            "status": "success",
            "tool_count": len(tools_list),
            "tools": tools_list,
        }
    except Exception as e:
        lqcd_logger.error(f"Error introspecting proxy server tools: {e}")
        return {
            "status": "error",
            "message": f"Could not fetch proxy tools: {str(e)}",
            "tool_count": 0,
            "tools": [],
        }


@dashboard_router.get("/servers/{mcp_name}/tools")
async def get_server_tools(
    mcp_name: str,
    current_user: str = Depends(get_dashboard_user),
) -> dict[str, Any]:
    """
    Connect to a running backend MCP server and introspect its available tools,
    docstrings, and input schemas.
    """
    try:
        from slurm_mcp_server import lqcd_mcp_servers
        from fastmcp import Client
        from fastmcp.client.transports import StreamableHttpTransport

        server: Optional[cdata.SlurmMcpServer] = (
            await lqcd_mcp_servers.get_slurm_mcp_server(mcp_name)
        )
        if not server:
            raise HTTPException(
                status_code=404, detail=f"MCP server '{mcp_name}' not found."
            )

        if server.owner and server.owner != current_user:
            detail = f"Dashboard user '{current_user}' attempted to list tools on backend '{mcp_name}' owned by '{server.owner}'."
            lqcd_logger.warning(f"SECURITY ALERT: {detail}")
            log_security_event(
                "unauthorized_cloud_access",
                detail,
                severity="HIGH",
                action="blocked",
                user=current_user,
                status_code=403,
                metadata={"mcp_name": mcp_name, "owner": server.owner, "operation": "dashboard_get_tools"},
            )
            raise HTTPException(
                status_code=403,
                detail=f"Permission denied: you are not the owner of MCP server '{mcp_name}'.",
            )

        if server.slurm_job_state != "RUNNING" or not server.url:
            return {
                "status": "pending",
                "mcp_name": mcp_name,
                "state": server.slurm_job_state,
                "message": f"Server '{mcp_name}' is currently {server.slurm_job_state}. Tools will become available once running.",
                "tools": [],
            }

        # Connect to backend MCP server with timeout
        lqcd_logger.info(f"Querying tools for backend MCP '{mcp_name}' at {server.url}...")
        transport = StreamableHttpTransport(url=server.url)

        tools_list = []
        try:
            async with asyncio.timeout(10):
                async with Client(transport=transport) as client:
                    tools = await client.list_tools()
                    for t in tools:
                        params = (
                            getattr(t, "inputSchema", None)
                            or getattr(t, "input_schema", None)
                            or getattr(t, "parameters", None)
                        )
                        if params is None and isinstance(t, dict):
                            params = (
                                t.get("inputSchema")
                                or t.get("input_schema")
                                or t.get("parameters")
                                or {}
                            )
                        if params is not None and not isinstance(params, dict):
                            try:
                                params = (
                                    params.model_dump()
                                    if hasattr(params, "model_dump")
                                    else dict(params)
                                )
                            except Exception:
                                params = {}

                        tool_name = (
                            getattr(t, "name", None)
                            or (t.get("name") if isinstance(t, dict) else None)
                            or "unknown"
                        )
                        tool_desc = (
                            getattr(t, "description", None)
                            or (t.get("description") if isinstance(t, dict) else None)
                            or "No description provided."
                        )

                        tools_list.append({
                            "name": str(tool_name),
                            "description": str(tool_desc),
                            "parameters": params or {},
                        })
        except asyncio.TimeoutError:
            lqcd_logger.warning(f"Timeout querying tools from backend server '{mcp_name}' at {server.url}")
            return {
                "status": "timeout",
                "mcp_name": mcp_name,
                "message": "Timed out connecting to backend server to list tools.",
                "tools": [],
            }
        except Exception as e:
            lqcd_logger.error(f"Error querying tools from backend '{mcp_name}': {e}")
            return {
                "status": "error",
                "mcp_name": mcp_name,
                "message": f"Could not fetch tools: {str(e)}",
                "tools": [],
            }

        return {
            "status": "success",
            "mcp_name": mcp_name,
            "tool_count": len(tools_list),
            "tools": tools_list,
        }
    except HTTPException:
        raise
    except Exception as e:
        lqcd_logger.error(f"Error introspecting tools for {mcp_name}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@dashboard_router.post("/servers/{mcp_name}/tools/{tool_name}/execute")
async def execute_server_tool(
    mcp_name: str,
    tool_name: str,
    payload: ExecuteToolRequest = ExecuteToolRequest(),
    current_user: str = Depends(get_dashboard_user),
) -> dict[str, Any]:
    """Execute a specific MCP tool on a running backend server and return the formatted result."""
    try:
        from slurm_mcp_server import lqcd_mcp_servers
        from fastmcp import Client
        from fastmcp.client.transports import StreamableHttpTransport

        server: Optional[cdata.SlurmMcpServer] = (
            await lqcd_mcp_servers.get_slurm_mcp_server(mcp_name)
        )
        if not server:
            raise HTTPException(
                status_code=404, detail=f"MCP server '{mcp_name}' not found."
            )

        if server.owner and server.owner != current_user:
            detail = (
                f"Dashboard user '{current_user}' attempted to execute tool '{tool_name}' "
                f"on backend '{mcp_name}' owned by '{server.owner}'."
            )
            lqcd_logger.warning(f"SECURITY ALERT: {detail}")
            log_security_event(
                "unauthorized_cloud_access",
                detail,
                severity="HIGH",
                action="blocked",
                user=current_user,
                status_code=403,
                metadata={
                    "mcp_name": mcp_name,
                    "tool_name": tool_name,
                    "owner": server.owner,
                    "operation": "dashboard_execute_tool",
                },
            )
            raise HTTPException(
                status_code=403,
                detail=f"Permission denied: you are not the owner of MCP server '{mcp_name}'.",
            )

        if server.slurm_job_state != "RUNNING" or not server.url:
            raise HTTPException(
                status_code=400,
                detail=f"Server '{mcp_name}' is not running (state: {server.slurm_job_state}).",
            )

        args = payload.arguments or {}
        lqcd_logger.info(
            f"User '{current_user}' executing tool '{tool_name}' on backend '{mcp_name}' at {server.url} with args: {args}"
        )
        tool_timeout = float(os.getenv("LQCDMCP_BACKEND_TOOL_TIMEOUT", "300"))
        backend_headers: dict[str, str] = {}
        bridge_owner = server.owner or current_user
        if bridge_owner:
            try:
                from mcp_oauth import BRIDGE_TOKEN_HEADER, get_bridge_token_manager

                backend_headers[BRIDGE_TOKEN_HEADER] = (
                    get_bridge_token_manager().issue_token(mcp_name, bridge_owner)
                )
            except Exception as e:
                lqcd_logger.debug(f"Could not attach bridge token header: {e}")

        transport = StreamableHttpTransport(
            url=server.url,
            headers=backend_headers or None,
            sse_read_timeout=tool_timeout,
        )
        try:
            async with asyncio.timeout(tool_timeout):
                async with Client(transport=transport) as client:
                    result = await client.call_tool(tool_name, args)
                    is_error = getattr(result, "isError", False)
                    outputs = []
                    if hasattr(result, "content") and result.content:
                        for c in result.content:
                            text_val = getattr(c, "text", None)
                            if text_val is not None:
                                outputs.append(str(text_val))
                            else:
                                outputs.append(str(c))
                        text_output = "\n".join(outputs) if outputs else str(result)
                    else:
                        text_output = str(result)

                    return {
                        "status": "error" if is_error else "success",
                        "mcp_name": mcp_name,
                        "tool_name": tool_name,
                        "is_error": is_error,
                        "output": text_output,
                    }
        except asyncio.TimeoutError:
            lqcd_logger.warning(
                f"Timeout ({tool_timeout:.0f}s) executing tool '{tool_name}' on backend '{mcp_name}'"
            )
            return {
                "status": "timeout",
                "mcp_name": mcp_name,
                "tool_name": tool_name,
                "is_error": True,
                "output": f"Timeout ({tool_timeout:.0f}s) executing tool '{tool_name}' on '{mcp_name}'.",
            }
        except Exception as e:
            lqcd_logger.error(
                f"Error executing tool '{tool_name}' on '{mcp_name}': {e}"
            )
            return {
                "status": "error",
                "mcp_name": mcp_name,
                "tool_name": tool_name,
                "is_error": True,
                "output": f"Error: {str(e)}",
            }
    except HTTPException:
        raise
    except Exception as e:
        lqcd_logger.error(f"Error handling tool execution: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@dashboard_router.post("/servers/launch")
async def launch_dashboard_server(
    payload: LaunchServerRequest,
    current_user: str = Depends(get_dashboard_user),
) -> dict[str, Any]:
    """Submit a Slurm batch job to launch a new MCP server using a local script file or script content."""
    try:
        from slurm_mcp_server import lqcd_slurm_manager, lqcd_mcp_servers
        from lqcd_oidc_auth import can_user_launch_mcp

        # Check MCP launch permission
        if not can_user_launch_mcp(current_user):
            detail = f"Dashboard user '{current_user}' attempted unauthorized MCP server launch."
            lqcd_logger.warning(f"SECURITY ALERT: {detail}")
            log_security_event(
                "unauthorized_mcp_launch",
                detail,
                severity="HIGH",
                action="blocked",
                user=current_user,
                status_code=403,
            )
            raise HTTPException(
                status_code=403,
                detail=f"Permission Denied: User '{current_user}' is not authorized to launch interactive MCP servers on cluster nodes. Please submit regular Slurm batch jobs instead.",
            )

        mcp_name = payload.mcp_name.strip()
        if not mcp_name:
            raise HTTPException(status_code=400, detail="mcp_name cannot be empty")

        # Check existing
        existing = await lqcd_mcp_servers.get_slurm_mcp_server(mcp_name)
        if existing and existing.slurm_job_state in ["RUNNING", "PENDING"]:
            raise HTTPException(
                status_code=409,
                detail=f"An active MCP server with name '{mcp_name}' already exists.",
            )

        # Resolve submission script content
        submission_script = ""
        if payload.custom_script_content and payload.custom_script_content.strip():
            submission_script = payload.custom_script_content.strip()
        elif payload.run_script and payload.run_script.strip():
            from slurm_mcp_server import resolve_safe_user_file

            try:
                script_path = resolve_safe_user_file(
                    payload.run_script.strip(), current_user
                )
                with open(script_path, "r", encoding="utf-8", errors="replace") as f:
                    submission_script = f.read().strip()
            except PermissionError as e:
                raise HTTPException(status_code=403, detail=str(e))
            except FileNotFoundError as e:
                raise HTTPException(status_code=400, detail=str(e))
            except Exception as e:
                raise HTTPException(
                    status_code=400,
                    detail=f"Failed to read script file '{payload.run_script}': {e}",
                )
        else:
            raise HTTPException(
                status_code=400,
                detail="Please specify either a local Slurm script file path or paste the script content.",
            )

        if not submission_script:
            raise HTTPException(status_code=400, detail="Submission script content is empty.")

        # Ensure valid bash header
        if not submission_script.startswith("#!"):
            submission_script = "#!/bin/bash\n" + submission_script

        # Mint and inject a single-use pre-registration token for this MCP launch only
        from registration_tokens import (
            get_registration_token_manager,
            inject_registration_token_into_script,
        )

        reg_mgr = get_registration_token_manager()
        reg_token = await reg_mgr.create_pending_token(
            mcp_name=mcp_name, owner=current_user
        )
        script_with_token = inject_registration_token_into_script(
            submission_script, reg_token
        )

        # Submit via slurm manager
        try:
            pw = pwd.getpwnam(current_user)
            gid = pw.pw_gid
        except Exception:
            gid = os.getgid()

        try:
            jobid = await lqcd_slurm_manager.submit_slurm_job(
                current_user, gid, mcp_name, script_with_token
            )
        except Exception:
            await reg_mgr.revoke_token(reg_token)
            raise

        if not jobid:
            await reg_mgr.revoke_token(reg_token)
            raise HTTPException(
                status_code=500, detail="Failed to submit Slurm job to cluster. Please check script syntax and user permissions."
            )

        await reg_mgr.bind_job_id(reg_token, int(jobid))

        # Register in tracking map
        new_server = cdata.SlurmMcpServer(
            mcp_name=mcp_name,
            slurm_job_id=int(jobid),
            slurm_job_name=mcp_name,
            owner=current_user,
            slurm_job_state="PENDING",
            valid=True,
        )
        await lqcd_mcp_servers.add_slurm_mcp_server(new_server)

        lqcd_logger.info(
            f"User '{current_user}' launched MCP server '{mcp_name}' with Slurm job ID {jobid}."
        )

        return {
            "status": "success",
            "message": f"Successfully submitted Slurm job for '{mcp_name}'.",
            "job_id": int(jobid),
            "mcp_name": mcp_name,
        }
    except HTTPException:
        raise
    except Exception as e:
        lqcd_logger.error(f"Error launching server: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@dashboard_router.post("/servers/cancel")
async def cancel_dashboard_server(
    payload: CancelServerRequest,
    current_user: str = Depends(get_dashboard_user),
) -> dict[str, Any]:
    """Cancel / terminate a Slurm MCP server."""
    try:
        from slurm_mcp_server import lqcd_mcp_servers, lqcd_slurm_manager

        target_server: Optional[cdata.SlurmMcpServer] = None
        if payload.job_id:
            target_server = await lqcd_mcp_servers.get_slurm_mcp_server_by_jobid(
                payload.job_id
            )
        elif payload.mcp_name:
            target_server = await lqcd_mcp_servers.get_slurm_mcp_server(payload.mcp_name)

        if not target_server:
            # If job_id was directly passed, verify ownership before cancelling
            if payload.job_id:
                job_owner = await lqcd_slurm_manager.get_slurm_job_owner(payload.job_id)
                if not job_owner or job_owner != current_user:
                    detail = f"User '{current_user}' attempted to cancel job {payload.job_id} owned by '{job_owner}'."
                    lqcd_logger.warning(f"SECURITY ALERT: {detail}")
                    log_security_event(
                        "cross_user_job_access",
                        detail,
                        severity="HIGH",
                        action="blocked",
                        user=current_user,
                        status_code=403,
                        metadata={"job_id": payload.job_id, "job_owner": job_owner, "operation": "dashboard_cancel_server"},
                    )
                    raise HTTPException(
                        status_code=403,
                        detail=f"Permission denied: Job {payload.job_id} is not owned by user '{current_user}'.",
                    )
                res = await lqcd_slurm_manager.stop_slurm_job(str(payload.job_id))
                return {
                    "status": "success",
                    "message": f"Issued stop for Slurm job {payload.job_id}.",
                }
            raise HTTPException(status_code=404, detail="Server/Job not found.")

        # Check permissions (only owner or root)
        if target_server.owner != current_user and current_user != "root":
            raise HTTPException(
                status_code=403,
                detail=f"Permission denied: You are not the owner of {target_server.mcp_name}.",
            )

        job_id_str = str(target_server.slurm_job_id)
        stop_res = await lqcd_slurm_manager.stop_slurm_job(job_id_str)
        await lqcd_mcp_servers.remove_slurm_mcp_server_by_jobid(target_server.slurm_job_id)

        # Cleanup any active session registrations for this server
        await lqcd_session_manager().remove_resource_all_sessions_set(
            "connected_servers", target_server.mcp_name
        )

        lqcd_logger.info(
            f"User '{current_user}' cancelled MCP server '{target_server.mcp_name}' (Job {job_id_str})."
        )
        return {
            "status": "success",
            "message": f"MCP server '{target_server.mcp_name}' cancelled.",
            "job_id": target_server.slurm_job_id,
        }
    except HTTPException:
        raise
    except Exception as e:
        lqcd_logger.error(f"Error cancelling server: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@dashboard_router.get("/servers/{job_id}/logs")
async def get_server_logs(
    job_id: int,
    current_user: str = Depends(get_dashboard_user),
) -> dict[str, Any]:
    """Retrieve Slurm output log contents for a specific job owned by the authenticated user."""
    try:
        from slurm_mcp_server import lqcd_slurm_manager

        return await lqcd_slurm_manager.get_regular_job_logs(job_id, current_user)
    except Exception as e:
        lqcd_logger.error(f"Error reading logs for job {job_id}: {e}")
        return {"status": "error", "job_id": job_id, "logs": f"Error: {str(e)}"}


@dashboard_router.get("/mcp-config/{mcp_name}")
async def get_mcp_client_config(
    mcp_name: str,
    request: Request,
    current_user: str = Depends(get_dashboard_user),
) -> dict[str, Any]:
    """
    Generate ready-to-use JSON configuration snippets for Claude Desktop,
    VSCode (.vscode/mcp.json), and Codex.
    """
    try:
        from slurm_mcp_server import lqcd_mcp_servers

        server: Optional[cdata.SlurmMcpServer] = (
            await lqcd_mcp_servers.get_slurm_mcp_server(mcp_name)
        )
        if server and server.owner and server.owner != current_user:
            detail = f"Dashboard user '{current_user}' attempted to read MCP config for '{mcp_name}' owned by '{server.owner}'."
            lqcd_logger.warning(f"SECURITY ALERT: {detail}")
            log_security_event(
                "unauthorized_cloud_access",
                detail,
                severity="HIGH",
                action="blocked",
                user=current_user,
                status_code=403,
                metadata={"mcp_name": mcp_name, "owner": server.owner, "operation": "dashboard_mcp_config"},
            )
            raise HTTPException(
                status_code=403,
                detail=f"Permission denied: you are not the owner of MCP server '{mcp_name}'.",
            )

        base_url = str(request.base_url).rstrip("/")
        # Remote proxied endpoint
        proxied_url = f"{base_url}/cloud/{mcp_name}/mcp"
        direct_url = server.url if server else ""

        # VSCode mcp.json format
        vscode_config = {
            "mcpServers": {
                mcp_name: {
                    "url": proxied_url,
                    "type": "http",
                }
            }
        }

        # Claude Desktop format
        claude_config = {
            "mcpServers": {
                mcp_name: {
                    "url": proxied_url,
                }
            }
        }

        return {
            "status": "success",
            "mcp_name": mcp_name,
            "proxied_url": proxied_url,
            "direct_url": direct_url,
            "vscode_mcp_json": vscode_config,
            "claude_desktop_json": claude_config,
        }
    except HTTPException:
        raise
    except Exception as e:
        lqcd_logger.error(f"Error generating MCP config: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# --- Regular Slurm Jobs Endpoints ---


@dashboard_router.get("/regular-jobs")
async def list_dashboard_regular_jobs(
    current_user: str = Depends(get_dashboard_user),
) -> dict[str, Any]:
    """List regular Slurm batch jobs for the authenticated user (excluding MCP server jobs)."""
    try:
        from slurm_mcp_server import lqcd_slurm_manager, lqcd_mcp_servers

        jobs = await lqcd_slurm_manager.get_user_regular_jobs(current_user)

        # Exclude active and registered MCP server jobs
        mcp_servers = await lqcd_mcp_servers.get_all_slurm_mcp_servers()
        mcp_job_ids = {
            s.slurm_job_id for s in mcp_servers if s.slurm_job_id and s.slurm_job_id > 0
        }
        filtered_jobs = [j for j in jobs if j.get("job_id") not in mcp_job_ids]

        return {
            "status": "success",
            "user": current_user,
            "jobs": filtered_jobs,
        }
    except Exception as e:
        lqcd_logger.error(f"Error fetching regular Slurm jobs: {e}")
        return {
            "status": "error",
            "user": current_user,
            "jobs": [],
            "error": str(e),
        }


@dashboard_router.post("/regular-jobs/submit")
async def submit_dashboard_regular_job(
    payload: SubmitRegularJobRequest,
    current_user: str = Depends(get_dashboard_user),
) -> dict[str, Any]:
    """Submit a regular Slurm batch job."""
    try:
        from slurm_mcp_server import lqcd_slurm_manager, resolve_safe_user_file

        script_content = payload.submission_script
        if not script_content and payload.script_file:
            try:
                safe_path = resolve_safe_user_file(payload.script_file, current_user)
                with open(safe_path, "r", encoding="utf-8") as f:
                    script_content = f.read()
            except PermissionError as e:
                raise HTTPException(status_code=403, detail=str(e))
            except FileNotFoundError as e:
                raise HTTPException(status_code=400, detail=str(e))

        if not script_content:
            raise HTTPException(
                status_code=400,
                detail="Either submission_script or script_file must be provided.",
            )

        try:
            gid = pwd.getpwnam(current_user).pw_gid
        except Exception:
            gid = 0

        job_id = await lqcd_slurm_manager.submit_slurm_job(
            current_user, gid, payload.job_name, script_content
        )
        if not job_id:
            raise HTTPException(
                status_code=500,
                detail="Slurm rejected the batch submission script.",
            )

        job_state = (
            await lqcd_slurm_manager.check_slurm_job_state(str(job_id))
            or "PENDING"
        )
        return {
            "status": "success",
            "message": f"Successfully submitted regular Slurm job '{payload.job_name}'.",
            "job_id": int(job_id) if str(job_id).isdigit() else job_id,
            "job_name": payload.job_name,
            "state": job_state,
        }
    except HTTPException:
        raise
    except Exception as e:
        lqcd_logger.error(f"Error submitting regular Slurm job: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@dashboard_router.post("/regular-jobs/cancel")
async def cancel_dashboard_regular_job(
    payload: CancelRegularJobRequest,
    current_user: str = Depends(get_dashboard_user),
) -> dict[str, Any]:
    """Cancel a regular Slurm job."""
    try:
        from slurm_mcp_server import lqcd_slurm_manager

        job_owner = await lqcd_slurm_manager.get_slurm_job_owner(payload.job_id)
        if not job_owner or job_owner != current_user:
            detail = f"User '{current_user}' attempted to cancel regular job {payload.job_id} owned by '{job_owner}'."
            lqcd_logger.warning(f"SECURITY ALERT: {detail}")
            log_security_event(
                "cross_user_job_access",
                detail,
                severity="HIGH",
                action="blocked",
                user=current_user,
                status_code=403,
                metadata={"job_id": payload.job_id, "job_owner": job_owner, "operation": "dashboard_cancel_regular_job"},
            )
            raise HTTPException(
                status_code=403,
                detail=f"Permission denied: Job {payload.job_id} is not owned by user '{current_user}'.",
            )

        stop_res = await lqcd_slurm_manager.stop_slurm_job(str(payload.job_id))
        is_success = (
            getattr(stop_res, "status", None)
            == cdata.SlurmJobCancelStatus._status_value.SUCCESS
        )
        return {
            "status": "success" if is_success else "error",
            "job_id": payload.job_id,
            "message": getattr(
                stop_res,
                "error_message",
                f"Issued cancellation for job {payload.job_id}.",
            ),
        }
    except HTTPException:
        raise
    except Exception as e:
        lqcd_logger.error(f"Error cancelling regular Slurm job: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@dashboard_router.get("/regular-jobs/{job_id}/logs")
async def get_dashboard_regular_job_logs(
    job_id: int,
    current_user: str = Depends(get_dashboard_user),
) -> dict[str, Any]:
    """Fetch stdout/stderr logs for a regular Slurm job."""
    try:
        from slurm_mcp_server import lqcd_slurm_manager

        return await lqcd_slurm_manager.get_regular_job_logs(
            job_id, current_user
        )
    except Exception as e:
        lqcd_logger.error(f"Error reading regular job logs for {job_id}: {e}")
        return {"status": "error", "job_id": job_id, "logs": f"Error: {str(e)}"}

