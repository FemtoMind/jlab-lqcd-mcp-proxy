# Some common utilities for LQCD MCP client/server
import socket
import os
import pwd
import httpx
import asyncio
import json
import time
from datetime import timedelta
from contextlib import AsyncExitStack
from typing import Any
from dotenv import load_dotenv
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport
from openai import OpenAI
from pydantic import AnyUrl
from mcp.types import TextContent, TextResourceContents

from common_data import SlurmMcpServer
from common_data import FullSystemResource
from common_data import UserComputingAccounts
from lqcd_logger import lqcd_logger


def load_client_env(search_paths: list[str] | None = None, filename: str | None = None) -> bool:
    """Load client environment variables from .client_env or .client file."""
    explicit = filename or os.getenv("LQCDMCP_CLIENT_ENV") or os.getenv("CLIENT_ENV")
    candidates = []
    if explicit:
        candidates.append(os.path.abspath(explicit))

    dirs = search_paths or [
        os.getcwd(),
        os.path.dirname(os.path.abspath(__file__)),
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        os.path.expanduser("~"),
    ]
    for d in dirs:
        for fname in [".client_env", ".client"]:
            candidates.append(os.path.join(d, fname))

    for path in candidates:
        if os.path.isfile(path):
            load_dotenv(path, override=True)
            lqcd_logger.info(f"Loaded client environment from {path}")
            return True
    return False


# Automatically load client environment on import
load_client_env()


def get_cache_file_path() -> str:
    return os.path.expanduser("~/.lqcd_token_cache.json")


def load_token_cache() -> dict:
    path = get_cache_file_path()
    if os.path.exists(path):
        try:
            with open(path, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def save_token_cache(cache: dict):
    path = get_cache_file_path()
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(cache, f, indent=4)
        os.chmod(path, 0o600)  # Keep it private
    except Exception:
        pass


def get_cached_token_info(token: str) -> dict | None:
    import hashlib
    token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
    cache = load_token_cache()
    return cache.get(token_hash)


def cache_token_info(token: str, info: dict):
    import hashlib
    token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
    cache = load_token_cache()
    now = time.time()
    cleaned = {k: v for k, v in cache.items() if v.get("exp", 0) == 0 or v.get("exp", 0) > now}
    info["token"] = token
    cleaned[token_hash] = info
    save_token_cache(cleaned)


def find_valid_cached_token(min_remaining_seconds: int = 300) -> tuple[str | None, dict | None]:
    now = time.time()

    # 1. Check ~/.globus/auth_tokens.json
    globus_token_path = os.path.expanduser("~/.globus/auth_tokens.json")
    if os.path.exists(globus_token_path):
        try:
            with open(globus_token_path, "r") as f:
                data = json.load(f)
            tokens = data if isinstance(data, list) else data.get("other_tokens", [])
            for tok in tokens:
                exp = tok.get("expires_at_seconds") or tok.get("exp")
                if exp and (exp - now) >= min_remaining_seconds:
                    tok_copy = dict(tok)
                    tok_copy["source"] = "~/.globus/auth_tokens.json"
                    tok_copy["exp"] = exp
                    return tok.get("access_token"), tok_copy
        except Exception:
            pass

    # 2. Check ~/.lqcd_token_cache.json
    cache = load_token_cache()
    for entry in cache.values():
        token = entry.get("token")
        exp = entry.get("exp", 0)
        if token and (exp == 0 or (exp - now) >= min_remaining_seconds):
            entry_copy = dict(entry)
            entry_copy["source"] = "~/.lqcd_token_cache.json"
            return token, entry_copy

    return None, None



# Get process owner
def _client_process_owner() -> str | None:
    try:
        # Get the real user ID of the current process
        uid = os.getuid()
        # Look up the username associated with that UID
        user_info = pwd.getpwuid(uid)
        return user_info.pw_name
    except Exception as e:
        print(f"Error getting process owner: {e}")
        return None


# Try to open the browser, but redirect stdout and stderr at the OS level
# to /dev/null to hide any error/warning messages from xdg-open/browsers
# in headless or misconfigured environments.
def _open_browser_silently(url: str) -> bool:
    import os
    import sys
    import webbrowser

    devnull_fd = None
    saved_stdout_fd = None
    saved_stderr_fd = None
    try:
        devnull_fd = os.open(os.devnull, os.O_WRONLY)
        saved_stdout_fd = os.dup(1)
        saved_stderr_fd = os.dup(2)
        os.dup2(devnull_fd, 1)
        os.dup2(devnull_fd, 2)
    except Exception:
        pass

    try:
        res = webbrowser.open(url)
    except Exception:
        res = False
    finally:
        if saved_stdout_fd is not None:
            try:
                os.dup2(saved_stdout_fd, 1)
                os.close(saved_stdout_fd)
            except Exception:
                pass
        if saved_stderr_fd is not None:
            try:
                os.dup2(saved_stderr_fd, 2)
                os.close(saved_stderr_fd)
            except Exception:
                pass
        if devnull_fd is not None:
            try:
                os.close(devnull_fd)
            except Exception:
                pass

    return res


def extract_target_token_data(
    poll_data: dict,
    globus_rs_id: str | None = None,
    globus_rs_scope_suffix: str | None = None,
) -> dict:
    if not isinstance(poll_data, dict):
        return poll_data

    # If neither globus_rs_id nor globus_rs_scope_suffix is specified by the server,
    # use the primary top-level token (which contains openid scope for OIDC UserInfo validation).
    if not globus_rs_id and not globus_rs_scope_suffix:
        return poll_data

    other_tokens = poll_data.get("other_tokens", [])
    if not other_tokens:
        return poll_data

    top_rs = poll_data.get("resource_server", "")
    top_scope = poll_data.get("scope", "")

    if (globus_rs_id and (top_rs == globus_rs_id or globus_rs_id in top_scope)) or (
        globus_rs_scope_suffix and globus_rs_scope_suffix in top_scope
    ):
        return poll_data

    for t in other_tokens:
        t_rs = t.get("resource_server", "")
        t_scope = t.get("scope", "")
        match = False
        if globus_rs_id and (t_rs == globus_rs_id or globus_rs_id in t_scope):
            match = True
        elif globus_rs_scope_suffix and globus_rs_scope_suffix in t_scope:
            match = True

        if match:
            res_dict = dict(t)
            if "id_token" not in res_dict and "id_token" in poll_data:
                res_dict["id_token"] = poll_data["id_token"]
            return res_dict

    return poll_data



# Create a custom httpx.AsyncClient factory with verify=False
def _insecure_httpx_client_factory(
    headers: dict[str, str] | None = None,
    timeout: httpx.Timeout | None = None,
    auth: httpx.Auth | None = None,
    **kwargs,
) -> httpx.AsyncClient:
    kwargs.setdefault("follow_redirects", True)
    if timeout is None and not kwargs.get("timeout"):
        timeout = httpx.Timeout(30.0, read=300.0)
    return httpx.AsyncClient(
        verify=False, headers=headers, timeout=timeout, auth=auth, **kwargs
    )


# LQCD MCP client class
# This class manages both proxy and backend clients
# It also handles the connection to the proxy and backend servers and closing them
# Note: mcp_name is also the backend slurm job name
class LQCDMCPClient:
    # inner class for backend client
    class BackendClient:
        def __init__(self, https_connect: bool, server_self_signed_cert: bool):
            self.client_handle: Client | None = None
            self.exit_stack = AsyncExitStack()
            self._https_connect = https_connect
            self._server_self_signed_cert = server_self_signed_cert

        async def close(self):
            try:
                await self.exit_stack.aclose()
            except Exception as e:
                lqcd_logger.error(f"Error closing backend client: {e}")
            finally:
                self.client_handle = None

        async def connect(self, backend_url: str, elicitation_handler=None):
            do_verify: bool = True
            if self._https_connect and self._server_self_signed_cert:
                do_verify = False

            if not do_verify:
                transport = StreamableHttpTransport(
                    backend_url, httpx_client_factory=_insecure_httpx_client_factory
                )
            else:
                transport = StreamableHttpTransport(backend_url)

            self.client_handle = await self.exit_stack.enter_async_context(
                Client(
                    transport,
                    elicitation_handler=elicitation_handler,
                )
            )

        @property
        def client(self) -> Client | None:
            return self.client_handle

    def __init__(self, proxy_url: str | None = None):
        load_client_env()

        raw_url = proxy_url or os.getenv("LQCD_PROXY_URL") or os.getenv("PROXY_URL") or "https://localhost:8000"
        self.proxy_url = raw_url.rstrip("/")
        self.proxy_mcp_url = self.proxy_url + "/jlab"
        self.proxy_client: Client | None = None
        self.backend_clients: dict[str, LQCDMCPClient.BackendClient] = {}
        self.slurm_mcp_servers: dict[str, SlurmMcpServer] = {}
        self.exit_stack = AsyncExitStack()
        self._lock: asyncio.Lock = asyncio.Lock()
        self._server_self_signed_cert = False
        self._trust_client = False
        self._https_connect = self.proxy_url.startswith("https://")

        # GitHub PAT
        self.github_token = (
            os.getenv("GITHUB_TOKEN")
            or os.getenv("GITHUB_PERSONAL_ACCESS_TOKEN")
            or ""
        )

        # set up run environment
        self.jlab_run = False
        # Check whether we running inside jlab
        run_env = os.getenv("MCP_RUN_ENV", "global").lower()
        if run_env == "jlab":
            self.jlab_run = True

        self.debug = os.getenv("DEBUG", "false").lower() == "true"

        # check whether server use self-signed cert
        env_cert = os.getenv("SERVER_SELF_SIGNED_CERT")
        if env_cert is not None:
            self._server_self_signed_cert = env_cert.lower() == "true"
        elif self._https_connect and ("localhost" in self.proxy_url or "127.0.0.1" in self.proxy_url or "jlab.org" in self.proxy_url):
            self._server_self_signed_cert = True

        lqcd_logger.info(
            f"Server is using self-signed cert: {self._server_self_signed_cert}"
        )

        # If my server is using self-signed cert, I need to set verify=False
        # Otherwise, I need to set verify=True
        if self._https_connect and self._server_self_signed_cert:
            http_client = httpx.Client(verify=False)
        else:
            http_client = httpx.Client()

        # Initialize LLM client safely without crashing if API key is not yet set
        self.openai: OpenAI | None = None
        self.llm_model: str = ""
        if not self.jlab_run:
            lqcd_logger.info("MCP Application is running in an open environment.")
            gemini_key = os.getenv("GEMINI_API_KEY")
            openrouter_key = os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENROUTER_API_KEY_JLAB")
            if gemini_key:
                lqcd_logger.info("Using Google Gemini API endpoint directly.")
                self.openai = OpenAI(
                    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                    api_key=gemini_key,
                    http_client=http_client,
                )
                self.llm_model = os.getenv("GEMINI_LLM_MODEL") or "gemini-2.5-flash"
            elif openrouter_key:
                lqcd_logger.info("Using OpenRouter API endpoint.")
                self.openai = OpenAI(
                    base_url="https://openrouter.ai/api/v1",
                    api_key=openrouter_key,
                    http_client=http_client,
                )
                self.llm_model = os.getenv("OPENROUTER_LLM_MODEL") or os.getenv("LLM_MODEL") or "google/gemini-2.5-flash"
            else:
                lqcd_logger.info("No external LLM API key detected (MCP tools only mode).")
        else:
            lqcd_logger.info("MCP Application is running inside Jlab.")
            jlab_key = os.getenv("JLAB_LLM_KEY")
            if jlab_key:
                self.openai = OpenAI(
                    base_url="https://llm-vm1.jlab.org/api/v1/",
                    api_key=jlab_key,
                    http_client=http_client,
                )
                self.llm_model = os.getenv("JLAB_LLM_MODEL") or ""
            else:
                lqcd_logger.info("No JLab LLM key detected (MCP tools only mode).")

        # Check if no authentication is needed
        self._trust_client = os.getenv("TRUST_CLIENT", "false").lower() == "true"

    # Authenticate to OIDC provider
    async def __login(self) -> str | None:
        do_verify: bool = True
        if self._https_connect and self._server_self_signed_cert:
            do_verify = False

        flow_type = "device_code"
        authorization_url = ""
        redirect_uri = ""
        client_id = ""
        scope = ""
        globus_rs_id = ""
        globus_rs_scope_suffix = ""
        request_mfa = False
        required_domain = ""

        async with httpx.AsyncClient(verify=do_verify) as client:
            try:
                info_res = await client.get(f"{self.proxy_url}/auth/info")
                if info_res.status_code == 200:
                    info_data = info_res.json()
                    flow_type = info_data.get("flow_type", "device_code")
                    authorization_url = info_data.get("authorization_url", "")
                    redirect_uri = info_data.get("redirect_uri", "")
                    client_id = info_data.get("client_id", "")
                    scope = info_data.get("scope", "")
                    globus_rs_id = info_data.get("globus_rs_id", "")
                    globus_rs_scope_suffix = info_data.get("globus_rs_scope_suffix", "")
                    request_mfa = bool(info_data.get("request_mfa", False))
                    required_domain = str(info_data.get("session_required_single_domain", "") or "").strip()
            except Exception:
                pass

            if flow_type == "auth_code":
                # Authorization Code Flow with PKCE (required by Globus for native apps)
                import secrets
                import hashlib
                import base64
                import webbrowser

                code_verifier = secrets.token_urlsafe(64)
                code_challenge_hash = hashlib.sha256(
                    code_verifier.encode("utf-8")
                ).digest()
                code_challenge = (
                    base64.urlsafe_b64encode(code_challenge_hash)
                    .decode("utf-8")
                    .replace("=", "")
                )

                auth_url = (
                    f"{authorization_url}?client_id={client_id}"
                    f"&redirect_uri={redirect_uri}"
                    f"&scope={scope}"
                    f"&response_type=code"
                    f"&code_challenge={code_challenge}"
                    f"&code_challenge_method=S256"
                    f"&prompt=login"
                )
                if required_domain:
                    from urllib.parse import quote
                    auth_url += f"&session_required_single_domain={quote(required_domain, safe=',')}"
                    if request_mfa:
                        auth_url += "&session_required_mfa=true"

                print(f"\n1. Open your browser to: {auth_url}")
                print("2. Log in and copy the authorization code.")
                print("3. Paste the authorization code below.")

                _open_browser_silently(auth_url)

                auth_code = input("\nEnter the authorization code: ").strip()

                try:
                    res_exchange = await client.post(
                        f"{self.proxy_url}/auth/code-exchange",
                        params={"code": auth_code, "code_verifier": code_verifier},
                    )
                    res_exchange.raise_for_status()
                    poll_data = res_exchange.json()

                    target_data = extract_target_token_data(
                        poll_data, globus_rs_id, globus_rs_scope_suffix
                    )
                    if "access_token" in target_data:
                        print("✅ Login Successful!")
                        cache_token_info(
                            target_data["access_token"],
                            {"source": "auth_code_exchange", "time": time.time(), "exp": target_data.get("expires_in", 0) + time.time() if "expires_in" in target_data else 0},
                        )
                        return target_data["access_token"]
                    else:
                        print(f"Authentication failed: {poll_data}")
                        return None
                except Exception as e:
                    print(f"Failed to exchange code: {e}")
                    return None

            else:
                # Device Code Flow (e.g. CILogon / GitHub)
                res = (await client.post(f"{self.proxy_url}/auth/device-code")).json()

                if res is None:
                    return None

                print(f"\n1. Open: {res['verification_uri']}")
                print(f"2. Enter Code: {res['user_code']}")

                # 2. Poll Proxy for the result
                print("\nWaiting for you to authorize in your browser...")
                while True:
                    poll = (
                        await client.post(
                            f"{self.proxy_url}/auth/poll",
                            params={"device_code": res["device_code"]},
                        )
                    ).json()

                    target_data = extract_target_token_data(
                        poll, globus_rs_id, globus_rs_scope_suffix
                    )
                    if "access_token" in target_data:
                        print("✅ Login Successful!")
                        cache_token_info(
                            target_data["access_token"],
                            {"source": "device_code_poll", "time": time.time(), "exp": target_data.get("expires_in", 0) + time.time() if "expires_in" in target_data else 0},
                        )
                        return target_data["access_token"]

                    # GitHub sends 'authorization_pending' while user is busy
                    if poll.get("error") not in ["authorization_pending", "slow_down"]:
                        raise Exception(f"Auth failed: {poll}")

                    await asyncio.sleep(res.get("interval", 5))

    # Show computing resources
    async def show_computing_resources(self) -> FullSystemResource:
        """Return static information about computing resources."""

        if self.proxy_client is None:
            raise Exception("MCP client not initialized")

        info = await self.proxy_client.session.read_resource(
            AnyUrl("resource://system_info")
        )

        resource = info.contents[0]
        if isinstance(resource, TextResourceContents):
            system_info: FullSystemResource = FullSystemResource.model_validate_json(
                resource.text
            )
        else:
            raise ValueError(f"Expected TextResourceContents, got {type(resource)}")

        return system_info

    # Show user and computing resources
    async def show_user_accounts(self) -> UserComputingAccounts:
        """Return information about user projects and computing resources."""
        tool_name = "get_user_slurm_accounts"
        tool_args = {}

        if self.proxy_client is None:
            raise Exception("MCP client not initialized")

        result = await self.proxy_client.call_tool(tool_name, tool_args)

        # Explicitly validate/convert to ensure we have an instance of our local class
        # fastmcp might return a dynamic model or dict
        user_info: UserComputingAccounts = result.data

        return user_info

    # Launch dashboard for a slurm job
    async def launch_slurm_dashboard(self) -> str:
        """Launch dashboard for a slurm job. Returns url to the dashboard."""
        if self.proxy_client is None:
            raise Exception("MCP client not initialized")

        tool_name = "slurm_dashboard"
        tool_args = {}

        result = await self.proxy_client.call_tool(tool_name, tool_args)

        return result.data

    # connect to proxy server
    async def connect_to_proxy(self, elicitation_handler=None):
        """Connect to proxy server and authenticate the client."""
        # First, authenticate to get access token
        # If the environment variable LQCDMCP_TOKEN is set, use it as the access token.
        # This token comes from some place like "my.american-science-cloud.org"
        access_token = os.getenv("LQCDMCP_TOKEN", None)
        if not access_token and self._trust_client == False:
            # Check for a valid cached token first before triggering interactive login
            cached_token, meta = find_valid_cached_token(min_remaining_seconds=120)
            if cached_token:
                src = meta.get("source", "cache") if meta else "cache"
                lqcd_logger.info(f"Reusing valid cached token from {src}")
                access_token = cached_token
            else:
                access_token = await self.__login()

            # check token
            if access_token is None:
                lqcd_logger.error("Failed to obtain access token from OIDC provider.")
                raise Exception("Failed to authenticate to OIDC provider.")

        client_args: dict[str, Any]
        if self._trust_client:
            client_args = {
                "url": self.proxy_mcp_url,
            }
        else:
            client_args = {
                "url": self.proxy_mcp_url,
                "headers": {"Authorization": f"Bearer {access_token}"},
            }

        if self._https_connect and self._server_self_signed_cert:
            client_args["httpx_client_factory"] = _insecure_httpx_client_factory

        lqcd_logger.info(f"Connecting to Proxy at: {self.proxy_mcp_url}")

        try:
            self.proxy_client = await self.exit_stack.enter_async_context(
                Client(
                    StreamableHttpTransport(**client_args),
                    elicitation_handler=elicitation_handler,
                )
            )
        except Exception as e:
            lqcd_logger.error(f"Error connecting to proxy server: {self.proxy_mcp_url}")
            raise e

        # Verify Bearer token and local account mapping via authenticated REST endpoint
        # (validate_user is no longer exposed as an MCP tool; SessionIdentityMiddleware
        # binds verified OAuth/Bearer tokens automatically on /jlab/).
        if not access_token:
            await self.proxy_client.close()
            raise Exception("Access token is required to authenticate with the proxy.")

        do_verify = not (self._https_connect and self._server_self_signed_cert)
        async with httpx.AsyncClient(verify=do_verify, timeout=30.0) as http_client:
            whoami_res = await http_client.get(
                f"{self.proxy_url.rstrip('/')}/auth/whoami",
                headers={"Authorization": f"Bearer {access_token}"},
            )
            if whoami_res.status_code != 200:
                lqcd_logger.error(
                    f"Proxy authentication failed (HTTP {whoami_res.status_code}): {whoami_res.text}"
                )
                await self.proxy_client.close()
                raise Exception(f"Proxy authentication failed (HTTP {whoami_res.status_code}).")
            user_info = whoami_res.json()

        lqcd_logger.debug(f"Connected to Proxy. User Info: {user_info}")

        user_account = user_info.get("user_account") or "unknown"
        user_id = user_info.get("user_id") or "unknown"
        lqcd_logger.info(f"✅ Connected to Proxy as user id: {user_id}")
        lqcd_logger.info(f"✅ Connected to Proxy as local user: {user_account}")
        if user_account == "unknown":
            lqcd_logger.error(
                "User account mapping not found. Please ensure your identity is mapped to a local account."
            )
            await self.proxy_client.close()
            raise Exception("User account mapping not found.")
        else:
            lqcd_logger.info(
                f"✅ Connected to Proxy {self.proxy_mcp_url} as user: {user_account}"
            )

        # Get welcome message from proxy server
        # Talk to proxy server and get welcome message
        welcome_message = await self.proxy_client.get_prompt("welcome_user")

        # returned message is a jsonrpc response
        welcome_content = welcome_message.messages[0].content
        if isinstance(welcome_content, TextContent):
            print(welcome_content.text)

        print("")
        resources: FullSystemResource = await self.show_computing_resources()
        cinfo: UserComputingAccounts = await self.show_user_accounts()

        if cinfo.valid:
            print(
                "User {} has slurm accounts: {}".format(
                    cinfo.user_name, cinfo.slurm_accounts
                )
            )
        else:
            print(
                "User {} has no slurm accounts and error message: {}".format(
                    cinfo.user_name, cinfo.error_message
                )
            )

        print("")
        print("Jefferson Lab Current Computing Resources:")
        print(resources)

        print("")

    # Check whether a backend mcp server already exists
    async def backend_mcp_server_exists(self, mcp_name: str) -> bool:
        async with self._lock:
            if mcp_name in self.slurm_mcp_servers:
                return True

        # talk to proxy server to check if the backend mcp server exists
        if self.proxy_client is None:
            lqcd_logger.error("Proxy client is not initialized.")
            return False

        tool_name = "get_backend_url"
        tool_args = {"mcp_name": mcp_name}
        result = await self.proxy_client.call_tool(tool_name, tool_args)
        lqcd_logger.debug(f"Backend mcp server info: {result}")
        mcp_server: SlurmMcpServer = result.data
        lqcd_logger.info(f"Backend mcp server info: {mcp_server}")

        if mcp_server.slurm_job_id != -1:
            async with self._lock:
                self.slurm_mcp_servers[mcp_name] = mcp_server
            return True
        else:
            return False

    # Check whether there are any free computing nodes so that one can start
    # a new backend mcp server
    async def computing_nodes_available(self) -> int:
        if self.proxy_client is None:
            lqcd_logger.error("Proxy client is not initialized.")
            return 0

        tool_name = "number_of_idle_nodes"
        tool_args = {}
        result = await self.proxy_client.call_tool(tool_name, tool_args)
        lqcd_logger.debug(f"Available computing nodes: {result}")
        idle_nodes = result.data

        return idle_nodes

    # Check the status of a backend mcp server
    async def backend_mcp_server_status(self, mcp_name: str) -> str:
        lqcd_logger.debug(f"Checking status of backend mcp server {mcp_name}...")
        async with self._lock:
            if mcp_name not in self.slurm_mcp_servers:
                return "N/A"

        # Check the status of the backend mcp server by contacting the proxy server
        if self.proxy_client is None:
            lqcd_logger.error("Proxy client is not initialized.")
            return "N/A"

        tool_name = "check_mcp_server_status"
        job_id = self.slurm_mcp_servers[mcp_name].slurm_job_id
        tool_args = {"job_id": job_id}
        result = await self.proxy_client.call_tool(tool_name, tool_args)
        lqcd_logger.debug(f"Server status info: {result}")
        mcp_server: SlurmMcpServer = result.data

        lqcd_logger.debug(f"Backend MCP server {mcp_name} info: {mcp_server}")

        async with self._lock:
            # We may need to update the cached mcp server info
            self.slurm_mcp_servers[mcp_name] = mcp_server

        return mcp_server.slurm_job_state

    # Check the status of mcp server by name
    async def backend_mcp_server_status_by_name(self, mcp_name: str) -> str:
        lqcd_logger.debug(f"Checking status of backend mcp server {mcp_name}...")

        # Check the status of the backend mcp server by contacting the proxy server
        if self.proxy_client is None:
            lqcd_logger.error("Proxy client is not initialized.")
            return "N/A"

        tool_name = "check_mcp_server_status_by_name"
        tool_args = {"mcp_name": mcp_name}
        result = await self.proxy_client.call_tool(tool_name, tool_args)
        lqcd_logger.debug(f"Server status info: {result}")
        mcp_server: SlurmMcpServer = result.data

        lqcd_logger.debug(f"Backend MCP server {mcp_name} info: {mcp_server}")

        async with self._lock:
            # We may need to update the cached mcp server info
            self.slurm_mcp_servers[mcp_name] = mcp_server

        return mcp_server.slurm_job_state

    # Launch mcp backend server in serveral flavors
    async def launch_backend_mcp_server(
        self, mcp_name: str, filename: str, local_file: bool = True, wait: bool = True
    ) -> SlurmMcpServer:
        """Launch an mcp server on the slurm cluster using a specified file.
        This file can be a local file or a file on the machine hosting the proxy server.
        One can wait for the server to be ready or not.
        Note: mcp_name should be unique for each server and it is the same as the job name.
        """
        """args:
            mcp_name: The name of the mcp server. It is the same as the job name.
            filename: The name of the file to use for the mcp server.
            local_file: Whether the file is a local file or a file on the machine 
                        hosting the proxy server.
            wait: Whether to wait for the server to be ready or not.
        """
        # empty backend mcp server
        backend_mcp_server = SlurmMcpServer(
            mcp_name="N/A",
            url="",
            owner="",
            slurm_job_id=-1,
            slurm_job_name="N/A",
            slurm_job_state="UNKNOWN",
            error_message="",
            valid=False,
        )
        if self.proxy_client is None:
            lqcd_logger.error("Proxy client is not initialized.")
            return backend_mcp_server

        # check whether the server is already running
        if await self.backend_mcp_server_exists(mcp_name):
            lqcd_logger.info(f"Server {mcp_name} is already submitted.")
            return self.slurm_mcp_servers[mcp_name]

        if local_file == True:
            # check local file here
            if not os.path.exists(filename):
                lqcd_logger.error(f"Local file {filename} does not exist.")
                return backend_mcp_server

            # check local file is readable
            if not os.access(filename, os.R_OK):
                lqcd_logger.error(f"Local file {filename} is not readable.")
                return backend_mcp_server

            # read file content
            with open(filename, "r") as f:
                submission_script = f.read()

            tool_name = "launch_mcp_server_using_script"
            tool_args = {
                "mcp_name": mcp_name,
                "wait": wait,
                "submission_script": submission_script,
                "base64_content": False,
            }
        else:
            tool_name = "launch_mcp_server_using_remote_file"
            tool_args = {"mcp_name": mcp_name, "wait": wait, "script_file": filename}

        result = await self.proxy_client.call_tool(tool_name, tool_args)
        mcp_server: SlurmMcpServer = result.data
        lqcd_logger.debug(f"Server launch result: {mcp_server}")

        if mcp_server.valid:
            lqcd_logger.info(f"Server {mcp_server.mcp_name} launched successfully.")
        elif mcp_server.slurm_job_id == -1:
            lqcd_logger.error(
                f"Server {mcp_server.mcp_name} launch failed. Error message: {mcp_server.error_message}"
            )
            return backend_mcp_server

        # add the server to the cache
        async with self._lock:
            lqcd_logger.debug(f"Adding server {mcp_server.mcp_name} to cache.")
            self.slurm_mcp_servers[mcp_server.mcp_name] = mcp_server

        return mcp_server

    # Connect to a backend server
    async def connect_to_backend_mcp_server(
        self, mcp_name: str, timeout: int = 60, elicitation_handler=None
    ) -> Client | None:
        """Connect to a backend server.
        args:
            mcp_name: The name of the mcp server.
            timeout: The timeout in seconds to wait for the server to be ready.
            elicitation_handler: The elicitation handler to use for the connection.
        """
        if self.proxy_client is None:
            lqcd_logger.error("Proxy client is not initialized.")
            return None

        # check if the server is already cached
        async with self._lock:
            if mcp_name not in self.slurm_mcp_servers:
                lqcd_logger.error(f"Server {mcp_name} is not launched yet.")
                return None

        # Check whether we already connected to the backend server
        async with self._lock:
            if mcp_name in self.backend_clients:
                lqcd_logger.info(f"Server {mcp_name} is already connected.")
                return self.backend_clients[mcp_name].client

        # Wait for the server to be ready
        server_status = await self.backend_mcp_server_status(mcp_name)
        if server_status == "NOT_REGISTERED":
            lqcd_logger.error(
                f"Server {mcp_name} is not registered. Please check it manually."
            )
            return None

        while server_status != "RUNNING" and timeout > 0:
            lqcd_logger.info(
                f"Server {mcp_name} is not running. Waiting for it to be ready."
            )
            await asyncio.sleep(5)
            server_status = await self.backend_mcp_server_status(mcp_name)
            timeout -= 5

        if timeout <= 0:
            lqcd_logger.error(
                f"Server {mcp_name} is not running after {timeout} seconds."
            )
            return None

        # Now get mcp server from our cache which should be updated by the calling
        # server status checker
        async with self._lock:
            backend_info = self.slurm_mcp_servers[mcp_name]
            # sanity check
            if backend_info.url == "" or backend_info.valid == False:
                lqcd_logger.error(
                    f"Strange: backend server {mcp_name} is not ready. Error message is {backend_info.error_message}."
                )
                return None

        # Construct full backend URL (routed through proxy)
        # Proxy path: /cloud/{id}/mcp routes to Backend: /mcp
        lqcd_logger.debug(f"Backend URL: {backend_info.url}")
        backend_url = f"{self.proxy_url}/cloud/{mcp_name}/mcp"
        lqcd_logger.debug(f"Resolved Backend URL: {backend_url}")

        # 3. Connect to Backend (while keeping Proxy connection alive)
        lqcd_logger.debug(f"Connecting to Backend at: {backend_url}")
        try:
            backend_client = LQCDMCPClient.BackendClient(
                self._https_connect, self._server_self_signed_cert
            )
            await backend_client.connect(backend_url, elicitation_handler)
        except Exception as e:
            lqcd_logger.error(
                "Error connecting to backend server: {}. Error message: {}".format(
                    backend_url, e
                )
            )
            return None

        # add the backend client to the cache
        async with self._lock:
            self.backend_clients[mcp_name] = backend_client

        return backend_client.client

    # Disconnect from a backend server
    async def disconnect_from_backend_mcp_server(self, mcp_name: str):
        """Disconnect from a backend server.
        args:
            mcp_name: The name of the mcp server.
        """
        async with self._lock:
            if mcp_name not in self.backend_clients:
                lqcd_logger.error(f"Server {mcp_name} is not connected.")
                return
            backend_client = self.backend_clients[mcp_name]
            await backend_client.close()
            del self.backend_clients[mcp_name]
            del self.slurm_mcp_servers[mcp_name]

    async def close(self):
        try:
            await self.exit_stack.aclose()
        except Exception as e:
            lqcd_logger.error(f"Error closing backend client: {e}")
        finally:
            self.proxy_client = None

    async def get_proxy_client(self) -> Client | None:
        return self.proxy_client

    async def get_backend_client(self, mcp_name: str) -> Client | None:
        async with self._lock:
            if mcp_name not in self.backend_clients:
                lqcd_logger.error(f"Server {mcp_name} is not connected.")
                return None
            return self.backend_clients[mcp_name].client

    async def get_proxy_url(self) -> str:
        return self.proxy_mcp_url

    async def get_openai_client(self) -> OpenAI:
        if self.openai is None:
            raise RuntimeError(
                "OpenAI LLM client is not configured. Please set OPENROUTER_API_KEY, GEMINI_API_KEY, or JLAB_LLM_KEY in your environment or .client file."
            )
        return self.openai

    async def get_llm_model(self) -> str:
        return self.llm_model

    async def get_exit_stack(self):
        return self.exit_stack

    async def do_debug(self) -> bool:
        return self.debug

    # =========================================================================
    # Proxy Tool Helpers (GitHub REST API & Web Tools)
    # =========================================================================

    @staticmethod
    def _unwrap_tool_result(result: Any) -> Any:
        """Helper to extract structured data or parsed json from CallToolResult."""
        if hasattr(result, "content") and result.content:
            first = result.content[0]
            if isinstance(first, TextContent):
                text = first.text.strip()
                if (text.startswith("{") and text.endswith("}")) or (
                    text.startswith("[") and text.endswith("]")
                ):
                    try:
                        return json.loads(text)
                    except Exception:
                        return text
                return text
        if hasattr(result, "data") and result.data is not None:
            return result.data
        if hasattr(result, "structured_content") and result.structured_content is not None:
            return result.structured_content
        return result

    async def call_proxy_tool(
        self, tool_name: str, tool_args: dict | None = None, timeout: int = 30
    ) -> Any:
        """Call a tool directly on the connected Proxy MCP server."""
        if self.proxy_client is None:
            raise RuntimeError("Proxy client is not initialized or connected.")
        args = tool_args or {}
        lqcd_logger.debug(f"Calling proxy tool '{tool_name}' with args: {args}")
        result = await self.proxy_client.call_tool(tool_name, args, timeout=timeout)
        return self._unwrap_tool_result(result)

    async def github_get_file(
        self,
        repo: str,
        path: str = "",
        ref: str | None = None,
        token: str | None = None,
    ) -> Any:
        """Fetch file contents or directory listing from a GitHub repository."""
        tok = token or self.github_token or None
        args: dict[str, Any] = {"repo": repo, "path": path}
        if ref:
            args["ref"] = ref
        if tok:
            args["token"] = tok
        return await self.call_proxy_tool("github_get_file", args)

    async def github_search_code(
        self,
        query: str,
        repo: str | None = None,
        max_results: int = 5,
        token: str | None = None,
    ) -> Any:
        """Search code in a repository or across GitHub."""
        tok = token or self.github_token or None
        args: dict[str, Any] = {"query": query, "max_results": max_results}
        if repo:
            args["repo"] = repo
        if tok:
            args["token"] = tok
        return await self.call_proxy_tool("github_search_code", args)

    async def github_commit_file(
        self,
        repo: str,
        path: str,
        content: str,
        commit_message: str,
        branch: str = "main",
        sha: str | None = None,
        token: str | None = None,
    ) -> Any:
        """Create or update a file in a GitHub repository."""
        tok = token or self.github_token or None
        args: dict[str, Any] = {
            "repo": repo,
            "path": path,
            "content": content,
            "commit_message": commit_message,
            "branch": branch,
        }
        if sha:
            args["sha"] = sha
        if tok:
            args["token"] = tok
        return await self.call_proxy_tool("github_commit_file", args)

    async def github_create_pr(
        self,
        repo: str,
        title: str,
        head: str,
        base: str = "main",
        body: str = "",
        token: str | None = None,
    ) -> Any:
        """Create a pull request on GitHub."""
        tok = token or self.github_token or None
        args: dict[str, Any] = {
            "repo": repo,
            "title": title,
            "head": head,
            "base": base,
            "body": body,
        }
        if tok:
            args["token"] = tok
        return await self.call_proxy_tool("github_create_pr", args)

    async def github_merge_pr(
        self,
        repo: str,
        pull_number: int,
        commit_title: str | None = None,
        merge_method: str = "merge",
        token: str | None = None,
    ) -> Any:
        """Merge an open pull request on GitHub."""
        tok = token or self.github_token or None
        args: dict[str, Any] = {
            "repo": repo,
            "pull_number": pull_number,
            "merge_method": merge_method,
        }
        if commit_title:
            args["commit_title"] = commit_title
        if tok:
            args["token"] = tok
        return await self.call_proxy_tool("github_merge_pr", args)

    async def github_create_branch(
        self,
        repo: str,
        new_branch: str,
        from_branch: str = "main",
        token: str | None = None,
    ) -> Any:
        """Create a new branch in a GitHub repository."""
        tok = token or self.github_token or None
        args: dict[str, Any] = {
            "repo": repo,
            "new_branch": new_branch,
            "from_branch": from_branch,
        }
        if tok:
            args["token"] = tok
        return await self.call_proxy_tool("github_create_branch", args)

    async def github_delete_branch(
        self,
        repo: str,
        branch: str,
        token: str | None = None,
    ) -> Any:
        """Delete a branch in a GitHub repository."""
        tok = token or self.github_token or None
        args: dict[str, Any] = {"repo": repo, "branch": branch}
        if tok:
            args["token"] = tok
        return await self.call_proxy_tool("github_delete_branch", args)

    async def web_search(self, query: str, max_results: int = 5) -> Any:
        """Search the web using DuckDuckGo via the proxy MCP tool."""
        return await self.call_proxy_tool("web_search", {"query": query, "max_results": max_results})

    async def web_fetch(self, url: str, max_length: int = 50000) -> Any:
        """Fetch and extract web page content via the proxy MCP tool."""
        return await self.call_proxy_tool("web_fetch", {"url": url, "max_length": max_length})

    async def run_github_test_suite(
        self,
        repo: str = "FemtoMind/jlab-lqcd-mcp-proxy",
        token: str | None = None,
        test_write: bool = False,
        base_branch: str = "main",
    ) -> dict[str, Any]:
        """
        Extensive test suite for all GitHub MCP tools.
        Performs read tests (get file, list dir, search code) and optionally
        write tests on an isolated test branch (create branch, commit, PR, delete branch).
        """
        tok = token or self.github_token or None
        report: dict[str, Any] = {
            "repo": repo,
            "token_configured": bool(tok),
            "test_write_enabled": test_write,
            "tests": {},
        }

        # Test 1: List directory (repo root)
        try:
            t0 = time.time()
            res_dir: Any = await self.github_get_file(repo=repo, path="", token=tok)
            dt = round(time.time() - t0, 3)
            if isinstance(res_dir, dict) and "error" in res_dir:
                report["tests"]["list_root_dir"] = {"status": "FAIL", "latency_s": dt, "error": res_dir["error"]}
            elif isinstance(res_dir, dict):
                items = res_dir.get("items", [])
                report["tests"]["list_root_dir"] = {"status": "PASS", "latency_s": dt, "items_count": len(items)}
            elif isinstance(res_dir, list):
                report["tests"]["list_root_dir"] = {"status": "PASS", "latency_s": dt, "items_count": len(res_dir)}
            else:
                report["tests"]["list_root_dir"] = {"status": "PASS", "latency_s": dt}
        except Exception as e:
            report["tests"]["list_root_dir"] = {"status": "FAIL", "error": str(e)}

        # Test 2: Read specific file (README.md)
        try:
            t0 = time.time()
            res_file: Any = await self.github_get_file(repo=repo, path="README.md", token=tok)
            dt = round(time.time() - t0, 3)
            if isinstance(res_file, dict) and "error" in res_file:
                report["tests"]["read_readme_file"] = {"status": "FAIL", "latency_s": dt, "error": res_file["error"]}
            elif isinstance(res_file, dict):
                report["tests"]["read_readme_file"] = {
                    "status": "PASS",
                    "latency_s": dt,
                    "sha": res_file.get("sha"),
                    "size": res_file.get("size"),
                }
            else:
                report["tests"]["read_readme_file"] = {"status": "PASS", "latency_s": dt}
        except Exception as e:
            report["tests"]["read_readme_file"] = {"status": "FAIL", "error": str(e)}

        # Test 3: Search code
        try:
            t0 = time.time()
            res_search: Any = await self.github_search_code(query="FastMCP", repo=repo, max_results=5, token=tok)
            dt = round(time.time() - t0, 3)
            if isinstance(res_search, list):
                if len(res_search) > 0 and isinstance(res_search[0], dict) and "error" in res_search[0]:
                    report["tests"]["search_code"] = {"status": "FAIL", "latency_s": dt, "error": res_search[0]["error"]}
                else:
                    report["tests"]["search_code"] = {"status": "PASS", "latency_s": dt, "matches_count": len(res_search)}
            elif isinstance(res_search, dict) and "error" in res_search:
                report["tests"]["search_code"] = {"status": "FAIL", "latency_s": dt, "error": res_search["error"]}
            else:
                report["tests"]["search_code"] = {"status": "PASS", "latency_s": dt, "matches_count": 0}
        except Exception as e:
            report["tests"]["search_code"] = {"status": "FAIL", "error": str(e)}

        # Test 4: Write operations (Branch -> Commit -> PR -> Clean up) if requested
        if test_write:
            test_ts = int(time.time())
            test_branch = f"test/mcp-suite-{test_ts}"
            test_file_path = f"test_artifacts/test_run_{test_ts}.txt"
            test_content = f"LQCD MCP Client Automated Test Run at {time.ctime()}\nBranch: {test_branch}\n"

            # 4a. Create test branch
            try:
                t0 = time.time()
                res_br: Any = await self.github_create_branch(repo=repo, new_branch=test_branch, from_branch=base_branch, token=tok)
                dt = round(time.time() - t0, 3)
                if isinstance(res_br, dict) and "error" in res_br:
                    report["tests"]["create_test_branch"] = {"status": "FAIL", "latency_s": dt, "error": res_br["error"]}
                else:
                    report["tests"]["create_test_branch"] = {"status": "PASS", "latency_s": dt, "branch": test_branch}
            except Exception as e:
                report["tests"]["create_test_branch"] = {"status": "FAIL", "error": str(e)}

            # 4b. Commit file on test branch
            if report["tests"].get("create_test_branch", {}).get("status") == "PASS":
                try:
                    t0 = time.time()
                    res_com: Any = await self.github_commit_file(
                        repo=repo,
                        path=test_file_path,
                        content=test_content,
                        commit_message=f"Test commit by LQCD MCP test suite ({test_ts})",
                        branch=test_branch,
                        token=tok,
                    )
                    dt = round(time.time() - t0, 3)
                    if isinstance(res_com, dict) and "error" in res_com:
                        report["tests"]["commit_file"] = {"status": "FAIL", "latency_s": dt, "error": res_com["error"]}
                    elif isinstance(res_com, dict):
                        report["tests"]["commit_file"] = {
                            "status": "PASS",
                            "latency_s": dt,
                            "commit_sha": res_com.get("commit_sha"),
                            "path": test_file_path,
                        }
                    else:
                        report["tests"]["commit_file"] = {"status": "PASS", "latency_s": dt}
                except Exception as e:
                    report["tests"]["commit_file"] = {"status": "FAIL", "error": str(e)}

                # 4c. Verify committed file
                try:
                    t0 = time.time()
                    res_verify: Any = await self.github_get_file(repo=repo, path=test_file_path, ref=test_branch, token=tok)
                    dt = round(time.time() - t0, 3)
                    if isinstance(res_verify, dict) and "error" in res_verify:
                        report["tests"]["verify_committed_file"] = {"status": "FAIL", "latency_s": dt, "error": res_verify["error"]}
                    else:
                        report["tests"]["verify_committed_file"] = {"status": "PASS", "latency_s": dt, "verified": True}
                except Exception as e:
                    report["tests"]["verify_committed_file"] = {"status": "FAIL", "error": str(e)}

                # 4d. Create test Pull Request
                try:
                    t0 = time.time()
                    res_pr: Any = await self.github_create_pr(
                        repo=repo,
                        title=f"[Automated Test] MCP Client Test PR ({test_ts})",
                        head=test_branch,
                        base=base_branch,
                        body="This PR was automatically created by the LQCD MCP Client test suite to verify GitHub MCP tools.",
                        token=tok,
                    )
                    dt = round(time.time() - t0, 3)
                    if isinstance(res_pr, dict) and "error" in res_pr:
                        report["tests"]["create_pull_request"] = {"status": "FAIL", "latency_s": dt, "error": res_pr["error"]}
                    elif isinstance(res_pr, dict):
                        report["tests"]["create_pull_request"] = {
                            "status": "PASS",
                            "latency_s": dt,
                            "pr_number": res_pr.get("pr_number"),
                            "html_url": res_pr.get("html_url"),
                        }
                    else:
                        report["tests"]["create_pull_request"] = {"status": "PASS", "latency_s": dt}
                except Exception as e:
                    report["tests"]["create_pull_request"] = {"status": "FAIL", "error": str(e)}

                # 4e. Clean up test branch
                try:
                    res_del: Any = await self.github_delete_branch(repo=repo, branch=test_branch, token=tok)
                    report["tests"]["cleanup_test_branch"] = {"status": "PASS", "result": res_del}
                except Exception as e:
                    report["tests"]["cleanup_test_branch"] = {"status": "FAIL", "error": str(e)}

        return report
