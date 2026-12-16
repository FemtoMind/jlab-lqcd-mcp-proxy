First implementation of fastmcp/fastapi based proxy server to launch and manage mcp servers on slurm cluster. The launched mcp servers are running as slurm jobs and communicate with the proxy server via http. FastMCP clients communicate with backend servers through the proxy server which forwards the requests to the backend servers.

## Configuration & Environment Variables

Proxy server settings are loaded from `.server_env` (copied from `.server_env.prod` to `<install_dir>/etc/.server_env` during offline installation, or from `.server_env` in the source directory for local development).

| Environment Variable | Component / Config File | Default | Description |
|---|---|---|---|
| `LQCDMCP_MCP_SERVERS_STORE` | Proxy (`.server_env`) | `<install_dir>/run/lqcd_mcp_servers_store.json` | Persistent JSON file tracking running Slurm MCP backend servers across proxy restarts/upgrades. |
| `LQCDMCP_BACKEND_TOOL_TIMEOUT` | Proxy & Dashboard (`.server_env`) | `300` | Timeout (in seconds) for `call_backend_tool` and dashboard backend tool execution (`/execute`). |
| `DASHBOARD_TOKEN_CACHE_TTL` | Web Dashboard (`.server_env`) | `300` | Cache TTL (in seconds) for validated Globus/OIDC bearer tokens in `dashboard_auth.py` (capped by token `exp`; `300s` = 10 × 30s dashboard refreshes). |
| `CODEX_RUN_WAIT_TIMEOUT` | Codex Backend (`codex_mcp_server.py` Slurm job env or `--wait-timeout`) | `30` | Default seconds `slurm_codex_run` and `slurm_codex_start` wait before returning `status="running"` and letting Codex continue in the background (poll `slurm_codex_status` for progress/final output). |
| `CODEX_FILE_READ_MAX_BYTES` | Codex Backend (`codex_mcp_server.py`) | `131072` (128 KiB) | Default chunk size (hard-capped at 5 MiB) for `slurm_codex_read_file`. |
| `CODEX_ENABLE_HTTP_DOWNLOAD` | Codex Backend (`codex_mcp_server.py`) | `false` | Opt-in toggle for `slurm_codex_prepare_download` and `/mcp/download/{token}` (disabled by default; use `slurm_codex_read_file` up to 5 MiB or Globus Transfer). |
| `CODEX_DOWNLOAD_TTL` | Codex Backend (`codex_mcp_server.py`) | `600` | Default lifetime (seconds, max `3600`) for short-lived download tokens issued by `slurm_codex_prepare_download`. |
| `CODEX_MAX_DOWNLOAD_BYTES` | Codex Backend (`codex_mcp_server.py`) | `2147483648` (2 GiB) | Max single-file or `.tar.gz` archive size for `slurm_codex_prepare_download` (`0` = unlimited). |
| `CODEX_STRICT_WORKDIR` | Codex Backend (`codex_mcp_server.py`) | `false` | If `true`, forbids `allow_outside_workdir=True` in `slurm_codex_list_files`, `slurm_codex_read_file`, and `slurm_codex_prepare_download`. |
| `MCP_USE_JLAB_SLURM` | Proxy (`.server_env`) | `true` | Use JLab production Slurm (`true`) or local test Slurm (`false`). |
| `LQCDMCP_OIDC_INFO_FILE` | Proxy (`.server_env`) | — | Path to Globus/OIDC settings JSON file. |
| `LQCDMCP_USERID_MAP_FILE` | Proxy (`.server_env`) | — | Path to OIDC identity → local account mapping JSON file. |
| `MCP_OAUTH_ENABLED` | Proxy (`.server_env`) | `false` | Enables native MCP OAuth 2.1 (`OAuthProxy` + `MultiAuth`) on `/jlab/` for direct in-app sign-in from Codex Desktop, VS Code, Claude Desktop, Cursor, and Antigravity, while continuing to accept static Globus/OIDC Bearer tokens. |
| `MCP_OAUTH_BASE_URL` | Proxy (`.server_env`) | — | Public external origin of the proxy (e.g. `https://<proxy-host>:8000`). Required when `MCP_OAUTH_ENABLED=true`. Register `<MCP_OAUTH_BASE_URL>/jlab/oauth/callback` as a Redirect URI in Globus Auth Console. |
| `MCP_OAUTH_REDIRECT_PATH` | Proxy (`.server_env`) | `/oauth/callback` | Upstream OAuth callback path under `/jlab` (full callback URL: `<MCP_OAUTH_BASE_URL>/jlab<MCP_OAUTH_REDIRECT_PATH>`). |
| `MCP_OAUTH_REQUIRE_CONSENT` | Proxy (`.server_env`) | `true` | Shows FastMCP's one-time client authorization consent page before redirecting to Globus/OIDC. |
| `MCP_OAUTH_PROTECT_CLOUD` | Proxy (`.server_env`) | `true` | Requires a valid Bearer token (OAuth 2.1 JWT or Globus/OIDC token) matching the server owner on `/cloud/{mcp_name}/...` (checked before backend lookup to prevent server-name enumeration). |
| `MCP_OAUTH_STORAGE_DIR` | Proxy (`.server_env`) | `<store_dir>/oauth_store` | Directory for persisting OAuth DCR clients and upstream token mappings across proxy restarts. |
| `MCP_OAUTH_JWT_SIGNING_KEY` | Proxy (`.server_env`) | auto-derived/persisted | Optional explicit signing key for FastMCP OAuth JWTs. |
| `GLOBUS_MAX_AUTH_AGE_SECONDS` | Proxy (`.server_env`) | `0` (`43200` in `.server_env.*`) | Maximum age (seconds) since the user's interactive Globus IdP login (`auth_time`); `43200` enforces re-authentication every 12 hours. (`0` disables the age cutoff.) |
| `GLOBUS_REQUIRE_MFA` / `GLOBUS_REQUEST_MFA` / `GLOBUS_SESSION_REQUIRED_DOMAIN` | Proxy (`.server_env`) | `false` / `false` / unset | Optional Globus MFA enforcement (`session_info` `acr`/`amr` check) and authorize-time `session_required_mfa=true` + `session_required_single_domain` flags (for IdPs that assert REFEDS MFA). |
| `MCP_BRIDGE_TOKEN_TTL` | Proxy (`.server_env`) | `3600` | Lifetime (seconds) of short-lived, job-scoped internal bridge tokens (`X-JLab-Bridge-Token`) handed by the proxy to Slurm backend Codex servers so remote `codex exec` can authenticate back to `/jlab/` with `allow_mcp=False`. |
| `MCP_REGISTRATION_ALLOWED_CIDRS` | Proxy (`.server_env`) | `127.0.0.0/8,::1/128` | Comma-separated IP/CIDR allowlist for `POST /server` Slurm backend registration (enforced on both client source IP and `server_url` host). In `.server_env.prod`, set to `127.0.0.0/8,::1/128,129.57.126.0/24`. |
| `MCP_REGISTRATION_VERIFY_SLURM` | Proxy (`.server_env`) | `true` | Verifies every `POST /server` registration directly against `squeue` (job must be `RUNNING`, owner & job name must match, `allow_mcp=True`, and client/backend IPs must match the Slurm-allocated compute node). |
| `MCP_REGISTRATION_REQUIRE_TOKEN` / `MCP_REGISTRATION_TOKEN_TTL` | Proxy (`.server_env`) | `true` / `86400` | Requires a single-use 256-bit `X-MCP-Registration-Token` header minted by the proxy exclusively during authorized MCP launches (`launch_mcp_server` / dashboard launch) and injected into the batch script automatically (popped from `os.environ` by `server_util.py`). Blocks regular Slurm jobs or rogue node processes from registering via `POST /server`. |
| `MCP_REGISTRATION_PORT_MIN` / `MCP_REGISTRATION_PORT_MAX` | Proxy (`.server_env`) | `8000` / `8100` | Allowed TCP port range for `server_url` in `POST /server` registrations (matching JLab's compute-node firewall range; blocks ports such as `22`, `80`, `443`, `9447`). |
| `WEB_FETCH_BLOCKED_CIDRS` | Proxy (`web_tools.py`) | `129.57.0.0/16` | Extra comma-separated internal CIDRs blocked from `web_fetch` (in addition to all non-global IPs: loopback, RFC1918 private, link-local/metadata, multicast, reserved). |
| `SECURITY_LOG_FILE` | Proxy (`.server_env`) | `<log_dir>/security.log` | Dedicated rotating JSON Lines security event log (Splunk-ready) capturing rate limits, auth failure bursts, SSRF, forbidden file/SBATCH reads, cross-user job access, and unauthorized `/server` or `/cloud/` attempts. |
| `SECURITY_RATE_LIMIT_REQUESTS` / `SECURITY_RATE_LIMIT_WINDOW_SECONDS` | Proxy (`.server_env`) | `120` / `60` | Per-IP HTTP sliding-window rate limit (returns HTTP `429 Too Many Requests` + logs `rate_limit_exceeded`). Set requests to `0` to disable. |
| `SECURITY_AUTH_FAIL_MAX` / `SECURITY_AUTH_FAIL_WINDOW_SECONDS` / `SECURITY_AUTH_FAIL_BLOCK_SECONDS` | Proxy (`.server_env`) | `15` / `60` / `300` | Auth failure (`401`/`403`) burst detector per IP; temporarily blocks the IP with `429` and logs `auth_failure_burst` (`HIGH`). |
| `SECURITY_SLURM_MAX_SUBMISSIONS` / `SECURITY_SLURM_WINDOW_SECONDS` | Proxy (`.server_env`) | `20` / `300` | Per-user Slurm job submission rate limit (blocks floods and logs `slurm_submission_burst`). |
| `IRI_INTEGRATION` / `IRI_DIR` | Proxy (`.server_env`) | `true` | Enables and locates the mounted IRI Facility API app. |
| `USE_HTTPS` / `PROXY_CERT_FILE` / `PROXY_KEY_FILE` | Proxy (`.server_env`) | `false` | Enables HTTPS and configures SSL certificate/key paths. |
| `PROXY_LOG_FILE` / `DEBUG` | Proxy (`.server_env`) | — / `false` | Optional log file path and debug logging toggle. |

## Native Sign-In from Codex Desktop App (MCP OAuth 2.1)

1. In your Globus Auth application console (https://app.globus.org/settings/developers), add the proxy callback URL to **Redirect URLs**:
   ```
   https://lqcdmcp.jlab.org:8000/jlab/oauth/callback
   https://hpcdev02.jlab.org:8000/jlab/oauth/callback
   ```
2. In `.server_env`, enable MCP OAuth:
   ```bash
   MCP_OAUTH_ENABLED=true
   MCP_OAUTH_BASE_URL=https://lqcdmcp.jlab.org:8000
   ```
3. In your local `~/.codex/config.toml` (Codex Desktop / Codex CLI), point to `/jlab/` with no static token needed:
   ```toml
   [mcp_servers.jlab_lqcd]
   url = "https://lqcdmcp.jlab.org:8000/jlab/"
   ```
   Then click **Sign In** in Codex Desktop (or run `codex mcp login jlab_lqcd`). Existing clients using `get_globus_token.sh`, `lqcd_auth_ui.py`, or the Web Dashboard Bearer token continue to work simultaneously via `MultiAuth`.

## Native Sign-In from Antigravity IDE / CLI (MCP OAuth 2.1)

Antigravity supports native MCP OAuth 2.1 via Client ID Metadata Documents (CIMD, `https://antigravity.google/oauth/client-metadata.json`) against `/jlab/`.

1. Configure the server in `~/.gemini/config/mcp_config.json` (which `~/.gemini/antigravity/mcp_config.json` symlinks to; `~/.gemini/antigravity-ide/mcp_config.json` is legacy and unused) with no static `headers` required:
   ```json
   {
       "mcpServers": {
           "lqcd-mcp-proxy": {
               "serverUrl": "https://lqcdmcp.jlab.org:8000/jlab/"
           }
       }
   }
   ```
   (Use `https://hpcdev02.jlab.org:8000/jlab/` when connecting to a local development proxy.)
2. Authenticate using the `agy` CLI:
   - **For Antigravity IDE** (which runs `agy --hub --app_data_dir=antigravity` and stores OAuth tokens separately from the default CLI directory in `~/.gemini/antigravity/mcp_oauth_tokens.json`):
     ```bash
     agy --app_data_dir=antigravity
     ```
     Inside `agy`, run `/mcp`, highlight `lqcd-mcp-proxy`, press `Enter` (or `→`), select **Authenticate**, and complete the browser sign-in flow. Then click **Refresh** in Antigravity IDE's MCP Servers panel (or run `Ctrl+Shift+P` → **Developer: Reload Window**).
   - **For Antigravity CLI (`agy`)**: run `agy`, then `/mcp` → select `lqcd-mcp-proxy` → **Authenticate** (stores tokens in `~/.gemini/antigravity-cli/mcp_oauth_tokens.json`).
   - Note: Because Antigravity IDE and Antigravity CLI use separate `app_data_dir` directories, authenticating in plain `agy` does not automatically authenticate Antigravity IDE unless you run `agy --app_data_dir=antigravity` (or copy `~/.gemini/antigravity-cli/mcp_oauth_tokens.json` to `~/.gemini/antigravity/mcp_oauth_tokens.json`).

### Upgrades & Re-Authentication Troubleshooting

- **Preserve `oauth_store` across upgrades:** Registered OAuth DCR/CIMD `client_id` records, encrypted upstream Globus tokens, and `.jwt_signing_key` live in `MCP_OAUTH_STORAGE_DIR` (default `/usr/local/lqcd_proxy/run/oauth_store`). When upgrading with `install_offline.sh`, the script automatically preserves an existing in-place `oauth_store` or migrates it from `-p <prev_dir>`, `<install_dir>.old`, or `<install_dir>.bak` and enforces `0700`/`0600` permissions.
- **CIMD key sanitization (`FileTreeV1*SanitizationStrategy`):** `mcp_oauth.py` enables FastMCP's V1 key and collection sanitization strategies on `FileTreeStore` so URL-based CIMD client IDs (such as Antigravity's `https://antigravity.google/oauth/client-metadata.json`) are stored safely on disk. When upgrading from an earlier unsanitized `oauth_store`, previously registered DCR clients (such as Codex Desktop) will need a one-time re-authentication.
- **Recovering from `invalid_client: Invalid client_id` in Codex Desktop:** If `oauth_store` is wiped or reset on the server, Codex Desktop still holds its previously registered `client_id` and refresh token and will fail the handshake with `invalid_client: Invalid client_id`. Because Codex Desktop's Settings UI (**Uninstall** / **Edit**) does not clear stored OAuth credentials or reset the active session's cached error state, clear and re-authenticate via the Codex CLI and start a fresh chat session (or restart Codex Desktop):
  ```bash
  /usr/lib/chatgpt/resources/codex mcp logout <server-name>
  /usr/lib/chatgpt/resources/codex mcp login <server-name>
  ```
  (Use `codex mcp logout` / `codex mcp login` if the `codex` binary is already on your `PATH`.)
