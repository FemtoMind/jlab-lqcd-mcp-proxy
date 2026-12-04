First implementation of fastmcp/fastapi based proxy server to launch and manage mcp servers on slurm cluster. The launched mcp servers are running as slurm jobs and communicate with the proxy server via http. FastMCP clients communicate with backend servers through the proxy server which forwards the requests to the backend servers.

## Configuration & Environment Variables

Proxy server settings are loaded from `.server_env` (copied from `.server_env.prod` to `<install_dir>/etc/.server_env` during offline installation, or from `.server_env` in the source directory for local development).

| Environment Variable | Component / Config File | Default | Description |
|---|---|---|---|
| `LQCDMCP_MCP_SERVERS_STORE` | Proxy (`.server_env`) | `<install_dir>/run/lqcd_mcp_servers_store.json` | Persistent JSON file tracking running Slurm MCP backend servers across proxy restarts/upgrades. |
| `LQCDMCP_BACKEND_TOOL_TIMEOUT` | Proxy & Dashboard (`.server_env`) | `300` | Timeout (in seconds) for `call_backend_tool` and dashboard backend tool execution (`/execute`). |
| `DASHBOARD_TOKEN_CACHE_TTL` | Web Dashboard (`.server_env`) | `300` | Cache TTL (in seconds) for validated Globus/OIDC bearer tokens in `dashboard_auth.py` (capped by token `exp`; `300s` = 10 × 30s dashboard refreshes). |
| `CODEX_RUN_WAIT_TIMEOUT` | Codex Backend (`codex_mcp_server.py` Slurm job env or `--wait-timeout`) | `30` | Default seconds `slurm_codex_run` and `slurm_codex_start` wait before returning `status="running"` and letting Codex continue in the background (poll `slurm_codex_status` for progress/final output). |
| `MCP_USE_JLAB_SLURM` | Proxy (`.server_env`) | `true` | Use JLab production Slurm (`true`) or local test Slurm (`false`). |
| `LQCDMCP_OIDC_INFO_FILE` | Proxy (`.server_env`) | — | Path to Globus/OIDC settings JSON file. |
| `LQCDMCP_USERID_MAP_FILE` | Proxy (`.server_env`) | — | Path to OIDC identity → local account mapping JSON file. |
| `IRI_INTEGRATION` / `IRI_DIR` | Proxy (`.server_env`) | `true` | Enables and locates the mounted IRI Facility API app. |
| `USE_HTTPS` / `PROXY_CERT_FILE` / `PROXY_KEY_FILE` | Proxy (`.server_env`) | `false` | Enables HTTPS and configures SSL certificate/key paths. |
| `PROXY_LOG_FILE` / `DEBUG` | Proxy (`.server_env`) | — / `false` | Optional log file path and debug logging toggle. |
