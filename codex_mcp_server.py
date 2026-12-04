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

import argparse
import asyncio
import json
import os
import shlex
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Union

import uvicorn
from fastmcp import Context, FastMCP

from lqcd_logger import lqcd_logger
from server_util import get_hostname_and_ip_address, register_mcp_slurm_server

# Default max seconds slurm_codex_start/slurm_codex_run will wait before returning
# control to the caller while letting Codex continue in the background.
DEFAULT_WAIT_TIMEOUT: float = float(os.getenv("CODEX_RUN_WAIT_TIMEOUT", "30"))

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
                "config_overrides": self.config_overrides,
                "configured_env_vars": configured_env_keys,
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

    # If proxy_url is configured, automatically inject the proxy's MCP endpoint
    # so Codex can use the proxy's web_search and web_fetch tools!
    if state.proxy_url:
        base_proxy = state.proxy_url.rstrip("/")
        # The main LQCD proxy mounts FastMCP under /jlab/
        proxy_mcp_endpoint = f"{base_proxy}/jlab/"
        args.extend(["-c", f'mcp_servers.jlab_proxy.url="{proxy_mcp_endpoint}"'])

    if bypass_sandbox:
        args.append("--dangerously-bypass-approvals-and-sandbox")

    args.append(prompt)

    # Prepare subprocess environment (inherits current env + cached extra env vars)
    env = os.environ.copy()
    if state.extra_env:
        env.update(state.extra_env)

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
        "or 'slurm_codex_cancel' to stop/reset."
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
) -> dict[str, Any]:
    """Configure remote Codex settings, proxy URL, and environment variables in memory on the Slurm node."""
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

    if job_id is not None:
        state.proxy_url = proxy_url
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
