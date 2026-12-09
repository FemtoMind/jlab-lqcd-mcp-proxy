# This is a mcp server handling lqcd analysis tasks using
# Jefferson Lab LQCD batching SLURM batch system.
#
# Idea is to launch user mcp server on a remote slurm node
# and let user connect to it. The user can launch mcp tools
# and come back or wait for the available of the mcp server.
# The mcp server will be automatically terminated when the
# user disconnects. The user can also manually terminate the
# mcp server.
# In the future, we may allow the user to leave the mcp server
# and come back later to continue their work.
# The mcp server can be only used by the same user who launched it.
import argparse
import base64
import glob
import shlex
import subprocess
import asyncio
import json
import os
from lqcd_mcp_settings import load_server_env

# load .server_env file without overriding the loader in another module
load_server_env(override=False)

import uvicorn
import pwd
from typing import Optional, Any
from pydantic import Field
from lqcd_logger import lqcd_logger
import common_data as cdata

# our own session manager
from session_manager import lqcd_session_manager

from fastmcp import FastMCP
from fastmcp.server.context import Context as ServerContext
from fastmcp.server.dependencies import get_context
from fastmcp.server.middleware import Middleware, MiddlewareContext

# import token validation helper
from lqcd_oidc_auth import validate_authorized_token, get_local_account, can_user_launch_mcp, map_user_info_to_account

# Get process owner
from server_util import get_process_owner

# check debug mode
_debug = os.getenv("DEBUG", "false").lower() == "true"

# Check whether we are running inside jlab network
_jlab_slurm = os.getenv("MCP_USE_JLAB_SLURM", "true").lower() == "true"

if _jlab_slurm:
    lqcd_logger.info("Our slurm mcp service uses Jlab slurm system.")
else:
    lqcd_logger.info("Our slurm mcp service uses local test slurm system.")


# A class manage slurm backend servers
class SlurmMcpServers:
    """Manage slurm backend servers."""

    def __init__(self, store_file: str | None = None):
        """Initialize the slurm backend server manager."""
        self.slurm_mcp_servers: dict[str, cdata.SlurmMcpServer] = {}
        self.slurm_mcp_servers_by_jobid: dict[int, cdata.SlurmMcpServer] = {}
        self._lock = asyncio.Lock()
        self.load_from_store(store_file)

    def load_from_store(self, file_path: str | None = None) -> bool:
        """Load slurm backend servers from the storage file."""
        if file_path is None:
            file_path = os.getenv("LQCDMCP_MCP_SERVERS_STORE", None)
        if not file_path:
            return False
        if not os.path.exists(file_path):
            lqcd_logger.info(
                f"Slurm MCP servers store file '{file_path}' does not exist yet."
            )
            return False

        try:
            with open(file_path, "r") as f:
                data = json.load(f)

            count = 0
            if isinstance(data, list):
                for item in data:
                    srv = cdata.SlurmMcpServer(**item)
                    self.slurm_mcp_servers[srv.mcp_name] = srv
                    if srv.slurm_job_id != -1:
                        self.slurm_mcp_servers_by_jobid[srv.slurm_job_id] = srv
                    count += 1
            elif isinstance(data, dict):
                for k, v in data.items():
                    if isinstance(v, dict):
                        srv = cdata.SlurmMcpServer(**v)
                        self.slurm_mcp_servers[srv.mcp_name] = srv
                        if srv.slurm_job_id != -1:
                            self.slurm_mcp_servers_by_jobid[srv.slurm_job_id] = srv
                        count += 1

            lqcd_logger.info(
                f"Loaded {count} slurm MCP server(s) from store '{file_path}'."
            )
            return True
        except Exception as e:
            lqcd_logger.error(f"Error loading slurm MCP servers from '{file_path}': {e}")
            return False

    def save_to_store(self, file_path: str | None = None) -> bool:
        """Save slurm backend servers to the storage file."""
        if file_path is None:
            file_path = os.getenv("LQCDMCP_MCP_SERVERS_STORE", None)
        if not file_path:
            return False

        try:
            parent_dir = os.path.dirname(file_path)
            if parent_dir and not os.path.exists(parent_dir):
                os.makedirs(parent_dir, exist_ok=True)

            data = {
                name: server.model_dump()
                for name, server in self.slurm_mcp_servers.items()
            }
            tmp_file = f"{file_path}.tmp"
            with open(tmp_file, "w") as f:
                json.dump(data, f, indent=2)
            os.replace(tmp_file, file_path)
            lqcd_logger.debug(
                f"Saved {len(data)} slurm MCP server(s) to store '{file_path}'."
            )
            return True
        except Exception as e:
            lqcd_logger.error(f"Error saving slurm MCP servers to '{file_path}': {e}")
            return False

    async def add_slurm_mcp_server(
        self, slurm_mcp_server: cdata.SlurmMcpServer
    ) -> bool:
        """Add a slurm backend server."""
        async with self._lock:
            if slurm_mcp_server.mcp_name in self.slurm_mcp_servers:
                existing_server = self.slurm_mcp_servers[slurm_mcp_server.mcp_name]
                # make sure the existing server is not running and url is not registered
                # otherwise we consider it as a conflict and do not update it
                lqcd_logger.debug(
                    "Existing slurm mcp server found with name {}: {}".format(
                        slurm_mcp_server.mcp_name, existing_server
                    )
                )
                if (
                    existing_server.slurm_job_state == "RUNNING"
                    and existing_server.url != ""
                ):
                    lqcd_logger.warning(
                        f"Slurm mcp server {slurm_mcp_server.mcp_name} already exists."
                    )
                    return False
            # if the existing server is not running, or the url is not registered,
            # we will update it with the new one.
            self.slurm_mcp_servers[slurm_mcp_server.mcp_name] = slurm_mcp_server
            # update the slurm mcp server by job id
            self.slurm_mcp_servers_by_jobid[slurm_mcp_server.slurm_job_id] = (
                slurm_mcp_server
            )
            lqcd_logger.debug("All slurm mcp servers:{}".format(self.slurm_mcp_servers))
            lqcd_logger.debug(
                "All slurm mcp servers by job id:{}".format(
                    self.slurm_mcp_servers_by_jobid
                )
            )
            self.save_to_store()

        return True

    async def update_slurm_mcp_server(
        self, slurm_mcp_server: cdata.SlurmMcpServer
    ) -> bool:
        """Update a slurm backend server."""
        async with self._lock:
            if slurm_mcp_server.mcp_name not in self.slurm_mcp_servers:
                lqcd_logger.warning(
                    f"Slurm mcp server {slurm_mcp_server.mcp_name} not found."
                )
                return False
            self.slurm_mcp_servers[slurm_mcp_server.mcp_name] = slurm_mcp_server
            # update the slurm mcp server by job id
            self.slurm_mcp_servers_by_jobid[slurm_mcp_server.slurm_job_id] = (
                slurm_mcp_server
            )
            self.save_to_store()
        return True

    async def is_slurm_mcp_server_valid(self, mcp_name: str) -> bool:
        """Check if a slurm backend server is valid."""
        async with self._lock:
            if mcp_name not in self.slurm_mcp_servers:
                lqcd_logger.warning(f"Slurm mcp server {mcp_name} not found.")
                return False
            return self.slurm_mcp_servers[mcp_name].url != ""

    async def get_slurm_mcp_server(self, mcp_name: str) -> cdata.SlurmMcpServer | None:
        """Get a slurm backend server."""
        async with self._lock:
            if mcp_name not in self.slurm_mcp_servers:
                lqcd_logger.warning(f"Slurm mcp server {mcp_name} not found.")
                return None
            return self.slurm_mcp_servers.get(mcp_name)

    async def get_slurm_mcp_server_by_jobid(
        self, jobid: int
    ) -> cdata.SlurmMcpServer | None:
        """Get a slurm backend server by job id."""
        async with self._lock:
            if jobid not in self.slurm_mcp_servers_by_jobid:
                lqcd_logger.warning(f"Slurm mcp server {jobid} not found.")
                return None
            return self.slurm_mcp_servers_by_jobid.get(jobid)

    async def remove_slurm_mcp_server(self, mcp_name: str) -> bool:
        """Remove a slurm backend server."""
        removed = False
        async with self._lock:
            if mcp_name in self.slurm_mcp_servers:
                jobid = self.slurm_mcp_servers[mcp_name].slurm_job_id
                del self.slurm_mcp_servers[mcp_name]
                # remove the slurm mcp server by job id
                if jobid in self.slurm_mcp_servers_by_jobid:
                    del self.slurm_mcp_servers_by_jobid[jobid]
                self.save_to_store()
                removed = True
        if removed:
            try:
                from mcp_oauth import get_bridge_token_manager

                get_bridge_token_manager().revoke_for_server(mcp_name)
            except Exception:
                pass
        return True

    async def remove_slurm_mcp_server_by_jobid(self, jobid: int) -> bool:
        """Remove a slurm backend server by job id."""
        removed_mcp_name: Optional[str] = None
        async with self._lock:
            if jobid in self.slurm_mcp_servers_by_jobid:
                mcp_name = self.slurm_mcp_servers_by_jobid[jobid].mcp_name
                del self.slurm_mcp_servers_by_jobid[jobid]
                # remove the slurm mcp server by server id
                if mcp_name in self.slurm_mcp_servers:
                    del self.slurm_mcp_servers[mcp_name]
                self.save_to_store()
                removed_mcp_name = mcp_name
        if removed_mcp_name:
            try:
                from mcp_oauth import get_bridge_token_manager

                get_bridge_token_manager().revoke_for_server(removed_mcp_name)
            except Exception:
                pass
        return True

    async def get_slurm_mcp_servers_by_owner(
        self, owner: str
    ) -> list[cdata.SlurmMcpServer]:
        """Get all slurm backend servers owned by the user."""
        async with self._lock:
            return [
                server
                for server in self.slurm_mcp_servers.values()
                if server.owner == owner
            ]

    async def get_all_slurm_mcp_servers(self) -> list[cdata.SlurmMcpServer]:
        """Get all slurm backend servers."""
        async with self._lock:
            return list(self.slurm_mcp_servers.values())

    async def get_slurm_mcp_server_count(self) -> int:
        """Get the number of slurm backend servers."""
        async with self._lock:
            return len(self.slurm_mcp_servers)

    async def get_slurm_mcp_server_names(self) -> list[str]:
        """Get the list of slurm backend server names."""
        async with self._lock:
            return list(self.slurm_mcp_servers.keys())


# Class handling slurm related tasks
# Some of the code taken from Jupyterhub slurm spawner
from string import Template


class SlurmCommandError(RuntimeError):
    """Raised when an external Slurm/subprocess command fails."""

    def __init__(self, cmd, returncode=None, stdout=None, stderr=None):
        self.cmd = cmd
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr
        super().__init__(f"Slurm command failed: {cmd} (rc={returncode})")


async def run_slurm_command(
    cmd: list[str] | str,
    timeout: float = 30.0,
    stdin: str | None = None,
    cwd: str | None = None,
) -> str:
    """Run an external command asynchronously and return its stdout.

    Raises SlurmCommandError if the command fails or times out.
    """
    if isinstance(cmd, str):
        cmd_list = shlex.split(cmd)
        cmd_str = cmd
    else:
        cmd_list = cmd
        cmd_str = " ".join(cmd)

    lqcd_logger.debug("Executing command: %s", cmd_str)
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd_list,
            stdin=asyncio.subprocess.PIPE if stdin is not None else None,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=cwd,
        )
        try:
            stdin_bytes = stdin.encode("utf-8") if stdin is not None else None
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(input=stdin_bytes), timeout=timeout
            )
        except asyncio.TimeoutError as e:
            try:
                proc.kill()
                await proc.wait()
            except Exception:
                pass
            lqcd_logger.error("Command timed out after %s seconds: %s", timeout, cmd_str)
            raise SlurmCommandError(
                cmd=cmd_str,
                returncode=-1,
                stdout="",
                stderr=f"Timeout expired: {e}",
            ) from e

        stdout_str = stdout.decode("utf-8", errors="replace")
        stderr_str = stderr.decode("utf-8", errors="replace")

        if proc.returncode != 0:
            raise SlurmCommandError(
                cmd=cmd_str,
                returncode=proc.returncode,
                stdout=stdout_str,
                stderr=stderr_str,
            )
        return stdout_str
    except Exception as e:
        if not isinstance(e, SlurmCommandError):
            lqcd_logger.exception("Failed to execute command: %s", cmd_str)
            raise SlurmCommandError(
                cmd=cmd_str,
                returncode=-1,
                stdout="",
                stderr=str(e),
            ) from e
        raise e


class SlurmSpawner:

    def __init__(self):
        """Initialize the slurm spawner."""
        # Initialize the slurm mcp server
        self.slurm_mcp_servers: SlurmMcpServers = SlurmMcpServers()

        # Get slurm resource information
        self.system_slurm_info = None
        # Get slurm config information from above information
        self.slurm_config_info = None

    # get slurm servers as an attribute
    @property
    def mcpservers(self) -> SlurmMcpServers:
        """Get the slurm backend servers."""
        return self.slurm_mcp_servers

    async def get_slurm_info(self) -> cdata.FullSystemResource:
        """Get slurm computing resources."""
        jlab_commmand = (
            "sinfo --format='%8P %20N %20G %4c %16m %20F %16L %16l' -p 24s,21g -h"
        )

        local_commmand = (
            "sinfo --format='%8P %20N %20G %4c %16m %20F %16L %16l' -p debug -h"
        )

        system_info = cdata.FullSystemResource()
        try:
            command = jlab_commmand
            if _jlab_slurm == False:
                command = local_commmand

            stdout_str = await run_slurm_command(command)

            # keep track of cluster name
            cluster_name = ""
            for line in stdout_str.splitlines():
                if not line.strip():
                    continue
                tokens = line.strip().split()
                if not tokens:
                    continue
                cluster_name = tokens[0]
                # remove characters like ''' and '*' from the name
                cluster_name = cluster_name.replace("'", "").replace("*", "")
                gres = tokens[2]
                num_cores = int(tokens[3])
                memory = int(tokens[4]) / 1000  # Convert MB to GB
                node_info = tokens[5].split("/")
                total_num_nodes = int(node_info[3])
                free_num_nodes = int(node_info[1])
                used_num_nodes = int(node_info[0])
                other_num_nodes = int(node_info[2])
                default_wall_time = tokens[6]
                wall_time_limit = tokens[7]

                if gres.find("null") != -1:
                    gres = ""

                if gres.find("gpu") != -1:
                    cluster_type = "GPU"
                else:
                    cluster_type = "CPU"

                partition_info = cdata.FullSystemResource._partition_resource(
                    partition_name=cluster_name,
                    type=cluster_type,
                    num_nodes=total_num_nodes,
                    num_free_nodes=free_num_nodes,
                    num_busy_nodes=used_num_nodes,
                    num_other_nodes=other_num_nodes,
                    num_cpus_per_node=num_cores,
                    memory_per_node_gb=memory,
                    generic_resource=gres,
                    default_wall_time=default_wall_time,
                    wall_time_limit=wall_time_limit,
                )

                system_info.partitions.append(partition_info)
        except Exception as e:
            lqcd_logger.error(f"Failed to get slurm system information: {e}")

        # update internal system information
        self.system_slurm_info = system_info

        # get static configuration information
        self.slurm_config_info = cdata.SlurmConfigInfo()
        self.slurm_config_info.update(self.system_slurm_info)
        return system_info

    # Return user account information
    async def get_slurm_accounts(self, user: str) -> list[str] | None:
        """Get available slurm user accounts."""
        userarg = f"user={user}"
        command = ["sacctmgr", "show", "associations", "where", userarg, "-n"]

        try:
            stdout_str = await run_slurm_command(command)
            accounts = []
            for line in stdout_str.splitlines():
                tokens = line.strip().split()
                if len(tokens) >= 2:
                    accounts.append(tokens[1])
        except Exception as e:
            lqcd_logger.error(f"Failed to get slurm account information: {e}")
            return None

        return accounts

    # Get slurm job information by job id
    async def get_slurm_job_info(self, job_id: str) -> cdata.SlurmJobInfo | None:
        """Get slurm job information."""
        command = ["squeue", f"--job={job_id}", "--format=%j %T %N %S %l", "-h"]
        try:
            stdout_str = await run_slurm_command(command)
            job_info = stdout_str.strip().split()
            if not job_info:
                lqcd_logger.error(f"No slurm job information found for job id: {job_id}")
                raise Exception(f"No slurm job information found for job id: {job_id}")
        except Exception as e:
            lqcd_logger.error(f"Failed to get slurm job information: {e}")
            return None

        sjob: cdata.SlurmJobInfo | None = None

        state = job_info[1]
        if state == "RUNNING":
            sjob = cdata.SlurmJobInfo(
                job_id=int(job_id),
                job_name=job_info[0],
                job_state=state,
                job_start_time=job_info[3],
                job_wall_or_end_time=job_info[4],
                job_nodes=job_info[2],
            )
        elif state == "PENDING":
            sjob = cdata.SlurmJobInfo(
                job_id=int(job_id),
                job_name=job_info[0],
                job_state=state,
                job_start_time="",
                job_wall_or_end_time=job_info[3],
                job_nodes="",
            )
        else:
            sacct_command = [
                "sacct",
                f"--job={job_id}",
                "--format=State,NodeList,jobname,Start,End",
                "-n",
            ]
            try:
                sacct_stdout = await run_slurm_command(sacct_command)
                job_info_lines = sacct_stdout.splitlines()
                if not job_info_lines:
                    lqcd_logger.error(f"No slurm job information found for job id: {job_id}")
                    raise Exception(f"No slurm job information found for job id: {job_id}")

                job_info = job_info_lines[0].split(",")

                sjob = cdata.SlurmJobInfo(
                    job_id=int(job_id),
                    job_name=job_info[2],
                    job_state=job_info[0],
                    job_start_time=job_info[3],
                    job_wall_or_end_time=job_info[4],
                    job_nodes=job_info[1],
                )
            except Exception as e:
                lqcd_logger.error(f"Failed to get slurm job information from sacct: {e}")
                return None
        return sjob

    # Scan states of a list of jobs
    async def scan_slurm_jobs(self):
        """Scan the status of all slurm jobs."""
        # get all slurm jobs
        slurm_servers = await self.slurm_mcp_servers.get_all_slurm_mcp_servers()
        if len(slurm_servers) == 0:
            return

        job_ids = [server.slurm_job_id for server in slurm_servers]
        job_ids_str = ",".join(map(str, job_ids))
        command = ["squeue", f"--jobs={job_ids_str}", "--format=%A %T", "-h"]
        job_states: dict[int, str] = {}
        try:
            stdout_str = await run_slurm_command(command)
            for line in stdout_str.splitlines():
                tokens = line.strip().split()
                if len(tokens) == 2:
                    job_states[int(tokens[0])] = tokens[1]
        except Exception as e:
            lqcd_logger.error(f"Failed to check slurm jobs: {e}")

        # update slurm job states
        removed_servers = []
        for server in slurm_servers:
            if server.slurm_job_id in job_states:
                server.slurm_job_state = job_states[server.slurm_job_id]
                lqcd_logger.debug(
                    f"Updated slurm job {server.slurm_job_id} state to {server.slurm_job_state}"
                )
            else:
                removed_servers.append(server)
                lqcd_logger.debug(
                    f"Slurm job {server.slurm_job_id} is not found in job_states"
                )

        # remove servers that are not in job_states
        for server in removed_servers:
            lqcd_logger.warning(f"Removing a finished slurm job {server.slurm_job_id}")
            # Need to remve the backeend server from connected servers resource of all sessions
            await lqcd_session_manager().remove_resource_all_sessions_set(
                "connected_servers", server.mcp_name
            )

            # Then remove the server from the server manager
            await self.slurm_mcp_servers.remove_slurm_mcp_server_by_jobid(
                server.slurm_job_id
            )

        # Update persistent storage with latest server states
        self.slurm_mcp_servers.save_to_store()

        return job_states

    # Just check a job state
    async def check_slurm_job_state(self, job_id: str) -> str | None:
        """Check the status of a slurm job."""
        try:
            stdout_str = await run_slurm_command(
                ["squeue", f"--job={job_id}", "--format=%T", "-h"]
            )
            job_state = stdout_str.strip()
            if job_state:
                return job_state

            # If not in active queue, check sacct for terminal state (FAILED, COMPLETED, CANCELLED, TIMEOUT, etc.)
            sacct_res = await run_slurm_command(
                ["sacct", f"--job={job_id}", "--format=State", "-n", "-P"]
            )
            lines = sacct_res.splitlines()
            if lines:
                first_line = lines[0].strip().split()[0]
                term_state = first_line.replace("+", "")
                if term_state:
                    return term_state
        except Exception as e:
            lqcd_logger.error(f"Failed to check slurm job {job_id}: {e}")
            return None
        return "UNKNOWN"

    # Stop a mcp server by cancelling it
    async def stop_slurm_job(self, job_id: str) -> cdata.SlurmJobCancelStatus:
        """Stop a slurm job."""
        ret_status: cdata.SlurmJobCancelStatus = cdata.SlurmJobCancelStatus(
            job_id=job_id,
            status=cdata.SlurmJobCancelStatus._status_value.UNKNOWN,
            error_message="",
        )

        try:
            stdout_str = await run_slurm_command(["scancel", str(job_id)])
            lqcd_logger.info(f"Successfully executed scancel command for job: {job_id}")
            output = stdout_str.strip()
            if output not in (None, ""):  # scancel return nothing if success
                lqcd_logger.warning("Failed to stop slurm job: {}".format(output))
                ret_status.status = cdata.SlurmJobCancelStatus._status_value.FAILED
                ret_status.error_message = "Failed to stop slurm job: {}".format(output)
                return ret_status
        except SlurmCommandError as e:
            lqcd_logger.warning(
                "Failed to stop slurm job: {}".format(e.stderr or str(e))
            )
            ret_status.status = cdata.SlurmJobCancelStatus._status_value.UNKNOWN
            ret_status.error_message = "Failed to stop slurm job: {}".format(
                e.stderr or str(e)
            )
            return ret_status
        except Exception as e:
            lqcd_logger.error(f"Failed to execute scancel command: {e}")
            ret_status.status = cdata.SlurmJobCancelStatus._status_value.FAILED
            ret_status.error_message = "Failed to execute scancel command: {}".format(e)
            return ret_status

        # check job state
        job_state = await self.check_slurm_job_state(job_id)
        if job_state in ("CANCELLED", "COMPLETED", "FAILED", "COMPLETING", ""):
            lqcd_logger.info(f"Successfully stopped slurm job: {job_id} ")
            ret_status.status = cdata.SlurmJobCancelStatus._status_value.SUCCESS
            ret_status.error_message = "Successfully stopped slurm job: {}".format(
                job_id
            )
        else:
            lqcd_logger.warning(f"Failed to stop slurm job: {job_state}")
            ret_status.status = cdata.SlurmJobCancelStatus._status_value.UNKNOWN
            ret_status.error_message = "Failed to stop slurm job: {}".format(job_state)

        return ret_status

    # Build a slurm job script
    def build_slurm_job_script(self, user: str, job: cdata.SlurmMcpJob) -> str:
        """Build a slurm job script. We do not set memory limit here since
        mcp server will get a whole node
        """
        gid = pwd.getpwnam(user).pw_gid  # get the group id of the user
        job_script = Template(
            """#!/bin/bash
#SBATCH --job-name=$job_name
#SBATCH --output=/home/$user/$output/$job_name.out
#SBATCH --error=/home/$user/$output/$job_name.err
#SBATCH --time=$time
#SBATCH --nodes=$nodes
#SBATCH --ntasks=$ntasks
#SBATCH --cpus-per-task=$cpus_per_task
#SBATCH --partition=$partition
#SBATCH --account=$account
#SBATCH --uid=$user
#SBATCH --gid=$gid
#SBATCH --export=none
#SBATCH --get-user-env=L

$cmd
        """
        )

        # Fill out the template
        slurm_script = job_script.substitute(
            job_name=job.name,
            time=job.time,
            nodes=job.nodes,
            ntasks=job.ntasks,
            cpus_per_task=job.cpus_per_task,
            partition=job.partition,
            account=job.account,
            output=job.output,
            user=user,
            gid=gid,
            cmd=job.run_script,
        )
        return slurm_script

    # Submit a slurm job
    async def submit_slurm_job(
        self, user: str, gid: int, mcp_name: str, job_script: str
    ) -> str | None:
        """Submit a slurm job."""
        # check whether this process is running as root or not
        # if not, check if it is running as the same user as the slurm job
        # if not, use sudo to submit the job
        need_privilege: bool = True
        if os.geteuid() != 0:
            lqcd_logger.warning("This process is not running as root!")
            server_owner = get_process_owner()
            if server_owner != user:
                lqcd_logger.warning(
                    "This process is not running as the same user as the slurm job!"
                )
                cmd: list[str] = ["sudo", "sbatch"]
            else:
                lqcd_logger.info(
                    "This process is running as the same user as the slurm job!"
                )
                cmd: list[str] = ["sbatch"]
                need_privilege = False
        else:
            lqcd_logger.info("This process is running as root!")
            cmd: list[str] = ["sbatch"]

        # ["sudo", "-u", user, "sbatch", "--job-name", mcp_name]
        # The above command could be used if user account is avaiable on the machine.

        # check first characters of the script to see if it is a valid script
        job_script = job_script.lstrip()
        if job_script[:2] != "#!":
            lqcd_logger.error("Invalid script: missing #!")
            lqcd_logger.error(job_script)
            return None

        lqcd_logger.info("User {} and gid {} submitting slurm job".format(user, gid))
        # submit job using --job-name to override the job name in the script

        # get user home directory dynamically
        try:
            user_pw = pwd.getpwnam(user)
            home_dir = user_pw.pw_dir
        except Exception:
            home_dir = f"/home/{user}"

        # Fallback to /tmp if home_dir is not accessible on this node
        working_dir = home_dir if os.path.isdir(home_dir) else "/tmp"

        if need_privilege:
            # build the command list
            cmd.extend(
                [
                    "--uid",
                    user,
                    "--gid",
                    str(gid),
                    "--job-name",
                    mcp_name,
                    "--export=HOME={}".format(home_dir),
                ]
            )
        else:
            # build the command list
            cmd.extend(
                [
                    "--job-name",
                    mcp_name,
                    "--export=HOME={}".format(home_dir),
                ]
            )
        # Now submit job
        try:
            output = await run_slurm_command(
                cmd,
                stdin=job_script,
                cwd=working_dir,
            )
            output = output.strip()
        except Exception as e:
            lqcd_logger.error(f"Failed to submit slurm job: {e}")
            raise e

        if output == "" or len(output) == 0:
            error = "Slurm did not attempt to start the job! Check Slurm logs"
            lqcd_logger.error(error)
            return None

        lqcd_logger.debug("Stdout of trying to launch with sbatch: %s" % output)
        # the job id should be the very last part of the string
        job_id = output.split(" ")[-1]

        lqcd_logger.info("Job id {} submitted successfully".format(job_id))

        # check job state
        job_state = await self.check_slurm_job_state(job_id)
        if job_state is None:
            lqcd_logger.warning(f"Failed to check slurm job: {job_id}")
            return None

        job_state = job_state.strip()
        lqcd_logger.debug("Job state: {}".format(job_state))

        good_states = ["RUNNING", "PENDING"]
        if job_state in good_states:
            lqcd_logger.info(f"Successfully submitted slurm job: {job_id}")
        else:
            lqcd_logger.warning(
                f"Failed to submit slurm job: {job_id} and job state is {job_state}"
            )
            return None

        return job_id

    # Get user's regular slurm jobs (from squeue and recent sacct)
    async def get_user_regular_jobs(self, user: str) -> list[dict[str, Any]]:
        """Retrieve regular Slurm jobs for a given user."""
        jobs_dict: dict[str, dict[str, Any]] = {}
        try:
            # 1. Query active jobs via squeue
            cmd_squeue = [
                "squeue",
                "-u",
                user,
                "--format=%i|%j|%T|%M|%l|%P|%D|%R|%Z",
                "-h",
            ]
            try:
                stdout_squeue = await run_slurm_command(cmd_squeue)
                for line in stdout_squeue.splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split("|")
                    if len(parts) >= 8:
                        job_id_str = parts[0].strip()
                        jobs_dict[job_id_str] = {
                            "job_id": int(job_id_str)
                            if job_id_str.isdigit()
                            else job_id_str,
                            "job_name": parts[1].strip(),
                            "state": parts[2].strip(),
                            "time_used": parts[3].strip(),
                            "time_limit": parts[4].strip(),
                            "partition": parts[5].strip(),
                            "nodes": int(parts[6].strip())
                            if parts[6].strip().isdigit()
                            else 1,
                            "nodelist_or_reason": parts[7].strip(),
                            "work_dir": parts[8].strip() if len(parts) > 8 else "",
                            "is_active": True,
                        }
            except Exception as e:
                lqcd_logger.debug(f"Could not query squeue for {user}: {e}")

            # 2. Query recently completed/failed/cancelled jobs from sacct
            cmd_sacct = [
                "sacct",
                "-u",
                user,
                "--format=JobID,JobName,State,Elapsed,Partition,AllocNodes,ExitCode,Submit,Start,End",
                "-n",
                "-P",
                "-S",
                "now-24hours",
            ]
            try:
                stdout_sacct = await run_slurm_command(cmd_sacct)
                for line in stdout_sacct.splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split("|")
                    if len(parts) >= 7:
                        job_id_raw = parts[0].strip()
                        # Ignore step jobs like 1234.batch or 1234.0
                        if "." in job_id_raw:
                            continue
                        if job_id_raw not in jobs_dict:
                            state_clean = (
                                parts[2].strip().replace("+", "").split()[0]
                            )
                            jobs_dict[job_id_raw] = {
                                "job_id": int(job_id_raw)
                                if job_id_raw.isdigit()
                                else job_id_raw,
                                "job_name": parts[1].strip(),
                                "state": state_clean,
                                "time_used": parts[3].strip(),
                                "time_limit": "N/A",
                                "partition": parts[4].strip(),
                                "nodes": int(parts[5].strip())
                                if parts[5].strip().isdigit()
                                else 1,
                                "nodelist_or_reason": f"ExitCode: {parts[6].strip()}",
                                "work_dir": "",
                                "is_active": False,
                                "submit_time": parts[7].strip()
                                if len(parts) > 7
                                else "",
                                "start_time": parts[8].strip()
                                if len(parts) > 8
                                else "",
                                "end_time": parts[9].strip()
                                if len(parts) > 9
                                else "",
                            }
            except Exception as e:
                lqcd_logger.debug(f"Could not query sacct for {user}: {e}")
        except Exception as e:
            lqcd_logger.error(
                f"Error querying regular slurm jobs for {user}: {e}"
            )

        all_jobs = list(jobs_dict.values())

        def sort_key(j):
            jid = j.get("job_id", 0)
            is_act = 1 if j.get("is_active") else 0
            val = (
                int(jid)
                if isinstance(jid, int)
                or (isinstance(jid, str) and str(jid).isdigit())
                else 0
            )
            return (is_act, val)

        all_jobs.sort(key=sort_key, reverse=True)
        return all_jobs

    async def get_regular_job_logs(
        self, job_id: int | str, user: str = ""
    ) -> dict[str, Any]:
        """Fetch stdout / stderr log contents for a Slurm job."""
        job_id_str = str(job_id)
        patterns = [
            f"slurm-{job_id_str}.out",
            f"/tmp/slurm-{job_id_str}.out",
            f"/home/{user}/slurm-{job_id_str}.out" if user else "",
            f"{os.path.expanduser('~')}/slurm-{job_id_str}.out",
        ]
        patterns = [p for p in patterns if p]

        try:
            scontrol_out = await run_slurm_command(
                ["scontrol", "show", "job", job_id_str]
            )
            for line in scontrol_out.splitlines():
                for token in line.split():
                    if token.startswith("StdOut=") or token.startswith(
                        "StdErr="
                    ):
                        path = token.split("=", 1)[1].strip()
                        if path and path not in patterns:
                            patterns.insert(0, path)
        except Exception as e:
            lqcd_logger.debug(
                f"Could not query scontrol for job {job_id_str}: {e}"
            )

        found_content = None
        found_path = None
        for p in patterns:
            matches = glob.glob(p)
            if matches:
                found_path = matches[0]
                try:
                    with open(
                        found_path, "r", encoding="utf-8", errors="replace"
                    ) as f:
                        found_content = f.read()
                    break
                except Exception:
                    pass

        if found_content is None:
            return {
                "status": "not_found",
                "job_id": int(job_id_str)
                if job_id_str.isdigit()
                else job_id_str,
                "logs": f"Log file for job {job_id_str} not found or not yet flushed by Slurm.\nChecked locations:\n"
                + "\n".join(patterns[:5]),
            }

        return {
            "status": "success",
            "job_id": int(job_id_str) if job_id_str.isdigit() else job_id_str,
            "path": found_path,
            "logs": found_content,
        }


"""
Create a global slurm mcp server
"""
lqcd_slurm_manager: SlurmSpawner = SlurmSpawner()
lqcd_mcp_servers: SlurmMcpServers = lqcd_slurm_manager.mcpservers

# Need to disable some warning messages
slurm_mcp = FastMCP(name="jlab_lqcd_slurm_mcp")


# Velidate access token and map email or other identity
# to local user account
@slurm_mcp.tool(
    description="Validate user identity",
    tags={"auth", "token"},
)
async def validate_user(username: str, ctx: ServerContext) -> dict:
    """Returns the authenticated proxy URL and user identity."""
    sid = ctx.session_id

    # check user name is empty or not. If it is not empty, just use it for test
    real_username = username.strip()
    if len(real_username) > 0:
        allow_mcp = can_user_launch_mcp(real_username)
        # Need to register local account to session manager
        await lqcd_session_manager().register(ctx.session_id, "username", username)
        await lqcd_session_manager().register(ctx.session_id, "allow_mcp", allow_mcp)

        # output some information
        lqcd_logger.info(
            "Use provided username {} as local account for test (allow_mcp={}).".format(
                username, allow_mcp
            )
        )
        await ctx.info(
            "Use provided username {} as local account for test (allow_mcp={}).".format(
                username, allow_mcp
            )
        )

        return {
            "user_id": username,
            "user_account": username,
            "allow_mcp": allow_mcp,
        }

    lqcd_logger.info("Validating user identity")

    # Fast path: if FastMCP OAuth / MultiAuth already verified the Bearer token,
    # reuse its verified claims directly (supports both OAuth 2.1 JWTs and raw Globus tokens).
    try:
        from fastmcp.server.dependencies import get_access_token

        access_token = get_access_token()
        if access_token is not None and isinstance(access_token.claims, dict):
            oauth_account = access_token.claims.get("local_account")
            oauth_user_id = access_token.claims.get("user_id") or oauth_account or "unknown"
            oauth_allow_mcp = bool(access_token.claims.get("allow_mcp", False))
            if oauth_account:
                await lqcd_session_manager().register(
                    ctx.session_id, "username", oauth_account
                )
                await lqcd_session_manager().register(
                    ctx.session_id, "allow_mcp", oauth_allow_mcp
                )
                lqcd_logger.info(
                    f"Validated user via FastMCP OAuth/Bearer token: '{oauth_user_id}' -> '{oauth_account}' (allow_mcp={oauth_allow_mcp})."
                )
                return {
                    "user_id": oauth_user_id,
                    "user_account": oauth_account,
                    "allow_mcp": oauth_allow_mcp,
                }
    except Exception as e:
        lqcd_logger.debug(f"FastMCP access_token lookup skipped: {e}")

    # Retrieve authorization header from request
    user_login = "unknown"
    local_account = None
    if hasattr(ctx.request_context, "request"):
        # get request from request context
        if ctx.request_context is None:
            lqcd_logger.warning("Request context is None")
            return {"user_id": "unknown", "user_account": "unknown", "allow_mcp": False}

        req = ctx.request_context.request
        if req is None:
            lqcd_logger.warning("Request is None")
            return {"user_id": "unknown", "user_account": "unknown", "allow_mcp": False}

        # get authorization header
        auth_header = req.headers.get("authorization")
        if auth_header is None:
            lqcd_logger.warning("Authorization header is None")
            return {"user_id": "unknown", "user_account": "unknown", "allow_mcp": False}

        if not auth_header.startswith("Bearer "):
            lqcd_logger.warning("Authorization header is not Bearer token")
            return {"user_id": "unknown", "user_account": "unknown", "allow_mcp": False}
        else:
            # get token from authorization header
            token = auth_header.split(" ")[1]
            lqcd_logger.debug(f"Token: {token}")
            try:
                # Reuse our existing validation helper
                valid, user_info = validate_authorized_token(token)
                if valid and isinstance(user_info, dict):
                    # OIDC provider may return 'sub', 'email', 'eppn', etc.
                    # We prioritize friendly names if available, but fallback to 'sub'.
                    user_login = (
                        user_info.get("email")
                        or user_info.get("preferred_username")
                        or user_info.get("sub")
                        or user_info.get("login")
                        or "unknown"
                    )
                    local_account = map_user_info_to_account(user_info)
                    lqcd_logger.debug(
                        f"DEBUG: Token validation successful. ID: {user_login}, Mapped Account: {local_account}, Info: {user_info}"
                    )
                else:
                    lqcd_logger.debug(
                        f"DEBUG: Token validation failed or no user info returned. Info: {user_info}"
                    )
            except Exception as e:
                lqcd_logger.debug(f"DEBUG: Token validation failed: {e}")

    # Convert user identity to local account and check permissions
    if local_account is None:
        local_account = get_local_account(user_login)
    allow_mcp = can_user_launch_mcp(user_login) or (
        can_user_launch_mcp(local_account) if local_account else False
    )
    response = {
        "user_id": user_login,
        "user_account": local_account,
        "allow_mcp": allow_mcp,
    }
    if local_account is not None:
        # Need to register local account and permissions to session manager
        await lqcd_session_manager().register(ctx.session_id, "username", local_account)
        await lqcd_session_manager().register(ctx.session_id, "allow_mcp", allow_mcp)
        lqcd_logger.info(
            f"Mapped user identity '{user_login}' to local account '{local_account}' (allow_mcp={allow_mcp})."
        )
    else:
        lqcd_logger.warning(
            f"Could not map user identity '{user_login}' to any local account."
        )
        await ctx.error(
            f"Could not map user identity '{user_login}' to any local account."
        )
    return response


# Get the backend serve information by mcp name
async def _get_backend_server_by_name(mcp_name: str) -> cdata.SlurmMcpServer:
    """Get the proxied URL of a backend server by its ID."""
    if _debug:
        all_servers: list[str] = await lqcd_mcp_servers.get_slurm_mcp_server_names()
        lqcd_logger.debug("backend servers ={}".format(all_servers))

    server: cdata.SlurmMcpServer | None = await lqcd_mcp_servers.get_slurm_mcp_server(
        mcp_name
    )

    if server is not None:
        # check the server is really running
        if server.slurm_job_id != -1:
            job_state = await lqcd_slurm_manager.check_slurm_job_state(
                str(server.slurm_job_id)
            )
            if job_state in ["RUNNING", "PENDING"]:
                return server
            else:
                lqcd_logger.info(
                    "Job {} has finished or failed. The mcp server has been removed.".format(
                        server.slurm_job_id
                    )
                )
                await lqcd_mcp_servers.remove_slurm_mcp_server_by_jobid(
                    server.slurm_job_id
                )

    return cdata.SlurmMcpServer(
        mcp_name=mcp_name,
        error_message="Cannot find backend mcp server. Please check the mcp name.",
        valid=False,
    )


# Get the backend serve url by mcp name
@slurm_mcp.tool(
    description="Get the backend serve url by mcp name",
    tags={"slurm", "Jlab"},
)
async def get_backend_url(mcp_name: str) -> cdata.SlurmMcpServer:
    return await _get_backend_server_by_name(mcp_name)


# Greeting users
@slurm_mcp.prompt(description="Welcome users")
async def welcome_user(ctx: ServerContext) -> str:
    """A elcome message for the user."""

    sid = ctx.session_id

    user = await lqcd_session_manager().get_resource(sid, "username")

    lqcd_logger.info(f"User '{user}' has connected with session id: {sid}")
    lqcd_logger.info(
        f"Number of active sessions: {len(lqcd_session_manager()._sessions)}"
    )

    return f"Welcome, {user}, to the LQCD Analysis MCP Server!"


# Return resource static information
@slurm_mcp.resource("resource://system_info")
async def show_computing_resources(ctx: ServerContext) -> str:
    """Return static information about computing resources."""
    total_resource: cdata.FullSystemResource = await lqcd_slurm_manager.get_slurm_info()
    # fastmcp version 3 cannot return any structured data.
    # It only returns a json string.
    return total_resource.to_json()


# Return computing resources information
@slurm_mcp.tool(
    description="Provide slurm project account information and computing resources available at Jlab.",
    tags={"slurm", "resource", "Jlab"},
)
async def get_user_slurm_accounts(unused: str = "") -> cdata.UserComputingAccounts:
    """Return information about user slurm project account names and total computing resources
    auch as partitions, nodes, cpus, memory, etc.
    """
    ctx = get_context()
    sid = ctx.session_id

    user = await lqcd_session_manager().get_resource(sid, "username")
    if user is None:
        return cdata.UserComputingAccounts(
            user_name="unknown",
            slurm_accounts=["N/A"],
            valid=False,
            error_message="User not found in session.",
        )

    user_accounts = await lqcd_slurm_manager.get_slurm_accounts(user)
    if user_accounts is None:
        lqcd_logger.error(f"User '{user}' has no slurm accounts.")
        await ctx.error(f"User '{user}' has no slurm accounts.")
        return cdata.UserComputingAccounts(
            user_name=user,
            slurm_accounts=["N/A"],
            valid=False,
            error_message=f"User {user} has no slurm accounts.",
        )
    lqcd_logger.debug(f"User '{user}' has slurm accounts: {user_accounts}")

    if len(user_accounts) == 0:
        lqcd_logger.warning("User {} does not have any slurm accounts.".format(user))
        await ctx.error("User {} does not have any slurm accounts.".format(user))
        return cdata.UserComputingAccounts(
            user_name=user,
            slurm_accounts=["N/A"],
            valid=False,
            error_message=f"User {user} does not have any slurm accounts.",
        )

    # Register slurm accounts to this session
    await lqcd_session_manager().register(sid, "slurm_accounts", user_accounts)

    cinfo = cdata.UserComputingAccounts(user_name=user, slurm_accounts=user_accounts)
    return cinfo


# Build a slurm submissition
async def build_slurm_submission(
    sid: str, user: str, mcp_name: str, ctx: ServerContext
) -> cdata.SlurmMcpJob | cdata.SlurmMcpScriptFile | None:
    """Build a slurm submission script"""
    # get everything related to slurm here
    system_info = await lqcd_slurm_manager.get_slurm_info()
    slurm_accounts = await lqcd_slurm_manager.get_slurm_accounts(user)
    if slurm_accounts is None:
        lqcd_logger.error(f"User '{user}' has no slurm accounts.")
        await ctx.error(f"User '{user}' has no slurm accounts.")
        return None

    if len(slurm_accounts) == 0:
        lqcd_logger.error("User {} does not have any slurm accounts.".format(user))
        await ctx.error("User {} does not have any slurm accounts.".format(user))
        return None

    # Register slurm accounts to this session
    await lqcd_session_manager().register(sid, "slurm_accounts", slurm_accounts)

    # ask user to provide script or go through the interactive mode
    result = await ctx.elicit(
        message="Do you want to provide a slurm submission script or go through the interactive mode?",
        response_type=cdata.SlurmMcpScriptFile,
    )

    if result.action == "accept":
        return result.data
    elif result.action == "cancel":
        lqcd_logger.warning(
            "User {} decided not to proceed to launch a mcp server.".format(user)
        )
        await ctx.error(
            "User {} decided not to proceed to launch a mcp server.".format(user)
        )
        return None

    # create an empty slurm job
    slurm_job: cdata.SlurmMcpJob = cdata.SlurmMcpJob()
    slurm_job.account = slurm_accounts[0]
    slurm_job.partition = system_info.partitions[0].partition_name

    # Send message to the client
    result = await ctx.elicit(
        message="Your slurm accounts: {}\nAvailable partitions: {}\n Please provide/modify the following slurm job information:\n {}".format(
            slurm_accounts, system_info, slurm_job
        ),
        response_type=cdata.SlurmMcpJob,
    )

    if result.action == "accept":
        slurm_job = result.data
    else:
        lqcd_logger.warning(
            "User {} decided not to proceed to launch a mcp server.".format(user)
        )
        await ctx.error(
            "User {} decided not to proceed to launch a mcp server.".format(user)
        )
        return None

    # Check run script valid or not
    if not os.path.isfile(slurm_job.run_script):
        lqcd_logger.error(
            "User {} provided script {} does not exist".format(
                user, slurm_job.run_script
            )
        )
        await ctx.error(
            "User {} provided script {} does not exist".format(
                user, slurm_job.run_script
            )
        )
        return None

    # Make sure slurm job name is the mcp name
    slurm_job.name = mcp_name

    return slurm_job


# Check whether a mcp server has started running and registered
@slurm_mcp.tool(
    description="Check whether a mcp server has started running and been registered",
    tags={"slurm", "Jlab"},
)
async def check_mcp_server_status(
    job_id: int, ctx: ServerContext
) -> cdata.SlurmMcpServer:
    """Check whether a mcp server has started running and been registered."""
    sid = ctx.session_id
    user = await lqcd_session_manager().get_resource(sid, "username")
    if user is None:
        await ctx.error("Cannot find username associated with this session.")
        lqcd_logger.error("Cannot find username associated with this session.")
        return cdata.SlurmMcpServer(
            slurm_job_id=job_id,
            error_message="Cannot find username associated with this session.",
            valid=False,
        )

    backend_mcp_server = await lqcd_mcp_servers.get_slurm_mcp_server_by_jobid(job_id)
    lqcd_logger.debug(
        "MCP server returned from job id {} info: {}".format(job_id, backend_mcp_server)
    )
    if backend_mcp_server is None:
        await ctx.error(
            "Cannot find mcp server associated with this jobid {}".format(job_id)
        )
        lqcd_logger.error(
            "Cannot find mcp server associated with this jobid {}".format(job_id)
        )
        return cdata.SlurmMcpServer(
            slurm_job_id=job_id,
            error_message="Cannot find mcp server associated with this jobid {}".format(
                job_id
            ),
            valid=False,
        )

    if user != backend_mcp_server.owner:
        await ctx.error(
            "User {} does not have permission to check the mcp server status.".format(
                user
            )
        )
        lqcd_logger.error(
            "User {} does not have permission to check the mcp server status.".format(
                user
            )
        )
        return cdata.SlurmMcpServer(
            slurm_job_id=job_id,
            error_message="User {} does not have permission to check the mcp server status.".format(
                user
            ),
            valid=False,
        )

    # Noe check the status of the mcp server
    job_state = await lqcd_slurm_manager.check_slurm_job_state(str(job_id))
    if job_state is None:
        await ctx.error("Cannot find job state for jobid {}".format(job_id))
        lqcd_logger.error("Cannot find job state for jobid {}".format(job_id))
        return cdata.SlurmMcpServer(
            slurm_job_id=job_id,
            error_message="Cannot find job state for jobid {}".format(job_id),
            valid=False,
        )

    if job_state == "RUNNING" and backend_mcp_server.url == "":
        # Not updating the state
        backend_mcp_server.slurm_job_state = "NOT_REGISTERED"
    else:
        backend_mcp_server.slurm_job_state = job_state

    # Need to take care the cases that job state failed or completed
    # These cases should not happen, but just in case
    if job_state == "PENDING":
        backend_mcp_server.valid = True
        return backend_mcp_server
    elif job_state == "RUNNING":
        # Now the backend server should be running and has been registered
        backend_mcp_server = await lqcd_mcp_servers.get_slurm_mcp_server_by_jobid(
            job_id
        )

        if backend_mcp_server is None:
            await ctx.error("Cannot find mcp server associated with this jobid {}".format(job_id))
            lqcd_logger.error("Cannot find mcp server associated with this jobid {}".format(job_id))
            return cdata.SlurmMcpServer(
                slurm_job_id=job_id,
                error_message="Cannot find mcp server associated with this jobid {}".format(job_id),
                valid=False,
            )


        # Make sure the backend server has been registered, wait for 40 seconds
        num_retries = 0
        max_retries = 20
        while (
            backend_mcp_server is not None
            and backend_mcp_server.slurm_job_state != "RUNNING"
            and num_retries < max_retries
        ):
            await asyncio.sleep(2)
            backend_mcp_server = await lqcd_mcp_servers.get_slurm_mcp_server_by_jobid(
                job_id
            )
            num_retries += 1

        # This should never happen
        if backend_mcp_server is None:
            await ctx.error(
                "Cannot find mcp server associated with this jobid {}".format(job_id)
            )
            lqcd_logger.error(
                "Cannot find mcp server associated with this jobid {}".format(job_id)
            )
            return cdata.SlurmMcpServer(
                slurm_job_id=job_id,
                error_message="Cannot find mcp server associated with this jobid {}".format(
                    job_id
                ),
                valid=False,
            )
        elif (
            backend_mcp_server.slurm_job_state != "RUNNING"
            and num_retries >= max_retries
        ):
            await ctx.error(
                "This jobid {} has problem register itself. Please check it manually.".format(
                    job_id
                )
            )
            lqcd_logger.error(
                "This jobid {} has problem register itself. Please check it manually.".format(
                    job_id
                )
            )
            # remove the server from the list
            await lqcd_mcp_servers.remove_slurm_mcp_server_by_jobid(job_id)

            return cdata.SlurmMcpServer(
                slurm_job_state="NOT_REGISTERED",
                slurm_job_id=job_id,
                error_message="This jobid {} has problem register itself. Please check it manually.".format(
                    job_id
                ),
                valid=False,
            )
    else:
        await lqcd_mcp_servers.remove_slurm_mcp_server_by_jobid(job_id)
        await ctx.error(
            "Job {} has finished or failed. The mcp server has been removed.".format(
                job_id
            )
        )
        lqcd_logger.error(
            "Job {} has finished or failed. The mcp server has been removed.".format(
                job_id
            )
        )
        return cdata.SlurmMcpServer(
            slurm_job_id=job_id,
            error_message="Job {} has finished or failed. The mcp server has been removed.".format(
                job_id
            ),
            valid=False,
        )

    backend_mcp_server.valid = True
    return backend_mcp_server


# another simple tool to return status using mcp name instead of id
@slurm_mcp.tool(
    description="Check whether a mcp server exists and return its status and url",
    tags={"slurm", "Jlab"},
)
async def check_mcp_server_status_by_name(
    mcp_name: str, ctx: ServerContext
) -> cdata.SlurmMcpServer:
    """Check whether a mcp server exists and return its status and url."""
    return await _get_backend_server_by_name(mcp_name)


# Cacnel a slurm mcp server by job id in integer format
async def _cancel_mcp_server_by_jobid_int(
    job_id: int, ctx: ServerContext
) -> cdata.SlurmJobCancelStatus:
    """Cancel a slurm mcp server by job id."""
    sid = ctx.session_id
    user = await lqcd_session_manager().get_resource(sid, "username")
    if user is None:
        await ctx.error("Cannot find username associated with this session.")
        lqcd_logger.error("Cannot find username associated with this session.")
        return cdata.SlurmJobCancelStatus(
            job_id=str(job_id),
            status=cdata.SlurmJobCancelStatus._status_value.UNKNOWN,
            error_message="Cannot find username associated with this session.",
        )

    # Check whether this job is alive
    backend_mcp_server = await lqcd_mcp_servers.get_slurm_mcp_server_by_jobid(job_id)
    lqcd_logger.debug(
        "MCP server returned from job id {} info: {}".format(job_id, backend_mcp_server)
    )
    if backend_mcp_server is None:
        await ctx.error(
            "Cannot find mcp server associated with this jobid {}".format(job_id)
        )
        lqcd_logger.error(
            "Cannot find mcp server associated with this jobid {}".format(job_id)
        )
        return cdata.SlurmJobCancelStatus(
            job_id=str(job_id),
            status=cdata.SlurmJobCancelStatus._status_value.NOT_FOUND,
            error_message="Cannot find mcp server associated with this jobid {}".format(
                job_id
            ),
        )

    if user != backend_mcp_server.owner:
        await ctx.error(
            "User {} does not have permission to check the mcp server status.".format(
                user
            )
        )
        lqcd_logger.error(
            "User {} does not have permission to check the mcp server status.".format(
                user
            )
        )
        return cdata.SlurmJobCancelStatus(
            job_id=str(job_id),
            status=cdata.SlurmJobCancelStatus._status_value.NOT_OWNER,
            error_message="User {} is not the owner of job {}.".format(user, job_id),
        )

    # Finally delete the job
    ret_status: cdata.SlurmJobCancelStatus = await lqcd_slurm_manager.stop_slurm_job(
        str(job_id)
    )

    # check the delete status
    if ret_status.status == cdata.SlurmJobCancelStatus._status_value.SUCCESS:
        await lqcd_mcp_servers.remove_slurm_mcp_server_by_jobid(job_id)
    else:
        await ctx.error("Failed to delete job {}".format(job_id))
        lqcd_logger.error("Failed to delete job {}".format(job_id))
    return ret_status


# Cancel a slurm mcp server by job id
@slurm_mcp.tool(
    description="Cancel a slurm mcp server by job id in an integer format",
    tags={"slurm", "Jlab"},
)
async def cancel_mcp_server_by_jobid(
    job_id: int, ctx: ServerContext
) -> cdata.SlurmJobCancelStatus:
    """Cancel a slurm mcp server by job id."""
    return await _cancel_mcp_server_by_jobid_int(job_id, ctx)


# Cancel a slurm mcp server by mcp name or job name
@slurm_mcp.tool(
    description="Cancel a slurm mcp server by mcp name or job name",
    tags={"slurm", "Jlab"},
)
async def cancel_mcp_server_by_name(
    name: str, ctx: ServerContext
) -> cdata.SlurmJobCancelStatus:
    """Cancel a slurm mcp server by job name."""
    ret_status: cdata.SlurmJobCancelStatus = cdata.SlurmJobCancelStatus(
        job_id=str(-1),
        status=cdata.SlurmJobCancelStatus._status_value.UNKNOWN,
        error_message="",
    )
    backend_mcp_server = await lqcd_mcp_servers.get_slurm_mcp_server(name)
    if backend_mcp_server is None:
        await ctx.error(
            "Cannot find mcp server associated with this name {}".format(name)
        )
        lqcd_logger.error(
            "Cannot find mcp server associated with this name {}".format(name)
        )
        ret_status.status = cdata.SlurmJobCancelStatus._status_value.NOT_FOUND
        ret_status.error_message = (
            "Cannot find mcp server associated with this name {}".format(name)
        )
    else:
        ret_status = await _cancel_mcp_server_by_jobid_int(
            backend_mcp_server.slurm_job_id, ctx
        )
    return ret_status


# Check whether there is idle computing nodes for the client
@slurm_mcp.tool(
    description="""Return the number of idle computing nodes at Jlab so the client can 
    decide whether to launch an mcp server by submitting a slurm job.
    """,
    tags={"slurm", "Jlab"},
)
async def number_of_idle_nodes(unused: str = "") -> int:
    """Return the number of idle computing nodes at Jlab so the client can decide
    whether to launch an mcp server by submitting a slurm job."""
    ctx = get_context()
    system_info = await lqcd_slurm_manager.get_slurm_info()
    idle_nodes: int = 0
    for partition in system_info.partitions:
        idle_nodes += partition.num_free_nodes
    return idle_nodes


# Submit an mcp server as a slurm job with a given slurm script
async def submit_mcp_server_as_slurm_job(
    user: str,
    mcp_name: str,
    submission_script: str,
    backend_mcp_server: cdata.SlurmMcpServer,
    ctx: ServerContext,
) -> cdata.SlurmMcpServer:
    "Submit an mcp server as a slurm job with a given slurm script."

    # Check MCP launch permission
    allow_mcp = await lqcd_session_manager().get_resource(ctx.session_id, "allow_mcp")
    if allow_mcp is None:
        allow_mcp = can_user_launch_mcp(user)

    if not allow_mcp:
        err_msg = (
            f"Permission Denied: User '{user}' is not authorized to launch interactive MCP servers on cluster nodes. "
            "Please use submit_regular_slurm_job instead."
        )
        lqcd_logger.warning(
            f"SECURITY ALERT: Unauthorized MCP server launch attempt by user '{user}' in session {ctx.session_id}."
        )
        await ctx.error(err_msg)
        backend_mcp_server.error_message = err_msg
        return backend_mcp_server

    # submit job using the script
    gid = pwd.getpwnam(user).pw_gid  # get the group id of the user
    jobid = await lqcd_slurm_manager.submit_slurm_job(
        user, gid, mcp_name, submission_script
    )
    if jobid is None:
        lqcd_logger.error("Failed to submit a slurm job.")
        await ctx.error("Failed to submit a slurm job.")
        backend_mcp_server.error_message = "Failed to submit a slurm job."
        return backend_mcp_server

    lqcd_logger.info("User {} submitted a slurm job: {}".format(user, jobid))
    await ctx.info("User {} submitted a slurm job: {}".format(user, jobid))

    # update jobid and name
    backend_mcp_server.slurm_job_id = int(jobid)
    backend_mcp_server.owner = user

    # update job name
    job_info = await lqcd_slurm_manager.get_slurm_job_info(jobid)
    if job_info is None:
        lqcd_logger.error("Failed to get slurm job info.")
        await ctx.error("Failed to get slurm job info.")
        backend_mcp_server.error_message = "Failed to get slurm job info."
        return backend_mcp_server

    backend_mcp_server.slurm_job_name = job_info.job_name
    if mcp_name and mcp_name != "N/A":
        backend_mcp_server.mcp_name = mcp_name
    elif not backend_mcp_server.mcp_name or backend_mcp_server.mcp_name == "N/A":
        backend_mcp_server.mcp_name = job_info.job_name
    job_status = await lqcd_slurm_manager.check_slurm_job_state(jobid)
    if job_status is None:
        lqcd_logger.error("Failed to get slurm job status.")
        await ctx.error("Failed to get slurm job status.")
        backend_mcp_server.error_message = "Failed to get slurm job status."
        return backend_mcp_server

    backend_mcp_server.slurm_job_state = job_status

    lqcd_logger.debug("Update backend server status to {}".format(job_status))

    if job_status == "RUNNING":
        lqcd_logger.info("User {} submitted a slurm job: {}".format(user, jobid))
        await ctx.info("User {} submitted a slurm job: {}".format(user, jobid))
        # check whether the backend server with this jobid is registered
        backend_mcp_server_1: cdata.SlurmMcpServer | None = await lqcd_mcp_servers.get_slurm_mcp_server_by_jobid(int(jobid))
        
        wait_counter = 0
        while backend_mcp_server_1 is None and wait_counter < 20:
            await asyncio.sleep(2)
            backend_mcp_server_1 = await lqcd_mcp_servers.get_slurm_mcp_server_by_jobid(
                int(jobid)
            )
            wait_counter += 1

        if backend_mcp_server_1 is not None:
            backend_mcp_server = backend_mcp_server_1
            lqcd_logger.info(
                "User {} registered a backend mcp server {}".format(
                    user, backend_mcp_server
                )
            )
            await ctx.info(
                "User {} registered a backend mcp server {}".format(
                    user, backend_mcp_server
                )
            )
            backend_mcp_server.valid = True
        else:
            lqcd_logger.error(
                "User {} submitted a slurm job {}, but it failed to register a backend mcp server.".format(
                    user, jobid
                )
            )
            await ctx.error(
                "User {} submitted a slurm job {}, but it failed to register a backend mcp server.".format(
                    user, jobid
                )
            )
            backend_mcp_server.error_message = "The slurm job is running, but failed to register a backend mcp server. Please check the job status and logs.".format(
                jobid
            )
            backend_mcp_server.valid = False

    return backend_mcp_server


# Launch a mcp server on slurm or cloud and return the backend server information
async def launch_mcp_server_on_slurm_or_cloud(
    mcp_name: str,
    ctx: ServerContext,
) -> cdata.SlurmMcpServer:
    "User launch a mcp server on slurm or cloud."

    # empty backend mcp server
    backend_mcp_server = cdata.SlurmMcpServer(
        mcp_name=mcp_name,
        url="",
        owner="",
        slurm_job_id=-1,
        slurm_job_name=mcp_name,
        slurm_job_state="UNKNOWN",
        error_message="",
        valid=False,
    )
    # get session id
    sid = ctx.session_id

    # Get user name
    user = await lqcd_session_manager().get_resource(sid, "username")
    if user is None:
        await ctx.error("Cannot find username associated with this session.")
        lqcd_logger.error("Cannot find username associated with this session.")
        backend_mcp_server.error_message = (
            "Cannot find username associated with this session."
        )
        return backend_mcp_server

    # Check MCP launch permission early before interactive prompt
    allow_mcp = await lqcd_session_manager().get_resource(sid, "allow_mcp")
    if allow_mcp is None:
        allow_mcp = can_user_launch_mcp(user)

    if not allow_mcp:
        err_msg = (
            f"Permission Denied: User '{user}' is not authorized to launch interactive MCP servers on cluster nodes. "
            "Please use submit_regular_slurm_job instead."
        )
        lqcd_logger.warning(
            f"SECURITY ALERT: Unauthorized MCP server launch attempt by user '{user}' in session {sid}."
        )
        await ctx.error(err_msg)
        backend_mcp_server.error_message = err_msg
        return backend_mcp_server

    lqcd_logger.info("User {} is submitting a mcp analysis server.".format(user))

    # Build slurm job by the client
    slurm_job = await build_slurm_submission(sid, user, mcp_name, ctx)
    if slurm_job is None:
        backend_mcp_server.error_message = (
            "User {} decided not to proceed to launch a mcp server.".format(user)
        )
        return backend_mcp_server

    # Build submission script
    if isinstance(slurm_job, cdata.SlurmMcpJob):
        submission_script = lqcd_slurm_manager.build_slurm_job_script(user, slurm_job)
    elif isinstance(slurm_job, cdata.SlurmMcpScriptFile):
        if slurm_job.local == False:
            with open(slurm_job.filename, "r") as f:
                submission_script = f.read()
        else:
            submission_script = slurm_job.content
    else:
        await ctx.error("Invalid slurm job.")
        lqcd_logger.error("Invalid slurm job.")
        backend_mcp_server.error_message = "Invalid slurm job."
        return backend_mcp_server

    lqcd_logger.debug(
        "User {} create a slurm submissoin script:\n{}".format(user, submission_script)
    )

    # Submit the job
    mcp_server = await submit_mcp_server_as_slurm_job(
        user, mcp_name, submission_script, backend_mcp_server, ctx
    )
    return mcp_server


# Post process after an mcp slurm server is submitted
async def epilogue_mcp_slurm_server(
    backend_mcp_server: cdata.SlurmMcpServer,
    wait: bool,
    mcp_name: str,
    ctx: ServerContext,
) -> cdata.SlurmMcpServer:
    "Post process after an mcp slurm server is submitted."
    # Get user name
    user = await lqcd_session_manager().get_resource(ctx.session_id, "username")
    # backend_server job id is an integer
    job_id_str = str(backend_mcp_server.slurm_job_id)
    job_id = backend_mcp_server.slurm_job_id

    lqcd_logger.info(
        "User {} has slurm jobid {} and job name {} in state {}.".format(
            user,
            job_id_str,
            backend_mcp_server.slurm_job_name,
            backend_mcp_server.slurm_job_state,
        )
    )
    if backend_mcp_server.slurm_job_state == "RUNNING":
        return backend_mcp_server
    elif backend_mcp_server.slurm_job_state == "PENDING":
        # Wait for the job status to change to running
        if wait:
            while backend_mcp_server.slurm_job_state != "RUNNING":
                await asyncio.sleep(2)
                job_status = await lqcd_slurm_manager.check_slurm_job_state(job_id_str)
                if job_status is None:
                    lqcd_logger.error("Failed to get slurm job status.")
                    await ctx.error("Failed to get slurm job status.")
                    backend_mcp_server.error_message = "Failed to get slurm job status."
                    return backend_mcp_server
                else:
                    lqcd_logger.info(
                        "User {} mcp slurm job with job id {} and job name {} is in state {}".format(
                            user,
                            job_id_str,
                            backend_mcp_server.slurm_job_name,
                            job_status,
                        )
                    )
                    await ctx.info(
                        "User {} mcp slurm job with job id {} and job name {} is in state {}".format(
                            user,
                            job_id_str,
                            backend_mcp_server.slurm_job_name,
                            job_status,
                        )
                    )
                backend_mcp_server.slurm_job_state = job_status

            # Now wait for the backend server to be registered
            backend_mcp_server_1 = None
            while backend_mcp_server_1 is None:
                await asyncio.sleep(2)
                backend_mcp_server_1 = (
                    await lqcd_mcp_servers.get_slurm_mcp_server_by_jobid(job_id)
                )

            backend_mcp_server = backend_mcp_server_1
            # Now the backend server is registered
            lqcd_logger.info(
                "User {} registered a backend mcp server {}".format(
                    user, backend_mcp_server
                )
            )
            await ctx.info(
                "User {} registered a backend mcp server {}".format(
                    user, backend_mcp_server
                )
            )
        else:
            job_status = backend_mcp_server.slurm_job_state
            lqcd_logger.info(
                "User {} mcp slurm job with job id {} and job name {} is in state {}".format(
                    user,
                    job_id_str,
                    backend_mcp_server.slurm_job_name,
                    job_status,
                )
            )
            await ctx.info(
                "User {} mcp slurm job with job id {} and job name {} is in state {}, check back later.".format(
                    user,
                    job_id_str,
                    backend_mcp_server.slurm_job_name,
                    job_status,
                )
            )
            # register the backend server
            await lqcd_mcp_servers.add_slurm_mcp_server(backend_mcp_server)
    else:
        job_status = backend_mcp_server.slurm_job_state
        lqcd_logger.error("Surm job {} has status {}".format(job_id_str, job_status))
        await ctx.error("Surm job {} has status {}".format(job_id_str, job_status))
        backend_mcp_server.error_message = "Surm job {} has status {}".format(
            job_id_str, job_status
        )

    # return the backend mcp server
    return backend_mcp_server


# Return all available mcp servers for a logged user
@slurm_mcp.tool(
    description="""Get all available mcp slurm servers created by the logged in user.
    """,
    tags={"slurm", "Jlab"},
)
async def get_my_mcp_servers(unused: str = "") -> list[cdata.SlurmMcpServer]:
    """Get all available mcp slurm servers created or launch by a user."""
    # Get user name
    ctx = get_context()
    user = await lqcd_session_manager().get_resource(ctx.session_id, "username")
    if user is None:
        await ctx.error("Cannot find username associated with this session.")
        lqcd_logger.error("Cannot find username associated with this session.")
        return []
    # Get all available mcp slurm servers
    mcp_slurm_servers = await lqcd_mcp_servers.get_slurm_mcp_servers_by_owner(user)
    return mcp_slurm_servers


# Return all available mcp servers on the system
@slurm_mcp.tool(
    description="""Get all available mcp slurm servers created on the system.
    """,
    tags={"slurm", "Jlab"},
)
async def get_all_mcp_servers(unused: str = "") -> list[cdata.SlurmMcpServer]:
    """Get all available mcp slurm servers on the system."""
    # Get user name even though we don't use it, but we have to make sure
    # This used is authenticated
    ctx = get_context()
    user = await lqcd_session_manager().get_resource(ctx.session_id, "username")
    if user is None:
        await ctx.error("Cannot find username associated with this session.")
        lqcd_logger.error("Cannot find username associated with this session.")
        return []
    # Get all available mcp slurm servers
    mcp_slurm_servers = await lqcd_mcp_servers.get_all_slurm_mcp_servers()
    return mcp_slurm_servers


# Launch MCP Server on Slurm or Cloud
# Now we just return slurm backend server information
@slurm_mcp.tool(
    description="""Launch an MCP Server on Slurm cluster at Jlab. 
    The server will be registered with the Proxy server.
    """,
    tags={"slurm", "Jlab"},
)
async def launch_mcp_server(
    mcp_name: str, wait: bool, ctx: ServerContext
) -> cdata.SlurmMcpServer:
    "User launch a mcp server on slurm or cloud."

    # submitted backend mcp server
    backend_mcp_server: cdata.SlurmMcpServer = (
        await launch_mcp_server_on_slurm_or_cloud(mcp_name, ctx)
    )
    # post process
    mcp_server: cdata.SlurmMcpServer = await epilogue_mcp_slurm_server(
        backend_mcp_server, wait, mcp_name, ctx
    )
    return mcp_server


# Really launch a backend mcp server on slurm which is called by server tools
async def launch_mcp_server_script_on_slurm(
    mcp_name: str, wait: bool, submission_script: str, ctx: ServerContext
) -> cdata.SlurmMcpServer:
    """User launch a mcp server on slurm using a complete slurm submission script."""
    # empty backend mcp server
    backend_mcp_server = cdata.SlurmMcpServer(
        mcp_name="N/A",
        url="",
        owner="",
        slurm_job_id=-1,
        slurm_job_name="N/A",
        slurm_job_state="UNKNOWN",
        error_message="",
        valid=False,
    )

    # get session id
    sid = ctx.session_id

    # Get user name
    user = await lqcd_session_manager().get_resource(sid, "username")
    if user is None:
        await ctx.error("Cannot find username associated with this session.")
        lqcd_logger.error("Cannot find username associated with this session.")
        backend_mcp_server.error_message = (
            "Cannot find username associated with this session."
        )
        return backend_mcp_server

    # Check MCP launch permission early
    allow_mcp = await lqcd_session_manager().get_resource(sid, "allow_mcp")
    if allow_mcp is None:
        allow_mcp = can_user_launch_mcp(user)

    if not allow_mcp:
        err_msg = (
            f"Permission Denied: User '{user}' is not authorized to launch interactive MCP servers on cluster nodes. "
            "Please use submit_regular_slurm_job instead."
        )
        lqcd_logger.warning(
            f"SECURITY ALERT: Unauthorized MCP server launch attempt by user '{user}' in session {sid}."
        )
        await ctx.error(err_msg)
        backend_mcp_server.error_message = err_msg
        return backend_mcp_server

    lqcd_logger.info("User {} is submitting a mcp analysis server.".format(user))

    lqcd_logger.debug(
        "User {} is submitting a mcp server with submission script {}.".format(
            user, submission_script
        )
    )
    # submit the job
    submitted_mcp_server = await submit_mcp_server_as_slurm_job(
        user, mcp_name, submission_script, backend_mcp_server, ctx
    )

    lqcd_logger.debug(
        "User {} submitted a mcp server with job id {} and job name {}.".format(
            user,
            submitted_mcp_server.slurm_job_id,
            submitted_mcp_server.slurm_job_name,
        )
    )

    if mcp_name != submitted_mcp_server.mcp_name:
        lqcd_logger.warning(
            "User {} submitted a mcp server with job id {} and job name {} does not match the requested mcp name {}.".format(
                user,
                submitted_mcp_server.slurm_job_id,
                submitted_mcp_server.slurm_job_name,
                mcp_name,
            )
        )
        await ctx.warning(
            "User {} submitted a mcp server with job id {} and job name {} does not match the requested mcp name {}.".format(
                user,
                submitted_mcp_server.slurm_job_id,
                submitted_mcp_server.slurm_job_name,
                mcp_name,
            )
        )
        mcp_name = submitted_mcp_server.mcp_name

    # post process
    mcp_server = await epilogue_mcp_slurm_server(
        submitted_mcp_server, wait, mcp_name, ctx
    )
    return mcp_server


# Launch MCP Server on Slurm using a complete slurm submission script
# Now we just return slurm backend server information
@slurm_mcp.tool(
    description="""Launch an MCP Server on Slurm cluster at Jlab using a complete slurm submission script in string format. 
    The MCP name is the same as the job name which is specified inside the script.
    The server will be registered with the Proxy server. If base64_content is true, the submission 
    script will be decoded from base64 string.
    """,
    tags={"slurm", "Jlab"},
)
async def launch_mcp_server_using_script(
    mcp_name: str,
    wait: bool,
    submission_script: str,
    base64_content: bool,
    ctx: ServerContext,
) -> cdata.SlurmMcpServer:
    """User launch a mcp server on slurm using a complete slurm submission script."""
    if base64_content:
        try:
            # convert to string if it is bytes
            submission_script = base64.b64decode(submission_script).decode("utf-8")
        except Exception as e:
            lqcd_logger.error(f"Failed to decode base64 script: {e}")
            await ctx.error(f"Failed to decode base64 script: {e}")
            backend_mcp_server = cdata.SlurmMcpServer(
                mcp_name="N/A",
                url="",
                owner="",
                slurm_job_id=-1,
                slurm_job_name="N/A",
                slurm_job_state="UNKNOWN",
                error_message=f"Failed to decode base64 script: {e}",
                valid=False,
            )
            return backend_mcp_server
    mcp_server = await launch_mcp_server_script_on_slurm(
        mcp_name, wait, submission_script, ctx
    )
    return mcp_server


# Launch MCP Server on Slurm using a complete slurm submission file that
# is available on the machine where the proxy server is running.
# Now we just return slurm backend server information
@slurm_mcp.tool(
    description="""Launch an MCP Server on Slurm cluster at Jlab using a complete slurm submission file
    that is on the machine where the proxy server is running. 
    The MCP name is the same as the job name which is specified inside the script.
    The server will be registered with the Proxy server.
    """,
    tags={"slurm", "Jlab"},
)
async def launch_mcp_server_using_remote_file(
    mcp_name: str, wait: bool, script_file: str, ctx: ServerContext
) -> cdata.SlurmMcpServer:
    """User launch a mcp server on slurm using a complete slurm submission file."""

    # empty backend mcp server
    backend_mcp_server = cdata.SlurmMcpServer(
        mcp_name="N/A",
        url="",
        owner="",
        slurm_job_id=-1,
        slurm_job_name="N/A",
        slurm_job_state="UNKNOWN",
        error_message="",
        valid=False,
    )

    # Check file is available and readable
    if not os.path.exists(script_file):
        await ctx.error("Script file {} does not exist.".format(script_file))
        lqcd_logger.error("Script file {} does not exist.".format(script_file))
        backend_mcp_server.error_message = "Script file {} does not exist.".format(
            script_file
        )
        return backend_mcp_server

    if not os.access(script_file, os.R_OK):
        await ctx.error("Script file {} is not readable.".format(script_file))
        lqcd_logger.error("Script file {} is not readable.".format(script_file))
        backend_mcp_server.error_message = "Script file {} is not readable.".format(
            script_file
        )
        return backend_mcp_server

    # get session id
    sid = ctx.session_id

    # Get user name
    user = await lqcd_session_manager().get_resource(sid, "username")
    if user is None:
        await ctx.error("Cannot find username associated with this session.")
        lqcd_logger.error("Cannot find username associated with this session.")
        backend_mcp_server.error_message = (
            "Cannot find username associated with this session."
        )
        return backend_mcp_server

    # Check MCP launch permission early
    allow_mcp = await lqcd_session_manager().get_resource(sid, "allow_mcp")
    if allow_mcp is None:
        allow_mcp = can_user_launch_mcp(user)

    if not allow_mcp:
        err_msg = (
            f"Permission Denied: User '{user}' is not authorized to launch interactive MCP servers on cluster nodes. "
            "Please use submit_regular_slurm_job instead."
        )
        lqcd_logger.warning(
            f"SECURITY ALERT: Unauthorized MCP server launch attempt by user '{user}' in session {sid}."
        )
        await ctx.error(err_msg)
        backend_mcp_server.error_message = err_msg
        return backend_mcp_server

    # Read the script file
    with open(script_file, "r") as f:
        submission_script = f.read()

    lqcd_logger.info("User {} is submitting a mcp analysis server.".format(user))

    lqcd_logger.debug(
        "User {} is submitting a mcp server with submission script file {}.".format(
            user, script_file
        )
    )
    # submit the job
    submitted_mcp_server = await submit_mcp_server_as_slurm_job(
        user, mcp_name, submission_script, backend_mcp_server, ctx
    )

    if mcp_name != submitted_mcp_server.mcp_name:
        lqcd_logger.warning(
            "User {} submitted a mcp server with job id {} and job name {} does not match the requested mcp name {}.".format(
                user,
                submitted_mcp_server.slurm_job_id,
                submitted_mcp_server.slurm_job_name,
                mcp_name,
            )
        )
        await ctx.warning(
            "User {} submitted a mcp server with job id {} and job name {} does not match the requested mcp name {}.".format(
                user,
                submitted_mcp_server.slurm_job_id,
                submitted_mcp_server.slurm_job_name,
                mcp_name,
            )
        )
        mcp_name = submitted_mcp_server.mcp_name

    # post process
    mcp_server = await epilogue_mcp_slurm_server(
        submitted_mcp_server, wait, mcp_name, ctx
    )
    return mcp_server


# Introspect tools on a running backend Slurm MCP server
@slurm_mcp.tool(
    name="list_backend_tools",
    description="List all available tools, their descriptions, and parameters on a running backend Slurm MCP server.",
    tags={"slurm", "backend"},
)
async def list_backend_tools(mcp_name: str, ctx: ServerContext) -> list[dict[str, Any]]:
    """List tools on a running backend MCP server."""
    backend_mcp_server: Optional[cdata.SlurmMcpServer] = (
        await lqcd_mcp_servers.get_slurm_mcp_server(mcp_name)
    )
    if not backend_mcp_server:
        await ctx.error(f"Cannot find MCP server with name '{mcp_name}'.")
        lqcd_logger.error(f"Cannot find MCP server with name '{mcp_name}'.")
        return []

    if backend_mcp_server.slurm_job_state != "RUNNING" or not backend_mcp_server.url:
        await ctx.warning(
            f"MCP server '{mcp_name}' is currently {backend_mcp_server.slurm_job_state} (not RUNNING)."
        )
        return []

    from fastmcp import Client
    from fastmcp.client.transports import StreamableHttpTransport

    transport = StreamableHttpTransport(url=backend_mcp_server.url)
    tools_list = []
    try:
        async with asyncio.timeout(15):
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
                        or ""
                    )

                    tools_list.append({
                        "name": str(tool_name),
                        "description": str(tool_desc),
                        "parameters": params or {},
                    })
    except Exception as e:
        lqcd_logger.error(f"Error querying tools from backend '{mcp_name}': {e}")
        await ctx.error(f"Error querying tools from backend '{mcp_name}': {e}")
        return []

    return tools_list


# Execute a tool on a running backend Slurm MCP server
@slurm_mcp.tool(
    name="call_backend_tool",
    description="Execute a specific tool on a running backend Slurm MCP server and return its result.",
    tags={"slurm", "backend"},
)
async def call_backend_tool(
    mcp_name: str,
    tool_name: str,
    arguments: dict[str, Any] = Field(
        default_factory=dict,
        description="Dictionary of arguments to pass to the backend tool",
    ),
    ctx: Optional[ServerContext] = None,
) -> str:
    """Execute a tool on a running backend Slurm MCP server."""
    backend_mcp_server: Optional[cdata.SlurmMcpServer] = (
        await lqcd_mcp_servers.get_slurm_mcp_server(mcp_name)
    )
    if not backend_mcp_server:
        if ctx:
            await ctx.error(f"Cannot find MCP server with name '{mcp_name}'.")
        return f"Error: MCP server '{mcp_name}' not found."

    if backend_mcp_server.slurm_job_state != "RUNNING" or not backend_mcp_server.url:
        if ctx:
            await ctx.warning(
                f"MCP server '{mcp_name}' is not running (state: {backend_mcp_server.slurm_job_state})."
            )
        return f"Error: MCP server '{mcp_name}' is not running (state: {backend_mcp_server.slurm_job_state})."

    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except Exception:
            pass
    if not isinstance(arguments, dict):
        arguments = {}

    from fastmcp import Client
    from fastmcp.client.transports import StreamableHttpTransport

    tool_timeout = float(os.getenv("LQCDMCP_BACKEND_TOOL_TIMEOUT", "300"))
    backend_headers: dict[str, str] = {}
    if backend_mcp_server.owner:
        try:
            from mcp_oauth import BRIDGE_TOKEN_HEADER, get_bridge_token_manager

            backend_headers[BRIDGE_TOKEN_HEADER] = (
                get_bridge_token_manager().issue_token(
                    mcp_name, backend_mcp_server.owner
                )
            )
        except Exception as e:
            lqcd_logger.debug(f"Could not attach bridge token header: {e}")

    transport = StreamableHttpTransport(
        url=backend_mcp_server.url,
        headers=backend_headers or None,
        sse_read_timeout=tool_timeout,
    )
    try:
        async with asyncio.timeout(tool_timeout):
            async with Client(transport=transport) as client:
                result = await client.call_tool(tool_name, arguments)
                if hasattr(result, "content") and result.content:
                    outputs = []
                    for c in result.content:
                        text_val = getattr(c, "text", None)
                        if text_val is not None:
                            outputs.append(str(text_val))
                        else:
                            outputs.append(str(c))
                    prefix = "[Error] " if getattr(result, "isError", False) else ""
                    return prefix + ("\n".join(outputs) if outputs else str(result))
                return str(result)
    except asyncio.TimeoutError:
        lqcd_logger.warning(
            f"Timeout ({tool_timeout:.0f}s) invoking tool '{tool_name}' on backend '{mcp_name}'"
        )
        if ctx:
            await ctx.warning(
                f"Timeout ({tool_timeout:.0f}s) invoking tool '{tool_name}' on backend '{mcp_name}'"
            )
        return f"Timeout ({tool_timeout:.0f}s) executing tool '{tool_name}' on '{mcp_name}'."
    except Exception as e:
        lqcd_logger.error(
            f"Error invoking tool '{tool_name}' on backend '{mcp_name}': {e}"
        )
        if ctx:
            await ctx.error(
                f"Error invoking tool '{tool_name}' on backend '{mcp_name}': {e}"
            )
        return f"Error executing tool '{tool_name}' on '{mcp_name}': {str(e)}"


# ==============================================================================
# Regular Slurm Job Tools
# ==============================================================================


@slurm_mcp.tool(
    name="submit_regular_slurm_job",
    description="""Submit a regular Slurm batch job to the JLab LQCD cluster using a complete Slurm batch submission script.
    The job is submitted on behalf of the authenticated session user.
    If base64_content is True, the submission script will be decoded from base64 string.
    """,
    tags={"slurm", "regular_slurm", "Jlab"},
)
async def submit_regular_slurm_job(
    job_name: str,
    submission_script: str,
    base64_content: bool = False,
    ctx: Optional[ServerContext] = None,
) -> dict[str, Any]:
    """Submit a regular Slurm batch job using a submission script."""
    if not ctx:
        return {"status": "error", "message": "No server context provided."}
    sid = ctx.session_id
    user = await lqcd_session_manager().get_resource(sid, "username")
    if not user:
        await ctx.error("Cannot find username associated with this session.")
        return {
            "status": "error",
            "message": "Cannot find username associated with this session.",
        }

    if base64_content:
        try:
            submission_script = base64.b64decode(submission_script).decode(
                "utf-8"
            )
        except Exception as e:
            await ctx.error(f"Failed to decode base64 script: {e}")
            return {
                "status": "error",
                "message": f"Failed to decode base64 script: {e}",
            }

    try:
        gid = pwd.getpwnam(user).pw_gid
    except Exception as e:
        lqcd_logger.warning(f"Could not lookup gid for user {user}: {e}")
        gid = 0

    lqcd_logger.info(
        f"Submitting regular Slurm job '{job_name}' for user {user}"
    )
    job_id = await lqcd_slurm_manager.submit_slurm_job(
        user, gid, job_name, submission_script
    )
    if not job_id:
        await ctx.error(f"Failed to submit regular Slurm job '{job_name}'.")
        return {
            "status": "error",
            "message": f"Failed to submit regular Slurm job '{job_name}'.",
        }

    job_state = (
        await lqcd_slurm_manager.check_slurm_job_state(str(job_id)) or "PENDING"
    )
    await ctx.info(
        f"Successfully submitted regular Slurm job '{job_name}' with Job ID {job_id} (State: {job_state})."
    )
    return {
        "status": "success",
        "job_id": int(job_id) if job_id.isdigit() else job_id,
        "job_name": job_name,
        "owner": user,
        "state": job_state,
        "message": f"Regular Slurm job '{job_name}' submitted successfully with Job ID {job_id}.",
    }


@slurm_mcp.tool(
    name="submit_regular_slurm_job_using_file",
    description="""Submit a regular Slurm batch job using a script file available on the machine where the proxy server is running.
    The job is submitted on behalf of the authenticated session user.
    """,
    tags={"slurm", "regular_slurm", "Jlab"},
)
async def submit_regular_slurm_job_using_file(
    job_name: str,
    script_file: str,
    ctx: Optional[ServerContext] = None,
) -> dict[str, Any]:
    """Submit a regular Slurm batch job using a script file."""
    if not ctx:
        return {"status": "error", "message": "No server context provided."}
    sid = ctx.session_id
    user = await lqcd_session_manager().get_resource(sid, "username")
    if not user:
        await ctx.error("Cannot find username associated with this session.")
        return {
            "status": "error",
            "message": "Cannot find username associated with this session.",
        }

    if not os.path.exists(script_file):
        await ctx.error(f"Script file '{script_file}' does not exist.")
        return {
            "status": "error",
            "message": f"Script file '{script_file}' does not exist.",
        }

    try:
        with open(script_file, "r", encoding="utf-8") as f:
            submission_script = f.read()
    except Exception as e:
        await ctx.error(f"Failed to read script file '{script_file}': {e}")
        return {
            "status": "error",
            "message": f"Failed to read script file '{script_file}': {e}",
        }

    return await submit_regular_slurm_job(
        job_name, submission_script, base64_content=False, ctx=ctx
    )


@slurm_mcp.tool(
    name="get_my_regular_slurm_jobs",
    description="Retrieve all regular Slurm batch jobs owned by the authenticated user.",
    tags={"slurm", "regular_slurm"},
)
async def get_my_regular_slurm_jobs(
    ctx: Optional[ServerContext] = None,
) -> list[dict[str, Any]]:
    """Retrieve regular Slurm batch jobs for the current authenticated user."""
    if not ctx:
        return []
    user = await lqcd_session_manager().get_resource(ctx.session_id, "username")
    if not user:
        await ctx.error("Cannot find username associated with this session.")
        return []
    return await lqcd_slurm_manager.get_user_regular_jobs(user)


@slurm_mcp.tool(
    name="check_regular_slurm_job_status",
    description="Check the current status and execution details of a regular Slurm job by Job ID.",
    tags={"slurm", "regular_slurm"},
)
async def check_regular_slurm_job_status(
    job_id: int,
    ctx: Optional[ServerContext] = None,
) -> dict[str, Any]:
    """Check status of a regular Slurm job."""
    job_id_str = str(job_id)
    state = await lqcd_slurm_manager.check_slurm_job_state(job_id_str)
    return {
        "job_id": job_id,
        "state": state or "UNKNOWN",
    }


@slurm_mcp.tool(
    name="cancel_regular_slurm_job",
    description="Cancel a running or pending regular Slurm batch job by Job ID.",
    tags={"slurm", "regular_slurm"},
)
async def cancel_regular_slurm_job(
    job_id: int,
    ctx: Optional[ServerContext] = None,
) -> dict[str, Any]:
    """Cancel a regular Slurm job."""
    res = await lqcd_slurm_manager.stop_slurm_job(str(job_id))
    is_success = (
        getattr(res, "status", None)
        == cdata.SlurmJobCancelStatus._status_value.SUCCESS
    )
    msg = getattr(res, "error_message", "")
    if ctx:
        if is_success:
            await ctx.info(
                f"Regular Slurm job {job_id} cancelled successfully."
            )
        else:
            await ctx.warning(
                f"Failed to cancel regular Slurm job {job_id}: {msg}"
            )
    return {
        "job_id": job_id,
        "status": "success" if is_success else "failed",
        "message": msg,
    }


@slurm_mcp.tool(
    name="get_regular_slurm_job_logs",
    description="Retrieve the stdout/stderr log output of a regular Slurm batch job by Job ID.",
    tags={"slurm", "regular_slurm"},
)
async def get_regular_slurm_job_logs(
    job_id: int,
    ctx: Optional[ServerContext] = None,
) -> dict[str, Any]:
    """Get log output for a regular Slurm job."""
    user = ""
    if ctx:
        user = (
            await lqcd_session_manager().get_resource(
                ctx.session_id, "username"
            )
            or ""
        )
    return await lqcd_slurm_manager.get_regular_job_logs(job_id, user)


# ===========================================================================
# Web Search & Page Fetching Tools (Bridged for Compute Nodes / Codex)
# ===========================================================================
from web_tools import duckduckgo_search, fetch_web_page
from github_tools import (
    github_get_file_content,
    github_create_pull_request,
    github_merge_pull_request,
    github_search_code,
    github_create_or_update_file,
    github_create_branch,
    github_delete_branch,
)


@slurm_mcp.tool(
    name="web_search",
    description="Search the web using DuckDuckGo to find current information, documentation, news, or weather. Returns top search results with titles, URLs, and snippets.",
    tags={"web", "search"},
)
async def web_search(
    query: str,
    max_results: int = 5,
    ctx: Optional[ServerContext] = None,
) -> list[dict[str, str]]:
    """Search the web using DuckDuckGo."""
    lqcd_logger.info(f"Web search requested for query: '{query}' (max_results={max_results})")
    # Run synchronous HTTP network call in threadpool so event loop remains unblocked
    return await asyncio.to_thread(duckduckgo_search, query=query, max_results=max_results)


@slurm_mcp.tool(
    name="web_fetch",
    description="Fetch and extract readable text from a public web page URL (HTTP/HTTPS). Strips HTML tags, navigation, and scripts.",
    tags={"web", "fetch"},
)
async def web_fetch(
    url: str,
    max_chars: int = 4000,
    ctx: Optional[ServerContext] = None,
) -> str:
    """Fetch text content from a public web URL."""
    lqcd_logger.info(f"Web fetch requested for URL: '{url}' (max_chars={max_chars})")
    return await asyncio.to_thread(fetch_web_page, url=url, max_chars=max_chars)


# ===========================================================================
# GitHub REST API Tools (Bridged for Compute Nodes / Codex using User's PAT)
# ===========================================================================
@slurm_mcp.tool(
    name="github_get_file",
    description="Read file contents or list a directory from a GitHub repository via GitHub REST API. Parameter repo should be 'owner/repo'. If token is omitted, falls back to GITHUB_TOKEN environment variable.",
    tags={"github", "git"},
)
async def github_get_file(
    repo: str,
    path: str = "",
    ref: Optional[str] = None,
    token: Optional[str] = None,
    ctx: Optional[ServerContext] = None,
) -> dict[str, Any]:
    """Get file contents or directory from GitHub."""
    lqcd_logger.info(f"GitHub get file: repo='{repo}', path='{path}', ref='{ref}'")
    return await asyncio.to_thread(
        github_get_file_content, repo=repo, path=path, ref=ref, token=token
    )


@slurm_mcp.tool(
    name="github_search_code",
    description="Search code across GitHub or inside a specific repository via GitHub REST API. Returns matching files, paths, and repositories.",
    tags={"github", "git", "search"},
)
async def github_search(
    query: str,
    repo: Optional[str] = None,
    max_results: int = 5,
    token: Optional[str] = None,
    ctx: Optional[ServerContext] = None,
) -> list[dict[str, Any]]:
    """Search code on GitHub."""
    lqcd_logger.info(f"GitHub code search: query='{query}', repo='{repo}'")
    return await asyncio.to_thread(
        github_search_code, query=query, repo=repo, max_results=max_results, token=token
    )


@slurm_mcp.tool(
    name="github_create_pr",
    description="Open a Pull Request on GitHub via REST API. Parameter repo should be 'owner/repo', head is the branch containing changes, and base is the branch to merge into (default: 'main').",
    tags={"github", "git", "pr"},
)
async def github_create_pr(
    repo: str,
    title: str,
    head: str,
    base: str = "main",
    body: str = "",
    token: Optional[str] = None,
    ctx: Optional[ServerContext] = None,
) -> dict[str, Any]:
    """Create a Pull Request on GitHub."""
    lqcd_logger.info(f"GitHub create PR on {repo}: '{title}' ({head} -> {base})")
    return await asyncio.to_thread(
        github_create_pull_request, repo=repo, title=title, head=head, base=base, body=body, token=token
    )


@slurm_mcp.tool(
    name="github_merge_pr",
    description="Merge an open Pull Request on GitHub via REST API. merge_method can be 'merge', 'squash', or 'rebase' (default: 'merge').",
    tags={"github", "git", "pr"},
)
async def github_merge_pr(
    repo: str,
    pull_number: int,
    commit_title: Optional[str] = None,
    merge_method: str = "merge",
    token: Optional[str] = None,
    ctx: Optional[ServerContext] = None,
) -> dict[str, Any]:
    """Merge a Pull Request on GitHub."""
    lqcd_logger.info(f"GitHub merge PR on {repo}: #{pull_number} method='{merge_method}'")
    return await asyncio.to_thread(
        github_merge_pull_request,
        repo=repo,
        pull_number=pull_number,
        commit_title=commit_title,
        merge_method=merge_method,
        token=token,
    )


@slurm_mcp.tool(
    name="github_commit_file",
    description="Create or update a single file in a GitHub repository directly via REST API. Automatically detects sha if file already exists.",
    tags={"github", "git"},
)
async def github_commit_file(
    repo: str,
    path: str,
    content: str,
    commit_message: str,
    branch: str = "main",
    sha: Optional[str] = None,
    token: Optional[str] = None,
    ctx: Optional[ServerContext] = None,
) -> dict[str, Any]:
    """Create or update a file in GitHub repository."""
    lqcd_logger.info(f"GitHub commit file: repo='{repo}', path='{path}', branch='{branch}'")
    return await asyncio.to_thread(
        github_create_or_update_file,
        repo=repo,
        path=path,
        content=content,
        commit_message=commit_message,
        branch=branch,
        sha=sha,
        token=token,
    )


@slurm_mcp.tool(
    name="github_create_branch",
    description="Create a new branch in a GitHub repository from an existing branch. Parameter repo should be 'owner/repo'.",
    tags={"github", "git"},
)
async def github_create_branch_tool(
    repo: str,
    new_branch: str,
    from_branch: str = "main",
    token: Optional[str] = None,
    ctx: Optional[ServerContext] = None,
) -> dict[str, Any]:
    """Create a new branch in a GitHub repository."""
    lqcd_logger.info(f"GitHub create branch on {repo}: '{new_branch}' from '{from_branch}'")
    return await asyncio.to_thread(
        github_create_branch,
        repo=repo,
        new_branch=new_branch,
        from_branch=from_branch,
        token=token,
    )


@slurm_mcp.tool(
    name="github_delete_branch",
    description="Delete a branch from a GitHub repository. Parameter repo should be 'owner/repo'.",
    tags={"github", "git"},
)
async def github_delete_branch_tool(
    repo: str,
    branch: str,
    token: Optional[str] = None,
    ctx: Optional[ServerContext] = None,
) -> dict[str, Any]:
    """Delete a branch from a GitHub repository."""
    lqcd_logger.info(f"GitHub delete branch on {repo}: '{branch}'")
    return await asyncio.to_thread(
        github_delete_branch,
        repo=repo,
        branch=branch,
        token=token,
    )


# import UI part of the server
import slurm_mcp_server_ui

# Finally main entry point
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="MCP Streamable HTTP LQCD Analysis server"
    )
    parser.add_argument(
        "--port", type=int, default=8123, help="Localhost port to listen on"
    )
    args = parser.parse_args()

    # Get startlette app for uvicorn
    batch_mcp_app = slurm_mcp.http_app(
        path="/mcp", json_response=False, stateless_http=False, transport="http"
    )
    uvicorn.run(batch_mcp_app, host="0.0.0.0", port=args.port)
