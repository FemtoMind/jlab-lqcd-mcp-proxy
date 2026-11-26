# This is a sample client for testing connection to a backend mcp server
# through a well known proxy server which is also a mcp server.
# It uses the LQCDMCPClient to connect to the proxy and backend servers
# and directly call or test proxy tools (including GitHub REST tools and Web tools).
import asyncio
import argparse
import os
import sys
import json
import logging
import textwrap
from dataclasses import dataclass
from typing import Any
from pydantic import AnyUrl
from mcp.types import TextContent, TextResourceContents
from fastmcp import Client
from fastmcp.client.elicitation import ElicitResult
from fastmcp.exceptions import ToolError

from client_util import LQCDMCPClient, load_client_env
from common_data import FullSystemResource
from lqcd_logger import lqcd_logger


# Test data structure for elicitation
@dataclass
class BinaryInput:
    a: int
    b: int


# Show computing resources
async def show_computing_resources(proxy_client: Client) -> FullSystemResource:
    """Return static information about computing resources."""
    info = await proxy_client.session.read_resource(AnyUrl("resource://system_info"))
    lqcd_logger.debug(f"System resource information:\n {info}")

    resource = info.contents[0]
    if isinstance(resource, TextResourceContents):
        system_info: FullSystemResource = FullSystemResource.model_validate_json(
            resource.text
        )
    else:
        raise ValueError(f"Expected TextResourceContents, got {type(resource)}")
    return system_info


# Handle elicitation
async def elicitation_handle_method(
    message: str, response_type: type, params, context
) -> Any:
    """Routine used to handle elicitations from server side."""
    lqcd_logger.info(f"Elicitation: {message}")
    lqcd_logger.info(f"Response type: {response_type}")
    lqcd_logger.info(f"Params: {params}")
    lqcd_logger.info(f"Context: {context}")

    if response_type.__name__ == "BinaryInput":
        lqcd_logger.info("Please provide two numbers to multiply.")
        try:
            a = int(input("Enter a: "))
            b = int(input("Enter b: "))
            return BinaryInput(a=a, b=b)
        except Exception:
            return ElicitResult(action="cancel")
    else:
        lqcd_logger.error(f"Unknown response type: {response_type.__name__}")
        return ElicitResult(action="cancel")


def print_json(data: Any):
    """Pretty-print a dictionary or JSON-serializable object."""
    try:
        print(json.dumps(data, indent=2))
    except Exception:
        print(data)


def print_test_report(report: dict[str, Any]):
    """Format and print test suite report."""
    print("\n" + "=" * 65)
    print(" GitHub MCP Tools Test Suite Report")
    print("=" * 65)
    print(f" Target Repository : {report.get('repo')}")
    print(f" Token Configured  : {'✅ YES' if report.get('token_configured') else '❌ NO (Unauthenticated / Public only)'}")
    print(f" Write Tests Mode  : {'ENABLED' if report.get('test_write_enabled') else 'DISABLED (Read-only)'}")
    print("-" * 65)

    all_passed = True
    tests = report.get("tests", {})
    for name, res in tests.items():
        status = res.get("status", "UNKNOWN")
        lat = f"({res.get('latency_s')}s)" if "latency_s" in res else ""
        if status == "PASS":
            icon = "✅ PASS"
        else:
            icon = "❌ FAIL"
            all_passed = False

        print(f" {icon:9} | {name:<26} {lat}")
        if status == "FAIL" and "error" in res:
            print(f"           Error: {res['error']}")
        elif status == "PASS":
            details = {k: v for k, v in res.items() if k not in ("status", "latency_s")}
            if details:
                detail_str = ", ".join(f"{k}={v}" for k, v in details.items())
                print(f"           Details: {detail_str}")

    print("=" * 65)
    if all_passed and len(tests) > 0:
        print(" 🎉 Overall Result: ALL GITHUB MCP TESTS PASSED!")
    else:
        print(" ⚠️  Overall Result: SOME TESTS FAILED OR SKIPPED.")
    print("=" * 65 + "\n")


async def run_interactive_menu(
    client_manager: LQCDMCPClient,
    backend_client: Client | None,
    backend_name: str,
    default_repo: str,
):
    """Interactive CLI menu for driving proxy tools and backend tools."""
    proxy_client = await client_manager.get_proxy_client()
    print("\n" + "=" * 60)
    print(" Interactive LQCD MCP Client Shell")
    print("=" * 60)
    print(" Commands:")
    print("   test_github        - Run automated GitHub MCP tools test suite")
    print("   github_get         - Get file content or list directory in GitHub repo")
    print("   github_search      - Search code across repository or GitHub")
    print("   github_commit      - Create or update a file in repository via REST")
    print("   github_pr          - Create a Pull Request via REST")
    print("   github_merge       - Merge an open Pull Request")
    print("   web_search         - Search the web using DuckDuckGo")
    print("   web_fetch          - Scrape and extract content from a URL")
    print("   resources          - View computing system resources")
    print("   accounts           - View user Slurm computing accounts")
    print("   slurm_dashboard    - Launch dashboard")
    print("   tools              - List available tools on Proxy (and Backend)")
    if backend_client:
        print(f"   [Backend: {backend_name}] random, multiply, remote_exec")
    print("   help               - Show this help message")
    print("   exit               - Quit client shell")
    print("=" * 60 + "\n")

    while True:
        try:
            line = input("\n[lqcd-mcp] > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting...")
            break

        if not line:
            continue

        parts = line.split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd in ("exit", "quit", "q"):
            break

        elif cmd == "help":
            print("\nAvailable commands:")
            print("  test_github [repo] [--write] - Run comprehensive GitHub test suite")
            print("  github_get [path]            - Get file or directory (repo defaults to current)")
            print("  github_search <query>        - Search code")
            print("  github_commit                - Commit file interactively")
            print("  github_pr                    - Create pull request interactively")
            print("  github_merge <pr_number>     - Merge pull request")
            print("  web_search <query>           - Query DuckDuckGo search")
            print("  web_fetch <url>              - Scrape web page")
            print("  resources                    - Display computing cluster resources")
            print("  accounts                     - Display Slurm account affiliations")
            print("  slurm_dashboard              - Launch dashboard")
            print("  tools                        - List all exposed MCP tools")
            print("  exit                         - Disconnect and exit")

        elif cmd == "test_github":
            repo = arg.split()[0] if arg and not arg.startswith("--") else default_repo
            test_write = "--write" in arg
            print(f"\nRunning GitHub test suite on '{repo}' (write tests: {test_write})...")
            report = await client_manager.run_github_test_suite(
                repo=repo, test_write=test_write
            )
            print_test_report(report)

        elif cmd == "github_get":
            path = arg
            print(f"Fetching '{path}' from {default_repo}...")
            res = await client_manager.github_get_file(repo=default_repo, path=path)
            if isinstance(res, dict) and res.get("type") == "file" and "content" in res:
                print(f"\n--- File: {res.get('path')} (SHA: {res.get('sha')}, Size: {res.get('size')} bytes) ---")
                print(res.get("content"))
            else:
                print_json(res)

        elif cmd == "github_search":
            query = arg
            if not query:
                query = input("Enter search query: ").strip()
            print(f"Searching for '{query}' in {default_repo}...")
            res = await client_manager.github_search_code(
                query=query, repo=default_repo, max_results=5
            )
            print_json(res)

        elif cmd == "github_commit":
            path = input("File path (e.g. test.txt): ").strip()
            content = input("File content: ").strip()
            msg = input("Commit message: ").strip() or "Update via LQCD MCP Client"
            branch = input("Branch [main]: ").strip() or "main"
            print(f"Committing {path} to {default_repo} (branch: {branch})...")
            res = await client_manager.github_commit_file(
                repo=default_repo,
                path=path,
                content=content,
                commit_message=msg,
                branch=branch,
            )
            print_json(res)

        elif cmd == "github_pr":
            title = input("PR Title: ").strip()
            head = input("Head branch (containing changes): ").strip()
            base = input("Base branch [main]: ").strip() or "main"
            body = input("PR Description: ").strip()
            print(f"Creating PR '{title}' ({head} -> {base})...")
            res = await client_manager.github_create_pr(
                repo=default_repo, title=title, head=head, base=base, body=body
            )
            print_json(res)

        elif cmd == "github_merge":
            pr_num_str = arg
            if not pr_num_str:
                pr_num_str = input("PR number to merge: ").strip()
            try:
                pr_num = int(pr_num_str)
                res = await client_manager.github_merge_pr(
                    repo=default_repo, pull_number=pr_num
                )
                print_json(res)
            except ValueError:
                print("Invalid PR number.")

        elif cmd == "web_search":
            query = arg
            if not query:
                query = input("Search query: ").strip()
            print(f"Searching web for: {query}...")
            res = await client_manager.web_search(query=query, max_results=5)
            print_json(res)

        elif cmd == "web_fetch":
            url = arg
            if not url:
                url = input("URL to fetch: ").strip()
            print(f"Fetching: {url}...")
            res = await client_manager.web_fetch(url=url)
            print_json(res)

        elif cmd == "resources":
            res = await client_manager.show_computing_resources()
            print(res)

        elif cmd == "accounts":
            info = await client_manager.show_user_accounts()
            print_json(info.model_dump() if hasattr(info, "model_dump") else info)

        elif cmd == "slurm_dashboard":
            res = await client_manager.launch_slurm_dashboard()
            print(res)

        elif cmd == "tools":
            if proxy_client:
                print("\n[Proxy Tools]:")
                tools = await proxy_client.list_tools()
                for t in tools:
                    indent = " " * len(f"  - {t.name:<25}   ")
                    print(f"  - {t.name:<25} : {textwrap.fill(t.description, width=100, subsequent_indent=indent) if t.description else ''}")
            if backend_client:
                print(f"\n[Backend Tools ({backend_name})]:")
                b_tools = await backend_client.list_tools()
                for t in b_tools:
                    indent = " " * len(f"  - {t.name:<25}  ")
                    print(f"  - {t.name:<25} : {textwrap.fill(t.description, width=100, subsequent_indent=indent) if t.description else ''}")

        elif cmd == "random" and backend_client:
            res = await backend_client.call_tool("generate_random_number", {})
            print_json(res)

        elif cmd == "multiply" and backend_client:
            res = await backend_client.call_tool("interactiveMultiplication", {})
            print_json(res)

        elif cmd == "remote_exec" and backend_client:
            sub_cmd = arg or input("Command to run on backend node: ")
            res = await backend_client.call_tool("remote_exec", {"cmd": sub_cmd})
            print_json(res)

        else:
            print(f"Unknown command: '{cmd}'. Type 'help' for available commands.")


async def main():
    parser = argparse.ArgumentParser(description="LQCD MCP Client Sample & Test Tool")
    parser.add_argument(
        "--proxy-url",
        default=os.getenv("LQCD_PROXY_URL") or os.getenv("PROXY_URL") or "https://localhost:8000",
        help="Proxy Server URL (default: https://localhost:8000)",
    )
    parser.add_argument(
        "--mcp-name",
        default="",
        help="Backend Slurm MCP server name (optional, only needed for backend compute jobs)",
    )
    parser.add_argument(
        "--client-file",
        default="",
        help="Explicit path to .client or .client_env file",
    )
    parser.add_argument(
        "--test-github",
        action="store_true",
        help="Run extensive automated test suite for GitHub MCP tools",
    )
    parser.add_argument(
        "--test-write",
        action="store_true",
        help="Include write tests (branch creation, commit, PR, cleanup) in GitHub test suite",
    )
    parser.add_argument(
        "--repo",
        default="FemtoMind/jlab-lqcd-mcp-proxy",
        help="Target GitHub repository for testing (default: FemtoMind/jlab-lqcd-mcp-proxy)",
    )
    parser.add_argument(
        "--github-token",
        default="",
        help="Manual GitHub Personal Access Token (PAT) override",
    )
    parser.add_argument(
        "--non-interactive",
        action="store_true",
        help="Run specified tests and exit immediately without entering interactive shell",
    )
    args = parser.parse_args()

    # Load client environment
    if args.client_file:
        load_client_env(filename=args.client_file)
    else:
        load_client_env()

    if args.github_token:
        os.environ["GITHUB_TOKEN"] = args.github_token

    lqcd_logger.info(f"Starting LQCD MCP client with proxy: {args.proxy_url}")

    client_manager = LQCDMCPClient(args.proxy_url)

    if await client_manager.do_debug():
        lqcd_logger.setLevel(logging.DEBUG)
    else:
        lqcd_logger.setLevel(logging.INFO)

    # 1. Connect to Proxy Server
    try:
        await client_manager.connect_to_proxy()
    except Exception as e:
        lqcd_logger.error(f"Failed to connect to LQCD MCP Proxy at {args.proxy_url}: {e}")
        sys.exit(1)

    proxy_client = await client_manager.get_proxy_client()
    lqcd_logger.info(f"Connected to Proxy MCP Server at: {client_manager.proxy_mcp_url}")

    # 2. Automated GitHub Test Suite Mode
    if args.test_github:
        lqcd_logger.info("Executing automated GitHub test suite...")
        report = await client_manager.run_github_test_suite(
            repo=args.repo,
            token=args.github_token or None,
            test_write=args.test_write,
        )
        print_test_report(report)
        if args.non_interactive:
            await client_manager.close()
            return

    # 3. Optional Backend Slurm MCP Server Connection
    backend_client = None
    if args.mcp_name:
        lqcd_logger.info(f"Checking backend MCP server '{args.mcp_name}'...")
        server_exists = await client_manager.backend_mcp_server_exists(args.mcp_name)
        if not server_exists:
            lqcd_logger.info(f"Backend MCP server {args.mcp_name} does not exist.")
            print(f"Deploy backend MCP server '{args.mcp_name}'? [y/N]: ", end="")
            choice = input().strip().lower()
            if choice == "y":
                print("Enter local submission script filename: ", end="")
                script_file = input().strip()
                mcp_server = await client_manager.launch_backend_mcp_server(
                    args.mcp_name, script_file, True, False
                )
                if mcp_server.slurm_job_id == -1:
                    lqcd_logger.error(f"Launch failed: {mcp_server.error_message}")
                    sys.exit(1)
            else:
                lqcd_logger.info("Skipping backend server deployment.")

        if await client_manager.backend_mcp_server_exists(args.mcp_name):
            backend_client = await client_manager.connect_to_backend_mcp_server(
                args.mcp_name, 60, elicitation_handler=elicitation_handle_method
            )
            if backend_client:
                lqcd_logger.info(f"Connected to backend server {args.mcp_name}!")

    if args.non_interactive:
        await client_manager.close()
        return

    # 4. Interactive Shell Loop
    try:
        await run_interactive_menu(
            client_manager=client_manager,
            backend_client=backend_client,
            backend_name=args.mcp_name,
            default_repo=args.repo,
        )
    finally:
        lqcd_logger.info("Closing all client connections...")
        await client_manager.close()


if __name__ == "__main__":
    asyncio.run(main())
