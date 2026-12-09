# This is the top level mcp server for lqcd ananlysis tasks.
# This server is just a holder to import and mount other other mcp servers
# developed by other physicits in the collaboration.
import argparse
import asyncio
import uvicorn
from fastmcp import FastMCP
from lqcd_logger import lqcd_logger
import lqcd_mcp_settings


# Import our servers here
from slurm_mcp_server import slurm_mcp

# Ceate the main FastMCP app
lqcd_mcp_main = FastMCP(name="lqcd_mcp_main")


def create_lqcd_mcp_main_app(auth_provider=None, extra_middleware=None):
    """Configure optional FastMCP auth/middleware on lqcd_mcp_main and build its ASGI http_app."""
    if auth_provider is not None:
        lqcd_mcp_main.auth = auth_provider
    if extra_middleware:
        for mw in extra_middleware:
            if mw not in lqcd_mcp_main.middleware:
                lqcd_mcp_main.add_middleware(mw)
    return lqcd_mcp_main.http_app(
        path="/", json_response=False, stateless_http=False, transport="http"
    )


# Default unauthenticated ASGI app (for standalone usage; proxy rebuilds with auth when enabled)
lqcd_mcp_main_app = lqcd_mcp_main.http_app(
    path="/", json_response=False, stateless_http=False, transport="http"
)


# Import other mcp servers and mount them
async def setup_mcp_servers():
    if lqcd_mcp_settings.is_fastmcp_version_3:
        lqcd_logger.info("Using fastmcp version 3.0.0 or higher")
        lqcd_mcp_main.mount(slurm_mcp)
    else:
        lqcd_logger.info("Using fastmcp version lower than 3.0.0")
        await lqcd_mcp_main.import_server(slurm_mcp)


# Main entry point
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LQCD MCP Main Server")
    parser.add_argument(
        "--port", type=int, default=8123, help="Localhost port to listen on"
    )
    args = parser.parse_args()

    # setup servers
    asyncio.run(setup_mcp_servers())
    # Start the server with Streamable HTTP transport
    uvicorn.run(lqcd_mcp_main_app, host="0.0.0.0", port=args.port)
