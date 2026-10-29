"""Backward-compatible executable entry point for the MCP server."""

from app.mcp.config import MCP_HOST, MCP_PORT
from app.mcp.registry import register_mcp_tools
from app.mcp.server import (
    SERVER_DESCRIPTION,
    SERVER_INSTRUCTIONS,
    SERVER_NAME,
    SERVER_TITLE,
    mcp,
)

__all__ = [
    "MCP_HOST",
    "MCP_PORT",
    "SERVER_DESCRIPTION",
    "SERVER_INSTRUCTIONS",
    "SERVER_NAME",
    "SERVER_TITLE",
    "mcp",
    "register_mcp_tools",
]


if __name__ == "__main__":
    mcp.run(
        transport="streamable-http",
        host=MCP_HOST,
        port=MCP_PORT,
        stateless_http=True,
        json_response=True,
    )
