"""
Configuración de conexión del servidor MCP.

Centraliza host, puerto y URL para evitar
acoplar LangGraph a una ubicación concreta
del servidor.
"""

from __future__ import annotations

import os


MCP_HOST = os.getenv(
    "MCP_HOST",
    "127.0.0.1",
)

MCP_PORT = int(
    os.getenv(
        "MCP_PORT",
        "8000",
    )
)

MCP_PATH = os.getenv(
    "MCP_PATH",
    "/mcp",
)

if not MCP_PATH.startswith("/"):
    MCP_PATH = f"/{MCP_PATH}"


MCP_SERVER_URL = os.getenv(
    "MCP_SERVER_URL",
    (
        f"http://{MCP_HOST}:"
        f"{MCP_PORT}"
        f"{MCP_PATH}"
    ),
)