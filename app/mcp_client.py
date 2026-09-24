from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from mcp import Client
from mcp.client.stdio import StdioServerParameters


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def create_server_parameters() -> StdioServerParameters:
    """
    Configuración necesaria para que el cliente MCP
    inicie nuestro servidor como subprocess.
    """

    return StdioServerParameters(
        command=sys.executable,
        args=[
            "-m",
            "app.mcp_server",
        ],
        cwd=str(PROJECT_ROOT),
    )


async def list_tools() -> list[dict[str, Any]]:
    """
    Obtiene las tools disponibles en el servidor MCP.
    """

    server_params = create_server_parameters()

    async with Client(server_params) as client:

        result = await client.list_tools()

        return [
            {
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.input_schema,
            }
            for tool in result.tools
        ]


async def call_tool(
    tool_name: str,
    arguments: dict[str, Any],
) -> dict[str, Any]:
    """
    Ejecuta una tool del servidor MCP.
    """

    server_params = create_server_parameters()

    async with Client(server_params) as client:

        result = await client.call_tool(
            tool_name,
            arguments,
        )

        if result.is_error:

            messages = []

            for content in result.content:
                text = getattr(content, "text", None)

                if text:
                    messages.append(text)

            return {
                "status": "error",
                "tool": tool_name,
                "error_type": "MCPToolError",
                "message": "\n".join(messages)
                or "La tool MCP devolvió un error.",
            }

        if result.structured_content is not None:
            return dict(result.structured_content)

        return {
            "status": "success",
            "tool": tool_name,
            "message": "La herramienta fue ejecutada correctamente.",
        }


async def main() -> None:

    print("=== Cliente MCP ===")

    result = await call_tool(
        tool_name="analizar_imagen",
        arguments={
            "image_id": "muestra_01.jpg",
        },
    )

    print(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    asyncio.run(main())