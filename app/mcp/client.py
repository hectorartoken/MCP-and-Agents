"""
Cliente MCP utilizado por el agente LangGraph.

Este módulo encapsula completamente la comunicación
con el servidor MCP. El agente no necesita conocer
el transporte ni detalles del protocolo.
"""

from __future__ import annotations

from typing import Any

import mcp.types as types
from mcp import Client

from app.mcp.config import (
    MCP_SERVER_URL,
)


async def list_tools() -> list[dict[str, Any]]:
    """
    Obtiene las herramientas publicadas
    por el servidor MCP.
    """

    async with Client(
        MCP_SERVER_URL
    ) as client:

        result = await client.list_tools()

        return [
            {
                "name": tool.name,
                "description": (
                    tool.description
                ),
                "input_schema": (
                    tool.input_schema
                ),
            }
            for tool in result.tools
        ]

def extract_exception_details(
    error: BaseException,
) -> list[str]:
    """
    Extrae las excepciones internas de un
    ExceptionGroup de forma recursiva.
    """

    if isinstance(
        error,
        BaseExceptionGroup,
    ):

        details: list[str] = []

        for sub_error in error.exceptions:

            details.extend(
                extract_exception_details(
                    sub_error
                )
            )

        return details

    return [
        (
            f"{type(error).__name__}: "
            f"{error}"
        )
    ]


async def call_tool(
    tool_name: str,
    arguments: dict[str, Any],
) -> dict[str, Any]:
    """
    Ejecuta una herramienta del servidor MCP.

    Los errores producidos durante call_tool()
    se capturan dentro del contexto del cliente
    para evitar que AnyIO los envuelva
    innecesariamente en ExceptionGroup.
    """

    try:

        async with Client(
            MCP_SERVER_URL
        ) as client:

            try:

                result = await client.call_tool(
                    tool_name,
                    arguments,
                )

            except Exception as error:

                return {
                    "status": "error",
                    "tool": tool_name,
                    "error_type": (
                        type(error).__name__
                    ),
                    "message": str(error),
                }

            # ---------------------------------
            # TOOL DEVOLVIÓ ERROR MCP
            # ---------------------------------

            if result.is_error:

                messages: list[str] = []

                for block in result.content:

                    if isinstance(
                        block,
                        types.TextContent,
                    ):
                        messages.append(
                            block.text
                        )

                return {
                    "status": "error",
                    "tool": tool_name,
                    "error_type": (
                        "MCPToolError"
                    ),
                    "message": (
                        "\n".join(messages)
                        or (
                            "La herramienta MCP "
                            "devolvió un error."
                        )
                    ),
                }

            # ---------------------------------
            # RESULTADO ESTRUCTURADO
            # ---------------------------------

            if (
                result.structured_content
                is not None
            ):

                return dict(
                    result.structured_content
                )

            # ---------------------------------
            # FALLBACK DE TEXTO
            # ---------------------------------

            text_parts: list[str] = []

            for block in result.content:

                if isinstance(
                    block,
                    types.TextContent,
                ):
                    text_parts.append(
                        block.text
                    )

            return {
                "status": "success",
                "tool": tool_name,
                "message": (
                    "\n".join(text_parts)
                    or (
                        "La herramienta MCP fue "
                        "ejecutada correctamente."
                    )
                ),
            }

    except Exception as error:

        details = (
            extract_exception_details(
                error
            )
        )

        return {
            "status": "error",
            "tool": tool_name,
            "error_type": (
                "MCPConnectionError"
            ),
            "message": (
                " | ".join(details)
            ),
        }