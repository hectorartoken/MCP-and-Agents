"""
Registro central de herramientas expuestas por el servidor MCP.

Este módulo define qué funciones del proyecto son públicas
a través de Model Context Protocol.

La lógica real de procesamiento NO vive aquí.
Las funciones continúan implementándose en app/tools/.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from mcp.server import MCPServer

from app.tools.image_tools import (
    analizar_imagen,
    convertir_blanco_negro,
    inspeccionar_imagen,
    rotar_imagen,
)


ToolFunction = Callable[..., Any]


@dataclass(frozen=True)
class MCPToolDefinition:
    """
    Describe una herramienta que será publicada
    por el servidor MCP.

    function:
        Función Python que ejecuta la operación.

    name:
        Nombre público que verá el cliente MCP.

    title:
        Nombre legible para interfaces y documentación.

    description:
        Descripción enviada al cliente y al agente.
    """

    function: ToolFunction
    name: str
    title: str
    description: str


# =========================================================
# HERRAMIENTAS BÁSICAS DE IMAGEN
# =========================================================

BASIC_IMAGE_TOOLS: tuple[
    MCPToolDefinition,
    ...,
] = (
    MCPToolDefinition(
        function=inspeccionar_imagen,
        name="inspeccionar_imagen",
        title="Inspeccionar imagen",
        description=(
            "Obtiene dimensiones, formato, modo, tamaño "
            "de archivo y SHA-256 de una imagen."
        ),
    ),

    MCPToolDefinition(
        function=analizar_imagen,
        name="analizar_imagen",
        title="Analizar imagen",
        description=(
            "Calcula estadísticas básicas de brillo, "
            "intensidad y canales RGB de una imagen."
        ),
    ),

    MCPToolDefinition(
        function=rotar_imagen,
        name="rotar_imagen",
        title="Rotar imagen",
        description=(
            "Rota una imagen en sentido horario y guarda "
            "el resultado como una nueva imagen."
        ),
    ),

    MCPToolDefinition(
        function=convertir_blanco_negro,
        name="convertir_blanco_negro",
        title="Convertir imagen a escala de grises",
        description=(
            "Convierte una imagen a escala de grises "
            "y guarda el resultado como una nueva imagen."
        ),
    ),
)


# =========================================================
# HERRAMIENTAS DE VISIÓN COMPUTACIONAL
# =========================================================
#
# En el futuro aquí podremos registrar:
#
# detectar_parasito
# segmentar_parasito
# contar_parasitos
#
# Por ahora permanece vacío.
# =========================================================

COMPUTER_VISION_TOOLS: tuple[
    MCPToolDefinition,
    ...,
] = ()


# =========================================================
# REGISTRO COMPLETO
# =========================================================

MCP_TOOLS: tuple[
    MCPToolDefinition,
    ...,
] = (
    *BASIC_IMAGE_TOOLS,
    *COMPUTER_VISION_TOOLS,
)


def register_mcp_tools(
    server: MCPServer,
) -> None:
    """
    Registra todas las herramientas públicas
    en una instancia MCPServer.

    El servidor no necesita conocer la
    implementación interna de cada tool.
    """

    for tool in MCP_TOOLS:

        server.add_tool(
            tool.function,
            name=tool.name,
            title=tool.title,
            description=tool.description,
        )