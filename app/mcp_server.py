from __future__ import annotations

from typing import Any

from mcp.server import MCPServer

from app.tools.image_tools import (
    analizar_imagen as analizar_imagen_local,
    inspeccionar_imagen as inspeccionar_imagen_local,
)


mcp = MCPServer(
    "Trypanosoma Image Analysis MCP"
)


@mcp.tool()
def inspeccionar_imagen(
    image_id: str,
) -> dict[str, Any]:
    """
    Obtiene información básica de una imagen.

    Devuelve dimensiones, formato, modo, tamaño
    y hash SHA-256.
    """

    return inspeccionar_imagen_local(
        image_id=image_id
    )


@mcp.tool()
def analizar_imagen(
    image_id: str,
) -> dict[str, Any]:
    """
    Realiza un análisis estadístico básico de una imagen.

    Calcula información relacionada con brillo
    y canales RGB.
    """

    return analizar_imagen_local(
        image_id=image_id
    )


if __name__ == "__main__":
    mcp.run()