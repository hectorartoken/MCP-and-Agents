from __future__ import annotations

from typing import Any

from mcp.server import MCPServer

from app.tools.image_tools import (
    analizar_imagen as analizar_imagen_local,
    convertir_blanco_negro as convertir_blanco_negro_local,
    inspeccionar_imagen as inspeccionar_imagen_local,
    rotar_imagen as rotar_imagen_local,
)


mcp = MCPServer("Trypanosoma Image Analysis MCP")


@mcp.tool()
def inspeccionar_imagen(image_id: str) -> dict[str, Any]:
    """Obtiene dimensiones, formato, modo, tamaño y SHA-256."""
    return inspeccionar_imagen_local(image_id=image_id)


@mcp.tool()
def analizar_imagen(image_id: str) -> dict[str, Any]:
    """Calcula estadísticas básicas de brillo e información RGB."""
    return analizar_imagen_local(image_id=image_id)


@mcp.tool()
def rotar_imagen(
    image_id: str,
    rotation_degrees: int = 90,
) -> dict[str, Any]:
    """Rota una imagen y guarda el resultado en outputs/."""
    return rotar_imagen_local(
        image_id=image_id,
        rotation_degrees=rotation_degrees,
    )


@mcp.tool()
def convertir_blanco_negro(image_id: str) -> dict[str, Any]:
    """Convierte una imagen a escala de grises y la guarda en outputs/."""
    return convertir_blanco_negro_local(image_id=image_id)


if __name__ == "__main__":
    mcp.run()
