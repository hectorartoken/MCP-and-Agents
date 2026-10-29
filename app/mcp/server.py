"""
Servidor MCP del proyecto.

Su responsabilidad es exclusivamente:

1. crear la instancia MCPServer;
2. registrar las herramientas disponibles;
3. iniciar el transporte cuando se ejecuta directamente.
"""

from __future__ import annotations

from mcp.server import MCPServer

from app.mcp.registry import (
    register_mcp_tools,
)

from app.mcp.config import (
    MCP_HOST,
    MCP_PORT,
)


SERVER_NAME = (
    "MCP tools CV"
)

SERVER_TITLE = (
    "Analisis de imágenes"
)

SERVER_DESCRIPTION = (
    "Servidor MCP para exponer herramientas "
    "de procesamiento y visión computacional "
    "aplicadas a imágenes microscópicas."
)

SERVER_INSTRUCTIONS = """
Este servidor proporciona herramientas para trabajar
con imágenes mediante un identificador image_id.

Las herramientas pueden inspeccionar, analizar y
transformar imágenes.

Las transformaciones pueden generar output_image_id.
Cuando una herramienta devuelva output_image_id,
ese identificador puede utilizarse como entrada de
una operación posterior.

El servidor está diseñado para incorporar posteriormente
herramientas de visión computacional para detección,
segmentación y conteo de Trypanosoma cruzi.
""".strip()


mcp = MCPServer(
    name=SERVER_NAME,
    title=SERVER_TITLE,
    description=SERVER_DESCRIPTION,
    instructions=SERVER_INSTRUCTIONS,
    version="0.1.0",
)


register_mcp_tools(
    mcp
)


if __name__ == "__main__":
    mcp.run(
        transport="streamable-http",
        host=MCP_HOST,
        port=MCP_PORT,
        stateless_http=True,
        json_response=True,
    )