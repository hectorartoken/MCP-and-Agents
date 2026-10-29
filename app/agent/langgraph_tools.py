"""Helpers de ejecución y seguimiento de herramientas del agente."""

from __future__ import annotations

from typing import Any

from app.agent.agent_contracts import AgentAction
from app.mcp.client import (
    call_tool,
)


TRANSFORMATION_TOOLS = {
    "rotar_imagen",
    "convertir_blanco_negro",
}

async def execute_mcp_action(
    action: AgentAction,
    workspace_dir: str = "",
) -> dict[str, Any]:
    """
    Ejecuta una AgentAction mediante el
    servidor MCP.

    LangGraph decide qué hacer.

    MCP decide cómo acceder y ejecutar
    la herramienta correspondiente.
    """

    arguments = build_mcp_arguments(
        action,
        workspace_dir,
    )

    return await call_tool(
        tool_name=action.tool_name,
        arguments=arguments,
    )

def build_mcp_arguments(
    action: AgentAction,
    workspace_dir: str = "",
) -> dict[str, Any]:
    """
    Traduce AgentAction al contrato MCP.

    El workspace se transmite explícitamente
    para que el servidor MCP permanezca stateless.
    """

    if (
        action.tool_name
        == "configurar_directorio_imagenes"
    ):
        return {
            "directory_path": (
                action.directory_path
            ),
        }

    if (
        action.tool_name
        == "listar_imagenes"
    ):
        return {
            "workspace_dir": (
                workspace_dir
            ),
        }

    if action.tool_name in {
        "inspeccionar_imagen",
        "analizar_imagen",
        "convertir_blanco_negro",
        "detectar_parasitos",
    }:
        return {
            "image_id": (
                action.image_id
            ),
            "workspace_dir": (
                workspace_dir
            ),
        }

    if (
        action.tool_name
        == "rotar_imagen"
    ):
        return {
            "image_id": (
                action.image_id
            ),
            "rotation_degrees": (
                action.rotation_degrees
            ),
            "workspace_dir": (
                workspace_dir
            ),
        }

    raise ValueError(
        "La acción "
        f"{action.tool_name!r} "
        "no corresponde a una "
        "herramienta MCP ejecutable."
    )


def count_successful_transformations(
    history: list[dict[str, Any]],
    tool_name: str,
    rotation_degrees: int = 0,
) -> int:
    """Cuenta ejecuciones exitosas de una transformación durante el turno."""

    count = 0

    for step in history:
        observation = step.get("observation")
        if not observation or observation.get("status") != "success":
            continue

        previous_action = step.get("action", {})
        if previous_action.get("tool_name") != tool_name:
            continue

        if tool_name == "rotar_imagen":
            if previous_action.get("rotation_degrees", 0) == rotation_degrees:
                count += 1
        elif tool_name == "convertir_blanco_negro":
            count += 1

    return count


def was_generated_in_current_run(
    history: list[dict[str, Any]],
    image_id: str,
) -> bool:
    """Indica si image_id fue generado por una tool en el turno actual."""

    if not image_id:
        return False

    for step in history:
        observation = step.get("observation")
        if not isinstance(observation, dict):
            continue

        if (
            observation.get("status") == "success"
            and observation.get("output_image_id") == image_id
        ):
            return True

    return False
