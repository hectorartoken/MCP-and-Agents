"""Helpers de ejecución y seguimiento de herramientas del agente."""

from __future__ import annotations

from typing import Any

from app.agent_contracts import AgentAction
from app.tools.image_tools import (
    analizar_imagen,
    convertir_blanco_negro,
    inspeccionar_imagen,
    rotar_imagen,
)


TRANSFORMATION_TOOLS = {
    "rotar_imagen",
    "convertir_blanco_negro",
}


def execute_image_action(action: AgentAction) -> dict[str, Any]:
    """Despacha una acción validada hacia la image tool correspondiente.

    Esta función no interpreta lenguaje natural y no decide qué tool utilizar.
    Su única responsabilidad es ejecutar la acción ya seleccionada y validada.
    """

    if action.tool_name == "inspeccionar_imagen":
        return inspeccionar_imagen(image_id=action.image_id)

    if action.tool_name == "analizar_imagen":
        return analizar_imagen(image_id=action.image_id)

    if action.tool_name == "rotar_imagen":
        return rotar_imagen(
            image_id=action.image_id,
            rotation_degrees=action.rotation_degrees,
        )

    if action.tool_name == "convertir_blanco_negro":
        return convertir_blanco_negro(image_id=action.image_id)

    return {
        "status": "error",
        "tool": "execute_image_action",
        "error_type": "UnsupportedActionError",
        "message": f"La acción {action.tool_name!r} no debe ejecutarse como tool.",
    }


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
