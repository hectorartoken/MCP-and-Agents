from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


AllowedActionName = Literal[
    "inspeccionar_imagen",
    "analizar_imagen",
    "rotar_imagen",
    "convertir_blanco_negro",
    "responder_sin_herramienta",
    "finalizar",
]


class AgentAction(BaseModel):
    """
    Contrato común para las acciones seleccionadas
    por cualquier implementación del agente.
    """

    tool_name: AllowedActionName

    image_id: str = ""

    rotation_degrees: int = 0

    target_repetitions: int = Field(
        default=1,
        ge=1,
    )

    reason_summary: str


ACTION_SCHEMA: dict[str, Any] = {
    "type": "object",

    "properties": {
        "tool_name": {
            "type": "string",
            "enum": [
                "inspeccionar_imagen",
                "analizar_imagen",
                "rotar_imagen",
                "convertir_blanco_negro",
                "responder_sin_herramienta",
                "finalizar",
            ],
        },

        "image_id": {
            "type": "string",
            "description": (
                "Identificador de la imagen dentro "
                "de uploads/ u outputs/. "
                "Cadena vacía cuando no aplique."
            ),
        },

        "rotation_degrees": {
            "type": "integer",
            "description": (
                "Grados de rotación en sentido horario. "
                "Usa 0 cuando no aplique."
            ),
        },

        "target_repetitions": {
            "type": "integer",
            "minimum": 1,
            "description": (
                "Número TOTAL de veces que el usuario "
                "solicitó ejecutar la acción. "
                "Usa 1 si no pidió repeticiones."
            ),
        },

        "reason_summary": {
            "type": "string",
            "description": (
                "Justificación breve de la acción "
                "seleccionada. No incluir razonamiento "
                "interno detallado."
            ),
        },
    },

    "required": [
        "tool_name",
        "image_id",
        "rotation_degrees",
        "target_repetitions",
        "reason_summary",
    ],

    "additionalProperties": False,
}