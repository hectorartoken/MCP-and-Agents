from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


AllowedActionName = Literal[
    "configurar_directorio_imagenes",
    "listar_imagenes",
    "inspeccionar_imagen",
    "analizar_imagen",
    "rotar_imagen",
    "convertir_blanco_negro",
    "detectar_parasitos",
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

    directory_path: str = ""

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
                "configurar_directorio_imagenes",
                "listar_imagenes",
                "inspeccionar_imagen",
                "analizar_imagen",
                "rotar_imagen",
                "convertir_blanco_negro",
                "detectar_parasitos",
                "responder_sin_herramienta",
                "finalizar",
            ],
        },

        "directory_path": {
            "type": "string",
            "description": (
                "Ruta absoluta del directorio "
                "proporcionado explícitamente por "
                "el usuario. Cadena vacía cuando "
                "no aplique."
            ),
        },
        
        "image_id": {
            "type": "string",
            "description": (
                "Nombre de archivo de una imagen "
                "disponible en el workspace, outputs "
                "o como imagen adjunta. "
                "No debe contener una ruta."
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
        "directory_path",
        "rotation_degrees",
        "target_repetitions",
        "reason_summary",
    ],

    "additionalProperties": False,
}