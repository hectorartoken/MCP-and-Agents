from __future__ import annotations

import json
import re
import time
import uuid
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ValidationError

from app.agent_logger import append_summary_log, now_iso, save_run_detail
from app.llm_client import LLMClient
from app.tools.image_tools import (
    analizar_imagen,
    convertir_blanco_negro,
    inspeccionar_imagen,
    rotar_imagen,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROMPTS_DIR = PROJECT_ROOT / "prompts"


AllowedToolName = Literal[
    "inspeccionar_imagen",
    "analizar_imagen",
    "rotar_imagen",
    "convertir_blanco_negro",
    "responder_sin_herramienta",
]


class AgentAction(BaseModel):
    """
    Acción propuesta por el router o por el LLM.

    El LLM propone acciones; Python valida y ejecuta.
    """

    tool_name: AllowedToolName
    image_id: str = ""
    rotation_degrees: int = 0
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
            ],
        },
        "image_id": {
            "type": "string",
            "description": (
                "Identificador de la imagen dentro de uploads/ u outputs/. "
                "Cadena vacía si no aplica."
            ),
        },
        "rotation_degrees": {
            "type": "integer",
            "description": (
                "Grados de rotación en sentido horario. "
                "Usa 0 cuando no aplique. Si se solicita rotar sin grados, usa 90."
            ),
        },
        "reason_summary": {
            "type": "string",
            "description": "Justificación breve de la herramienta seleccionada.",
        },
    },
    "required": [
        "tool_name",
        "image_id",
        "rotation_degrees",
        "reason_summary",
    ],
    "additionalProperties": False,
}


def load_prompt(filename: str) -> str:
    path = PROMPTS_DIR / filename

    if not path.exists():
        raise FileNotFoundError(f"No existe el prompt: {path}")

    return path.read_text(encoding="utf-8")


def build_action_prompt(
    user_input: str,
    current_image_id: str = "",
) -> str:
    return f"""
Solicitud del usuario:
{user_input}

Imagen disponible:
{current_image_id}

Herramientas disponibles:

inspeccionar_imagen
- Obtiene dimensiones, formato, tamaño, modo y metadatos.
- Requiere image_id.

analizar_imagen
- Calcula estadísticas básicas de brillo, intensidad y canales RGB.
- Requiere image_id.

rotar_imagen
- Rota una imagen y guarda una nueva imagen en outputs/.
- Requiere image_id.
- rotation_degrees usa grados horarios.
- Si no se especifican grados, usa 90.

convertir_blanco_negro
- Convierte una imagen a escala de grises y la guarda en outputs/.
- Requiere image_id.

responder_sin_herramienta
- Utilizar cuando la solicitud no necesite procesar una imagen
  o cuando falte una imagen requerida.

Selecciona exactamente una herramienta.

Reglas:
- Nunca inventes un image_id.
- Usa la imagen proporcionada si existe.
- Si no hay una imagen y la herramienta la requiere,
  selecciona responder_sin_herramienta.
- Para herramientas distintas de rotar_imagen usa rotation_degrees = 0.
"""


def choose_action(
    llm: LLMClient,
    user_input: str,
    current_image_id: str = "",
) -> tuple[AgentAction, dict[str, Any]]:
    system_prompt = load_prompt("react_system_prompt.txt")
    user_prompt = build_action_prompt(
        user_input=user_input,
        current_image_id=current_image_id,
    )

    llm_result = llm.generate_json(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        schema_name="agent_action",
        schema=ACTION_SCHEMA,
    )

    raw_action = json.loads(llm_result.output)
    action = AgentAction.model_validate(raw_action)

    metadata = {
        "response_id": llm_result.response_id,
        "model": llm_result.model,
        "elapsed_ms": llm_result.elapsed_ms,
        "usage": llm_result.usage,
    }

    return action, metadata


def validate_tool_arguments(action: AgentAction) -> AgentAction:
    """Valida la acción antes de ejecutar una herramienta de imagen."""

    if action.tool_name == "responder_sin_herramienta":
        return AgentAction(
            tool_name="responder_sin_herramienta",
            image_id="",
            rotation_degrees=0,
            reason_summary=action.reason_summary,
        )

    image_id = action.image_id.strip()

    if image_id == "":
        return AgentAction(
            tool_name="responder_sin_herramienta",
            image_id="",
            rotation_degrees=0,
            reason_summary=(
                "La herramienta requiere una imagen, "
                "pero no se proporcionó un image_id."
            ),
        )

    if "/" in image_id or "\\" in image_id or ".." in image_id:
        return AgentAction(
            tool_name="responder_sin_herramienta",
            image_id="",
            rotation_degrees=0,
            reason_summary="El image_id proporcionado no es válido.",
        )

    if action.tool_name == "rotar_imagen":
        degrees = int(action.rotation_degrees) % 360
        if degrees == 0:
            degrees = 90

        return AgentAction(
            tool_name="rotar_imagen",
            image_id=image_id,
            rotation_degrees=degrees,
            reason_summary=action.reason_summary,
        )

    return AgentAction(
        tool_name=action.tool_name,
        image_id=image_id,
        rotation_degrees=0,
        reason_summary=action.reason_summary,
    )


def execute_action(action: AgentAction) -> dict[str, Any]:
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
        "status": "no_tool_used",
        "tool": "responder_sin_herramienta",
        "message": action.reason_summary,
    }


def build_final_prompt(
    user_input: str,
    action: AgentAction,
    observation: dict[str, Any],
) -> str:
    return f"""
Solicitud original del usuario:
{user_input}

Acción seleccionada por el agente:
{action.model_dump_json(indent=2)}

Observación obtenida desde la herramienta:
{json.dumps(observation, indent=2, ensure_ascii=False)}

Redacta una respuesta final para el usuario.
"""


def extract_image_id_from_text(user_input: str) -> str:
    """
    Extrae un nombre de imagen escrito directamente en la petición.
    """
    pattern = r"(?i)\b([\w.-]+\.(?:jpg|jpeg|png|bmp|tif|tiff))\b"
    match = re.search(pattern, user_input)

    if match:
        return match.group(1)

    return ""


def extract_rotation_degrees_from_text(user_input: str) -> int:
    """
    Extrae grados indicados explícitamente.

    Si no se especifican, devuelve 90 grados.
    """
    match = re.search(
        r"(-?\d{1,3})\s*(?:grados|grado|°)",
        user_input.lower(),
    )

    if not match:
        return 90

    degrees = int(match.group(1)) % 360

    if degrees == 0:
        return 90

    return degrees


def is_potentially_dangerous_request(user_input: str) -> bool:
    """Detecta rutas arbitrarias o intentos básicos de path traversal."""
    text = user_input.strip()

    dangerous_patterns = [
        "../",
        "..\\",
        "/etc/",
        "C:\\",
        "C:/",
        "\\Users\\",
        "/Users/",
    ]

    return any(pattern in text for pattern in dangerous_patterns)


def _missing_image_action(operation: str) -> tuple[AgentAction, str]:
    return AgentAction(
        tool_name="responder_sin_herramienta",
        image_id="",
        rotation_degrees=0,
        reason_summary=(
            f"La solicitud requiere una imagen para {operation}, "
            "pero no hay ninguna imagen disponible."
        ),
    ), "python_router_missing_image"


def try_python_router(
    user_input: str,
    current_image_id: str = "",
) -> tuple[AgentAction | None, str]:
    """
    Router híbrido.

    Python resuelve peticiones claras y seguras.
    El LLM se reserva para solicitudes ambiguas.
    """
    text = user_input.lower().strip()

    if text == "":
        return None, "llm_fallback_empty_input"

    if is_potentially_dangerous_request(user_input):
        return AgentAction(
            tool_name="responder_sin_herramienta",
            image_id="",
            rotation_degrees=0,
            reason_summary=(
                "La solicitud contiene una ruta no permitida. "
                "Solo se aceptan identificadores de imágenes."
            ),
        ), "python_router_security_block"

    explicit_image_id = extract_image_id_from_text(user_input)
    image_id = explicit_image_id or current_image_id.strip()

    # Rotación se evalúa antes del análisis para evitar ambigüedad.
    rotate_keywords = [
        "rota",
        "rotar",
        "gira",
        "girar",
        "rotación",
        "rotacion",
    ]

    if any(keyword in text for keyword in rotate_keywords):
        if image_id == "":
            return _missing_image_action("rotarla")

        return AgentAction(
            tool_name="rotar_imagen",
            image_id=image_id,
            rotation_degrees=extract_rotation_degrees_from_text(user_input),
            reason_summary=(
                "Python detectó una solicitud clara para rotar una imagen."
            ),
        ), "python_router_clear_task"

    bw_keywords = [
        "blanco y negro",
        "blanco negro",
        "escala de grises",
        "escala de gris",
        "grayscale",
    ]

    if any(keyword in text for keyword in bw_keywords):
        if image_id == "":
            return _missing_image_action("convertirla a blanco y negro")

        return AgentAction(
            tool_name="convertir_blanco_negro",
            image_id=image_id,
            rotation_degrees=0,
            reason_summary=(
                "Python detectó una solicitud clara para convertir "
                "la imagen a blanco y negro."
            ),
        ), "python_router_clear_task"

    inspection_keywords = [
        "dimensiones",
        "dimension",
        "resolución",
        "resolucion",
        "tamaño",
        "tamano",
        "formato",
        "metadatos",
        "ancho",
        "alto",
        "modo",
        "hash",
        "sha256",
        "inspecciona",
        "inspeccionar",
    ]

    if any(keyword in text for keyword in inspection_keywords):
        if image_id == "":
            return _missing_image_action("inspeccionarla")

        return AgentAction(
            tool_name="inspeccionar_imagen",
            image_id=image_id,
            rotation_degrees=0,
            reason_summary=(
                "Python detectó una solicitud clara de inspección de imagen."
            ),
        ), "python_router_clear_task"

    analysis_keywords = [
        "analiza",
        "analizar",
        "análisis",
        "analisis",
        "brillo",
        "intensidad",
        "rgb",
        "canales",
        "canal rojo",
        "canal verde",
        "canal azul",
        "estadísticas",
        "estadisticas",
    ]

    if any(keyword in text for keyword in analysis_keywords):
        if image_id == "":
            return _missing_image_action("analizarla")

        return AgentAction(
            tool_name="analizar_imagen",
            image_id=image_id,
            rotation_degrees=0,
            reason_summary=(
                "Python detectó una solicitud clara de análisis estadístico "
                "de imagen."
            ),
        ), "python_router_clear_task"

    conceptual_keywords = [
        "qué es",
        "que es",
        "explícame",
        "explicame",
        "cómo funciona",
        "como funciona",
        "define",
        "diferencia entre",
    ]

    if any(keyword in text for keyword in conceptual_keywords):
        return AgentAction(
            tool_name="responder_sin_herramienta",
            image_id="",
            rotation_degrees=0,
            reason_summary=(
                "Python detectó una consulta conceptual "
                "que no requiere herramientas."
            ),
        ), "python_router_conceptual_task"

    return None, "llm_fallback_ambiguous_task"


def build_python_final_answer(
    action: AgentAction,
    observation: dict[str, Any],
) -> str:
    status = observation.get("status")

    if status == "success":
        if action.tool_name == "inspeccionar_imagen":
            return (
                f"Imagen: {observation.get('image_id')}\n"
                f"Dimensiones: {observation.get('width')} x "
                f"{observation.get('height')} píxeles\n"
                f"Formato: {observation.get('format')}\n"
                f"Modo: {observation.get('mode')}\n"
                f"Tamaño: {observation.get('file_size_bytes')} bytes\n"
                f"SHA-256: {observation.get('sha256')}"
            )

        if action.tool_name == "analizar_imagen":
            brightness = observation.get("brightness", {})
            channels = observation.get("channels", {})

            return (
                f"Análisis de {observation.get('image_id')}:\n\n"
                f"Brillo promedio: {brightness.get('mean')}\n"
                f"Desviación de brillo: {brightness.get('std')}\n\n"
                f"Promedio RGB:\n"
                f"- Rojo: {channels.get('red_mean')}\n"
                f"- Verde: {channels.get('green_mean')}\n"
                f"- Azul: {channels.get('blue_mean')}"
            )

        if action.tool_name == "rotar_imagen":
            return (
                f"La imagen {observation.get('input_image_id')} fue rotada "
                f"{observation.get('rotation_degrees')} grados en sentido horario.\n"
                f"Resultado guardado en: {observation.get('output_path')}\n"
                f"Nueva imagen: {observation.get('output_image_id')}"
            )

        if action.tool_name == "convertir_blanco_negro":
            return (
                f"La imagen {observation.get('input_image_id')} fue convertida "
                "a escala de grises.\n"
                f"Resultado guardado en: {observation.get('output_path')}\n"
                f"Nueva imagen: {observation.get('output_image_id')}"
            )

    if action.tool_name == "responder_sin_herramienta":
        return action.reason_summary

    return (
        "No se pudo completar la solicitud.\n\n"
        f"Detalle: {observation.get('message', 'Error no especificado.')}"
    )


def _zero_usage() -> dict[str, int]:
    return {
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "cached_tokens": 0,
        "reasoning_tokens": 0,
    }


def run_agent(
    user_input: str,
    current_image_id: str = "",
) -> dict[str, Any]:
    """
    Ejecuta el agente ReAct híbrido.

    - Tarea clara: Python decide, ejecuta y responde sin LLM.
    - Tarea conceptual: LLM responde sin tool.
    - Tarea ambigua: LLM selecciona la tool y redacta la respuesta.
    """
    request_id = str(uuid.uuid4())
    started_at = now_iso()
    total_start = time.perf_counter()

    action_metadata: dict[str, Any] = {}
    final_answer_metadata: dict[str, Any] = {}
    validation_status = "success"
    validation_message = ""

    routing_start = time.perf_counter()
    routed_action, routing_strategy = try_python_router(
        user_input=user_input,
        current_image_id=current_image_id,
    )
    routing_time_ms = round((time.perf_counter() - routing_start) * 1000, 3)

    llm_calls = 0

    if (
        routed_action is not None
        and routing_strategy == "python_router_clear_task"
    ):
        action = validate_tool_arguments(routed_action)

        tool_start = time.perf_counter()
        observation = execute_action(action)
        tool_execution_time_ms = round(
            (time.perf_counter() - tool_start) * 1000,
            3,
        )

        final_start = time.perf_counter()
        final_answer = build_python_final_answer(action, observation)
        final_answer_time_ms = round(
            (time.perf_counter() - final_start) * 1000,
            3,
        )

    elif (
        routed_action is not None
        and routing_strategy in {
            "python_router_missing_image",
            "python_router_security_block",
        }
    ):
        action = routed_action
        observation = {
            "status": "no_tool_used",
            "tool": "responder_sin_herramienta",
            "message": action.reason_summary,
        }
        tool_execution_time_ms = 0.0

        final_start = time.perf_counter()
        final_answer = build_python_final_answer(action, observation)
        final_answer_time_ms = round(
            (time.perf_counter() - final_start) * 1000,
            3,
        )

    elif (
        routed_action is not None
        and routing_strategy == "python_router_conceptual_task"
    ):
        action = routed_action
        observation = {
            "status": "no_tool_used",
            "tool": "responder_sin_herramienta",
            "message": (
                "La solicitud es conceptual y no requiere ejecutar herramientas."
            ),
        }
        tool_execution_time_ms = 0.0

        final_system_prompt = load_prompt("final_answer_prompt.txt")
        final_user_prompt = f"""
Solicitud original del usuario:
{user_input}

No se ejecutó ninguna herramienta porque la solicitud es conceptual.

Redacta una respuesta clara, breve y útil para el usuario.
"""

        try:
            llm = LLMClient()
            final_llm_result = llm.generate_text(
                system_prompt=final_system_prompt,
                user_prompt=final_user_prompt,
            )
            llm_calls += 1
            final_answer = final_llm_result.output
            final_answer_time_ms = final_llm_result.elapsed_ms
            final_answer_metadata = {
                "response_id": final_llm_result.response_id,
                "model": final_llm_result.model,
                "elapsed_ms": final_llm_result.elapsed_ms,
                "usage": final_llm_result.usage,
            }
        except Exception as error:
            final_answer = (
                "La solicitud es conceptual, pero no fue posible generar "
                "una respuesta con el modelo de lenguaje."
            )
            final_answer_time_ms = 0.0
            final_answer_metadata = {
                "status": "error",
                "error_type": type(error).__name__,
                "message": str(error),
                "elapsed_ms": 0.0,
                "usage": _zero_usage(),
            }

    else:
        selection_failed = False
        try:
            llm = LLMClient()
            action, action_metadata = choose_action(
                llm=llm,
                user_input=user_input,
                current_image_id=current_image_id,
            )
            llm_calls += 1

            original_action = action.model_dump()
            action = validate_tool_arguments(action)
            validated_action = action.model_dump()

            if original_action != validated_action:
                validation_status = "modified"
                validation_message = (
                    "La acción propuesta por el LLM fue modificada "
                    "por validación de seguridad."
                )

        except ValidationError as error:
            selection_failed = True
            action = AgentAction(
                tool_name="responder_sin_herramienta",
                image_id="",
                rotation_degrees=0,
                reason_summary=(
                    "La salida del LLM no cumplió el esquema esperado."
                ),
            )
            observation = {
                "status": "error",
                "tool": "choose_action",
                "error_type": "ValidationError",
                "message": str(error),
            }
            validation_status = "error"
            validation_message = str(error)
            tool_execution_time_ms = 0.0

        except Exception as error:
            selection_failed = True
            action = AgentAction(
                tool_name="responder_sin_herramienta",
                image_id="",
                rotation_degrees=0,
                reason_summary=(
                    "No fue posible seleccionar una acción usando el LLM."
                ),
            )
            observation = {
                "status": "error",
                "tool": "choose_action",
                "error_type": type(error).__name__,
                "message": str(error),
            }
            validation_status = "error"
            validation_message = str(error)
            tool_execution_time_ms = 0.0

        else:
            tool_start = time.perf_counter()
            observation = execute_action(action)
            tool_execution_time_ms = round(
                (time.perf_counter() - tool_start) * 1000,
                3,
            )

        if selection_failed:
            final_answer = build_python_final_answer(action, observation)
            final_answer_time_ms = 0.0
        else:
            final_system_prompt = load_prompt("final_answer_prompt.txt")
            final_user_prompt = build_final_prompt(
                user_input=user_input,
                action=action,
                observation=observation,
            )

            try:
                final_llm_result = llm.generate_text(
                    system_prompt=final_system_prompt,
                    user_prompt=final_user_prompt,
                )
                llm_calls += 1
                final_answer = final_llm_result.output
                final_answer_time_ms = final_llm_result.elapsed_ms
                final_answer_metadata = {
                    "response_id": final_llm_result.response_id,
                    "model": final_llm_result.model,
                    "elapsed_ms": final_llm_result.elapsed_ms,
                    "usage": final_llm_result.usage,
                }
            except Exception as error:
                final_answer = (
                    "Se ejecutó la acción, pero no fue posible generar "
                    "la respuesta final con el modelo de lenguaje."
                )
                final_answer_time_ms = 0.0
                final_answer_metadata = {
                    "status": "error",
                    "error_type": type(error).__name__,
                    "message": str(error),
                    "elapsed_ms": 0.0,
                    "usage": _zero_usage(),
                }

    total_time_ms = round((time.perf_counter() - total_start) * 1000, 3)
    ended_at = now_iso()

    action_usage = action_metadata.get("usage", {})
    final_usage = final_answer_metadata.get("usage", {})

    total_input_tokens = (
        action_usage.get("input_tokens", 0)
        + final_usage.get("input_tokens", 0)
    )
    total_output_tokens = (
        action_usage.get("output_tokens", 0)
        + final_usage.get("output_tokens", 0)
    )
    total_tokens = (
        action_usage.get("total_tokens", 0)
        + final_usage.get("total_tokens", 0)
    )
    total_cached_tokens = (
        action_usage.get("cached_tokens", 0)
        + final_usage.get("cached_tokens", 0)
    )
    total_reasoning_tokens = (
        action_usage.get("reasoning_tokens", 0)
        + final_usage.get("reasoning_tokens", 0)
    )

    output_image_id = observation.get("output_image_id")

    run_detail = {
        "request_id": request_id,
        "started_at": started_at,
        "ended_at": ended_at,
        "user_input": user_input,
        "routing": {
            "strategy": routing_strategy,
            "routing_time_ms": routing_time_ms,
            "llm_calls": llm_calls,
        },
        "react_trace": {
            "reason": {
                "selected_tool": action.tool_name,
                "image_id": action.image_id,
                "rotation_degrees": action.rotation_degrees,
                "reason_summary": action.reason_summary,
                "llm_metadata": action_metadata,
            },
            "validation": {
                "status": validation_status,
                "message": validation_message,
            },
            "act": {
                "tool_name": action.tool_name,
                "tool_execution_time_ms": tool_execution_time_ms,
            },
            "observe": observation,
            "final_answer": {
                "text": final_answer,
                "llm_metadata": final_answer_metadata,
            },
        },
        "metrics": {
            "total_time_ms": total_time_ms,
            "routing_time_ms": routing_time_ms,
            "action_selection_time_ms": action_metadata.get(
                "elapsed_ms",
                0.0,
            ),
            "tool_execution_time_ms": tool_execution_time_ms,
            "final_answer_time_ms": final_answer_time_ms,
            "llm_calls": llm_calls,
            "tokens": {
                "input_tokens": total_input_tokens,
                "output_tokens": total_output_tokens,
                "total_tokens": total_tokens,
                "cached_tokens": total_cached_tokens,
                "reasoning_tokens": total_reasoning_tokens,
            },
        },
    }

    detail_path = save_run_detail(request_id, run_detail)

    summary_log = {
        "request_id": request_id,
        "timestamp": started_at,
        "user_input": user_input,
        "image_id": action.image_id,
        "output_image_id": output_image_id,
        "rotation_degrees": action.rotation_degrees,
        "routing_strategy": routing_strategy,
        "llm_calls": llm_calls,
        "selected_tool": action.tool_name,
        "status": observation.get("status"),
        "error_type": observation.get("error_type"),
        "total_time_ms": total_time_ms,
        "routing_time_ms": routing_time_ms,
        "action_selection_time_ms": action_metadata.get(
            "elapsed_ms",
            0.0,
        ),
        "tool_execution_time_ms": tool_execution_time_ms,
        "final_answer_time_ms": final_answer_time_ms,
        "input_tokens": total_input_tokens,
        "output_tokens": total_output_tokens,
        "total_tokens": total_tokens,
        "cached_tokens": total_cached_tokens,
        "reasoning_tokens": total_reasoning_tokens,
        "detail_log_path": str(detail_path),
    }

    append_summary_log(summary_log)

    return {
        "request_id": request_id,
        "user_input": user_input,
        "routing": run_detail["routing"],
        "action": action.model_dump(),
        "observation": observation,
        "metrics": run_detail["metrics"],
        "final_answer": final_answer,
        "log_path": str(detail_path),
    }


def main() -> None:
    print("=== Agente ReAct de imágenes ===")
    print("Usa /imagen nombre.png para seleccionar una imagen.")
    print("Escribe 'salir' para terminar.")
    current_image_id = ""

    while True:
        user_input = input("Usuario: ").strip()

        if user_input.lower().startswith("/imagen "):
            current_image_id = user_input[8:].strip()
            print(f"Imagen actual: {current_image_id}")
            continue

        if user_input.lower() in {"salir", "exit", "quit"}:
            print("Agente finalizado.")
            break

        result = run_agent(
            user_input=user_input,
            current_image_id=current_image_id,
        )

        output_image_id = result["observation"].get("output_image_id")
        if output_image_id:
            current_image_id = output_image_id
            print(f"\nImagen actualizada: {current_image_id}")

        print("\n=== Traza ReAct resumida ===")
        print(
            json.dumps(
                {
                    "action": result["action"],
                    "observation": result["observation"],
                },
                indent=2,
                ensure_ascii=False,
            )
        )

        print("\n=== Respuesta final ===")
        print(result["final_answer"])

        print("\n=== Métricas ===")
        print(
            json.dumps(
                result["metrics"],
                indent=2,
                ensure_ascii=False,
            )
        )

        print("\nLog guardado en:")
        print(result["log_path"])
        print()


if __name__ == "__main__":
    main()
