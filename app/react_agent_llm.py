from __future__ import annotations

import json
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
    Acción seleccionada por el LLM.

    El LLM decide qué acción ejecutar.
    Python valida los argumentos antes de ejecutar la tool.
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
            "description": (
                "Justificación breve de la acción seleccionada. "
                "No incluyas razonamiento interno detallado."
            ),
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
    """
    Construye la entrada para la fase Reason/Action del agente.

    Todas las peticiones llegan al LLM. No existe un router por palabras clave.
    """
    return f"""
Solicitud del usuario:
{user_input}

Imagen actualmente disponible:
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
- Si el usuario no especifica grados, usa 90.

convertir_blanco_negro
- Convierte una imagen a escala de grises y la guarda en outputs/.
- Requiere image_id.

responder_sin_herramienta
- Úsala cuando la solicitud no necesite una tool.
- Úsala cuando una operación requiera imagen y no exista una imagen disponible.

Selecciona exactamente una acción.

Reglas:
- Toda decisión debe basarse en la solicitud del usuario y el contexto disponible.
- Nunca inventes un image_id.
- Si existe una imagen actual y el usuario se refiere a "esta imagen",
  "la imagen", "esa imagen" o expresiones equivalentes, usa ese image_id.
- Si el usuario escribe explícitamente un nombre de imagen válido, puedes usarlo.
- Si no hay una imagen disponible y una tool la requiere,
  selecciona responder_sin_herramienta.
- Para tools distintas de rotar_imagen usa rotation_degrees = 0.
- Devuelve únicamente la salida estructurada solicitada.
"""


def choose_action(
    llm: LLMClient,
    user_input: str,
    current_image_id: str = "",
) -> tuple[AgentAction, dict[str, Any]]:
    """
    Fase Reason/Action.

    El LLM analiza la solicitud y selecciona exactamente una acción
    mediante salida JSON estructurada.
    """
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
    """
    Valida la acción seleccionada por el LLM.

    Esta validación no decide la intención del usuario. Solo impide
    ejecutar argumentos inválidos o rutas arbitrarias.
    """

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
                "La herramienta seleccionada requiere una imagen, "
                "pero no se proporcionó un image_id."
            ),
        )

    if "/" in image_id or "\\" in image_id or ".." in image_id:
        return AgentAction(
            tool_name="responder_sin_herramienta",
            image_id="",
            rotation_degrees=0,
            reason_summary=(
                "El image_id seleccionado no es válido. "
                "Solo se permiten identificadores de imágenes."
            ),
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
    """
    Fase Act.

    Ejecuta únicamente la acción validada.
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
        "status": "no_tool_used",
        "tool": "responder_sin_herramienta",
        "message": action.reason_summary,
    }


def build_final_prompt(
    user_input: str,
    action: AgentAction,
    observation: dict[str, Any],
) -> str:
    """
    Construye la entrada para la fase de respuesta posterior a Observe.
    """

    return f"""
Solicitud original del usuario:
{user_input}

Acción seleccionada:
{action.model_dump_json(indent=2)}

Observación:
{json.dumps(observation, indent=2, ensure_ascii=False)}

Genera la respuesta final para el usuario.

Reglas:
- Si se ejecutó una tool, usa la observación y no inventes resultados.
- Si la tool devolvió error, explica el error de forma clara.
- Si la acción fue responder_sin_herramienta, responde directamente
  a la solicitud original cuando sea posible.
- Sé breve, claro y útil.
"""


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
    Ejecuta un ciclo ReAct básico de un solo paso:

    1. Reason/Action: el LLM interpreta la petición y selecciona una acción.
    2. Validation: Python valida únicamente los argumentos.
    3. Act: se ejecuta la tool seleccionada.
    4. Observe: se captura la respuesta estructurada de la tool.
    5. Final Answer: el LLM recibe la observación y redacta la respuesta.

    No existe router híbrido ni selección por palabras clave.
    """

    request_id = str(uuid.uuid4())
    started_at = now_iso()
    total_start = time.perf_counter()

    action_metadata: dict[str, Any] = {}
    final_answer_metadata: dict[str, Any] = {}
    validation_status = "success"
    validation_message = ""
    llm_calls = 0

    # ------------------------------------------------------------
    # REASON / ACTION: siempre lo decide el LLM
    # ------------------------------------------------------------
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
                "por la validación de argumentos."
            )

    except ValidationError as error:
        selection_failed = True
        action = AgentAction(
            tool_name="responder_sin_herramienta",
            image_id="",
            rotation_degrees=0,
            reason_summary="La salida del LLM no cumplió el esquema esperado.",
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

    # ------------------------------------------------------------
    # ACT / OBSERVE
    # ------------------------------------------------------------
    if not selection_failed:
        tool_start = time.perf_counter()
        observation = execute_action(action)
        tool_execution_time_ms = round(
            (time.perf_counter() - tool_start) * 1000,
            3,
        )

    # ------------------------------------------------------------
    # FINAL ANSWER: segundo paso del LLM
    # ------------------------------------------------------------
    if selection_failed:
        final_answer = (
            "No fue posible completar la solicitud porque falló "
            "la selección de la acción mediante el modelo de lenguaje."
        )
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
                "La acción fue procesada, pero no fue posible generar "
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

    # ------------------------------------------------------------
    # MÉTRICAS
    # ------------------------------------------------------------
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
        "decision": {
            "strategy": "llm",
            "llm_calls": llm_calls,
            "action_selection_time_ms": action_metadata.get(
                "elapsed_ms",
                0.0,
            ),
        },
        "react_trace": {
            "reason_action": {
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
        "decision_strategy": "llm",
        "llm_calls": llm_calls,
        "selected_tool": action.tool_name,
        "status": observation.get("status"),
        "error_type": observation.get("error_type"),
        "total_time_ms": total_time_ms,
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
        "decision": run_detail["decision"],
        "action": action.model_dump(),
        "observation": observation,
        "metrics": run_detail["metrics"],
        "final_answer": final_answer,
        "log_path": str(detail_path),
    }


def main() -> None:
    print("=== Agente ReAct de imágenes (LLM-only) ===")
    print("Usa /imagen nombre.png para seleccionar una imagen.")
    print("Todas las peticiones se interpretan mediante el LLM.")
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
