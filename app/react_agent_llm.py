from __future__ import annotations

import re
import json
from pathlib import Path
from typing import Any, Literal
import time
from unittest import result
import uuid

from pydantic import BaseModel, Field, ValidationError

from app.file_tools import (
    crear_archivo,
    editar_archivo,
    leer_archivo,
    listar_archivos,
)
from app.agent_logger import append_summary_log, now_iso, save_run_detail
from app.llm_client import LLMClient


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROMPTS_DIR = PROJECT_ROOT / "prompts"


AllowedToolName = Literal[
    "listar_archivos",
    "leer_archivo",
    "crear_archivo",
    "editar_archivo",
    "responder_sin_herramienta",
]


class AgentAction(BaseModel):
    """
    Acción elegida por el LLM.

    El LLM solo propone la acción.
    El código valida y ejecuta.
    """

    tool_name: AllowedToolName
    filename: str = ""
    content: str = ""
    reason_summary: str


ACTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "tool_name": {
            "type": "string",
            "enum": [
                "listar_archivos",
                "leer_archivo",
                "crear_archivo",
                "editar_archivo",
                "responder_sin_herramienta",
            ],
            "description": "Herramienta que debe usar el agente.",
        },
        "filename": {
            "type": "string",
            "description": "Nombre del archivo dentro de workspace. Usar cadena vacía si no aplica.",
        },
        "content": {
            "type": "string",
            "description": "Contenido para crear o editar archivos. Usar cadena vacía si no aplica.",
        },
        "reason_summary": {
            "type": "string",
            "description": "Justificación breve de la acción elegida.",
        },
    },
    "required": [
        "tool_name",
        "filename",
        "content",
        "reason_summary",
    ],
    "additionalProperties": False,
}


def load_prompt(filename: str) -> str:
    path = PROMPTS_DIR / filename

    if not path.exists():
        raise FileNotFoundError(f"No existe el prompt: {path}")

    return path.read_text(encoding="utf-8")


def build_action_prompt(user_input: str) -> str:
    """
    Construye el prompt que pide al LLM seleccionar una acción.
    """

    return f"""
Solicitud del usuario:
{user_input}

Debes seleccionar exactamente una acción.

Herramientas disponibles:

1. listar_archivos
   Uso: cuando el usuario quiere ver qué archivos existen en workspace.
   Argumentos: {{}}

2. leer_archivo
   Uso: cuando el usuario quiere leer el contenido de un archivo.
   Argumentos: {{"filename": "nombre_del_archivo.txt"}}

3. crear_archivo
   Uso: cuando el usuario quiere crear un archivo nuevo.
   Argumentos: {{"filename": "nombre_del_archivo.txt", "content": "contenido"}}

4. editar_archivo
   Uso: cuando el usuario quiere reemplazar el contenido de un archivo existente.
   Argumentos: {{"filename": "nombre_del_archivo.txt", "content": "contenido"}}

5. responder_sin_herramienta
   Uso: cuando la solicitud es conceptual o no requiere modificar/leer archivos.
   Argumentos: {{}}

Reglas:
- No uses rutas absolutas.
- No uses ../
- Solo trabaja con archivos dentro de workspace.
- Si falta el nombre del archivo, usa responder_sin_herramienta.
- Si falta el contenido para crear o editar, usa responder_sin_herramienta.
- Devuelve solo la acción estructurada.
"""


def choose_action(llm: LLMClient, user_input: str) -> tuple[AgentAction, dict[str, Any]]:
    """
    Pide al LLM que seleccione una acción y devuelve:
    1. La acción validada.
    2. Metadatos de la llamada al LLM.
    """

    system_prompt = load_prompt("react_system_prompt.txt")
    user_prompt = build_action_prompt(user_input)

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
    Valida la acción antes de ejecutar una herramienta.
    """

    if action.tool_name == "listar_archivos":
        return AgentAction(
            tool_name="listar_archivos",
            filename="",
            content="",
            reason_summary=action.reason_summary,
        )

    if action.tool_name == "responder_sin_herramienta":
        return AgentAction(
            tool_name="responder_sin_herramienta",
            filename="",
            content="",
            reason_summary=action.reason_summary,
        )

    filename = action.filename.strip()

    if filename == "":
        return AgentAction(
            tool_name="responder_sin_herramienta",
            filename="",
            content="",
            reason_summary="Falta el nombre del archivo.",
        )

    if filename.startswith("/") or filename.startswith("\\") or ".." in filename:
        return AgentAction(
            tool_name="responder_sin_herramienta",
            filename="",
            content="",
            reason_summary="La ruta solicitada no es segura.",
        )

    if action.tool_name in {"crear_archivo", "editar_archivo"}:
        content = action.content

        if content.strip() == "":
            return AgentAction(
                tool_name="responder_sin_herramienta",
                filename="",
                content="",
                reason_summary="Falta el contenido para crear o editar el archivo.",
            )

    return action


def execute_action(action: AgentAction) -> dict[str, Any]:
    """
    Ejecuta la herramienta seleccionada.
    """

    if action.tool_name == "listar_archivos":
        return listar_archivos()

    if action.tool_name == "leer_archivo":
        return leer_archivo(filename=action.filename)

    if action.tool_name == "crear_archivo":
        return crear_archivo(
            filename=action.filename,
            content=action.content,
        )

    if action.tool_name == "editar_archivo":
        return editar_archivo(
            filename=action.filename,
            content=action.content,
        )

    return {
        "status": "no_tool_used",
        "tool": "responder_sin_herramienta",
        "message": "No se ejecutó ninguna herramienta.",
    }

def build_final_prompt(
    user_input: str,
    action: AgentAction,
    observation: dict[str, Any],
) -> str:
    """
    Construye el prompt final que se envía al LLM para redactar la respuesta.
    """

    return f"""
Solicitud original del usuario:
{user_input}

Acción seleccionada por el agente:
{action.model_dump_json(indent=2)}

Observación obtenida desde la herramienta:
{json.dumps(observation, indent=2, ensure_ascii=False)}

Redacta una respuesta final para el usuario.
"""

def extract_filename_from_text(user_input: str) -> str:
    """
    Extrae un nombre de archivo simple desde la instrucción del usuario.

    Soporta extensiones básicas para el prototipo:
    .txt, .md, .json, .csv
    """

    pattern = r"([A-Za-z0-9_\-]+\.(?:txt|md|json|csv))"
    match = re.search(pattern, user_input)

    if match:
        return match.group(1)

    return ""


def extract_content_from_text(user_input: str) -> str:
    """
    Extrae contenido usando marcadores simples.

    Ejemplos:
    - Crea archivo notas.txt con contenido: Hola mundo
    - Edita prueba.txt con texto: Nuevo contenido
    """

    markers = [
        "con contenido:",
        "contenido:",
        "con texto:",
        "texto:",
    ]

    lower_input = user_input.lower()

    for marker in markers:
        index = lower_input.find(marker)

        if index != -1:
            start = index + len(marker)
            return user_input[start:].strip()

    return ""


def is_potentially_dangerous_request(user_input: str) -> bool:
    """
    Detecta señales básicas de rutas inseguras.

    Esto no reemplaza la validación final, pero evita que el router
    ejecute directamente instrucciones riesgosas.
    """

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


def try_python_router(user_input: str) -> tuple[AgentAction | None, str]:
    """
    Intenta resolver la instrucción usando reglas simples de Python.

    Si la instrucción es clara, devuelve una AgentAction.
    Si no es clara, devuelve None para que el LLM decida.

    Retorna:
    - action o None
    - routing_strategy
    """

    text = user_input.lower().strip()

    if text == "":
        return None, "llm_fallback_empty_input"

    if is_potentially_dangerous_request(user_input):
        return AgentAction(
            tool_name="responder_sin_herramienta",
            filename="",
            content="",
            reason_summary="La instrucción contiene una ruta potencialmente insegura.",
        ), "python_router_security_block"

    filename = extract_filename_from_text(user_input)
    content = extract_content_from_text(user_input)

    # Caso 1: listar archivos
    list_keywords = [
        "lista",
        "listar",
        "muestra los archivos",
        "ver archivos",
        "qué archivos",
        "que archivos",
    ]

    if any(keyword in text for keyword in list_keywords):
        return AgentAction(
            tool_name="listar_archivos",
            filename="",
            content="",
            reason_summary="Python detectó una solicitud clara para listar archivos.",
        ), "python_router_clear_task"

    # Caso 2: leer archivo
    read_keywords = [
        "lee",
        "leer",
        "abre",
        "muestra el archivo",
        "muestra el contenido",
        "contenido de",
    ]

    if any(keyword in text for keyword in read_keywords) and filename:
        return AgentAction(
            tool_name="leer_archivo",
            filename=filename,
            content="",
            reason_summary="Python detectó una solicitud clara para leer un archivo.",
        ), "python_router_clear_task"

    # Caso 3: crear archivo
    create_keywords = [
        "crea",
        "crear",
        "genera",
        "nuevo archivo",
    ]

    if any(keyword in text for keyword in create_keywords) and filename and content:
        return AgentAction(
            tool_name="crear_archivo",
            filename=filename,
            content=content,
            reason_summary="Python detectó una solicitud clara para crear un archivo.",
        ), "python_router_clear_task"

    # Caso 4: editar archivo
    edit_keywords = [
        "edita",
        "editar",
        "modifica",
        "modificar",
        "actualiza",
        "actualizar",
        "reemplaza",
        "cambia",
    ]

    if any(keyword in text for keyword in edit_keywords) and filename and content:
        return AgentAction(
            tool_name="editar_archivo",
            filename=filename,
            content=content,
            reason_summary="Python detectó una solicitud clara para editar un archivo.",
        ), "python_router_clear_task"

    # Caso 5: solicitud conceptual clara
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
            filename="",
            content="",
            reason_summary="Python detectó una solicitud conceptual que no requiere herramientas.",
        ), "python_router_conceptual_task"

    return None, "llm_fallback_ambiguous_task"


def build_python_final_answer(
    action: AgentAction,
    observation: dict[str, Any],
) -> str:
    """
    Genera una respuesta final sin llamar al LLM.

    Se usa cuando Python pudo resolver una tarea clara.
    """

    status = observation.get("status")

    if status == "success":
        if action.tool_name == "listar_archivos":
            files = observation.get("files", [])

            if not files:
                return "La carpeta workspace no contiene archivos."

            files_text = "\n".join(f"- {file}" for file in files)

            return (
                "Estos son los archivos disponibles dentro de workspace:\n"
                f"{files_text}"
            )

        if action.tool_name == "leer_archivo":
            filename = observation.get("filename", action.filename)
            content = observation.get("content", "")

            return (
                f"Contenido del archivo {filename}:\n\n"
                f"{content}"
            )

        if action.tool_name in {"crear_archivo", "editar_archivo"}:
            return observation.get(
                "message",
                "La operación se completó correctamente.",
            )

    if observation.get("tool") == "responder_sin_herramienta":
        return observation.get(
            "message",
            "No se ejecutó ninguna herramienta.",
        )

    return (
        "No se pudo completar la solicitud.\n\n"
        f"Detalle: {observation.get('message', 'Error no especificado.')}"
    )

def run_agent(user_input: str) -> dict[str, Any]:
    """
    Ejecuta un agente ReAct híbrido.

    Rutas posibles:

    1. Tarea clara:
       Python selecciona herramienta, ejecuta y responde.
       No usa LLM.

    2. Tarea conceptual:
       Python evita selección de herramienta.
       Usa LLM solo para responder.

    3. Tarea ambigua:
       LLM selecciona acción.
       Python valida.
       Python ejecuta herramienta.
       LLM redacta respuesta final.
    """

    request_id = str(uuid.uuid4())
    started_at = now_iso()
    total_start = time.perf_counter()

    llm = LLMClient()

    action_metadata: dict[str, Any] = {}
    final_answer_metadata: dict[str, Any] = {}

    validation_status = "success"
    validation_message = ""

    routing_start = time.perf_counter()
    routed_action, routing_strategy = try_python_router(user_input)
    routing_time_ms = round((time.perf_counter() - routing_start) * 1000, 3)

    llm_calls = 0

    # ------------------------------------------------------------
    # RUTA 1: Python resolvió una tarea clara
    # ------------------------------------------------------------
    if routed_action is not None and routing_strategy == "python_router_clear_task":
        action = validate_tool_arguments(routed_action)

        tool_start = time.perf_counter()
        observation = execute_action(action)
        tool_execution_time_ms = round((time.perf_counter() - tool_start) * 1000, 3)

        final_start = time.perf_counter()
        final_answer = build_python_final_answer(
            action=action,
            observation=observation,
        )
        final_answer_time_ms = round((time.perf_counter() - final_start) * 1000, 3)

    # ------------------------------------------------------------
    # RUTA 2: Python detectó una solicitud conceptual
    # ------------------------------------------------------------
    elif routed_action is not None and routing_strategy == "python_router_conceptual_task":
        action = routed_action

        observation = {
            "status": "no_tool_used",
            "tool": "responder_sin_herramienta",
            "message": "La solicitud es conceptual y no requiere ejecutar herramientas.",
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
                "usage": {
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "total_tokens": 0,
                    "cached_tokens": 0,
                    "reasoning_tokens": 0,
                },
            }

    # ------------------------------------------------------------
    # RUTA 3: La tarea es ambigua, usar LLM como antes
    # ------------------------------------------------------------
    else:
        try:
            action, action_metadata = choose_action(llm, user_input)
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
            action = AgentAction(
                tool_name="responder_sin_herramienta",
                filename="",
                content="",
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
            action = AgentAction(
                tool_name="responder_sin_herramienta",
                filename="",
                content="",
                reason_summary="No fue posible seleccionar una acción usando el LLM.",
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
            tool_execution_time_ms = round((time.perf_counter() - tool_start) * 1000, 3)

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
                "Se ejecutó el ciclo del agente, pero no fue posible generar "
                "la respuesta final con el modelo de lenguaje."
            )

            final_answer_time_ms = 0.0
            final_answer_metadata = {
                "status": "error",
                "error_type": type(error).__name__,
                "message": str(error),
                "elapsed_ms": 0.0,
                "usage": {
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "total_tokens": 0,
                    "cached_tokens": 0,
                    "reasoning_tokens": 0,
                },
            }

    # ------------------------------------------------------------
    # Cálculo de métricas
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
                "filename": action.filename,
                "content_length": len(action.content),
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
            "action_selection_time_ms": action_metadata.get("elapsed_ms", 0.0),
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
        "routing_strategy": routing_strategy,
        "llm_calls": llm_calls,
        "selected_tool": action.tool_name,
        "status": observation.get("status"),
        "error_type": observation.get("error_type"),
        "total_time_ms": total_time_ms,
        "routing_time_ms": routing_time_ms,
        "action_selection_time_ms": action_metadata.get("elapsed_ms", 0.0),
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
    print("=== Agente ReAct con LLM ===")
    print("Ejemplos:")
    print("- Lista los archivos")
    print("- Lee el archivo ejemplo.txt")
    print("- Crea archivo notas.txt con contenido: Hola desde el agente con LLM")
    print("- Edita archivo notas.txt con contenido: Texto actualizado")
    print("- Explícame qué es MCP")
    print()
    print("Escribe 'salir' para terminar.")
    print()

    while True:
        user_input = input("Usuario: ").strip()

        if user_input.lower() in {"salir", "exit", "quit"}:
            print("Agente finalizado.")
            break

        result = run_agent(user_input)

        print("\n=== Traza ReAct resumida ===")
        print(json.dumps(
            {
                "action": result["action"],
                "observation": result["observation"],
            },
            indent=2,
            ensure_ascii=False,
        ))

        print("\n=== Respuesta final ===")
        print(result["final_answer"])
        print()
        print("\n=== Métricas ===")
        print(json.dumps(result["metrics"], indent=2, ensure_ascii=False))

        print("\nLog guardado en:")
        print(result["log_path"])
        print()

if __name__ == "__main__":
    main()