from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ValidationError

from app.agent_state import AgentState
from app.agent_logger import append_summary_log, now_iso, save_run_detail
from app.llm_client import LLMClient
from app.tools.image_tools import (
    analizar_imagen,
    convertir_blanco_negro,
    inspeccionar_imagen,
    rotar_imagen,
)

MAX_STEPS = 10
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROMPTS_DIR = PROJECT_ROOT / "prompts"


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
    Acción seleccionada por el LLM.
    una iteración del ciclo ReAct.
    El LLM decide qué acción ejecutar.
    Python valida los argumentos antes de ejecutar la tool.
    """

    tool_name: AllowedActionName
    image_id: str = ""
    rotation_degrees: int = 0
    target_repetitions: int = 1
    reason_summary: str


ACTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "target_repetitions": {
            "type": "integer",
            "minimum": 1,
            "description": (
                "Número total de veces que el usuario solicita "
                "ejecutar esta acción. "
                "Usa 1 cuando no se soliciten repeticiones."
            ),
        },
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
        "target_repetitions",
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
    state: AgentState,
) -> str:
    """
    Construye el prompt para decidir la siguiente acción
    del ciclo ReAct.

    El LLM recibe:
    - solicitud original
    - imagen actual
    - número de iteración
    - historial de acciones
    - observaciones anteriores
    """

    history = state.get_history_for_prompt()

    completed_operations = (state.get_completed_operations())

    completed_operations_json = json.dumps(
    completed_operations,
    indent=2,
    ensure_ascii=False,
    )

    history_json = json.dumps(
        history,
        indent=2,
        ensure_ascii=False,
    )

    return f"""
Solicitud original del usuario:
{state.user_input}

Imagen actualmente disponible:
{state.current_image_id or "Ninguna"}

Iteración actual:
{state.iteration}

Historial ReAct:
{history_json}

Operaciones completadas correctamente:
{completed_operations_json}

Herramientas disponibles:

inspeccionar_imagen
- Obtiene dimensiones, formato, tamaño, modo y metadatos.
- Requiere image_id.

analizar_imagen
- Calcula estadísticas básicas de brillo,
  intensidad y canales RGB.
- Requiere image_id.

rotar_imagen
- Rota una imagen.
- Guarda el resultado en outputs/.
- Requiere image_id.
- rotation_degrees usa grados horarios.
- Si el usuario no especifica grados, usa 90.

convertir_blanco_negro
- Convierte una imagen a escala de grises.
- Guarda el resultado en outputs/.
- Requiere image_id.

responder_sin_herramienta
- Úsala cuando la solicitud no requiera procesar una imagen
  o cuando falte información indispensable.

finalizar
- Úsala únicamente cuando todas las tareas solicitadas
  por el usuario ya hayan sido completadas.
- No ejecuta ninguna herramienta.
- No la uses si todavía queda alguna operación pendiente.

Selecciona exactamente una siguiente acción.

Reglas:

- Analiza la solicitud original completa.
- Revisa el historial antes de decidir.
- No repitas una acción que ya fue completada correctamente,
  salvo que exista una razón explícita para hacerlo.
- Si una acción anterior produjo output_image_id,
  considera current_image_id como la imagen resultante actual.
- Nunca inventes un image_id.
- Si una herramienta necesita una imagen y no existe una disponible,
  selecciona responder_sin_herramienta.
- Para herramientas distintas de rotar_imagen,
  usa rotation_degrees = 0.
- Usa finalizar solamente cuando no quede ninguna tarea pendiente.
- reason_summary debe ser breve y describir únicamente
  por qué se seleccionó la siguiente acción.
- Devuelve únicamente la salida estructurada solicitada.
- Las operaciones listadas en "Operaciones completadas correctamente"
  ya fueron realizadas durante esta petición.
- NO repitas una transformación que ya aparece como completada,
  salvo que la solicitud original indique explícitamente que debe
  realizarse varias veces.
- Si inspeccionar_imagen ya proporcionó la información solicitada
  y las transformaciones pedidas ya fueron realizadas,
  selecciona finalizar.
- La existencia de una nueva current_image_id NO significa que debas
  repetir las transformaciones anteriores.
- Ejecuta solamente las operaciones necesarias para satisfacer
  explícitamente la solicitud original.
- No utilices una herramienta simplemente porque esté disponible
  o porque podría aportar información adicional.
- target_repetitions representa el número TOTAL de veces
  que el usuario pidió ejecutar la acción.
- Si el usuario dice "rota la imagen 90 grados",
  usa target_repetitions = 1.
- Si el usuario dice "rota la imagen dos veces 90 grados",
  usa target_repetitions = 2.
- Mantén el mismo target_repetitions en todas las iteraciones
  correspondientes a esa misma tarea.
- target_repetitions NO significa cuántas ejecuciones faltan;
  significa cuántas ejecuciones fueron solicitadas en total.
"""


def choose_action(
    llm: LLMClient,
    state: AgentState,
) -> tuple[AgentAction, dict[str, Any]]:
    """
    Fase Reason / Action del ciclo ReAct.

    El LLM analiza:
    - la solicitud original
    - el estado actual
    - las acciones anteriores
    - las observaciones anteriores

    y selecciona la siguiente acción.
    """

    system_prompt = load_prompt(
        "react_system_prompt.txt"
    )

    user_prompt = build_action_prompt(
        state=state,
    )

    llm_result = llm.generate_json(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        schema_name="agent_action",
        schema=ACTION_SCHEMA,
    )

    raw_action = json.loads(
        llm_result.output
    )

    action = AgentAction.model_validate(
        raw_action
    )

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

    if action.tool_name in {
        "responder_sin_herramienta",
        "finalizar",
    }:
        return AgentAction(
            tool_name=action.tool_name,
            image_id="",
            rotation_degrees=0,
            target_repetitions=1,
            reason_summary=action.reason_summary,
        )

    image_id = action.image_id.strip()
    target_repetitions = max(1,int(action.target_repetitions),)

    if image_id == "":
        return AgentAction(
            tool_name="responder_sin_herramienta",
            image_id="",
            rotation_degrees=0,
            target_repetitions=1,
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
            target_repetitions=1,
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
            target_repetitions=target_repetitions,
            reason_summary=action.reason_summary,
        )

    return AgentAction(
        tool_name=action.tool_name,
        image_id=image_id,
        rotation_degrees=0,
        target_repetitions=target_repetitions,
        reason_summary=action.reason_summary,
    )


def execute_action(action: AgentAction) -> dict[str, Any]:
    """
    Fase Act.

    Ejecuta únicamente la acción validada.
    """

    if action.tool_name == "finalizar":
        return {
            "status": "finished",
            "tool": "finalizar",
            "message": action.reason_summary,
        }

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
    state: AgentState,
) -> str:
    """
    Construye el prompt para generar la respuesta final
    después de terminar el ciclo ReAct.
    """

    history_json = json.dumps(
        state.get_history_for_prompt(),
        indent=2,
        ensure_ascii=False,
    )

    return f"""
Solicitud original del usuario:
{state.user_input}

Imagen final disponible:
{state.current_image_id or "Ninguna"}

Motivo de finalización:
{state.stop_reason}

Historial completo del ciclo ReAct:
{history_json}

Genera la respuesta final para el usuario.

Reglas:
- Resume únicamente las acciones que realmente fueron ejecutadas.
- Usa las observaciones obtenidas de las tools.
- No inventes resultados.
- Si alguna herramienta devolvió un error, indícalo.
- Si se generaron imágenes nuevas, indica cuál es la imagen final.
- Si no se utilizó ninguna herramienta, responde directamente
  a la solicitud original.
- Sé claro, breve y estructurado.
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
    Ejecuta un agente ReAct iterativo.

    Ciclo:

    Reason / Action
        ↓
    Validation
        ↓
    Act
        ↓
    Observe
        ↓
    actualizar estado
        ↓
    Reason / Action nuevamente

    El ciclo termina cuando:
    - el LLM selecciona "finalizar",
    - selecciona "responder_sin_herramienta",
    - falla la selección de acción,
    - o se alcanza MAX_STEPS.
    """

    request_id = str(uuid.uuid4())
    started_at = now_iso()
    total_start = time.perf_counter()

    # ---------------------------------------------------------
    # ESTADO DEL AGENTE
    # ---------------------------------------------------------

    state = AgentState(
        user_input=user_input,
        current_image_id=current_image_id,
    )

    # Traza detallada para métricas y logs.
    react_trace: list[dict[str, Any]] = []

    total_llm_calls = 0

    total_action_selection_time_ms = 0.0
    total_tool_execution_time_ms = 0.0

    total_input_tokens = 0
    total_output_tokens = 0
    total_tokens = 0
    total_cached_tokens = 0
    total_reasoning_tokens = 0

    # ---------------------------------------------------------
    # CREAR CLIENTE LLM
    # ---------------------------------------------------------

    try:
        llm = LLMClient()

    except Exception as error:
        state.mark_finished(
            "No fue posible inicializar el modelo de lenguaje."
        )

        observation = {
            "status": "error",
            "tool": "llm_client",
            "error_type": type(error).__name__,
            "message": str(error),
        }

        state.start_next_iteration()

        state.add_step(
            action={
                "tool_name": "responder_sin_herramienta",
                "image_id": "",
                "rotation_degrees": 0,
                "reason_summary": (
                    "No fue posible inicializar "
                    "el modelo de lenguaje."
                ),
            },
            observation=observation,
        )

        total_time_ms = round(
            (time.perf_counter() - total_start) * 1000,
            3,
        )

        return {
            "request_id": request_id,
            "user_input": user_input,
            "state": state.model_dump(),
            "react_trace": [],
            "metrics": {
                "total_time_ms": total_time_ms,
                "iterations": state.iteration,
                "llm_calls": 0,
                "action_selection_time_ms": 0.0,
                "tool_execution_time_ms": 0.0,
                "final_answer_time_ms": 0.0,
                "tokens": _zero_usage(),
            },
            "final_answer": (
                "No fue posible inicializar "
                "el modelo de lenguaje."
            ),
            "log_path": "",
        }

    # =========================================================
    # CICLO REACT
    # =========================================================

    while (
        not state.finished
        and state.iteration < MAX_STEPS
    ):

        iteration = state.start_next_iteration()

        validation_status = "success"
        validation_message = ""

        action_metadata: dict[str, Any] = {}

        # -----------------------------------------------------
        # REASON + ACTION
        # -----------------------------------------------------

        try:
            action, action_metadata = choose_action(
                llm=llm,
                state=state,
            )

            total_llm_calls += 1

            action_selection_time = (
                action_metadata.get(
                    "elapsed_ms",
                    0.0,
                )
            )

            total_action_selection_time_ms += (
                action_selection_time
            )

            usage = action_metadata.get(
                "usage",
                {},
            )

            total_input_tokens += usage.get(
                "input_tokens",
                0,
            )

            total_output_tokens += usage.get(
                "output_tokens",
                0,
            )

            total_tokens += usage.get(
                "total_tokens",
                0,
            )

            total_cached_tokens += usage.get(
                "cached_tokens",
                0,
            )

            total_reasoning_tokens += usage.get(
                "reasoning_tokens",
                0,
            )

        except ValidationError as error:

            observation = {
                "status": "error",
                "tool": "choose_action",
                "error_type": "ValidationError",
                "message": str(error),
            }

            state.add_step(
                action={
                    "tool_name": "responder_sin_herramienta",
                    "image_id": "",
                    "rotation_degrees": 0,
                    "reason_summary": (
                        "La salida del LLM no cumplió "
                        "el esquema esperado."
                    ),
                },
                observation=observation,
            )

            state.mark_finished(
                "La salida del LLM no cumplió "
                "el esquema esperado."
            )

            react_trace.append(
                {
                    "iteration": iteration,
                    "reason_action": {
                        "status": "error",
                        "error_type": (
                            "ValidationError"
                        ),
                    },
                    "observe": observation,
                }
            )

            break

        except Exception as error:

            observation = {
                "status": "error",
                "tool": "choose_action",
                "error_type": type(error).__name__,
                "message": str(error),
            }

            state.add_step(
                action={
                    "tool_name": "responder_sin_herramienta",
                    "image_id": "",
                    "rotation_degrees": 0,
                    "reason_summary": (
                        "No fue posible seleccionar "
                        "la siguiente acción."
                    ),
                },
                observation=observation,
            )

            state.mark_finished(
                "Falló la selección de la siguiente acción."
            )

            react_trace.append(
                {
                    "iteration": iteration,
                    "reason_action": {
                        "status": "error",
                        "error_type": (
                            type(error).__name__
                        ),
                    },
                    "observe": observation,
                }
            )

            break

        # -----------------------------------------------------
        # VALIDATION
        # -----------------------------------------------------

        original_action = action.model_dump()

        action = validate_tool_arguments(
            action
        )

        validated_action = action.model_dump()

        if original_action != validated_action:

            validation_status = "modified"

            validation_message = (
                "La acción propuesta por el LLM "
                "fue modificada por validación."
            )
        # -----------------------------------------------------
        # CONTROL DE REPETICIONES
        # -----------------------------------------------------

        completed_repetitions = 0

        controlled_transformation = (
            action.tool_name
            in {
                "rotar_imagen",
                "convertir_blanco_negro",
            }
        )

        if action.tool_name == "rotar_imagen":

            completed_repetitions = (
                state.count_successful_transformations(
                    tool_name="rotar_imagen",
                    rotation_degrees=(
                        action.rotation_degrees
                    ),
                )
            )

        elif (
            action.tool_name
            == "convertir_blanco_negro"
        ):

            completed_repetitions = (
                state.count_successful_transformations(
                    tool_name=(
                        "convertir_blanco_negro"
                    ),
                )
            )
        if (
            controlled_transformation
            and completed_repetitions
            >= action.target_repetitions
        ):

            observation = {
                "status": "repetition_limit_reached",
                "tool": action.tool_name,

                "completed_repetitions": (
                    completed_repetitions
                ),

                "target_repetitions": (
                    action.target_repetitions
                ),

                "message": (
                    "La transformación ya fue ejecutada "
                    "el número de veces solicitado por "
                    "el usuario."
                ),
            }

            state.add_step(
                action=action.model_dump(),
                observation=observation,
            )

            react_trace.append(
                {
                    "iteration": iteration,

                    "reason_action": {
                        **action.model_dump(),

                        "llm_metadata": (
                            action_metadata
                        ),
                    },

                    "validation": {
                        "status": (
                            "repetition_limit_reached"
                        ),

                        "message": (
                            "La acción no se ejecutó porque "
                            "ya alcanzó el número solicitado "
                            "de repeticiones."
                        ),
                    },

                    "act": {
                        "tool_name": (
                            action.tool_name
                        ),

                        "tool_execution_time_ms": 0.0,
                    },

                    "observe": observation,
                }
            )

            continue
        
        # -----------------------------------------------------
        # FINALIZAR
        # -----------------------------------------------------

        if action.tool_name == "finalizar":

            observation = {
                "status": "finished",
                "tool": "finalizar",
                "message": action.reason_summary,
            }

            state.add_step(
                action=action.model_dump(),
                observation=observation,
            )

            state.mark_finished(
                action.reason_summary
            )

            react_trace.append(
                {
                    "iteration": iteration,

                    "reason_action": {
                        **action.model_dump(),
                        "llm_metadata": (
                            action_metadata
                        ),
                    },

                    "validation": {
                        "status": (
                            validation_status
                        ),
                        "message": (
                            validation_message
                        ),
                    },

                    "act": {
                        "tool_name": "finalizar",
                        "tool_execution_time_ms": 0.0,
                    },

                    "observe": observation,
                }
            )

            break

        # -----------------------------------------------------
        # RESPONDER SIN TOOL
        # -----------------------------------------------------

        if (
            action.tool_name
            == "responder_sin_herramienta"
        ):

            observation = execute_action(
                action
            )

            state.add_step(
                action=action.model_dump(),
                observation=observation,
            )

            state.mark_finished(
                action.reason_summary
            )

            react_trace.append(
                {
                    "iteration": iteration,

                    "reason_action": {
                        **action.model_dump(),
                        "llm_metadata": (
                            action_metadata
                        ),
                    },

                    "validation": {
                        "status": (
                            validation_status
                        ),
                        "message": (
                            validation_message
                        ),
                    },

                    "act": {
                        "tool_name": (
                            action.tool_name
                        ),
                        "tool_execution_time_ms": (
                            0.0
                        ),
                    },

                    "observe": observation,
                }
            )

            break

        # -----------------------------------------------------
        # ACT
        # -----------------------------------------------------

        tool_start = time.perf_counter()

        observation = execute_action(
            action
        )

        tool_execution_time_ms = round(
            (
                time.perf_counter()
                - tool_start
            )
            * 1000,
            3,
        )

        total_tool_execution_time_ms += (
            tool_execution_time_ms
        )

        # -----------------------------------------------------
        # OBSERVE + ACTUALIZAR ESTADO
        # -----------------------------------------------------

        state.add_step(
            action=action.model_dump(),
            observation=observation,
        )

        react_trace.append(
            {
                "iteration": iteration,

                "reason_action": {
                    **action.model_dump(),
                    "llm_metadata": (
                        action_metadata
                    ),
                },

                "validation": {
                    "status": (
                        validation_status
                    ),
                    "message": (
                        validation_message
                    ),
                },

                "act": {
                    "tool_name": (
                        action.tool_name
                    ),
                    "tool_execution_time_ms": (
                        tool_execution_time_ms
                    ),
                },

                "observe": observation,
            }
        )

    # =========================================================
    # PROTECCIÓN MAX_STEPS
    # =========================================================

    if (
        not state.finished
        and state.iteration >= MAX_STEPS
    ):
        state.mark_finished(
            (
                f"Se alcanzó el máximo "
                f"de {MAX_STEPS} iteraciones."
            )
        )

    # =========================================================
    # RESPUESTA FINAL
    # =========================================================

    final_answer_metadata: dict[str, Any] = {}

    final_system_prompt = load_prompt(
        "final_answer_prompt.txt"
    )

    final_user_prompt = build_final_prompt(
        state=state,
    )

    try:

        final_llm_result = llm.generate_text(
            system_prompt=final_system_prompt,
            user_prompt=final_user_prompt,
        )

        total_llm_calls += 1

        final_answer = (
            final_llm_result.output
        )

        final_answer_time_ms = (
            final_llm_result.elapsed_ms
        )

        final_answer_metadata = {
            "response_id": (
                final_llm_result.response_id
            ),
            "model": (
                final_llm_result.model
            ),
            "elapsed_ms": (
                final_llm_result.elapsed_ms
            ),
            "usage": (
                final_llm_result.usage
            ),
        }

        usage = final_llm_result.usage

        total_input_tokens += usage.get(
            "input_tokens",
            0,
        )

        total_output_tokens += usage.get(
            "output_tokens",
            0,
        )

        total_tokens += usage.get(
            "total_tokens",
            0,
        )

        total_cached_tokens += usage.get(
            "cached_tokens",
            0,
        )

        total_reasoning_tokens += usage.get(
            "reasoning_tokens",
            0,
        )

    except Exception as error:

        final_answer = (
            "El ciclo ReAct terminó, "
            "pero no fue posible generar "
            "la respuesta final."
        )

        final_answer_time_ms = 0.0

        final_answer_metadata = {
            "status": "error",
            "error_type": (
                type(error).__name__
            ),
            "message": str(error),
            "elapsed_ms": 0.0,
            "usage": _zero_usage(),
        }

    # =========================================================
    # MÉTRICAS
    # =========================================================

    total_time_ms = round(
        (
            time.perf_counter()
            - total_start
        )
        * 1000,
        3,
    )

    ended_at = now_iso()

    metrics = {
        "total_time_ms": (
            total_time_ms
        ),

        "iterations": (
            state.iteration
        ),

        "max_steps": (
            MAX_STEPS
        ),

        "llm_calls": (
            total_llm_calls
        ),

        "action_selection_time_ms": round(
            total_action_selection_time_ms,
            3,
        ),

        "tool_execution_time_ms": round(
            total_tool_execution_time_ms,
            3,
        ),

        "final_answer_time_ms": (
            final_answer_time_ms
        ),

        "tokens": {
            "input_tokens": (
                total_input_tokens
            ),

            "output_tokens": (
                total_output_tokens
            ),

            "total_tokens": (
                total_tokens
            ),

            "cached_tokens": (
                total_cached_tokens
            ),

            "reasoning_tokens": (
                total_reasoning_tokens
            ),
        },
    }

    # =========================================================
    # LOG DETALLADO
    # =========================================================

    run_detail = {
        "request_id": request_id,

        "started_at": started_at,

        "ended_at": ended_at,

        "user_input": user_input,

        "initial_image_id": (
            current_image_id
        ),

        "final_image_id": (
            state.current_image_id
        ),

        "state": (
            state.model_dump()
        ),

        "react_trace": (
            react_trace
        ),

        "final_answer": {
            "text": (
                final_answer
            ),

            "llm_metadata": (
                final_answer_metadata
            ),
        },

        "metrics": metrics,
    }

    detail_path = save_run_detail(
        request_id,
        run_detail,
    )

    # =========================================================
    # LOG RESUMIDO
    # =========================================================

    summary_log = {
        "request_id": request_id,

        "timestamp": started_at,

        "user_input": user_input,

        "initial_image_id": (
            current_image_id
        ),

        "final_image_id": (
            state.current_image_id
        ),

        "iterations": (
            state.iteration
        ),

        "stop_reason": (
            state.stop_reason
        ),

        "llm_calls": (
            total_llm_calls
        ),

        "total_time_ms": (
            total_time_ms
        ),

        "action_selection_time_ms": round(
            total_action_selection_time_ms,
            3,
        ),

        "tool_execution_time_ms": round(
            total_tool_execution_time_ms,
            3,
        ),

        "final_answer_time_ms": (
            final_answer_time_ms
        ),

        "input_tokens": (
            total_input_tokens
        ),

        "output_tokens": (
            total_output_tokens
        ),

        "total_tokens": (
            total_tokens
        ),

        "cached_tokens": (
            total_cached_tokens
        ),

        "reasoning_tokens": (
            total_reasoning_tokens
        ),

        "detail_log_path": (
            str(detail_path)
        ),
    }

    append_summary_log(
        summary_log
    )

    # =========================================================
    # RESULTADO
    # =========================================================

    return {
        "request_id": request_id,

        "user_input": user_input,

        "state": state.model_dump(),

        "react_trace": react_trace,

        "metrics": metrics,

        "final_answer": final_answer,

        "log_path": str(
            detail_path
        ),
    }


def main() -> None:
    print("=== Agente ReAct de imágenes ===")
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

        final_image_id = (
    result["state"]
    .get("current_image_id")
)

        if final_image_id:
            current_image_id = final_image_id

            print(
                f"\nImagen actualizada: "
                f"{current_image_id}"
            )

        print("\n=== Traza ReAct resumida ===")
        print(
            json.dumps(
                result["react_trace"],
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