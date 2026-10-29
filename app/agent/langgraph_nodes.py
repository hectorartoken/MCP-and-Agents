"""Nodos del agente ReAct implementado con LangGraph.

Flujo principal:
    prepare_turn -> reason_action -> validate -> act_observe
                                     ^              |
                                     |--------------|
                         -> final_answer -> END

Cada nodo recibe LangGraphState y devuelve una actualización parcial del estado.
"""

from __future__ import annotations

import json
import time
from typing import Any

from langchain_core.messages import AIMessage
from langgraph.types import Overwrite
from pydantic import ValidationError

from app.agent.agent_contracts import ACTION_SCHEMA, AgentAction
from app.agent.langgraph_chat import extract_chat_input
from app.agent.langgraph_config import MAX_STEPS
from app.agent.langgraph_prompts import (
    build_action_prompt,
    build_final_answer_prompt,
    load_prompt,
)
from app.agent.langgraph_state import LangGraphState

from app.agent.langgraph_tools import (
    TRANSFORMATION_TOOLS,
    count_successful_transformations,
    execute_mcp_action,
    was_generated_in_current_run,
)

from app.agent.llm_client import LLMClient
from app.tools.image_tools import delete_output_image


CONTROL_ACTIONS = {
    "finalizar",
    "responder_sin_herramienta",
}


def _trace_step(
    state: LangGraphState,
    action: AgentAction,
    observation: dict[str, Any],
) -> dict[str, Any]:
    """Construye una entrada homogénea para history."""

    return {
        "iteration": state.get("iteration", 0),
        "action": action.model_dump(),
        "observation": observation,
    }


def _fallback_action(
    reason: str,
) -> AgentAction:
    """Crea una acción segura usada en rutas de error."""

    return AgentAction(
        tool_name="responder_sin_herramienta",
        image_id="",
        directory_path="",
        rotation_degrees=0,
        target_repetitions=1,
        reason_summary=reason,
    )


def _usage_updates(
    usage: dict[str, Any],
) -> dict[str, int]:
    """Normaliza el uso de tokens para los acumuladores del estado."""

    return {
        "input_tokens": int(
            usage.get("input_tokens", 0) or 0
        ),
        "output_tokens": int(
            usage.get("output_tokens", 0) or 0
        ),
        "total_tokens": int(
            usage.get("total_tokens", 0) or 0
        ),
        "cached_tokens": int(
            usage.get("cached_tokens", 0) or 0
        ),
        "reasoning_tokens": int(
            usage.get("reasoning_tokens", 0) or 0
        ),
    }


def _validation_failure(
    state: LangGraphState,
    *,
    message: str,
    error_type: str,
    reason_summary: str,
) -> dict[str, Any]:
    """Devuelve un error de validación con formato consistente."""

    action = _fallback_action(
        reason_summary
    )

    observation = {
        "status": "error",
        "tool": "validation",
        "error_type": error_type,
        "message": message,
    }

    return {
        "action": action.model_dump(),
        "observation": observation,
        "validation_status": "error",
        "validation_message": message,
        "finished": True,
        "stop_reason": message,
        "history": [
            _trace_step(
                state,
                action,
                observation,
            )
        ],
    }


def prepare_turn_node(
    state: LangGraphState,
) -> dict[str, Any]:
    """Prepara un nuevo turno proveniente de LangSmith Chat o Python.

    Persisten:
    - messages;
    - current_image_id si no se adjunta una imagen nueva.

    Se reinician:
    - history;
    - iteration;
    - action/observation;
    - banderas de control;
    - métricas acumulativas del turno.
    """

    workspace_dir = state.get(
    "workspace_dir",
    "",
)

    (
        user_input,
        current_image_id,
    ) = extract_chat_input(
        state
    )

    if not user_input:
        raise ValueError(
            "No se encontró una solicitud válida "
            "en el último mensaje."
        )

    return {
        "user_input": user_input,
        "current_image_id": current_image_id,
        "workspace_dir": workspace_dir,
        "iteration": 0,
        "history": Overwrite(value=[]),
        "action": None,
        "action_metadata": None,
        "validation_status": "not_started",
        "validation_message": "",
        "observation": None,
        "finished": False,
        "stop_reason": "",
        "final_answer": "",
        "final_answer_metadata": None,
        "final_answer_time_ms": 0.0,
        "llm_calls": Overwrite(value=0),
        "action_selection_time_ms": Overwrite(
            value=0.0
        ),
        "tool_execution_time_ms": Overwrite(
            value=0.0
        ),
        "input_tokens": Overwrite(value=0),
        "output_tokens": Overwrite(value=0),
        "total_tokens": Overwrite(value=0),
        "cached_tokens": Overwrite(value=0),
        "reasoning_tokens": Overwrite(value=0),
    }


def reason_action_node(
    state: LangGraphState,
) -> dict[str, Any]:
    """Nodo Reason/Action.

    Consulta al LLM con el estado del turno y solicita exactamente una acción
    estructurada mediante ACTION_SCHEMA. No ejecuta herramientas.
    """

    next_iteration = (
        state.get("iteration", 0)
        + 1
    )

    try:
        llm = LLMClient()

        llm_result = llm.generate_json(
            system_prompt=load_prompt(
                "react_system_prompt.txt"
            ),
            user_prompt=build_action_prompt(
                state=state,
                next_iteration=next_iteration,
            ),
            schema_name="agent_action",
            schema=ACTION_SCHEMA,
        )

        raw_action = json.loads(
            llm_result.output
        )

        action = AgentAction.model_validate(
            raw_action
        )

        usage = llm_result.usage or {}

        return {
            "iteration": next_iteration,
            "action": action.model_dump(),
            "action_metadata": {
                "response_id": (
                    llm_result.response_id
                ),
                "model": llm_result.model,
                "elapsed_ms": (
                    llm_result.elapsed_ms
                ),
                "usage": usage,
            },
            "observation": None,
            "validation_status": "pending",
            "validation_message": "",
            "llm_calls": 1,
            "action_selection_time_ms": float(
                llm_result.elapsed_ms
            ),
            **_usage_updates(usage),
        }

    except (
        json.JSONDecodeError,
        ValidationError,
    ) as error:
        action = _fallback_action(
            "La salida del LLM no cumplió "
            "el esquema esperado."
        )

        observation = {
            "status": "error",
            "tool": "reason_action",
            "error_type": (
                type(error).__name__
            ),
            "message": str(error),
        }

        return {
            "iteration": next_iteration,
            "action": action.model_dump(),
            "action_metadata": {
                "status": "error",
                "error_type": (
                    type(error).__name__
                ),
                "message": str(error),
            },
            "observation": observation,
            "validation_status": "error",
            "validation_message": str(error),
            "finished": True,
            "stop_reason": (
                "La salida estructurada del LLM "
                "fue inválida."
            ),
        }

    except Exception as error:
        action = _fallback_action(
            "No fue posible seleccionar "
            "la siguiente acción."
        )

        observation = {
            "status": "error",
            "tool": "reason_action",
            "error_type": (
                type(error).__name__
            ),
            "message": str(error),
        }

        return {
            "iteration": next_iteration,
            "action": action.model_dump(),
            "action_metadata": {
                "status": "error",
                "error_type": (
                    type(error).__name__
                ),
                "message": str(error),
            },
            "observation": observation,
            "validation_status": "error",
            "validation_message": str(error),
            "finished": True,
            "stop_reason": (
                "Falló la selección de la "
                "siguiente acción."
            ),
        }


def validation_node(
    state: LangGraphState,
) -> dict[str, Any]:
    """Valida y normaliza la acción propuesta por el LLM.

    Este nodo es la barrera de seguridad entre el LLM y las tools.
    """

    if (
        state.get("finished", False)
        and state.get(
            "validation_status"
        ) == "error"
    ):
        return {}

    raw_action = state.get(
        "action"
    )

    if raw_action is None:
        return _validation_failure(
            state,
            message=(
                "El nodo de razonamiento no "
                "produjo una acción."
            ),
            error_type="MissingActionError",
            reason_summary=(
                "No existe una acción para validar."
            ),
        )

    try:
        action = AgentAction.model_validate(
            raw_action
        )
    except ValidationError as error:
        return _validation_failure(
            state,
            message=str(error),
            error_type="ValidationError",
            reason_summary=(
                "La acción no cumplió el "
                "esquema esperado."
            ),
        )

    original_action = action.model_dump()

    if action.tool_name in CONTROL_ACTIONS:
        action = AgentAction(
            tool_name=action.tool_name,
            image_id="",
            directory_path="",
            rotation_degrees=0,
            target_repetitions=1,
            reason_summary=(
                action.reason_summary
            ),
        )

        if action.tool_name == "finalizar":
            observation = {
                "status": "finished",
                "tool": "finalizar",
                "message": (
                    action.reason_summary
                ),
            }
        else:
            observation = {
                "status": "no_tool_used",
                "tool": (
                    "responder_sin_herramienta"
                ),
                "message": (
                    action.reason_summary
                ),
            }

        validation_status = (
            "success"
            if action.model_dump()
            == original_action
            else "modified"
        )

        return {
            "action": action.model_dump(),
            "observation": observation,
            "validation_status": (
                validation_status
            ),
            "validation_message": "",
            "finished": True,
            "stop_reason": (
                action.reason_summary
            ),
            "history": [
                _trace_step(
                    state,
                    action,
                    observation,
                )
            ],
        }
    if (
        action.tool_name
        == "configurar_directorio_imagenes"
    ):
        directory_path = (
            action.directory_path.strip()
        )

        if not directory_path:
            return _validation_failure(
                state,
                message=(
                    "No se proporcionó un "
                    "directorio de imágenes."
                ),
                error_type=(
                    "MissingDirectoryPathError"
                ),
                reason_summary=(
                    "La herramienta requiere "
                    "un directorio explícito."
                ),
            )

        normalized_action = AgentAction(
            tool_name=(
                "configurar_directorio_imagenes"
            ),
            image_id="",
            directory_path=(
                directory_path
            ),
            rotation_degrees=0,
            target_repetitions=1,
            reason_summary=(
                action.reason_summary
            ),
        )

        return {
            "action": (
                normalized_action.model_dump()
            ),
            "validation_status": "success",
            "validation_message": "",
            "observation": None,
        }


    if (
        action.tool_name
        == "listar_imagenes"
    ):
        workspace_dir = (
            state.get(
                "workspace_dir",
                "",
            ).strip()
        )

        if not workspace_dir:
            return _validation_failure(
                state,
                message=(
                    "No existe un directorio "
                    "de imágenes activo."
                ),
                error_type=(
                    "MissingWorkspaceError"
                ),
                reason_summary=(
                    "Primero debe configurarse "
                    "un directorio de imágenes."
                ),
            )

        normalized_action = AgentAction(
            tool_name="listar_imagenes",
            image_id="",
            directory_path="",
            rotation_degrees=0,
            target_repetitions=1,
            reason_summary=(
                action.reason_summary
            ),
        )

        return {
            "action": (
                normalized_action.model_dump()
            ),
            "validation_status": "success",
            "validation_message": "",
            "observation": None,
        }

    if (
        action.tool_name
        == "detectar_parasitos"
        and not state.get(
            "workspace_dir",
            "",
        ).strip()
    ):
        return _validation_failure(
            state,
            message=(
                "La detección YOLO requiere "
                "un directorio de imágenes activo."
            ),
            error_type=(
                "MissingWorkspaceError"
            ),
            reason_summary=(
                "Primero debe configurarse "
                "un directorio de imágenes."
            ),
        )
    
    image_id = action.image_id.strip()

    if not image_id:
        return _validation_failure(
            state,
            message=(
                "La herramienta seleccionada "
                "requiere una imagen."
            ),
            error_type="MissingImageError",
            reason_summary=(
                "La acción requiere una imagen, "
                "pero no existe image_id."
            ),
        )

    if (
        "/" in image_id
        or '\\' in image_id
        or ".." in image_id
    ):
        return _validation_failure(
            state,
            message=(
                "Solo se permiten identificadores "
                "de imagen, no rutas arbitrarias."
            ),
            error_type="InvalidImageIdError",
            reason_summary=(
                "El image_id seleccionado "
                "no es válido."
            ),
        )

    if action.tool_name == "rotar_imagen":
        degrees = int(
            action.rotation_degrees
        )

        if degrees == 0:
            degrees = 90

        normalized_action = AgentAction(
            tool_name="rotar_imagen",
            image_id=image_id,
            directory_path="",
            rotation_degrees=degrees,
            target_repetitions=(
                action.target_repetitions
            ),
            reason_summary=(
                action.reason_summary
            ),
        )
    else:
        normalized_action = AgentAction(
            tool_name=action.tool_name,
            image_id=image_id,
            directory_path="",
            rotation_degrees=0,
            target_repetitions=(
                action.target_repetitions
            ),
            reason_summary=(
                action.reason_summary
            ),
        )

    normalized_dump = (
        normalized_action.model_dump()
    )

    validation_status = (
        "success"
        if normalized_dump == original_action
        else "modified"
    )

    return {
        "action": normalized_dump,
        "validation_status": (
            validation_status
        ),
        "validation_message": (
            ""
            if validation_status == "success"
            else (
                "La acción fue normalizada antes "
                "de ejecutar la herramienta."
            )
        ),
        "observation": None,
    }


async def act_observe_node(
    state: LangGraphState,
) -> dict[str, Any]:
    """Ejecuta la acción validada y registra la observación."""

    raw_action = state.get(
        "action"
    )

    if raw_action is None:
        observation = {
            "status": "error",
            "tool": "act_observe",
            "error_type": (
                "MissingActionError"
            ),
            "message": (
                "No existe una acción "
                "para ejecutar."
            ),
        }

        return {
            "observation": observation,
            "finished": True,
            "stop_reason": (
                observation["message"]
            ),
        }

    try:
        action = AgentAction.model_validate(
            raw_action
        )
    except ValidationError as error:
        observation = {
            "status": "error",
            "tool": "act_observe",
            "error_type": (
                "ValidationError"
            ),
            "message": str(error),
        }

        return {
            "observation": observation,
            "finished": True,
            "stop_reason": (
                "La acción validada dejó "
                "de cumplir el esquema."
            ),
        }

    history = state.get(
        "history",
        [],
    )

    completed_repetitions = 0

    if action.tool_name == "rotar_imagen":
        completed_repetitions = (
            count_successful_transformations(
                history=history,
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
            count_successful_transformations(
                history=history,
                tool_name=(
                    "convertir_blanco_negro"
                ),
            )
        )

    if (
        action.tool_name
        in TRANSFORMATION_TOOLS
        and completed_repetitions
        >= action.target_repetitions
    ):
        observation = {
            "status": (
                "repetition_limit_reached"
            ),
            "tool": action.tool_name,
            "completed_repetitions": (
                completed_repetitions
            ),
            "target_repetitions": (
                action.target_repetitions
            ),
            "message": (
                "La transformación ya fue "
                "ejecutada el número solicitado "
                "de veces."
            ),
        }

        return {
            "observation": observation,
            "history": [
                _trace_step(
                    state,
                    action,
                    observation,
                )
            ],
        }

    previous_image_id = state.get(
        "current_image_id",
        "",
    )

    tool_start = time.perf_counter()

    try:
        observation = await execute_mcp_action(
            action,
            workspace_dir=(
                state.get(
                    "workspace_dir",
                    "",
                )
            ),
        )
    except Exception as error:
        observation = {
            "status": "error",
            "tool": action.tool_name,
            "error_type": (
                type(error).__name__
            ),
            "message": str(error),
        }

    tool_execution_time_ms = round(
        (
            time.perf_counter()
            - tool_start
        )
        * 1000,
        3,
    )

    updates: dict[str, Any] = {
        "observation": observation,
        "history": [
            _trace_step(
                state,
                action,
                observation,
            )
        ],
        "tool_execution_time_ms": (
            tool_execution_time_ms
        ),
    }
    
    if (
        action.tool_name
        == "configurar_directorio_imagenes"
        and observation.get("status")
        == "success"
    ):
        new_workspace = (
            observation.get(
                "workspace_dir"
            )
        )

        if isinstance(
            new_workspace,
            str,
        ) and new_workspace.strip():

            updates["workspace_dir"] = (
                new_workspace
            )

            # Evita conservar accidentalmente
            # una imagen perteneciente al
            # workspace anterior.
            updates["current_image_id"] = ""

    output_image_id = observation.get(
        "output_image_id"
    )

    if output_image_id:
        updates["current_image_id"] = (
            output_image_id
        )

        previous_was_generated = (
            was_generated_in_current_run(
                history=history,
                image_id=previous_image_id,
            )
        )

        if (
            previous_was_generated
            and previous_image_id
            and previous_image_id
            != output_image_id
        ):
            if delete_output_image(
                previous_image_id
            ):
                observation[
                    "deleted_intermediate_image_id"
                ] = previous_image_id

    return updates


def _final_error(
    *,
    stop_reason: str,
    message: str,
    error: Exception,
    elapsed_ms: float = 0.0,
    llm_call_attempted: bool = False,
) -> dict[str, Any]:
    """Crea una salida final consistente y visible en LangSmith Chat."""

    result: dict[str, Any] = {
        "finished": True,
        "stop_reason": stop_reason,
        "final_answer": message,
        "messages": [
            AIMessage(
                content=message
            )
        ],
        "final_answer_metadata": {
            "status": "error",
            "error_type": (
                type(error).__name__
            ),
            "message": str(error),
            "elapsed_ms": elapsed_ms,
        },
        "final_answer_time_ms": (
            elapsed_ms
        ),
    }

    if llm_call_attempted:
        result["llm_calls"] = 1

    return result


def final_answer_node(
    state: LangGraphState,
) -> dict[str, Any]:
    """Genera la respuesta final y la agrega a messages."""

    stop_reason = state.get(
        "stop_reason",
        "",
    )

    if not stop_reason:
        if (
            state.get("iteration", 0)
            >= MAX_STEPS
        ):
            stop_reason = (
                f"Se alcanzó el máximo de "
                f"{MAX_STEPS} iteraciones."
            )
        else:
            stop_reason = (
                "El ciclo ReAct terminó."
            )

    try:
        llm = LLMClient()

        system_prompt = load_prompt(
            "final_answer_prompt.txt"
        )

        user_prompt = (
            build_final_answer_prompt(
                state
            )
        )

    except Exception as error:
        return _final_error(
            stop_reason=stop_reason,
            message=(
                "El ciclo terminó, pero no fue "
                "posible construir la respuesta final."
            ),
            error=error,
        )

    call_start = time.perf_counter()

    try:
        llm_result = llm.generate_text(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )

        usage = (
            llm_result.usage
            or {}
        )

        elapsed_ms = float(
            llm_result.elapsed_ms
        )

        return {
            "finished": True,
            "stop_reason": stop_reason,
            "final_answer": (
                llm_result.output
            ),
            "messages": [
                AIMessage(
                    content=(
                        llm_result.output
                    )
                )
            ],
            "final_answer_metadata": {
                "response_id": (
                    llm_result.response_id
                ),
                "model": (
                    llm_result.model
                ),
                "elapsed_ms": elapsed_ms,
                "usage": usage,
            },
            "final_answer_time_ms": (
                elapsed_ms
            ),
            "llm_calls": 1,
            **_usage_updates(usage),
        }

    except Exception as error:
        elapsed_ms = round(
            (
                time.perf_counter()
                - call_start
            )
            * 1000,
            3,
        )

        return _final_error(
            stop_reason=stop_reason,
            message=(
                "El ciclo ReAct terminó, "
                "pero no fue posible generar "
                "la respuesta final mediante el LLM."
            ),
            error=error,
            elapsed_ms=elapsed_ms,
            llm_call_attempted=True,
        )
