"""Esquemas de entrada y estado compartido del agente LangGraph."""

from __future__ import annotations

import operator
from typing import Annotated, Any, NotRequired

from langgraph.graph import MessagesState


class LangGraphInput(MessagesState):
    """Entrada pública del grafo.

    messages proviene de MessagesState y permite utilizar el modo Chat de
    LangSmith Studio. current_image_id es opcional para ejecuciones
    programáticas que ya conocen una imagen local.
    """

    current_image_id: NotRequired[str]
    workspace_dir: NotRequired[str]


class LangGraphState(MessagesState):
    """Estado compartido por todos los nodos del grafo.

    messages conserva la conversación entre turnos.
    history conserva únicamente la traza ReAct del turno actual.

    Los campos anotados con operator.add son acumuladores dentro del turno.
    prepare_turn los reinicia mediante Overwrite al comenzar un turno nuevo.
    """

    # Solicitud del turno.
    user_input: str
    current_image_id: str
    workspace_dir: str

    # Ciclo ReAct.
    iteration: int
    history: Annotated[
        list[dict[str, Any]],
        operator.add,
    ]

    # Acción propuesta por el LLM.
    action: dict[str, Any] | None
    action_metadata: dict[str, Any] | None

    # Validación.
    validation_status: str
    validation_message: str

    # Resultado de la última acción.
    observation: dict[str, Any] | None

    # Control del ciclo.
    finished: bool
    stop_reason: str

    # Respuesta final.
    final_answer: str
    final_answer_metadata: dict[str, Any] | None
    final_answer_time_ms: float

    # Métricas acumulativas del turno.
    llm_calls: Annotated[int, operator.add]
    action_selection_time_ms: Annotated[
        float,
        operator.add,
    ]
    tool_execution_time_ms: Annotated[
        float,
        operator.add,
    ]
    input_tokens: Annotated[int, operator.add]
    output_tokens: Annotated[int, operator.add]
    total_tokens: Annotated[int, operator.add]
    cached_tokens: Annotated[int, operator.add]
    reasoning_tokens: Annotated[int, operator.add]
