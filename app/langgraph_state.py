from __future__ import annotations

import operator

from typing import (
    Annotated,
    Any,
    NotRequired,
    TypedDict,
)

class LangGraphInput(TypedDict):
    """
    Datos que una aplicación externa necesita
    proporcionar para iniciar el agente.
    """

    user_input: str

    current_image_id: NotRequired[str]


class LangGraphState(TypedDict):
    """
    Estado compartido entre todos los nodos
    del agente LangGraph.
    """

    # -----------------------------------------
    # Solicitud
    # -----------------------------------------

    user_input: str

    current_image_id: str

    # -----------------------------------------
    # Ciclo ReAct
    # -----------------------------------------

    iteration: int

    history: Annotated[
        list[dict[str, Any]],
        operator.add,
    ]

    # -----------------------------------------
    # Acción actual
    # -----------------------------------------

    action: dict[str, Any] | None

    action_metadata: dict[str, Any] | None

    # -----------------------------------------
    # Validación
    # -----------------------------------------

    validation_status: str

    validation_message: str

    # -----------------------------------------
    # Observación actual
    # -----------------------------------------

    observation: dict[str, Any] | None

    # -----------------------------------------
    # Control del ciclo
    # -----------------------------------------

    finished: bool

    stop_reason: str

    # -----------------------------------------
    # Respuesta final
    # -----------------------------------------

    final_answer: str

    final_answer_metadata: dict[str, Any] | None

    final_answer_time_ms: float

    # -----------------------------------------
    # Métricas acumulativas
    # -----------------------------------------

    llm_calls: Annotated[
        int,
        operator.add,
    ]

    action_selection_time_ms: Annotated[
        float,
        operator.add,
    ]

    tool_execution_time_ms: Annotated[
        float,
        operator.add,
    ]

    input_tokens: Annotated[
        int,
        operator.add,
    ]

    output_tokens: Annotated[
        int,
        operator.add,
    ]

    total_tokens: Annotated[
        int,
        operator.add,
    ]

    cached_tokens: Annotated[
        int,
        operator.add,
    ]

    reasoning_tokens: Annotated[
        int,
        operator.add,
    ]