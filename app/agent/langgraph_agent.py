"""Construcción y ejecución del agente con LangGraph usando una estgructura ReAct.

Este archivo contiene únicamente:
- la topología del StateGraph;
- la compilación del grafo;
- una función de conveniencia para ejecutarlo desde Python.

"""

from __future__ import annotations

import time
from typing import Any

from langchain_core.messages import HumanMessage
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph

from app.agent.langgraph_config import (
    GRAPH_RECURSION_LIMIT,
)
from app.agent.langgraph_nodes import (
    act_observe_node,
    final_answer_node,
    prepare_turn_node,
    reason_action_node,
    validation_node,
)
from app.agent.langgraph_routing import (
    route_after_observe,
    route_after_validation,
)
from app.agent.langgraph_state import (
    LangGraphInput,
    LangGraphState,
)


def build_langgraph_agent():
    """Construye y compila el grafo ReAct.

    Topología:

        START
          |
          v
      prepare_turn
          |
          v
      reason_action
          |
          v
        validate
        /     \
       v       v
    act_observe final_answer
       |           |
       +----> reason_action
                   |
                   v
                  END

    route_after_validation decide si la acción se ejecuta o si el turno
    debe terminar. route_after_observe decide si se necesita otra
    iteración ReAct.
    """

    builder = StateGraph(
        state_schema=LangGraphState,
        input_schema=LangGraphInput,
    )

    builder.add_node(
        "prepare_turn",
        prepare_turn_node,
    )
    builder.add_node(
        "reason_action",
        reason_action_node,
    )
    builder.add_node(
        "validate",
        validation_node,
    )
    builder.add_node(
        "act_observe",
        act_observe_node,
    )
    builder.add_node(
        "final_answer",
        final_answer_node,
    )

    builder.add_edge(
        START,
        "prepare_turn",
    )
    builder.add_edge(
        "prepare_turn",
        "reason_action",
    )
    builder.add_edge(
        "reason_action",
        "validate",
    )

    builder.add_conditional_edges(
        "validate",
        route_after_validation,
        {
            "act_observe": "act_observe",
            "final_answer": "final_answer",
        },
    )

    builder.add_conditional_edges(
        "act_observe",
        route_after_observe,
        {
            "reason_action": "reason_action",
            "final_answer": "final_answer",
        },
    )

    builder.add_edge(
        "final_answer",
        END,
    )

    return builder.compile()


def _build_metrics(
    final_state: LangGraphState,
    total_time_ms: float,
) -> dict[str, Any]:
    """Extrae las métricas acumuladas del estado final."""

    return {
        "total_time_ms": total_time_ms,
        "iterations": final_state.get(
            "iteration",
            0,
        ),
        "llm_calls": final_state.get(
            "llm_calls",
            0,
        ),
        "action_selection_time_ms": (
            final_state.get(
                "action_selection_time_ms",
                0.0,
            )
        ),
        "tool_execution_time_ms": (
            final_state.get(
                "tool_execution_time_ms",
                0.0,
            )
        ),
        "final_answer_time_ms": (
            final_state.get(
                "final_answer_time_ms",
                0.0,
            )
        ),
        "tokens": {
            "input_tokens": final_state.get(
                "input_tokens",
                0,
            ),
            "output_tokens": final_state.get(
                "output_tokens",
                0,
            ),
            "total_tokens": final_state.get(
                "total_tokens",
                0,
            ),
            "cached_tokens": final_state.get(
                "cached_tokens",
                0,
            ),
            "reasoning_tokens": final_state.get(
                "reasoning_tokens",
                0,
            ),
        },
    }


async def run_langgraph_agent(
    user_input: str,
    current_image_id: str = "",
    workspace_dir: str = "",
) -> dict[str, Any]:
    """Ejecuta el mismo grafo usado por LangSmith desde Python.

    user_input se convierte en HumanMessage para mantener una única interfaz
    de entrada basada en messages.
    """

    if workspace_dir:
        graph_input[
            "workspace_dir"
        ] = workspace_dir

    total_start = time.perf_counter()

    graph_input: LangGraphInput = {
        "messages": [
            HumanMessage(
                content=user_input
            )
        ],
    }

    if current_image_id:
        graph_input[
            "current_image_id"
        ] = current_image_id

    try:
        final_state = await langgraph_agent.ainvoke(
            graph_input,
            {
                "recursion_limit": (
                    GRAPH_RECURSION_LIMIT
                ),
            },
        )

    except GraphRecursionError as error:
        total_time_ms = round(
            (
                time.perf_counter()
                - total_start
            )
            * 1000,
            3,
        )

        return {
            "status": "error",
            "error_type": (
                "GraphRecursionError"
            ),
            "message": str(error),
            "metrics": {
                "total_time_ms": (
                    total_time_ms
                )
            },
            "final_answer": (
                "El agente superó el límite "
                "de ejecución del grafo."
            ),
        }

    except Exception as error:
        total_time_ms = round(
            (
                time.perf_counter()
                - total_start
            )
            * 1000,
            3,
        )

        return {
            "status": "error",
            "error_type": (
                type(error).__name__
            ),
            "message": str(error),
            "metrics": {
                "total_time_ms": (
                    total_time_ms
                )
            },
            "final_answer": (
                "Ocurrió un error durante "
                "la ejecución del agente."
            ),
        }

    total_time_ms = round(
        (
            time.perf_counter()
            - total_start
        )
        * 1000,
        3,
    )

    return {
        "status": "success",
        "user_input": user_input,
        "initial_image_id": (
            current_image_id
        ),
        "final_image_id": (
            final_state.get(
                "current_image_id",
                "",
            )
        ),
        "iterations": (
            final_state.get(
                "iteration",
                0,
            )
        ),
        "stop_reason": (
            final_state.get(
                "stop_reason",
                "",
            )
        ),
        "history": (
            final_state.get(
                "history",
                [],
            )
        ),
        "metrics": _build_metrics(
            final_state,
            total_time_ms,
        ),
        "final_answer": (
            final_state.get(
                "final_answer",
                "",
            )
        ),
        "state": final_state,
    }


# Objeto exportado en langgraph.json:
# ./app/agent/langgraph_agent.py:langgraph_agent
langgraph_agent = build_langgraph_agent()
