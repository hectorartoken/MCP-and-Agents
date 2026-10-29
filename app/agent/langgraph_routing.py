"""Funciones de routing del StateGraph.

Los routers no ejecutan herramientas ni modifican el estado. Únicamente
seleccionan la siguiente arista a partir del estado actual.
"""

from typing import Literal

from app.agent.langgraph_config import MAX_STEPS
from app.agent.langgraph_state import LangGraphState


def route_after_validation(
    state: LangGraphState,
) -> Literal["act_observe", "final_answer"]:
    """Después de validar, ejecuta la tool o termina el turno."""

    if state.get("finished", False):
        return "final_answer"

    return "act_observe"


def route_after_observe(
    state: LangGraphState,
) -> Literal["reason_action", "final_answer"]:
    """Después de observar, repite ReAct o genera la respuesta final."""

    if state.get("finished", False):
        return "final_answer"

    if state.get("iteration", 0) >= MAX_STEPS:
        return "final_answer"

    return "reason_action"
