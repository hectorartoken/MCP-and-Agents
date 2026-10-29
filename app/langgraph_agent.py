"""Backward-compatible imports for the LangGraph agent entry point."""

from app.agent.langgraph_agent import (
    build_langgraph_agent,
    langgraph_agent,
    run_langgraph_agent,
)

__all__ = [
    "build_langgraph_agent",
    "langgraph_agent",
    "run_langgraph_agent",
]
