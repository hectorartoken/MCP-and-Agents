"""Configuración compartida por la implementación LangGraph.

Este módulo contiene únicamente valores de configuración. Mantenerlos aquí evita
que los nodos, routers y helpers repitan constantes o rutas del proyecto.
"""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROMPTS_DIR = PROJECT_ROOT / "prompts"

MAX_STEPS = 10

# Cada iteración ReAct puede recorrer reason -> validate -> act_observe.
# Se deja margen adicional para prepare_turn, final_answer y rutas de error.
GRAPH_RECURSION_LIMIT = MAX_STEPS * 4 + 10
