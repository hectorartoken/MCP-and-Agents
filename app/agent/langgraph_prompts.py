"""Construcción de prompts para los nodos que consultan al LLM."""

from __future__ import annotations

import json
from typing import Any

from app.agent.langgraph_config import PROMPTS_DIR
from app.agent.langgraph_state import LangGraphState


def load_prompt(filename: str) -> str:
    """Carga un prompt versionado desde prompts/."""

    path = PROMPTS_DIR / filename

    if not path.exists():
        raise FileNotFoundError(
            f"No existe el prompt: {path}"
        )

    return path.read_text(
        encoding="utf-8"
    )


def get_completed_operations(
    history: list[dict[str, Any]],
) -> list[str]:
    """Resume las operaciones exitosas y cuenta repeticiones."""

    counts: dict[str, int] = {}

    for step in history:
        observation = step.get(
            "observation"
        )

        if (
            not observation
            or observation.get("status")
            != "success"
        ):
            continue

        action = step.get(
            "action",
            {},
        )

        tool_name = action.get(
            "tool_name",
            "",
        )

        if tool_name == "rotar_imagen":
            operation = (
                "rotar_imagen"
                f"({action.get('rotation_degrees', 0)} grados)"
            )
        else:
            operation = tool_name

        if operation:
            counts[operation] = (
                counts.get(operation, 0)
                + 1
            )

    return [
        (
            f"{operation}: "
            f"{count} ejecución(es) exitosa(s)"
        )
        for operation, count
        in counts.items()
    ]


def build_action_prompt(
    state: LangGraphState,
    next_iteration: int,
) -> str:
    """Construye el contexto dinámico para elegir la siguiente acción."""

    history = state.get(
        "history",
        [],
    )

    history_json = json.dumps(
        history,
        indent=2,
        ensure_ascii=False,
    )

    completed_json = json.dumps(
        get_completed_operations(history),
        indent=2,
        ensure_ascii=False,
    )

    return f"""
Solicitud original del usuario:
{state["user_input"]}

Imagen actualmente disponible:
{state.get("current_image_id") or "Ninguna"}

Directorio de imágenes activo:
{state.get("workspace_dir") or "Ninguno"}

Iteración:
{next_iteration}

Historial ReAct:
{history_json}

Operaciones completadas correctamente:
{completed_json}

Herramientas disponibles:

inspeccionar_imagen
- Obtiene dimensiones, formato, tamaño, modo y metadatos.
- Requiere image_id.

analizar_imagen
- Calcula estadísticas de brillo, intensidad y canales RGB.
- Requiere image_id.

rotar_imagen
- Rota una imagen.
- Requiere image_id.
- rotation_degrees utiliza grados horarios.
- Si no se especifican grados, usa 90.

convertir_blanco_negro
- Convierte una imagen a escala de grises.
- Requiere image_id.

responder_sin_herramienta
- Utilizar cuando la solicitud no requiera ninguna herramienta
  o falte información indispensable.

configurar_directorio_imagenes
- Valida un directorio de imágenes proporcionado explícitamente
  por el usuario.
- Requiere directory_path.
- Nunca inventes una ruta.
- Solo utilizar cuando el usuario proporcione o solicite cambiar
  explícitamente el directorio.

listar_imagenes
- Lista las imágenes disponibles en el directorio activo.
- Requiere que exista un workspace configurado.
- No requiere image_id.

detectar_parasitos
- Ejecuta un modelo YOLO previamente entrenado para detectar
  Trypanosoma cruzi.
- Requiere image_id.
- Requiere un directorio de imágenes activo.
- Guarda una imagen anotada y metadatos en detections/.
- El resultado parasite_count indica cuántos objetos fueron detectados.

finalizar
- Seleccionar únicamente cuando todas las tareas explícitas
  de la solicitud original hayan sido completadas.

Reglas:
- Selecciona exactamente una acción.
- Revisa primero la solicitud original y después el historial.
- Ejecuta únicamente operaciones necesarias.
- No agregues operaciones no solicitadas.
- No repitas una transformación si ya alcanzó target_repetitions.
- target_repetitions representa el número TOTAL solicitado.
- "rota 90 grados" implica target_repetitions = 1.
- "rota dos veces 90 grados" implica target_repetitions = 2.
- Mantén target_repetitions constante para la misma tarea.
- Una nueva current_image_id no reinicia el contador.
- Si todas las tareas están completas, selecciona finalizar.
- Nunca inventes image_id.
- reason_summary debe ser breve.
- No incluyas razonamiento interno detallado.
- Nunca inventes image_id.
- Nunca inventes directory_path.
- Si el usuario proporciona un directorio nuevo, utiliza primero
  configurar_directorio_imagenes.
- Después de configurar correctamente un directorio, utiliza
  listar_imagenes solamente cuando sea necesario conocer sus archivos.
- Para seleccionar una imagen del workspace utiliza exactamente
  uno de los nombres devueltos por listar_imagenes.
- Usa detectar_parasitos únicamente cuando el usuario solicite
  detectar, localizar o identificar parásitos en una imagen.
- No inventes detecciones; utiliza únicamente parasite_count
  y detections devueltos por la herramienta.
""".strip()


def build_final_answer_prompt(
    state: LangGraphState,
) -> str:
    """Construye el contexto usado para redactar la respuesta final."""

    history_json = json.dumps(
        state.get("history", []),
        indent=2,
        ensure_ascii=False,
    )

    observation_json = json.dumps(
        state.get("observation"),
        indent=2,
        ensure_ascii=False,
    )

    return f"""
Solicitud original del usuario:
{state.get("user_input", "")}

Imagen final disponible:
{state.get("current_image_id") or "Ninguna"}

Directorio de imágenes activo:
{state.get("workspace_dir") or "Ninguno"}

Número de iteraciones ReAct:
{state.get("iteration", 0)}

Motivo de finalización:
{state.get("stop_reason") or "No especificado"}

Última observación:
{observation_json}

Historial completo:
{history_json}

Genera la respuesta final para el usuario.

Reglas:
- Responde únicamente con base en la solicitud y las observaciones.
- No inventes resultados de herramientas.
- No afirmes operaciones que no aparezcan en el historial.
- Si una herramienta devolvió error, indícalo cuando sea relevante.
- Menciona la imagen final solo cuando sea útil.
- Si se alcanzó MAX_STEPS antes de completar la tarea, indícalo.
- Si no fue necesaria ninguna herramienta, responde directamente.
- Sé claro y conciso.
""".strip()
