from __future__ import annotations

import json
import time

from pathlib import Path
from typing import Any, Literal

import base64

from langgraph.graph import (
    END,
    START,
    StateGraph,
)

from langgraph.errors import (
    GraphRecursionError,
)

from pydantic import ValidationError

from app.agent_contracts import (
    ACTION_SCHEMA,
    AgentAction,
)
from app.langgraph_state import (
    LangGraphInput,
    LangGraphState,
)

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
)

from langgraph.types import Overwrite

from app.llm_client import LLMClient

from app.tools.image_tools import (
    analizar_imagen,
    convertir_blanco_negro,
    delete_output_image,
    inspeccionar_imagen,
    rotar_imagen,
    save_chat_image,
)

PROJECT_ROOT = Path(
    __file__
).resolve().parents[1]

PROMPTS_DIR = (
    PROJECT_ROOT
    / "prompts"
)

MAX_STEPS = 10

GRAPH_RECURSION_LIMIT = (
    MAX_STEPS * 4
    + 10
)

def get_llm_client() -> LLMClient:
    """
    Crea el cliente LLM usando la configuración
    disponible en el entorno del proceso.

    Esto permite ejecutar el mismo grafo desde:
    - Python
    - langgraph dev
    - LangSmith Studio
    """

    return LLMClient()

def load_prompt(
    filename: str,
) -> str:
    """
    Carga un prompt desde prompts/.
    """

    path = (
        PROMPTS_DIR
        / filename
    )

    if not path.exists():
        raise FileNotFoundError(
            f"No existe el prompt: {path}"
        )

    return path.read_text(
        encoding="utf-8"
    )

def get_current_user_input(
    state: LangGraphState,
) -> str:
    """
    Obtiene el texto del último mensaje
    enviado por el usuario.
    """

    messages = state.get(
        "messages",
        [],
    )

    for message in reversed(messages):

        if not isinstance(
            message,
            HumanMessage,
        ):
            continue

        content = message.content

        if isinstance(content, str):
            return content.strip()

        if isinstance(content, list):

            text_parts: list[str] = []

            for block in content:

                if not isinstance(
                    block,
                    dict,
                ):
                    continue

                text = block.get(
                    "text"
                )

                if isinstance(
                    text,
                    str,
                ):
                    text_parts.append(
                        text
                    )

            return " ".join(
                text_parts
            ).strip()

    return ""

def get_last_user_message(
    messages: list[BaseMessage],
) -> str:
    """
    Obtiene el texto del último mensaje humano.
    """

    for message in reversed(messages):

        if not isinstance(
            message,
            HumanMessage,
        ):
            continue

        content = message.content

        if isinstance(content, str):
            return content.strip()

        if isinstance(content, list):

            parts: list[str] = []

            for block in content:

                if isinstance(block, str):
                    parts.append(block)

                elif isinstance(
                    block,
                    dict,
                ):

                    text = block.get(
                        "text"
                    )

                    if isinstance(
                        text,
                        str,
                    ):
                        parts.append(text)

            return " ".join(
                parts
            ).strip()

    return ""

def get_completed_operations(
    history: list[dict[str, Any]],
) -> list[str]:
    """
    Resume las operaciones que terminaron
    correctamente.

    También cuenta repeticiones.
    """

    counts: dict[str, int] = {}

    for step in history:

        observation = step.get(
            "observation"
        )

        if not observation:
            continue

        if (
            observation.get("status")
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

            degrees = action.get(
                "rotation_degrees",
                0,
            )

            operation = (
                f"rotar_imagen"
                f"({degrees} grados)"
            )

        else:
            operation = tool_name

        if not operation:
            continue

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
    """
    Construye el prompt para la siguiente
    decisión Reason / Action.
    """

    history = state.get(
        "history",
        [],
    )

    history_json = json.dumps(
        history,
        indent=2,
        ensure_ascii=False,
    )

    completed_operations = (
        get_completed_operations(
            history
        )
    )

    completed_json = json.dumps(
        completed_operations,
        indent=2,
        ensure_ascii=False,
    )

    return f"""
Solicitud original del usuario:
{state["user_input"]}

Imagen actualmente disponible:
{state.get("current_image_id") or "Ninguna"}

Iteración:
{next_iteration}

Historial ReAct:
{history_json}

Operaciones completadas correctamente:
{completed_json}

Herramientas disponibles:

inspeccionar_imagen
- Obtiene dimensiones, formato, tamaño,
  modo y metadatos.
- Requiere image_id.

analizar_imagen
- Calcula estadísticas de brillo,
  intensidad y canales RGB.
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
- Utilizar cuando la solicitud no requiera
  ninguna herramienta o falte información
  indispensable.

finalizar
- Seleccionar únicamente cuando todas las
  tareas explícitas de la solicitud original
  hayan sido completadas.

Reglas:

- Selecciona exactamente una acción.
- Revisa primero la solicitud original.
- Después revisa el historial.
- Ejecuta únicamente operaciones necesarias
  para satisfacer la solicitud.
- No agregues operaciones que el usuario
  no haya solicitado.
- No repitas una transformación si ya fue
  ejecutada el número solicitado de veces.
- target_repetitions representa el número TOTAL
  de veces solicitado por el usuario.
- "rota 90 grados" implica
  target_repetitions = 1.
- "rota dos veces 90 grados" implica
  target_repetitions = 2.
- Mantén target_repetitions constante para
  la misma tarea entre iteraciones.
- Una nueva current_image_id no reinicia
  el contador de repeticiones.
- Si todas las tareas explícitas ya están
  completadas, selecciona finalizar.
- Nunca inventes image_id.
- reason_summary debe ser breve.
- No incluyas razonamiento interno detallado.
"""

def execute_image_action(
    action: AgentAction,
) -> dict[str, Any]:
    """
    Ejecuta una acción de imagen ya validada.

    Esta función no interpreta lenguaje natural.
    Únicamente despacha la acción hacia la tool
    correspondiente.
    """

    if action.tool_name == "inspeccionar_imagen":
        return inspeccionar_imagen(
            image_id=action.image_id,
        )

    if action.tool_name == "analizar_imagen":
        return analizar_imagen(
            image_id=action.image_id,
        )

    if action.tool_name == "rotar_imagen":
        return rotar_imagen(
            image_id=action.image_id,
            rotation_degrees=(
                action.rotation_degrees
            ),
        )

    if (
        action.tool_name
        == "convertir_blanco_negro"
    ):
        return convertir_blanco_negro(
            image_id=action.image_id,
        )

    return {
        "status": "error",
        "tool": "execute_image_action",
        "error_type": "UnsupportedActionError",
        "message": (
            f"La acción {action.tool_name!r} "
            "no debe ejecutarse como tool."
        ),
    }

def count_successful_transformations(
    history: list[dict[str, Any]],
    tool_name: str,
    rotation_degrees: int = 0,
) -> int:
    """
    Cuenta cuántas veces una transformación
    específica terminó correctamente.
    """

    count = 0

    for step in history:

        observation = step.get(
            "observation"
        )

        if not observation:
            continue

        if observation.get("status") != "success":
            continue

        previous_action = step.get(
            "action",
            {},
        )

        if previous_action.get("tool_name") != tool_name:
            continue

        if tool_name == "rotar_imagen":

            previous_degrees = (
                previous_action.get(
                    "rotation_degrees",
                    0,
                )
            )

            if (
                previous_degrees
                == rotation_degrees
            ):
                count += 1

        elif (
            tool_name
            == "convertir_blanco_negro"
        ):
            count += 1

    return count

def decode_data_url(
    data_url: str,
) -> tuple[bytes, str]:
    """
    Convierte:

    data:image/png;base64,...

    en bytes + MIME type.
    """

    if not data_url.startswith(
        "data:"
    ):

        raise ValueError(
            "La URL recibida no es "
            "una data URL."
        )

    header, encoded = (
        data_url.split(
            ",",
            1,
        )
    )

    mime_type = (
        header
        .split(";", 1)[0]
        .replace("data:", "")
    )

    image_data = (
        base64.b64decode(
            encoded
        )
    )

    return (
        image_data,
        mime_type,
    )

def extract_chat_input(
    state: LangGraphState,
) -> tuple[str, str]:
    """
    Extrae del último HumanMessage:

    - el texto del usuario
    - la imagen adjunta, si existe

    Si encuentra una imagen de LangSmith Chat
    en formato base64, la guarda en uploads/
    y devuelve su image_id.
    """

    messages = state.get(
        "messages",
        [],
    )

    for message in reversed(
        messages
    ):
        if not isinstance(
            message,
            HumanMessage,
        ):
            continue

        text_parts: list[str] = []
        image_id = ""

        # ---------------------------------
        # MENSAJE SOLO TEXTO
        # ---------------------------------

        if isinstance(
            message.content,
            str,
        ):
            user_input = (
                message.content.strip()
            )

            return (
                user_input,
                state.get(
                    "current_image_id",
                    "",
                ),
            )

        # ---------------------------------
        # MENSAJE MULTIMODAL
        # ---------------------------------

        content = message.content

        if not isinstance(
            content,
            list,
        ):
            continue

        for block in content:
            if not isinstance(
                block,
                dict,
            ):
                continue

            block_type = block.get(
                "type"
            )

            # -----------------------------
            # BLOQUE DE TEXTO
            # -----------------------------

            if block_type == "text":
                text = block.get(
                    "text",
                    "",
                )

                if isinstance(
                    text,
                    str,
                ):
                    text_parts.append(
                        text
                    )

            # -----------------------------
            # BLOQUE DE IMAGEN
            # Formato real observado:
            # {
            #   "type": "image",
            #   "data": "...",
            #   "source_type": "base64",
            #   "mime_type": "image/jpeg",
            #   "metadata": {"filename": "..."}
            # }
            # -----------------------------

            elif block_type == "image":
                source_type = block.get(
                    "source_type",
                    "",
                )

                mime_type = block.get(
                    "mime_type"
                )

                metadata = block.get(
                    "metadata",
                    {}
                )

                suggested_filename = None

                if isinstance(
                    metadata,
                    dict,
                ):
                    filename = metadata.get(
                        "filename"
                    )

                    if isinstance(
                        filename,
                        str,
                    ) and filename.strip():
                        suggested_filename = (
                            filename.strip()
                        )

                # Caso real de LangSmith Chat:
                # source_type = "base64"
                # data = "<base64>"
                if source_type == "base64":
                    encoded_data = block.get(
                        "data"
                    )

                    if isinstance(
                        encoded_data,
                        str,
                    ) and encoded_data.strip():

                        image_data = (
                            base64.b64decode(
                                encoded_data
                            )
                        )

                        image_id = (
                            save_chat_image(
                                image_data=(
                                    image_data
                                ),
                                mime_type=(
                                    mime_type
                                ),
                                suggested_filename=(
                                    suggested_filename
                                ),
                            )
                        )

                # Compatibilidad adicional
                # si en otro entorno aparece
                # base64 en otra llave.
                elif isinstance(
                    block.get("base64"),
                    str,
                ):
                    image_data = (
                        base64.b64decode(
                            block["base64"]
                        )
                    )

                    image_id = (
                        save_chat_image(
                            image_data=(
                                image_data
                            ),
                            mime_type=(
                                mime_type
                            ),
                            suggested_filename=(
                                suggested_filename
                            ),
                        )
                    )

        user_input = " ".join(
            text_parts
        ).strip()

        if (
            not user_input
            and image_id
        ):
            user_input = (
                "Analiza la imagen adjunta."
            )

        if not image_id:
            image_id = state.get(
                "current_image_id",
                "",
            )

        return (
            user_input,
            image_id,
        )

    return (
        "",
        state.get(
            "current_image_id",
            "",
        ),
    )

def prepare_turn_node(
    state: LangGraphState,
) -> dict[str, Any]:
    """
    Prepara el turno actual a partir del último
    HumanMessage del chat.
    """

    (
        user_input,
        current_image_id,
    ) = extract_chat_input(
        state
    )

    if not user_input:
        raise ValueError(
            "No se encontró una solicitud "
            "válida en el mensaje."
        )

    return {
        "user_input": user_input,

        "current_image_id": current_image_id,

        "iteration": 0,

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
    }

def reason_action_node(
    state: LangGraphState,
) -> dict[str, Any]:
    """
    Nodo Reason / Action.

    El LLM analiza el estado completo
    y propone exactamente una acción.
    """

    next_iteration = (
        state.get("iteration", 0)
        + 1
    )

    try:

        llm = get_llm_client()

        system_prompt = load_prompt(
            "react_system_prompt.txt"
        )

        user_prompt = (
            build_action_prompt(
                state=state,
                next_iteration=(
                    next_iteration
                ),
            )
        )

        llm_result = (
            llm.generate_json(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                schema_name="agent_action",
                schema=ACTION_SCHEMA,
            )
        )

        raw_action = json.loads(
            llm_result.output
        )

        action = (
            AgentAction.model_validate(
                raw_action
            )
        )

        usage = (
            llm_result.usage
            or {}
        )

        action_metadata = {
            "response_id": (
                llm_result.response_id
            ),

            "model": (
                llm_result.model
            ),

            "elapsed_ms": (
                llm_result.elapsed_ms
            ),

            "usage": usage,
        }

        return {
            "iteration": (
                next_iteration
            ),

            "action": (
                action.model_dump()
            ),

            "action_metadata": (
                action_metadata
            ),

            "observation": None,

            "validation_status": (
                "pending"
            ),

            "validation_message": "",

            # Reducers:
            # estos valores se SUMAN.
            "llm_calls": 1,

            "action_selection_time_ms": (
                float(
                    llm_result.elapsed_ms
                )
            ),

            "input_tokens": (
                usage.get(
                    "input_tokens",
                    0,
                )
            ),

            "output_tokens": (
                usage.get(
                    "output_tokens",
                    0,
                )
            ),

            "total_tokens": (
                usage.get(
                    "total_tokens",
                    0,
                )
            ),

            "cached_tokens": (
                usage.get(
                    "cached_tokens",
                    0,
                )
            ),

            "reasoning_tokens": (
                usage.get(
                    "reasoning_tokens",
                    0,
                )
            ),
        }

    except (
        json.JSONDecodeError,
        ValidationError,
    ) as error:

        fallback_action = AgentAction(
            tool_name=(
                "responder_sin_herramienta"
            ),
            image_id="",
            rotation_degrees=0,
            target_repetitions=1,
            reason_summary=(
                "La salida del LLM no cumplió "
                "el esquema esperado."
            ),
        )

        return {
            "iteration": next_iteration,

            "action": (
                fallback_action.model_dump()
            ),

            "action_metadata": {
                "status": "error",
                "error_type": (
                    type(error).__name__
                ),
                "message": str(error),
            },

            "observation": {
                "status": "error",
                "tool": "reason_action",
                "error_type": (
                    type(error).__name__
                ),
                "message": str(error),
            },

            "validation_status": "error",

            "validation_message": str(
                error
            ),

            "finished": True,

            "stop_reason": (
                "La salida estructurada del "
                "LLM fue inválida."
            ),
        }

    except Exception as error:

        fallback_action = AgentAction(
            tool_name=(
                "responder_sin_herramienta"
            ),
            image_id="",
            rotation_degrees=0,
            target_repetitions=1,
            reason_summary=(
                "No fue posible seleccionar "
                "la siguiente acción."
            ),
        )

        return {
            "iteration": next_iteration,

            "action": (
                fallback_action.model_dump()
            ),

            "action_metadata": {
                "status": "error",
                "error_type": (
                    type(error).__name__
                ),
                "message": str(error),
            },

            "observation": {
                "status": "error",
                "tool": "reason_action",
                "error_type": (
                    type(error).__name__
                ),
                "message": str(error),
            },

            "validation_status": "error",

            "validation_message": str(
                error
            ),

            "finished": True,

            "stop_reason": (
                "Falló la selección de "
                "la siguiente acción."
            ),
        }

def build_initial_state(
    user_input: str,
    current_image_id: str = "",
) -> LangGraphState:
    """
    Genera un estado inicial completo
    para una ejecución independiente.
    """

    return {
        "user_input": user_input,

        "current_image_id": (
            current_image_id
        ),

        "iteration": 0,

        "history": [],

        "action": None,

        "action_metadata": None,

        "validation_status": (
            "not_started"
        ),

        "validation_message": "",

        "observation": None,

        "finished": False,

        "stop_reason": "",

        "final_answer": "",

        "final_answer_metadata": None,

        "final_answer_time_ms": 0.0,

        "llm_calls": 0,

        "action_selection_time_ms": 0.0,

        "tool_execution_time_ms": 0.0,

        "input_tokens": 0,

        "output_tokens": 0,

        "total_tokens": 0,

        "cached_tokens": 0,

        "reasoning_tokens": 0,
    }

def validation_node(
    state: LangGraphState,
) -> dict[str, Any]:
    """
    Valida y normaliza la acción propuesta
    por el LLM.

    Este nodo NO decide la intención del usuario.
    Solo valida argumentos y acciones de control.
    """
    if (
        state.get("finished", False)
        and state.get("validation_status") == "error"
    ):
        return {}

    raw_action = state.get(
        "action"
    )

    # -------------------------------------------------
    # ACCIÓN INEXISTENTE
    # -------------------------------------------------

    if raw_action is None:

        fallback_action = AgentAction(
            tool_name=(
                "responder_sin_herramienta"
            ),
            image_id="",
            rotation_degrees=0,
            target_repetitions=1,
            reason_summary=(
                "No existe una acción para validar."
            ),
        )

        observation = {
            "status": "error",
            "tool": "validation",
            "error_type": "MissingActionError",
            "message": (
                "El nodo de razonamiento no "
                "produjo una acción."
            ),
        }

        return {
            "action": (
                fallback_action.model_dump()
            ),

            "observation": observation,

            "validation_status": "error",

            "validation_message": (
                observation["message"]
            ),

            "finished": True,

            "stop_reason": (
                observation["message"]
            ),

            "history": [
                {
                    "iteration": (
                        state["iteration"]
                    ),
                    "action": (
                        fallback_action.model_dump()
                    ),
                    "observation": observation,
                }
            ],
        }

    # -------------------------------------------------
    # VALIDACIÓN PYDANTIC
    # -------------------------------------------------

    try:
        action = AgentAction.model_validate(
            raw_action
        )

    except ValidationError as error:

        fallback_action = AgentAction(
            tool_name=(
                "responder_sin_herramienta"
            ),
            image_id="",
            rotation_degrees=0,
            target_repetitions=1,
            reason_summary=(
                "La acción no cumplió "
                "el esquema esperado."
            ),
        )

        observation = {
            "status": "error",
            "tool": "validation",
            "error_type": "ValidationError",
            "message": str(error),
        }

        return {
            "action": (
                fallback_action.model_dump()
            ),

            "observation": observation,

            "validation_status": "error",

            "validation_message": str(
                error
            ),

            "finished": True,

            "stop_reason": (
                "La acción propuesta no "
                "cumplió el esquema."
            ),

            "history": [
                {
                    "iteration": (
                        state["iteration"]
                    ),
                    "action": (
                        fallback_action.model_dump()
                    ),
                    "observation": observation,
                }
            ],
        }

    original_action = action.model_dump()

    # -------------------------------------------------
    # ACCIONES DE CONTROL
    # -------------------------------------------------

    if action.tool_name in {
        "finalizar",
        "responder_sin_herramienta",
    }:

        action = AgentAction(
            tool_name=action.tool_name,
            image_id="",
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
                {
                    "iteration": (
                        state["iteration"]
                    ),
                    "action": (
                        action.model_dump()
                    ),
                    "observation": observation,
                }
            ],
        }

    # -------------------------------------------------
    # VALIDAR IMAGE_ID
    # -------------------------------------------------

    image_id = action.image_id.strip()

    if not image_id:

        fallback_action = AgentAction(
            tool_name=(
                "responder_sin_herramienta"
            ),
            image_id="",
            rotation_degrees=0,
            target_repetitions=1,
            reason_summary=(
                "La acción requiere una imagen, "
                "pero no existe image_id."
            ),
        )

        observation = {
            "status": "error",
            "tool": "validation",
            "error_type": "MissingImageError",
            "message": (
                "La herramienta seleccionada "
                "requiere una imagen."
            ),
        }

        return {
            "action": (
                fallback_action.model_dump()
            ),

            "observation": observation,

            "validation_status": "error",

            "validation_message": (
                observation["message"]
            ),

            "finished": True,

            "stop_reason": (
                observation["message"]
            ),

            "history": [
                {
                    "iteration": (
                        state["iteration"]
                    ),
                    "action": (
                        fallback_action.model_dump()
                    ),
                    "observation": observation,
                }
            ],
        }

    # -------------------------------------------------
    # SEGURIDAD DE RUTA
    # -------------------------------------------------

    if (
        "/" in image_id
        or "\\" in image_id
        or ".." in image_id
    ):

        fallback_action = AgentAction(
            tool_name=(
                "responder_sin_herramienta"
            ),
            image_id="",
            rotation_degrees=0,
            target_repetitions=1,
            reason_summary=(
                "El image_id seleccionado "
                "no es válido."
            ),
        )

        observation = {
            "status": "error",
            "tool": "validation",
            "error_type": "InvalidImageIdError",
            "message": (
                "Solo se permiten identificadores "
                "de imagen, no rutas arbitrarias."
            ),
        }

        return {
            "action": (
                fallback_action.model_dump()
            ),

            "observation": observation,

            "validation_status": "error",

            "validation_message": (
                observation["message"]
            ),

            "finished": True,

            "stop_reason": (
                observation["message"]
            ),

            "history": [
                {
                    "iteration": (
                        state["iteration"]
                    ),
                    "action": (
                        fallback_action.model_dump()
                    ),
                    "observation": observation,
                }
            ],
        }

    # -------------------------------------------------
    # NORMALIZAR ROTACIÓN
    # -------------------------------------------------

    if action.tool_name == "rotar_imagen":

        degrees = int(
            action.rotation_degrees
        )

        # Nuestro contrato indica que 0 significa:
        # "el modelo no especificó grados".
        if degrees == 0:
            degrees = 90

        normalized_action = AgentAction(
            tool_name="rotar_imagen",
            image_id=image_id,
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
            rotation_degrees=0,
            target_repetitions=(
                action.target_repetitions
            ),
            reason_summary=(
                action.reason_summary
            ),
        )

    # -------------------------------------------------
    # DETECTAR SI LA VALIDACIÓN MODIFICÓ ALGO
    # -------------------------------------------------

    normalized_dump = (
        normalized_action.model_dump()
    )

    validation_status = (
        "success"
        if normalized_dump == original_action
        else "modified"
    )

    validation_message = ""

    if validation_status == "modified":
        validation_message = (
            "La acción fue normalizada antes "
            "de ejecutar la herramienta."
        )

    return {
        "action": normalized_dump,

        "validation_status": (
            validation_status
        ),

        "validation_message": (
            validation_message
        ),

        "observation": None,
    }

def was_generated_in_current_run(
    history: list[dict[str, Any]],
    image_id: str,
) -> bool:
    """
    Comprueba si una imagen fue generada
    durante la ejecución actual del agente.

    Esto permite distinguir:
    - resultados anteriores que debemos conservar;
    - imágenes intermedias del run actual.
    """

    if not image_id:
        return False

    for step in history:

        observation = step.get(
            "observation"
        )

        if not observation:
            continue

        if observation.get("status") != "success":
            continue

        if (
            observation.get(
                "output_image_id"
            )
            == image_id
        ):
            return True

    return False

def act_observe_node(
    state: LangGraphState,
) -> dict[str, Any]:
    """
    Ejecuta la acción validada y registra
    su observación.

    También controla las repeticiones
    solicitadas por el usuario.
    """

    raw_action = state.get(
        "action"
    )

    if raw_action is None:

        observation = {
            "status": "error",
            "tool": "act_observe",
            "error_type": "MissingActionError",
            "message": (
                "No existe una acción para ejecutar."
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
            "error_type": "ValidationError",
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

    # -------------------------------------------------
    # CONTROL DE REPETICIONES
    # -------------------------------------------------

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

    controlled_transformation = (
        action.tool_name
        in {
            "rotar_imagen",
            "convertir_blanco_negro",
        }
    )

    if (
        controlled_transformation
        and completed_repetitions
        >= action.target_repetitions
    ):

        observation = {
            "status": (
                "repetition_limit_reached"
            ),

            "tool": (
                action.tool_name
            ),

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
                {
                    "iteration": (
                        state["iteration"]
                    ),

                    "action": (
                        action.model_dump()
                    ),

                    "observation": (
                        observation
                    ),
                }
            ],
        }

    # -------------------------------------------------
    # EJECUTAR TOOL
    # -------------------------------------------------
    previous_image_id = state.get(
        "current_image_id",
        "",
    )

    tool_start = time.perf_counter()

    try:

        observation = execute_image_action(
            action
        )

    except Exception as error:

        observation = {
            "status": "error",

            "tool": (
                action.tool_name
            ),

            "error_type": (
                type(error).__name__
            ),

            "message": str(
                error
            ),
        }

    tool_execution_time_ms = round(
        (
            time.perf_counter()
            - tool_start
        )
        * 1000,
        3,
    )

    # -------------------------------------------------
    # ACTUALIZAR IMAGEN ACTUAL
    # -------------------------------------------------

    updates: dict[str, Any] = {
        "observation": observation,

        "history": [
            {
                "iteration": (
                    state["iteration"]
                ),

                "action": (
                    action.model_dump()
                ),

                "observation": (
                    observation
                ),
            }
        ],

        # Reducer operator.add:
        # se acumula automáticamente.
        "tool_execution_time_ms": (
            tool_execution_time_ms
        ),
    }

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

        if (previous_was_generated and previous_image_id) != output_image_id:

            deleted = delete_output_image(
                previous_image_id
            )

            if deleted:
                observation[
                    "deleted_intermediate_image_id"
                ] = previous_image_id

    return updates

def final_answer_node(
    state: LangGraphState,
) -> dict[str, Any]:
    """
    Genera la respuesta final después de que
    el ciclo ReAct haya terminado.
    """

    # -----------------------------------------
    # DETERMINAR MOTIVO DE FINALIZACIÓN
    # -----------------------------------------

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

    # -----------------------------------------
    # CONSTRUIR PROMPTS
    # -----------------------------------------

    try:
        llm = get_llm_client()

        system_prompt = load_prompt(
            "final_answer_prompt.txt"
        )

        user_prompt = (
            build_final_answer_prompt(
                state
            )
        )

    except Exception as error:

        return {
            "finished": True,

            "stop_reason": (
                stop_reason
            ),

            "final_answer": (
                "El ciclo terminó, pero no fue "
                "posible construir la respuesta final."
            ),

            "final_answer_metadata": {
                "status": "error",
                "error_type": (
                    type(error).__name__
                ),
                "message": str(error),
            },

            "final_answer_time_ms": 0.0,
        }

    # -----------------------------------------
    # LLAMADA FINAL AL LLM
    # -----------------------------------------

    call_start = time.perf_counter()

    try:

        llm_result = (
            llm.generate_text(
                system_prompt=(
                    system_prompt
                ),
                user_prompt=(
                    user_prompt
                ),
            )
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

            "stop_reason": (
                stop_reason
            ),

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

                "elapsed_ms": (
                    elapsed_ms
                ),

                "usage": usage,
            },

            "final_answer_time_ms": (
                elapsed_ms
            ),

            # Reducer operator.add
            "llm_calls": 1,

            "input_tokens": (
                usage.get(
                    "input_tokens",
                    0,
                )
            ),

            "output_tokens": (
                usage.get(
                    "output_tokens",
                    0,
                )
            ),

            "total_tokens": (
                usage.get(
                    "total_tokens",
                    0,
                )
            ),

            "cached_tokens": (
                usage.get(
                    "cached_tokens",
                    0,
                )
            ),

            "reasoning_tokens": (
                usage.get(
                    "reasoning_tokens",
                    0,
                )
            ),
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

        return {
            "finished": True,

            "stop_reason": (
                stop_reason
            ),

            "final_answer": (
                "El ciclo ReAct terminó, pero "
                "no fue posible generar la "
                "respuesta final mediante el LLM."
            ),

            "final_answer_metadata": {
                "status": "error",
                "error_type": (
                    type(error).__name__
                ),
                "message": str(error),
                "elapsed_ms": (
                    elapsed_ms
                ),
            },

            "final_answer_time_ms": (
                elapsed_ms
            ),

            # Se intentó una llamada al LLM.
            "llm_calls": 1,
        }

def build_final_answer_prompt(
    state: LangGraphState,
) -> str:
    """
    Construye el contexto completo que recibirá
    el LLM para generar la respuesta final.
    """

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
{state["user_input"]}

Imagen inicial:
La imagen utilizada al comenzar la petición no necesita
ser mencionada salvo que sea relevante.

Imagen final disponible:
{state.get("current_image_id") or "Ninguna"}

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

- Responde únicamente con base en la solicitud original
  y en las observaciones obtenidas.
- No inventes resultados de herramientas.
- No afirmes que se ejecutó una operación que no aparezca
  en el historial.
- Si alguna herramienta devolvió un error, indícalo
  cuando sea relevante.
- Si se creó una nueva imagen, menciona la imagen final
  solamente cuando sea útil para la solicitud.
- Si se alcanzó el máximo de iteraciones antes de completar
  la tarea, indícalo claramente.
- Si no fue necesaria ninguna herramienta, responde
  directamente a la solicitud original.
- Sé claro y conciso.
"""

def route_after_validation(
    state: LangGraphState,
) -> Literal[
    "act_observe",
    "final_answer",
]:
    """
    Decide si ejecutar una tool
    o pasar a la respuesta final.
    """

    if state.get("finished", False):
        return "final_answer"

    return "act_observe"

def route_after_observe(
    state: LangGraphState,
) -> Literal[
    "reason_action",
    "final_answer",
]:
    """
    Decide si realizar otra iteración ReAct.
    """

    if state.get("finished", False):
        return "final_answer"

    if state["iteration"] >= MAX_STEPS:
        return "final_answer"

    return "reason_action"

def build_langgraph_agent():
    """
    Construye y compila el grafo ReAct.
    """

    builder = StateGraph(
        state_schema=LangGraphState,
        context_schema=LangGraphInput,
    )

    # ----------------------------
    # NODOS
    # ----------------------------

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

    builder.add_node(
        "prepare_turn",
        prepare_turn_node,
    )

    # ----------------------------
    # INICIO
    # ----------------------------

    builder.add_edge(
        START,
        "prepare_turn",
    )

    builder.add_edge(
        "prepare_turn",
        "reason_action",
    )

    # Reason → Validation

    builder.add_edge(
        "reason_action",
        "validate",
    )

    # Validation → Tool / Final

    builder.add_conditional_edges(
        "validate",
        route_after_validation,
        {
            "act_observe": "act_observe",
            "final_answer": "final_answer",
        },
    )

    # Observe → Reason / Final

    builder.add_conditional_edges(
        "act_observe",
        route_after_observe,
        {
            "reason_action": "reason_action",
            "final_answer": "final_answer",
        },
    )

    # Final → END

    builder.add_edge(
        "final_answer",
        END,
    )

    return builder.compile()

def run_langgraph_agent(
    user_input: str,
    current_image_id: str = "",
) -> dict[str, Any]:
    """
    Ejecuta el agente ReAct implementado
    mediante LangGraph.
    """

    total_start = time.perf_counter()

    # -----------------------------------------
    # ESTADO INICIAL
    # -----------------------------------------

    initial_state = (
        build_initial_state(
            user_input=user_input,
            current_image_id=(
                current_image_id
            ),
        )
    )

    # -----------------------------------------
    # EJECUTAR GRAFO
    # -----------------------------------------

    try:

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

        final_state = (
            langgraph_agent.invoke(
                graph_input,
                {
                    "recursion_limit": (
                        GRAPH_RECURSION_LIMIT
                    )
                },
            )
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

    # -----------------------------------------
    # MÉTRICAS FINALES
    # -----------------------------------------

    total_time_ms = round(
        (
            time.perf_counter()
            - total_start
        )
        * 1000,
        3,
    )

    metrics = {
        "total_time_ms": (
            total_time_ms
        ),

        "iterations": (
            final_state.get(
                "iteration",
                0,
            )
        ),

        "llm_calls": (
            final_state.get(
                "llm_calls",
                0,
            )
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
            "input_tokens": (
                final_state.get(
                    "input_tokens",
                    0,
                )
            ),

            "output_tokens": (
                final_state.get(
                    "output_tokens",
                    0,
                )
            ),

            "total_tokens": (
                final_state.get(
                    "total_tokens",
                    0,
                )
            ),

            "cached_tokens": (
                final_state.get(
                    "cached_tokens",
                    0,
                )
            ),

            "reasoning_tokens": (
                final_state.get(
                    "reasoning_tokens",
                    0,
                )
            ),
        },
    }

    return {
        "status": "success",

        "user_input": (
            user_input
        ),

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

        "metrics": metrics,

        "final_answer": (
            final_state.get(
                "final_answer",
                "",
            )
        ),

        "state": (
            final_state
        ),
    }

langgraph_agent = build_langgraph_agent()