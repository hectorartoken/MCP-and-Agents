"""Adaptación entre LangSmith Chat y el estado interno del agente.

LangSmith entrega la conversación como HumanMessage/AIMessage. Las herramientas
del proyecto trabajan con un image_id local. Este módulo traduce el último
mensaje humano a texto del turno actual + current_image_id.
"""

from __future__ import annotations

import base64
from typing import Any

from langchain_core.messages import HumanMessage

from app.agent.langgraph_state import LangGraphState
from app.tools.image_tools import save_chat_image


def _decode_base64_image(encoded_data: str) -> bytes:
    """Decodifica una imagen base64 y falla con un mensaje legible."""

    try:
        return base64.b64decode(encoded_data, validate=True)
    except (ValueError, base64.binascii.Error) as error:
        raise ValueError(
            "La imagen adjunta contiene base64 inválido."
        ) from error


def _filename_from_metadata(
    block: dict[str, Any],
) -> str | None:
    """Obtiene el nombre de archivo enviado por LangSmith, si existe."""

    metadata = block.get("metadata")
    if not isinstance(metadata, dict):
        return None

    filename = metadata.get("filename")
    if not isinstance(filename, str):
        return None

    filename = filename.strip()
    return filename or None


def _save_image_block(
    block: dict[str, Any],
) -> str:
    """Guarda un bloque de imagen base64 y devuelve el image_id local."""

    mime_type = block.get("mime_type")
    suggested_filename = _filename_from_metadata(block)

    # Formato observado en LangSmith Studio:
    # {
    #   "type": "image",
    #   "data": "...",
    #   "source_type": "base64",
    #   "mime_type": "image/jpeg",
    #   "metadata": {"filename": "muestra.jpg"}
    # }
    if block.get("source_type") == "base64":
        encoded_data = block.get("data")

        if (
            isinstance(encoded_data, str)
            and encoded_data.strip()
        ):
            return save_chat_image(
                image_data=_decode_base64_image(
                    encoded_data
                ),
                mime_type=(
                    mime_type
                    if isinstance(mime_type, str)
                    else None
                ),
                suggested_filename=(
                    suggested_filename
                ),
            )

    # Compatibilidad con bloques normalizados por LangChain.
    encoded_data = block.get("base64")

    if (
        isinstance(encoded_data, str)
        and encoded_data.strip()
    ):
        return save_chat_image(
            image_data=_decode_base64_image(
                encoded_data
            ),
            mime_type=(
                mime_type
                if isinstance(mime_type, str)
                else None
            ),
            suggested_filename=(
                suggested_filename
            ),
        )

    return ""


def extract_chat_input(
    state: LangGraphState,
) -> tuple[str, str]:
    """Extrae texto e imagen del último HumanMessage.

    Si el turno no incluye una imagen nueva, se conserva current_image_id.
    Esto permite conversaciones como: "ahora rótala 90 grados".
    """

    current_image_id = state.get(
        "current_image_id",
        "",
    )

    for message in reversed(
        state.get("messages", [])
    ):
        if not isinstance(
            message,
            HumanMessage,
        ):
            continue

        if isinstance(
            message.content,
            str,
        ):
            return (
                message.content.strip(),
                current_image_id,
            )

        if not isinstance(
            message.content,
            list,
        ):
            continue

        text_parts: list[str] = []
        image_id = ""

        for block in message.content:
            if isinstance(block, str):
                text_parts.append(block)
                continue

            if not isinstance(block, dict):
                continue

            block_type = block.get("type")

            if block_type == "text":
                text = block.get("text")
                if isinstance(text, str):
                    text_parts.append(text)
                continue

            if block_type == "image":
                saved_image_id = (
                    _save_image_block(block)
                )
                if saved_image_id:
                    image_id = saved_image_id

        user_input = " ".join(
            part.strip()
            for part in text_parts
            if part.strip()
        ).strip()

        if not user_input and image_id:
            user_input = (
                "Analiza la imagen adjunta."
            )

        return (
            user_input,
            image_id or current_image_id,
        )

    return "", current_image_id
