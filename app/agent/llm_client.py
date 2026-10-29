from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

from app.agent.agent_logger import extract_usage


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = PROJECT_ROOT / ".env"

load_dotenv(ENV_PATH, override=True)


@dataclass
class LLMResult:
    """
    Resultado de una llamada al modelo de lenguaje.
    """
    output: str
    response_id: str | None
    model: str
    elapsed_ms: float
    usage: dict[str, Any]


class LLMClient:
    """
    Cliente simple para llamar a un modelo de lenguaje.

    Esta versión también registra metadatos útiles:
    - tiempo de respuesta
    - tokens usados
    - id de respuesta
    - modelo usado
    """

    def __init__(self) -> None:
        api_key = os.getenv("OPENAI_API_KEY")

        if not api_key:
            raise ValueError(
                f"No se encontró OPENAI_API_KEY. Revisa tu archivo: {ENV_PATH}"
            )

        self.client = OpenAI(api_key=api_key)
        self.model = os.getenv("OPENAI_MODEL", "gpt-5-mini")

    def generate_text(self, system_prompt: str, user_prompt: str) -> LLMResult:
        """
        Genera texto libre y devuelve metadatos de uso.
        """
        start_time = time.perf_counter()

        response = self.client.responses.create(
            model=self.model,
            input=[
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": user_prompt,
                },
            ],
        )

        elapsed_ms = (time.perf_counter() - start_time) * 1000

        return LLMResult(
            output=response.output_text,
            response_id=getattr(response, "id", None),
            model=getattr(response, "model", self.model),
            elapsed_ms=round(elapsed_ms, 3),
            usage=extract_usage(getattr(response, "usage", None)),
        )

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        schema_name: str,
        schema: dict[str, Any],
    ) -> LLMResult:
        """
        Solicita una respuesta JSON estructurada y devuelve metadatos.
        """
        start_time = time.perf_counter()

        response = self.client.responses.create(
            model=self.model,
            input=[
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": user_prompt,
                },
            ],
            text={
                "format": {
                    "type": "json_schema",
                    "name": schema_name,
                    "schema": schema,
                    "strict": True,
                }
            },
        )

        elapsed_ms = (time.perf_counter() - start_time) * 1000

        return LLMResult(
            output=response.output_text,
            response_id=getattr(response, "id", None),
            model=getattr(response, "model", self.model),
            elapsed_ms=round(elapsed_ms, 3),
            usage=extract_usage(getattr(response, "usage", None)),
        )