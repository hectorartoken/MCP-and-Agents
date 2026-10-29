from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]

LOGS_DIR = PROJECT_ROOT / "logs"
RUNS_DIR = LOGS_DIR / "runs"

LOGS_DIR.mkdir(parents=True, exist_ok=True)
RUNS_DIR.mkdir(parents=True, exist_ok=True)

SUMMARY_LOG_PATH = LOGS_DIR / "agent_runs.jsonl"


def now_iso() -> str:
    """
    Devuelve fecha y hora actual en formato ISO.
    Esta fecha se guarda dentro del JSON, no como nombre de archivo.
    """
    return datetime.now(timezone.utc).isoformat()


def sanitize_filename(value: str) -> str:
    """
    Limpia un texto para que pueda usarse como nombre de archivo en Windows.
    """
    value = re.sub(r'[<>:"/\\|?*]', "_", value)
    value = value.strip()

    if not value:
        return "run"

    return value


def save_run_detail(request_id: str, data: dict[str, Any]) -> Path:
    """
    Guarda un archivo JSON completo para una petición individual.
    """
    safe_request_id = sanitize_filename(request_id)
    path = RUNS_DIR / f"{safe_request_id}.json"

    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return path


def append_summary_log(data: dict[str, Any]) -> None:
    """
    Agrega una línea JSON al archivo general de logs.
    Cada línea representa una petición.
    """
    if LOGS_DIR.exists() and not LOGS_DIR.is_dir():
        raise RuntimeError(
            f"La ruta {LOGS_DIR} existe, pero no es una carpeta."
        )

    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    with open(SUMMARY_LOG_PATH, "a", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(data, ensure_ascii=False) + "\n")


def extract_usage(usage: Any) -> dict[str, Any]:
    """
    Extrae tokens de forma segura desde response.usage.
    """
    if usage is None:
        return {
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "cached_tokens": 0,
            "reasoning_tokens": 0,
        }

    if hasattr(usage, "model_dump"):
        usage_dict = usage.model_dump()
    elif isinstance(usage, dict):
        usage_dict = usage
    else:
        usage_dict = {}

    input_tokens = usage_dict.get("input_tokens", 0)
    output_tokens = usage_dict.get("output_tokens", 0)
    total_tokens = usage_dict.get("total_tokens", 0)

    input_details = usage_dict.get("input_tokens_details") or {}
    output_details = usage_dict.get("output_tokens_details") or {}

    cached_tokens = input_details.get("cached_tokens", 0)
    reasoning_tokens = output_details.get("reasoning_tokens", 0)

    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "cached_tokens": cached_tokens,
        "reasoning_tokens": reasoning_tokens,
        "raw_usage": usage_dict,
    }