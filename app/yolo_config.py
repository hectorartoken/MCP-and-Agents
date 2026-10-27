"""
Configuración del modelo YOLO utilizado por
las herramientas de detección.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parents[1]
)

ENV_PATH = (
    PROJECT_ROOT
    / ".env"
)

load_dotenv(
    ENV_PATH,
    override=False,
)


def _resolve_weights_path() -> Path:
    """
    Obtiene la ruta absoluta a los pesos YOLO.
    """

    configured_path = os.getenv(
        "YOLO_WEIGHTS_PATH",
        "weights/best.pt",
    )

    path = Path(
        configured_path
    ).expanduser()

    if not path.is_absolute():
        path = (
            PROJECT_ROOT
            / path
        )

    return path.resolve()


YOLO_WEIGHTS_PATH = (
    _resolve_weights_path()
)

YOLO_DEFAULT_CONFIDENCE = float(
    os.getenv(
        "YOLO_CONFIDENCE",
        "0.25",
    )
)

YOLO_IMAGE_SIZE = int(
    os.getenv(
        "YOLO_IMAGE_SIZE",
        "640",
    )
)