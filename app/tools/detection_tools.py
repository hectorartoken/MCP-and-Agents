"""
Herramientas de detección mediante Ultralytics YOLO.

La lógica de visión computacional permanece separada
del servidor MCP y del agente LangGraph.
"""

from __future__ import annotations

import json
from pathlib import Path
from threading import Lock
from typing import Any
from uuid import uuid4

from ultralytics import YOLO

from app.tools.image_tools import (
    get_safe_image_path,
)

from app.tools.workspace_tools import (
    resolve_workspace_directory,
)

from app.tools.yolo_config import (
    YOLO_DEFAULT_CONFIDENCE,
    YOLO_IMAGE_SIZE,
    YOLO_WEIGHTS_PATH,
)


_MODEL: YOLO | None = None

# Evita inferencias simultáneas sobre
# la misma instancia de YOLO.
_MODEL_LOCK = Lock()


def _get_model() -> YOLO:
    """
    Carga los pesos YOLO bajo demanda.

    Después de la primera carga reutiliza
    la misma instancia mientras el servidor
    MCP permanezca activo.
    """

    global _MODEL

    if _MODEL is not None:
        return _MODEL

    if not YOLO_WEIGHTS_PATH.exists():
        raise FileNotFoundError(
            "No se encontraron los pesos YOLO en: "
            f"{YOLO_WEIGHTS_PATH}"
        )

    if not YOLO_WEIGHTS_PATH.is_file():
        raise ValueError(
            "YOLO_WEIGHTS_PATH no corresponde "
            "a un archivo."
        )

    _MODEL = YOLO(
        str(
            YOLO_WEIGHTS_PATH
        )
    )

    return _MODEL


def _class_name(
    names: Any,
    class_id: int,
) -> str:
    """
    Obtiene de forma segura el nombre de
    una clase devuelta por Ultralytics.
    """

    if isinstance(
        names,
        dict,
    ):
        return str(
            names.get(
                class_id,
                class_id,
            )
        )

    if (
        isinstance(names, list)
        and 0 <= class_id < len(names)
    ):
        return str(
            names[class_id]
        )

    return str(
        class_id
    )


def _extract_detections(
    result: Any,
) -> list[dict[str, Any]]:
    """
    Convierte Results.boxes de Ultralytics
    a estructuras JSON serializables.
    """

    boxes = result.boxes

    if boxes is None:
        return []

    xyxy = (
        boxes.xyxy
        .cpu()
        .tolist()
    )

    confidences = (
        boxes.conf
        .cpu()
        .tolist()
    )

    class_ids = (
        boxes.cls
        .cpu()
        .tolist()
    )

    detections: list[
        dict[str, Any]
    ] = []

    for (
        coordinates,
        confidence,
        class_id_raw,
    ) in zip(
        xyxy,
        confidences,
        class_ids,
        strict=True,
    ):
        class_id = int(
            class_id_raw
        )

        x1, y1, x2, y2 = (
            coordinates
        )

        detections.append(
            {
                "class_id": class_id,
                "class_name": (
                    _class_name(
                        result.names,
                        class_id,
                    )
                ),
                "confidence": round(
                    float(confidence),
                    6,
                ),
                "bbox_xyxy": {
                    "x1": round(
                        float(x1),
                        3,
                    ),
                    "y1": round(
                        float(y1),
                        3,
                    ),
                    "x2": round(
                        float(x2),
                        3,
                    ),
                    "y2": round(
                        float(y2),
                        3,
                    ),
                },
            }
        )

    return detections


def detectar_parasitos(
    image_id: str,
    workspace_dir: str,
    confidence: float = (
        YOLO_DEFAULT_CONFIDENCE
    ),
) -> dict[str, Any]:
    """
    Detecta parásitos mediante un modelo YOLO
    previamente entrenado.

    La imagen anotada y los datos de detección
    se guardan dentro de:

        <workspace>/detections/
    """

    try:
        confidence = float(
            confidence
        )

        if not (
            0.0
            <= confidence
            <= 1.0
        ):
            raise ValueError(
                "confidence debe estar "
                "entre 0 y 1."
            )

        # -----------------------------
        # Workspace
        # -----------------------------

        workspace_path = (
            resolve_workspace_directory(
                workspace_dir
            )
        )

        # -----------------------------
        # Imagen de entrada
        # -----------------------------

        image_path = (
            get_safe_image_path(
                image_id,
                workspace_dir,
            )
        )

        if not image_path.exists():
            return {
                "status": "error",
                "tool": (
                    "detectar_parasitos"
                ),
                "error_type": (
                    "ImageNotFoundError"
                ),
                "message": (
                    "La imagen no existe."
                ),
                "image_id": image_id,
            }

        # -----------------------------
        # Carpeta de detecciones
        # -----------------------------

        detections_dir = (
            workspace_path
            / "detections"
        )

        detections_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        # -----------------------------
        # Inferencia
        # -----------------------------

        with _MODEL_LOCK:

            model = _get_model()

            results = model.predict(
                source=str(
                    image_path
                ),
                conf=confidence,
                imgsz=YOLO_IMAGE_SIZE,
                verbose=False,
            )

        if not results:
            raise RuntimeError(
                "YOLO no devolvió resultados."
            )

        result = results[0]

        if result.boxes is None:
            raise RuntimeError(
                "Los pesos cargados no "
                "devolvieron resultados de "
                "detección mediante boxes."
            )

        detections = (
            _extract_detections(
                result
            )
        )

        # -----------------------------
        # Nombre único
        # -----------------------------

        run_id = (
            uuid4()
            .hex[:8]
        )

        input_stem = (
            Path(image_id)
            .stem
        )

        result_stem = (
            f"{input_stem}"
            f"__det_"
            f"{run_id}"
        )

        annotated_filename = (
            f"{result_stem}.jpg"
        )

        annotated_path = (
            detections_dir
            / annotated_filename
        )

        metadata_filename = (
            f"{result_stem}.json"
        )

        metadata_path = (
            detections_dir
            / metadata_filename
        )

        # -----------------------------
        # Guardar imagen anotada
        # -----------------------------

        result.save(
            filename=str(
                annotated_path
            )
        )

        # -----------------------------
        # Velocidad YOLO
        # -----------------------------

        speed = {
            key: round(
                float(value),
                3,
            )
            for key, value
            in (
                result.speed
                or {}
            ).items()
        }

        # -----------------------------
        # Resultado persistente
        # -----------------------------

        metadata = {
            "image_id": image_id,
            "model_weights": (
                YOLO_WEIGHTS_PATH.name
            ),
            "confidence_threshold": (
                confidence
            ),
            "image_size": (
                YOLO_IMAGE_SIZE
            ),
            "parasite_count": (
                len(detections)
            ),
            "detections": (
                detections
            ),
            "speed_ms": speed,
            "annotated_image": (
                annotated_filename
            ),
        }

        metadata_path.write_text(
            json.dumps(
                metadata,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        return {
            "status": "success",
            "tool": (
                "detectar_parasitos"
            ),
            "image_id": image_id,
            "parasite_count": (
                len(detections)
            ),
            "confidence_threshold": (
                confidence
            ),
            "model_weights": (
                YOLO_WEIGHTS_PATH.name
            ),
            "detections": (
                detections
            ),
            "detections_directory": (
                str(
                    detections_dir
                )
            ),
            "annotated_image": (
                annotated_filename
            ),
            "annotated_image_path": (
                str(
                    annotated_path
                )
            ),
            "metadata_file": (
                metadata_filename
            ),
            "metadata_path": (
                str(
                    metadata_path
                )
            ),
            "speed_ms": speed,
        }

    except Exception as error:

        return {
            "status": "error",
            "tool": (
                "detectar_parasitos"
            ),
            "error_type": (
                type(error).__name__
            ),
            "message": str(
                error
            ),
            "image_id": image_id,
        }