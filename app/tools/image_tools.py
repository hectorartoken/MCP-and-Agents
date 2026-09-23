from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError


PROJECT_ROOT = Path(__file__).resolve().parents[2]

UPLOADS_DIR = PROJECT_ROOT / "uploads"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


ALLOWED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
}


def get_safe_image_path(image_id: str) -> Path:
    """
    Obtiene una imagen exclusivamente desde uploads/.
    """

    if not image_id or image_id.strip() == "":
        raise ValueError("image_id no puede estar vacío.")

    image_path = (UPLOADS_DIR / image_id).resolve()
    uploads_root = UPLOADS_DIR.resolve()

    if (
        uploads_root not in image_path.parents
        or image_path == uploads_root
    ):
        raise ValueError(
            "Ruta no permitida. "
            "La imagen debe estar dentro de uploads/."
        )

    if image_path.suffix.lower() not in ALLOWED_EXTENSIONS:
        raise ValueError(
            "Formato de imagen no permitido."
        )

    return image_path

def inspeccionar_imagen(image_id: str) -> dict[str, Any]:
    """
    Obtiene información básica sobre una imagen sin modificarla.
    """

    try:
        image_path = get_safe_image_path(image_id)

        if not image_path.exists():
            return {
                "status": "error",
                "tool": "inspeccionar_imagen",
                "error_type": "ImageNotFoundError",
                "message": "La imagen no existe.",
                "image_id": image_id,
            }

        image_hash = calculate_sha256(image_path)

        file_size = image_path.stat().st_size

        with Image.open(image_path) as image:
            width, height = image.size
            image_format = image.format
            image_mode = image.mode

        return {
            "status": "success",
            "tool": "inspeccionar_imagen",
            "image_id": image_id,
            "width": width,
            "height": height,
            "format": image_format,
            "mode": image_mode,
            "file_size_bytes": file_size,
            "sha256": image_hash
        }

    except UnidentifiedImageError:
        return {
            "status": "error",
            "tool": "inspeccionar_imagen",
            "error_type": "InvalidImageError",
            "message": "El archivo no contiene una imagen válida.",
            "image_id": image_id,
        }

    except Exception as error:
        return {
            "status": "error",
            "tool": "inspeccionar_imagen",
            "error_type": type(error).__name__,
            "message": str(error),
            "image_id": image_id,
        }
def analizar_imagen(image_id: str) -> dict[str, Any]:
    """
    Obtiene estadísticas básicas de intensidad de una imagen.
    """

    try:
        image_path = get_safe_image_path(image_id)

        if not image_path.exists():
            return {
                "status": "error",
                "tool": "analizar_imagen",
                "error_type": "ImageNotFoundError",
                "message": "La imagen no existe.",
                "image_id": image_id,
            }

        with Image.open(image_path) as image:
            rgb_image = image.convert("RGB")
            array = np.asarray(rgb_image, dtype=np.float32)

        mean_rgb = array.mean(axis=(0, 1))
        std_rgb = array.std(axis=(0, 1))

        grayscale = array.mean(axis=2)

        return {
            "status": "success",
            "tool": "analizar_imagen",
            "image_id": image_id,

            "brightness": {
                "mean": round(float(grayscale.mean()), 3),
                "std": round(float(grayscale.std()), 3),
                "min": round(float(grayscale.min()), 3),
                "max": round(float(grayscale.max()), 3),
            },

            "channels": {
                "red_mean": round(float(mean_rgb[0]), 3),
                "green_mean": round(float(mean_rgb[1]), 3),
                "blue_mean": round(float(mean_rgb[2]), 3),

                "red_std": round(float(std_rgb[0]), 3),
                "green_std": round(float(std_rgb[1]), 3),
                "blue_std": round(float(std_rgb[2]), 3),
            },
        }

    except Exception as error:
        return {
            "status": "error",
            "tool": "analizar_imagen",
            "error_type": type(error).__name__,
            "message": str(error),
            "image_id": image_id,
        }
def calculate_sha256(image_path: Path) -> str:
    sha256 = hashlib.sha256()

    with image_path.open("rb") as file:
        while chunk := file.read(8192):
            sha256.update(chunk)

    return sha256.hexdigest()