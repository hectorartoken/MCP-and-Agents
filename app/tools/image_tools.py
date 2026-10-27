from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any
from uuid import uuid4
import re

from app.tools.workspace_tools import (
    ALLOWED_IMAGE_EXTENSIONS,
    resolve_workspace_directory,
)

import numpy as np
from PIL import Image, UnidentifiedImageError


PROJECT_ROOT = Path(__file__).resolve().parents[2]

UPLOADS_DIR = PROJECT_ROOT / "uploads"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


ALLOWED_EXTENSIONS = (
    ALLOWED_IMAGE_EXTENSIONS
)


def _validate_image_id(image_id: str) -> str:
    """Valida que image_id sea solo un nombre de archivo seguro."""
    image_id = image_id.strip()

    if not image_id:
        raise ValueError("image_id no puede estar vacío.")

    if "/" in image_id or "\\" in image_id or ".." in image_id:
        raise ValueError(
            "image_id no es válido. Solo se permite el nombre del archivo."
        )

    suffix = Path(image_id).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise ValueError("Formato de imagen no permitido.")

    return image_id


def get_safe_image_path(
    image_id: str,
    workspace_dir: str = "",
) -> Path:
    """
    Resuelve un image_id de forma segura.

    Orden de búsqueda:

    1. workspace proporcionado por el usuario;
    2. outputs/ del proyecto;
    3. uploads/ como compatibilidad con imágenes
       adjuntadas desde LangSmith Chat.

    El usuario nunca puede utilizar image_id para
    escapar del directorio mediante rutas relativas.
    """

    image_id = _validate_image_id(
        image_id
    )

    output_path = (
        OUTPUTS_DIR
        / image_id
    ).resolve()

    outputs_root = (
        OUTPUTS_DIR.resolve()
    )

    if (
        outputs_root
        not in output_path.parents
    ):
        raise ValueError(
            "Ruta no permitida para outputs/."
        )

    if workspace_dir.strip():

        workspace_root = (
            resolve_workspace_directory(
                workspace_dir
            )
        )

        workspace_path = (
            workspace_root
            / image_id
        ).resolve()

        if (
            workspace_root
            not in workspace_path.parents
        ):
            raise ValueError(
                "La imagen está fuera "
                "del workspace permitido."
            )

        if workspace_path.exists():
            return workspace_path

    if output_path.exists():
        return output_path

    # Compatibilidad con imágenes adjuntadas
    # directamente desde LangSmith Chat.
    upload_path = (
        UPLOADS_DIR
        / image_id
    ).resolve()

    uploads_root = (
        UPLOADS_DIR.resolve()
    )

    if (
        uploads_root
        not in upload_path.parents
    ):
        raise ValueError(
            "Ruta no permitida para uploads/."
        )

    if upload_path.exists():
        return upload_path

    # Si existe workspace, esta es la ruta que
    # conceptualmente debería contener la imagen.
    if workspace_dir.strip():
        return (
            resolve_workspace_directory(
                workspace_dir
            )
            / image_id
        ).resolve()

    return upload_path


def calculate_sha256(image_path: Path) -> str:
    sha256 = hashlib.sha256()

    with image_path.open("rb") as file:
        while chunk := file.read(8192):
            sha256.update(chunk)

    return sha256.hexdigest()


def build_output_image_id(
    input_image_id: str,
    operation_suffix: str,
    extension: str | None = None,
) -> str:
    """
    Genera un identificador corto y legible.

    Ejemplo:
        muestra.png
        -> muestra__rot90_a31f8c.png

        muestra__rot90_a31f8c.png
        -> muestra__bn_f19c22.png

    El prefijo anterior a '__' identifica
    la imagen original de la cadena.
    """

    input_path = Path(input_image_id)

    ext = (
        extension
        or input_path.suffix
        or ".png"
    ).lower()

    root_stem = (
        input_path.stem
        .split("__", 1)[0]
    )

    unique = uuid4().hex[:6]

    return (
        f"{root_stem}"
        f"__{operation_suffix}"
        f"_{unique}"
        f"{ext}"
    )


def inspeccionar_imagen(image_id: str,workspace_dir: str = "") -> dict[str, Any]:
    """Obtiene dimensiones, formato, modo, tamaño y SHA-256 de una imagen."""
    try:
        image_path = get_safe_image_path(image_id,workspace_dir)

        if not image_path.exists():
            return {
                "status": "error",
                "tool": "inspeccionar_imagen",
                "error_type": "ImageNotFoundError",
                "message": "La imagen no existe.",
                "image_id": image_id,
            }

        file_size = image_path.stat().st_size
        image_hash = calculate_sha256(image_path)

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
            "sha256": image_hash,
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


def analizar_imagen(image_id: str,workspace_dir: str = "") -> dict[str, Any]:
    """Obtiene estadísticas básicas de intensidad y canales RGB."""
    try:
        image_path = get_safe_image_path(image_id,workspace_dir)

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

    except UnidentifiedImageError:
        return {
            "status": "error",
            "tool": "analizar_imagen",
            "error_type": "InvalidImageError",
            "message": "El archivo no contiene una imagen válida.",
            "image_id": image_id,
        }

    except Exception as error:
        return {
            "status": "error",
            "tool": "analizar_imagen",
            "error_type": type(error).__name__,
            "message": str(error),
            "image_id": image_id,
        }


def rotar_imagen(
    image_id: str,
    rotation_degrees: int = 90,
    workspace_dir: str = "",
) -> dict[str, Any]:
    """
    Rota una imagen y guarda una nueva copia en outputs/.

    Los grados positivos se interpretan en sentido horario.
    """
    try:
        image_path = get_safe_image_path(image_id,workspace_dir)

        if not image_path.exists():
            return {
                "status": "error",
                "tool": "rotar_imagen",
                "error_type": "ImageNotFoundError",
                "message": "La imagen no existe.",
                "image_id": image_id,
            }

        degrees = int(rotation_degrees) % 360

        if degrees == 0:
            return {
                "status": "error",
                "tool": "rotar_imagen",
                "error_type": "InvalidRotationError",
                "message": "La rotación debe ser distinta de 0 grados.",
                "image_id": image_id,
            }

        output_image_id = build_output_image_id(
            input_image_id=image_id,
            operation_suffix=f"rot{degrees}",
        )
        output_path = OUTPUTS_DIR / output_image_id

        with Image.open(image_path) as image:
            # Pillow usa ángulos positivos antihorarios.
            # Se invierte el signo para que la API use grados positivos horarios.
            rotated_image = image.rotate(-degrees, expand=True)
            rotated_image.save(output_path)

        with Image.open(output_path) as result_image:
            width, height = result_image.size
            image_format = result_image.format
            image_mode = result_image.mode

        return {
            "status": "success",
            "tool": "rotar_imagen",
            "input_image_id": image_id,
            "output_image_id": output_image_id,
            "output_path": str(Path("outputs") / output_image_id),
            "rotation_degrees": degrees,
            "rotation_direction": "clockwise",
            "width": width,
            "height": height,
            "format": image_format,
            "mode": image_mode,
            "sha256": calculate_sha256(output_path),
        }

    except UnidentifiedImageError:
        return {
            "status": "error",
            "tool": "rotar_imagen",
            "error_type": "InvalidImageError",
            "message": "El archivo no contiene una imagen válida.",
            "image_id": image_id,
        }

    except Exception as error:
        return {
            "status": "error",
            "tool": "rotar_imagen",
            "error_type": type(error).__name__,
            "message": str(error),
            "image_id": image_id,
        }


def convertir_blanco_negro(image_id: str, workspace_dir: str = "") -> dict[str, Any]:
    """
    Convierte una imagen a escala de grises y guarda el resultado en outputs/.
    """
    try:
        image_path = get_safe_image_path(image_id, workspace_dir)

        if not image_path.exists():
            return {
                "status": "error",
                "tool": "convertir_blanco_negro",
                "error_type": "ImageNotFoundError",
                "message": "La imagen no existe.",
                "image_id": image_id,
            }

        output_image_id = build_output_image_id(
            input_image_id=image_id,
            operation_suffix="bn",
        )
        output_path = OUTPUTS_DIR / output_image_id

        with Image.open(image_path) as image:
            grayscale_image = image.convert("L")
            grayscale_image.save(output_path)

        with Image.open(output_path) as result_image:
            width, height = result_image.size
            image_format = result_image.format
            image_mode = result_image.mode

        return {
            "status": "success",
            "tool": "convertir_blanco_negro",
            "input_image_id": image_id,
            "output_image_id": output_image_id,
            "output_path": str(Path("outputs") / output_image_id),
            "width": width,
            "height": height,
            "format": image_format,
            "mode": image_mode,
            "sha256": calculate_sha256(output_path),
        }

    except UnidentifiedImageError:
        return {
            "status": "error",
            "tool": "convertir_blanco_negro",
            "error_type": "InvalidImageError",
            "message": "El archivo no contiene una imagen válida.",
            "image_id": image_id,
        }

    except Exception as error:
        return {
            "status": "error",
            "tool": "convertir_blanco_negro",
            "error_type": type(error).__name__,
            "message": str(error),
            "image_id": image_id,
        }

def delete_output_image(
    image_id: str,
) -> bool:
    """
    Elimina una imagen únicamente si existe
    dentro de outputs/.

    Nunca elimina archivos de uploads/.
    """

    try:
        image_id = _validate_image_id(
            image_id
        )

        output_path = (
            OUTPUTS_DIR
            / image_id
        ).resolve()

        outputs_root = (
            OUTPUTS_DIR.resolve()
        )

        if (
            outputs_root
            not in output_path.parents
        ):
            return False

        if not output_path.exists():
            return False

        output_path.unlink()

        return True

    except Exception:
        return False

def save_chat_image(
    image_data: bytes,
    mime_type: str | None = None,
    suggested_filename: str | None = None,
) -> str:
    """
    Guarda una imagen recibida desde el chat
    dentro de uploads/ y devuelve su image_id.

    Si se proporciona suggested_filename, se usa
    como base para generar un nombre corto y legible.
    """

    extension_by_mime = {
        "image/jpeg": ".jpg",
        "image/jpg": ".jpg",
        "image/png": ".png",
        "image/bmp": ".bmp",
        "image/tiff": ".tiff",
        "image/webp": ".webp",
    }

    suggested_path = (
        Path(suggested_filename)
        if suggested_filename
        else None
    )

    extension = (
        suggested_path.suffix.lower()
        if suggested_path
        and suggested_path.suffix
        else extension_by_mime.get(
            mime_type or "",
            ".png",
        )
    )

    base_name = (
        _sanitize_filename_stem(
            suggested_filename
        )
        if suggested_filename
        else "chat"
    )

    image_id = (
        f"{base_name}"
        f"__chat_"
        f"{uuid4().hex[:6]}"
        f"{extension}"
    )

    image_path = (
        UPLOADS_DIR
        / image_id
    )

    image_path.write_bytes(
        image_data
    )

    try:
        with Image.open(
            image_path
        ) as image:
            image.verify()

    except Exception:
        image_path.unlink(
            missing_ok=True
        )

        raise ValueError(
            "El archivo recibido desde "
            "el chat no es una imagen válida."
        )

    return image_id

def _sanitize_filename_stem(
    filename: str,
) -> str:
    """
    Convierte un nombre de archivo en un stem
    corto y seguro para usar como image_id.
    """

    stem = Path(filename).stem.strip()

    if not stem:
        return "chat"

    stem = re.sub(
        r"[^a-zA-Z0-9_-]+",
        "_",
        stem,
    )

    stem = stem.strip("_")

    return stem or "chat"