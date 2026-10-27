"""
Herramientas y utilidades para trabajar con
directorios de imágenes proporcionados por el usuario.

El servidor MCP no conserva un workspace global.
El workspace se transmite explícitamente en cada llamada.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


ALLOWED_IMAGE_EXTENSIONS = frozenset(
    {
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".tif",
        ".tiff",
        ".webp",
    }
)

MAX_LISTED_IMAGES = 200


def resolve_workspace_directory(
    directory_path: str,
) -> Path:
    """
    Valida y normaliza un directorio de imágenes.

    El directorio:
    - debe existir;
    - debe ser una carpeta;
    - debe proporcionarse como ruta absoluta.
    """

    cleaned_path = (
        directory_path
        .strip()
        .strip('"')
        .strip("'")
    )

    if not cleaned_path:
        raise ValueError(
            "El directorio de imágenes no puede estar vacío."
        )

    candidate = Path(
        cleaned_path
    ).expanduser()

    if not candidate.is_absolute():
        raise ValueError(
            "El directorio de imágenes debe ser una ruta absoluta."
        )

    try:
        resolved = candidate.resolve(
            strict=True
        )
    except FileNotFoundError as error:
        raise ValueError(
            "El directorio de imágenes no existe."
        ) from error

    if not resolved.is_dir():
        raise ValueError(
            "La ruta proporcionada no corresponde a un directorio."
        )

    return resolved


def _list_workspace_images(
    workspace_dir: Path,
) -> list[Path]:
    """
    Devuelve únicamente imágenes ubicadas directamente
    dentro del workspace.

    Por ahora no se recorren subdirectorios.
    """

    return sorted(
        (
            path
            for path in workspace_dir.iterdir()
            if (
                path.is_file()
                and path.suffix.lower()
                in ALLOWED_IMAGE_EXTENSIONS
            )
        ),
        key=lambda path: path.name.lower(),
    )


def configurar_directorio_imagenes(
    directory_path: str,
) -> dict[str, Any]:
    """
    Valida un directorio proporcionado por el usuario.

    No guarda estado dentro del servidor MCP.
    Devuelve la ruta normalizada para que el agente
    pueda conservarla en su estado.
    """

    try:
        workspace_dir = (
            resolve_workspace_directory(
                directory_path
            )
        )

        images = _list_workspace_images(
            workspace_dir
        )

        return {
            "status": "success",
            "tool": (
                "configurar_directorio_imagenes"
            ),
            "workspace_dir": str(
                workspace_dir
            ),
            "image_count": len(
                images
            ),
            "message": (
                "El directorio de imágenes "
                "fue validado correctamente."
            ),
        }

    except Exception as error:
        return {
            "status": "error",
            "tool": (
                "configurar_directorio_imagenes"
            ),
            "error_type": (
                type(error).__name__
            ),
            "message": str(error),
        }


def listar_imagenes(
    workspace_dir: str,
    limit: int = MAX_LISTED_IMAGES,
) -> dict[str, Any]:
    """
    Lista las imágenes disponibles directamente
    dentro del workspace.
    """

    try:
        workspace_path = (
            resolve_workspace_directory(
                workspace_dir
            )
        )

        images = _list_workspace_images(
            workspace_path
        )

        safe_limit = max(
            1,
            min(
                int(limit),
                MAX_LISTED_IMAGES,
            ),
        )

        selected = images[
            :safe_limit
        ]

        return {
            "status": "success",
            "tool": "listar_imagenes",
            "workspace_dir": str(
                workspace_path
            ),
            "count": len(
                images
            ),
            "returned": len(
                selected
            ),
            "truncated": (
                len(images)
                > len(selected)
            ),
            "images": [
                path.name
                for path in selected
            ],
        }

    except Exception as error:
        return {
            "status": "error",
            "tool": "listar_imagenes",
            "error_type": (
                type(error).__name__
            ),
            "message": str(error),
        }