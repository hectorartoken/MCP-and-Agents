from __future__ import annotations

from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_DIR = PROJECT_ROOT / "workspace"
WORKSPACE_DIR.mkdir(exist_ok=True)


def get_safe_path(filename: str) -> Path:
    """
    Devuelve una ruta segura dentro de workspace/.

    Esto evita que el agente modifique archivos fuera del proyecto.
    """

    if not filename or filename.strip() == "":
        raise ValueError("El nombre del archivo no puede estar vacío.")

    workspace_root = WORKSPACE_DIR.resolve()
    requested_path = (WORKSPACE_DIR / filename).resolve()

    if workspace_root not in requested_path.parents and requested_path != workspace_root:
        raise ValueError("Ruta no permitida. Solo se puede acceder a workspace/.")

    return requested_path


def listar_archivos() -> dict[str, Any]:
    files = [
        item.name
        for item in WORKSPACE_DIR.iterdir()
        if item.is_file()
    ]

    return {
        "status": "success",
        "tool": "listar_archivos",
        "files": files,
        "total_files": len(files),
    }


def leer_archivo(filename: str) -> dict[str, Any]:
    try:
        path = get_safe_path(filename)

        if not path.exists():
            return {
                "status": "error",
                "tool": "leer_archivo",
                "error_type": "FileNotFoundError",
                "message": "El archivo no existe.",
                "filename": filename,
            }

        content = path.read_text(encoding="utf-8")

        return {
            "status": "success",
            "tool": "leer_archivo",
            "filename": filename,
            "content": content,
            "characters": len(content),
        }

    except Exception as error:
        return {
            "status": "error",
            "tool": "leer_archivo",
            "error_type": type(error).__name__,
            "message": str(error),
            "filename": filename,
        }


def crear_archivo(filename: str, content: str) -> dict[str, Any]:
    try:
        path = get_safe_path(filename)

        if path.exists():
            return {
                "status": "error",
                "tool": "crear_archivo",
                "error_type": "FileAlreadyExistsError",
                "message": "El archivo ya existe.",
                "filename": filename,
            }

        path.write_text(content, encoding="utf-8")

        return {
            "status": "success",
            "tool": "crear_archivo",
            "message": "Archivo creado correctamente.",
            "filename": filename,
            "characters": len(content),
        }

    except Exception as error:
        return {
            "status": "error",
            "tool": "crear_archivo",
            "error_type": type(error).__name__,
            "message": str(error),
            "filename": filename,
        }


def editar_archivo(filename: str, content: str) -> dict[str, Any]:
    try:
        path = get_safe_path(filename)

        if not path.exists():
            return {
                "status": "error",
                "tool": "editar_archivo",
                "error_type": "FileNotFoundError",
                "message": "El archivo no existe.",
                "filename": filename,
            }

        path.write_text(content, encoding="utf-8")

        return {
            "status": "success",
            "tool": "editar_archivo",
            "message": "Archivo editado correctamente.",
            "filename": filename,
            "characters": len(content),
        }

    except Exception as error:
        return {
            "status": "error",
            "tool": "editar_archivo",
            "error_type": type(error).__name__,
            "message": str(error),
            "filename": filename,
        }