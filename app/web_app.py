"""Rutas de archivos para la UI local, montadas en el mismo Agent Server.

El chat usa la API oficial de threads/runs; estas rutas no ejecutan el agente
ni reciben claves. Uso previsto: investigación local, con el servidor en loopback.
"""
from __future__ import annotations

import io
import re
import warnings
from pathlib import Path
from uuid import uuid4
from urllib.parse import unquote

from PIL import Image, UnidentifiedImageError
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, RedirectResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parents[1]
UPLOADS = ROOT / "uploads"
OUTPUTS = ROOT / "outputs"
MAX_UPLOAD_BYTES = 12 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
SAFE_NAME = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,180}\.(?:png|jpe?g|webp|bmp|tiff?)", re.I)


async def config(request: Request):
    return JSONResponse({
        "assistant_id": "tesis_langgraph_agent",
        "workspace_dir": str(UPLOADS),
        "max_upload_bytes": MAX_UPLOAD_BYTES,
    }, headers={"Cache-Control": "no-store"})


def _save_image(data: bytes, filename: str) -> str:
    # Verificar contenido sin alterar valores de píxel, profundidad o formato.
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        with Image.open(io.BytesIO(data)) as source:
            if source.width * source.height > MAX_IMAGE_PIXELS:
                raise ValueError("La imagen supera el límite de 25 megapíxeles.")
            extension = {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp", "BMP": ".bmp", "TIFF": ".tiff"}.get(source.format)
            if not extension:
                raise ValueError("Formato no permitido.")
            source.load()
    stem = re.sub(r"[^A-Za-z0-9_-]", "_", Path(unquote(filename)).stem)[:60] or "muestra"
    image_id = f"{stem}_{uuid4().hex[:12]}{extension}"
    UPLOADS.mkdir(parents=True, exist_ok=True)
    (UPLOADS / image_id).write_bytes(data)
    return image_id


async def upload(request: Request):
    if request.headers.get("content-type", "").split(";")[0] != "application/octet-stream":
        return JSONResponse({"detail": "Se requiere un archivo binario."}, status_code=415)
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > MAX_UPLOAD_BYTES:
            return JSONResponse({"detail": "La imagen supera el límite de 12 MiB."}, status_code=413)
        data.extend(chunk)
    try:
        image_id = await run_in_threadpool(_save_image, bytes(data), request.headers.get("x-filename", "muestra"))
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning):
        return JSONResponse({"detail": "Imagen inválida o demasiado grande. Usa PNG, JPG, WebP, BMP o TIFF."}, status_code=400)
    return JSONResponse({"image_id": image_id}, status_code=201)


def image(request: Request):
    name = request.path_params["name"]
    if not SAFE_NAME.fullmatch(name) or ".." in name:
        return JSONResponse({"detail": "Nombre de imagen inválido."}, status_code=400)
    # No se aceptan rutas absolutas ni directorios arbitrarios desde el navegador.
    for directory in (OUTPUTS, UPLOADS, UPLOADS / "detections"):
        path = (directory / name).resolve()
        if path.parent == directory.resolve() and path.is_file():
            return FileResponse(path, headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})
    return JSONResponse({"detail": "La imagen ya no está disponible."}, status_code=404)


async def ui_redirect(request: Request):
    return RedirectResponse("/ui/")


app = Starlette(routes=[
    Route("/web/config", config),
    Route("/web/upload", upload, methods=["POST"]),
    Route("/web/images/{name}", image),
    Route("/ui", ui_redirect),
    Mount("/ui/", app=StaticFiles(directory=ROOT / "frontend" / "dist", html=True, check_dir=False), name="ui"),
])
