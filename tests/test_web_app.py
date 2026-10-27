"""Pruebas de archivos HTTP; no requieren claves, YOLO ni un LLM."""
import io

import pytest
from PIL import Image
from starlette.testclient import TestClient

from app import web_app


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(web_app, "UPLOADS", tmp_path / "uploads")
    monkeypatch.setattr(web_app, "OUTPUTS", tmp_path / "outputs")
    with TestClient(web_app.app) as test_client:
        yield test_client


def png():
    data = io.BytesIO()
    Image.new("RGB", (14, 8), "green").save(data, format="PNG")
    return data.getvalue()


def test_upload_roundtrip_normalizes_image_and_filename(client):
    response = client.post("/web/upload", content=png(), headers={"Content-Type": "application/octet-stream", "X-Filename": "../../muestra.jpg"})
    assert response.status_code == 201
    name = response.json()["image_id"]
    assert "/" not in name and name.endswith(".png")
    loaded = client.get(f"/web/images/{name}")
    assert loaded.status_code == 200
    assert loaded.headers["cache-control"] == "no-store"
    assert Image.open(io.BytesIO(loaded.content)).size == (14, 8)


def test_corrupt_upload_rejected(client):
    response = client.post("/web/upload", content=b"not an image", headers={"Content-Type": "application/octet-stream"})
    assert response.status_code == 400


def test_upload_size_limited(client, monkeypatch):
    monkeypatch.setattr(web_app, "MAX_UPLOAD_BYTES", 10)
    response = client.post("/web/upload", content=png(), headers={"Content-Type": "application/octet-stream"})
    assert response.status_code == 413


def test_image_pixel_limit(client, monkeypatch):
    monkeypatch.setattr(web_app, "MAX_IMAGE_PIXELS", 10)
    response = client.post("/web/upload", content=png(), headers={"Content-Type": "application/octet-stream"})
    assert response.status_code == 400


def test_content_type_rejected(client):
    assert client.post("/web/upload", content=png()).status_code == 415


@pytest.mark.parametrize("name", ["secret.env", "muestra..png", "unknown.png"])
def test_invalid_or_missing_files_not_exposed(client, name):
    assert client.get(f"/web/images/{name}").status_code in (400, 404)


def test_symlink_escape_not_exposed(client, tmp_path):
    web_app.UPLOADS.mkdir()
    outside = tmp_path / "private.png"
    outside.write_bytes(png())
    (web_app.UPLOADS / "escape.png").symlink_to(outside)
    assert client.get("/web/images/escape.png").status_code == 404


def test_annotated_detection_can_be_read(client):
    directory = web_app.UPLOADS / "detections"
    directory.mkdir(parents=True)
    (directory / "muestra_detectada.png").write_bytes(png())
    assert client.get("/web/images/muestra_detectada.png").status_code == 200


def test_config_has_no_credentials(client):
    response = client.get("/web/config")
    assert response.status_code == 200
    assert set(response.json()) == {"assistant_id", "workspace_dir", "max_upload_bytes"}


def test_upload_preserves_microscopy_bit_depth_and_bytes(client):
    data = io.BytesIO()
    Image.new("I;16", (5, 7), 2500).save(data, format="TIFF")
    original = data.getvalue()
    response = client.post("/web/upload", content=original, headers={"Content-Type": "application/octet-stream", "X-Filename": "muestra.tiff"})
    assert response.status_code == 201
    loaded = client.get(f"/web/images/{response.json()['image_id']}")
    assert loaded.content == original
    image = Image.open(io.BytesIO(loaded.content))
    assert image.mode == "I;16"
    assert image.getpixel((0, 0)) == 2500
