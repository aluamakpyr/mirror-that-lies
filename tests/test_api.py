import base64
import io

import numpy as np
import torch
from PIL import Image

from app.model import decode_image, preprocess, watermark


def _png_b64(size=64, seed=0):
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(size, size, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["models_loaded"] is True


def test_predict_returns_probability_and_consistent_label(client):
    r = client.post("/predict", json={"image_base64": _png_b64()})
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["p_synthetic"] <= 1.0
    expected = "synthetic" if body["p_synthetic"] >= body["threshold"] else "real"
    assert body["label"] == expected


def test_predict_accepts_any_size_and_data_uri(client):
    payload = "data:image/png;base64," + _png_b64(size=200)
    r = client.post("/predict", json={"image_base64": payload})
    assert r.status_code == 200


def test_predict_rejects_invalid_base64(client):
    r = client.post("/predict", json={"image_base64": "this is %%% not base64 at all!!"})
    assert r.status_code == 422  # rejected by Pydantic before the model


def test_predict_rejects_non_image_bytes(client):
    b64 = base64.b64encode(b"hello, I am a text file and not an image").decode()
    r = client.post("/predict", json={"image_base64": b64})
    assert r.status_code == 400


def test_predict_missing_field(client):
    assert client.post("/predict", json={}).status_code == 422


def test_generate_is_labelled_synthetic(client):
    r = client.post("/generate", json={"seed": 1, "n": 2})
    assert r.status_code == 200
    body = r.json()
    assert body["label"] == "synthetic" and body["watermark"] is True
    assert len(body["images_base64"]) == 2
    img = Image.open(io.BytesIO(base64.b64decode(body["images_base64"][0])))
    assert img.info.get("ai_generated") == "true"  # machine-readable marking


def test_generate_is_deterministic_for_a_seed(client):
    a = client.post("/generate", json={"seed": 7, "n": 1}).json()["images_base64"]
    b = client.post("/generate", json={"seed": 7, "n": 1}).json()["images_base64"]
    assert a == b


def test_generate_validates_n(client):
    assert client.post("/generate", json={"seed": 0, "n": 100}).status_code == 422


def test_watermark_adds_red_banner():
    img = Image.new("RGB", (64, 64), (0, 0, 0))
    out = np.asarray(watermark(img))
    assert out[-2, 0, 0] == 200 and out[-2, 0, 1] == 0


def test_preprocess_shape_and_range():
    img = decode_image(_png_b64(size=100))
    x = preprocess(img, 64)
    assert tuple(x.shape) == (1, 3, 64, 64)
    assert torch.all(x >= -1) and torch.all(x <= 1)
