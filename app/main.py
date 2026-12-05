"""FastAPI service: /health, /predict (real vs synthetic), /generate (labelled fakes), /ui (Gradio)."""
import os

from fastapi import FastAPI, HTTPException

from app.model import ModelBundle, decode_image
from app.schemas import (
    GenerateRequest,
    GenerateResponse,
    HealthResponse,
    PredictRequest,
    PredictResponse,
)

app = FastAPI(title="The Mirror That Lies - synthetic face detector", version="1.0.0")
_bundle: ModelBundle | None = None


def get_bundle() -> ModelBundle:
    global _bundle
    if _bundle is None:
        _bundle = ModelBundle()
    return _bundle


def reset_bundle() -> None:
    global _bundle
    _bundle = None


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    try:
        b = get_bundle()
        return HealthResponse(status="ok", models_loaded=True, model_version=b.version)
    except Exception:
        return HealthResponse(status="degraded", models_loaded=False, model_version="none")


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    try:
        img = decode_image(req.image_base64)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="payload is base64 but not a readable image") from exc
    try:
        b = get_bundle()
    except Exception as exc:
        raise HTTPException(status_code=503, detail="model not loaded") from exc
    p = b.predict(img)
    label = "synthetic" if p >= b.threshold else "real"
    return PredictResponse(p_synthetic=p, label=label, threshold=b.threshold, model_version=b.version)


@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest) -> GenerateResponse:
    try:
        b = get_bundle()
        images = b.generate_b64(req.n, req.seed)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"generator unavailable: {exc}") from exc
    return GenerateResponse(images_base64=images, model_version=b.version)


if os.getenv("ENABLE_GRADIO", "1") == "1":
    try:
        import gradio as gr

        from app.ui import build_ui

        app = gr.mount_gradio_app(app, build_ui(get_bundle), path="/ui")
    except ImportError:  # gradio is optional (tests, minimal images)
        pass
