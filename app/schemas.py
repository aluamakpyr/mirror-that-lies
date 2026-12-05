"""Pydantic schemas: every request is validated before it reaches the model."""
import base64
import binascii
from typing import List, Literal

from pydantic import BaseModel, Field, field_validator


class PredictRequest(BaseModel):
    image_base64: str = Field(
        ..., min_length=16, description="PNG or JPEG image encoded as base64 (data-URI prefix allowed)"
    )

    @field_validator("image_base64")
    @classmethod
    def must_be_base64(cls, v: str) -> str:
        if v.startswith("data:"):
            v = v.split(",", 1)[-1]
        try:
            base64.b64decode(v, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError("image_base64 is not valid base64") from exc
        return v


class PredictResponse(BaseModel):
    p_synthetic: float = Field(..., ge=0.0, le=1.0)
    label: Literal["synthetic", "real"]
    threshold: float = Field(..., ge=0.0, le=1.0)
    model_version: str
    disclaimer: str = (
        "A detector score is evidence, not proof. It is less reliable on compressed, "
        "low-light or out-of-distribution images and on generators it was not trained on."
    )


class GenerateRequest(BaseModel):
    seed: int = Field(0, ge=0, le=2**31 - 1)
    n: int = Field(1, ge=1, le=16)


class GenerateResponse(BaseModel):
    images_base64: List[str]
    label: Literal["synthetic"] = "synthetic"
    watermark: bool = True
    machine_readable_tag: bool = True
    model_version: str


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    models_loaded: bool
    model_version: str
