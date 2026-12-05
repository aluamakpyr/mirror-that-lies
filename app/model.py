"""Model loading, preprocessing, watermarking.

Both models are TorchScript files exported from the notebook, so the API does not
need the training code. Preprocessing here MUST match the notebook:
RGB -> 64x64 (LANCZOS) -> uint8 -> float in [-1, 1].
"""
import base64
import io
import json
import os
from pathlib import Path
from typing import List

import numpy as np
import torch
from PIL import Image, ImageDraw, PngImagePlugin

DEFAULT_MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
WATERMARK_TEXT = "SYNTHETIC - AI GENERATED"


def model_dir() -> Path:
    # read at call time so tests / docker can override MODEL_DIR
    return Path(os.getenv("MODEL_DIR", str(DEFAULT_MODEL_DIR)))


def decode_image(b64: str) -> Image.Image:
    if b64.startswith("data:"):
        b64 = b64.split(",", 1)[-1]
    raw = base64.b64decode(b64)
    img = Image.open(io.BytesIO(raw))
    img.load()
    return img.convert("RGB")


def encode_png(img: Image.Image, tags: dict | None = None) -> str:
    info = PngImagePlugin.PngInfo()
    for k, v in (tags or {}).items():
        info.add_text(k, str(v))
    buf = io.BytesIO()
    img.save(buf, format="PNG", pnginfo=info)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def watermark(img: Image.Image) -> Image.Image:
    """Visible label: red banner with text at the bottom of the image."""
    img = img.convert("RGB").copy()
    w, h = img.size
    band = max(12, h // 8)
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, h - band, w, h], fill=(200, 0, 0))
    draw.text((4, h - band + 1), WATERMARK_TEXT, fill=(255, 255, 255))
    return img


def preprocess(img: Image.Image, size: int = 64) -> torch.Tensor:
    img = img.convert("RGB").resize((size, size), Image.LANCZOS)
    arr = np.asarray(img, dtype=np.uint8)
    x = torch.from_numpy(arr.copy()).permute(2, 0, 1).float() / 127.5 - 1.0
    return x.unsqueeze(0)


class ModelBundle:
    def __init__(self, directory: Path | None = None):
        d = Path(directory) if directory else model_dir()
        meta = json.loads((d / "metadata.json").read_text())
        self.version = str(meta.get("version", "unknown"))
        self.threshold = float(meta.get("threshold", 0.5))
        self.z_dim = int(meta.get("z_dim", 128))
        self.img_size = int(meta.get("img_size", 64))
        self.detector = torch.jit.load(str(d / "detector.pt"), map_location="cpu").eval()
        gen_path = d / "generator.pt"
        self.generator = (
            torch.jit.load(str(gen_path), map_location="cpu").eval() if gen_path.exists() else None
        )

    @torch.no_grad()
    def predict(self, img: Image.Image) -> float:
        x = preprocess(img, self.img_size)
        logit = self.detector(x).reshape(-1)[0]
        return float(torch.sigmoid(logit))

    @torch.no_grad()
    def generate(self, n: int = 1, seed: int = 0, upscale: int = 256) -> List[Image.Image]:
        if self.generator is None:
            raise RuntimeError("generator.pt is not available")
        g = torch.Generator().manual_seed(int(seed))
        z = torch.randn(n, self.z_dim, generator=g)
        x = self.generator(z).clamp(-1, 1)
        arr = ((x + 1) * 127.5).round().byte().permute(0, 2, 3, 1).numpy()
        out = []
        for a in arr:
            im = Image.fromarray(a).resize((upscale, upscale), Image.NEAREST)
            out.append(watermark(im))
        return out

    def generate_b64(self, n: int, seed: int) -> List[str]:
        tags = {"ai_generated": "true", "generator": "mirror-that-lies-wgan-gp",
                "model_version": self.version, "seed": seed}
        return [encode_png(im, tags) for im in self.generate(n, seed)]
