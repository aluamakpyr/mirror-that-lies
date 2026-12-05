import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["ENABLE_GRADIO"] = "0"  # keep the test app light


@pytest.fixture(scope="session", autouse=True)
def model_dir(tmp_path_factory):
    real = ROOT / "models"
    if (real / "detector.pt").exists() and os.getenv("USE_DUMMY_MODELS") != "1":
        d = real
    else:
        from scripts.make_dummy_models import build

        d = build(tmp_path_factory.mktemp("models"))
    os.environ["MODEL_DIR"] = str(d)
    import app.main as m

    m.reset_bundle()
    yield d
    m.reset_bundle()


@pytest.fixture()
def client():
    from fastapi.testclient import TestClient

    from app.main import app

    return TestClient(app)
