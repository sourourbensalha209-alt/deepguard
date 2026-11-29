import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app, get_predictor


class FakePredictor:
    """Faux modèle : les tests de l'API n'ont besoin ni du vrai modèle ni de PyTorch."""

    def predict(self, img):
        return 0.93, np.random.default_rng(0).random((7, 7)).astype("float32")


@pytest.fixture(autouse=True)
def isolated_logs(tmp_path, monkeypatch):
    """Le journal des prédictions et le résumé de dérive des tests restent dans un dossier temporaire."""
    monkeypatch.setenv("PREDICTION_LOG", str(tmp_path / "predictions.jsonl"))
    monkeypatch.setenv("DRIFT_SUMMARY", str(tmp_path / "drift_summary.json"))
    return tmp_path


@pytest.fixture()
def client():
    app.dependency_overrides[get_predictor] = lambda: FakePredictor()
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


@pytest.fixture()
def real_client():
    """Client SANS faux modèle : utilise le vrai chargement (modèle de démo ONNX)."""
    with TestClient(app) as c:
        yield c


def make_image(size=(256, 256), fmt="PNG", color="gray"):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, fmt)
    return buf.getvalue()
