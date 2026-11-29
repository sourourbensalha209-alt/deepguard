"""Monitoring de l'API : journal des prédictions et métriques Prometheus (modèle et dérive)."""

import json

from .conftest import make_image


def test_prediction_is_logged_without_image(client, isolated_logs):
    client.post("/predict", files={"file": ("a.png", make_image(color="white"), "image/png")})
    client.post("/predict", files={"file": ("b.png", make_image(), "image/png")})
    lines = (isolated_logs / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    rec = json.loads(lines[0])
    assert rec["label"] == "FAKE" and rec["p_fake"] == 0.93 and rec["confidence"] == 0.93
    for key in (
        "time",
        "id",
        "latency_ms",
        "brightness",
        "contrast",
        "sharpness",
        "saturation",
        "width",
        "height",
    ):
        assert key in rec
    assert rec["brightness"] > 0.99  # image blanche
    assert rec["width"] == 256
    assert not any(isinstance(v, str) and len(v) > 200 for v in rec.values())  # aucune image encodée


def test_model_metrics_exposed(client):
    client.post("/predict", files={"file": ("a.png", make_image(), "image/png")})
    body = client.get("/metrics").text
    for name in (
        "deepguard_prob_fake_bucket",
        "deepguard_confidence_bucket",
        "deepguard_inference_seconds",
        "deepguard_image_brightness",
        "deepguard_model_info",
    ):
        assert name in body


def test_drift_metrics_follow_summary_file(client, isolated_logs):
    assert "deepguard_drift_detected " not in client.get("/metrics").text  # pas encore de test de dérive
    summary = {
        "time": "2026-11-29T10:00:00+00:00",
        "status": "drift",
        "drift_share": 0.67,
        "features": {
            "brightness": {"drift": True, "p_value": 0.0001},
            "p_fake": {"drift": False, "p_value": 0.4},
        },
    }
    (isolated_logs / "drift_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    body = client.get("/metrics").text
    assert "deepguard_drift_detected 1.0" in body
    assert "deepguard_drift_share 0.67" in body
    assert 'deepguard_drift_feature{feature="brightness"} 1.0' in body
    assert 'deepguard_drift_feature{feature="p_fake"} 0.0' in body


def test_log_failure_does_not_break_prediction(client, monkeypatch, tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    monkeypatch.setenv(
        "PREDICTION_LOG", str(blocker / "impossible.jsonl")
    )  # dossier = fichier : écriture impossible
    r = client.post("/predict", files={"file": ("a.png", make_image(), "image/png")})
    assert r.status_code == 200
