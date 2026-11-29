"""Monitoring : caractéristiques d'image, PSI, test de dérive, référence (sans GPU, sans PyTorch)."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image, ImageEnhance, ImageFilter

from src.monitoring import drift
from src.monitoring.features import image_features

ROOT = Path(__file__).resolve().parent.parent


def _random_face(seed):
    rng = np.random.default_rng(seed)
    base = rng.integers(90, 200, (8, 8, 3), dtype=np.uint8)
    return Image.fromarray(base).resize((256, 256), Image.BICUBIC)


def test_backend_copy_of_features_is_identical():
    """L'API (backend/app/features.py) et la référence (src/) doivent calculer exactement la même chose."""
    spec = importlib.util.spec_from_file_location("backend_features", ROOT / "backend/app/features.py")
    backend = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(backend)
    for seed in range(5):
        img = _random_face(seed)
        assert backend.image_features(img) == image_features(img)


def test_features_react_to_degradations():
    img = _random_face(0)
    base = image_features(img)
    dark = image_features(ImageEnhance.Brightness(img).enhance(0.4))
    blurred = image_features(img.filter(ImageFilter.GaussianBlur(3)))
    assert dark["brightness"] < base["brightness"] * 0.5
    assert blurred["sharpness"] < base["sharpness"]
    assert base["width"] == 256 and 0 <= base["saturation"] <= 1


def test_psi_is_small_for_same_distribution_and_large_for_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(0.5, 0.1, 2000)
    assert drift.psi(ref, rng.normal(0.5, 0.1, 500)) < 0.1
    assert drift.psi(ref, rng.normal(0.25, 0.1, 500)) > 0.25


def _frame(n, shift=0.0, seed=0):
    rng = np.random.default_rng(seed)
    p = np.clip(rng.beta(0.5, 0.5, n), 0, 1)
    return pd.DataFrame(
        {
            "brightness": rng.normal(0.5 - shift, 0.08, n),
            "contrast": rng.normal(0.2, 0.03, n),
            "sharpness": rng.normal(30 - 60 * shift, 5, n),
            "saturation": rng.normal(0.3 - shift / 2, 0.05, n),
            "p_fake": p,
            "confidence": np.maximum(p, 1 - p),
        }
    )


def test_detect_drift_statuses():
    ref = _frame(1000)
    assert drift.detect_drift(ref, _frame(10))["status"] == "insufficient_data"
    same = drift.detect_drift(ref, _frame(300, seed=1))
    assert same["status"] == "ok" and same["drift_share"] < 0.5
    shifted = drift.detect_drift(ref, _frame(300, shift=0.25, seed=2))
    assert shifted["status"] == "drift" and shifted["dataset_drift"]
    assert shifted["features"]["brightness"]["drift"] and not shifted["features"]["contrast"]["drift"]


def test_run_drift_check_writes_summary_for_the_api(tmp_path):
    ref_path, log = tmp_path / "reference.csv", tmp_path / "predictions.jsonl"
    _frame(500).to_csv(ref_path, index=False)
    with log.open("w") as f:
        for _, row in _frame(200, shift=0.25, seed=3).iterrows():
            f.write(json.dumps({"label": "FAKE", **row.to_dict()}) + "\n")
    summary = drift.run_drift_check(window=150, reference=ref_path, log=log, out_dir=tmp_path / "out")
    assert summary["status"] == "drift" and summary["n_current"] == 150
    saved = json.loads((tmp_path / "out/drift_summary.json").read_text())
    assert saved["status"] == "drift"  # fichier lu par l'API (métrique deepguard_drift_detected)
    assert len((tmp_path / "out/drift_history.jsonl").read_text().splitlines()) == 1


def test_run_drift_check_requires_reference(tmp_path):
    with pytest.raises(FileNotFoundError, match="src.monitoring.reference"):
        drift.run_drift_check(reference=tmp_path / "absente.csv", log=tmp_path / "x.jsonl", out_dir=tmp_path)


def test_build_reference(tmp_path, monkeypatch):
    pytest.importorskip("torch")  # src.utils.config importe torch
    from src.monitoring.reference import build_reference

    data = tmp_path / "raw"
    rows = []
    for i in range(12):
        rel = f"valid/{'fake' if i % 2 else 'real'}/{i}.jpg"
        (data / rel).parent.mkdir(parents=True, exist_ok=True)
        _random_face(i).save(data / rel)
        rows.append({"path": rel, "label": i % 2, "margin": 0.0, "p_fake": 0.1 + i / 20})
    (tmp_path / "params.yaml").write_text(f"seed: 0\ndata_dir: {data.as_posix()}\n", encoding="utf-8")
    pd.DataFrame(rows).to_csv(tmp_path / "preds_val.csv", index=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DATA_DIR", raising=False)
    monkeypatch.delenv("DEEPGUARD_PARAMS", raising=False)
    out = build_reference(n=10, preds="preds_val.csv", out=tmp_path / "ref.csv")
    ref = pd.read_csv(out)
    assert len(ref) == 10 and {"brightness", "p_fake", "confidence"} <= set(ref.columns)
    assert (ref["confidence"] >= 0.5).all()
