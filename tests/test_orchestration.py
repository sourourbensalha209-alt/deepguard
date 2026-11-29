"""Orchestration : classement des erreurs, contrôle qualité, et flows Prefect (reprises, échecs, CT)."""

import json
import sys
from pathlib import Path

import pytest

from src.orchestration import stages
from src.orchestration.stages import QualityGateError, StageError, is_retryable, quality_gate, stage_command

ROOT = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------------------- sans Prefect


def test_error_classification():
    assert not is_retryable("SystemExit: Aucune image trouvée dans data/raw/train/fake : vérifie data_dir.")
    assert not is_retryable("ModuleNotFoundError: No module named 'timm'")
    assert is_retryable("requests.exceptions.ConnectionError: dagshub.com")
    assert is_retryable("torch.OutOfMemoryError: CUDA out of memory")
    assert is_retryable("erreur inconnue")  # par défaut : une nouvelle tentative
    err = StageError("prepare", 1, "Aucune image trouvée")
    assert not err.retryable and "définitive" in str(err)


def test_stage_commands_come_from_dvc_yaml():
    cmd = stage_command("train", ROOT / "dvc.yaml")
    assert cmd == [sys.executable, "-m", "src.models.train"]
    assert stage_command("reference", ROOT / "dvc.yaml")[-1] == "src.monitoring.reference"
    with pytest.raises(KeyError):
        stage_command("inconnue", ROOT / "dvc.yaml")
    assert set(stages.STAGES) <= set(__import__("yaml").safe_load((ROOT / "dvc.yaml").read_text())["stages"])


def test_run_stage_raises_classified_error(tmp_path):
    (tmp_path / "dvc.yaml").write_text(
        "stages:\n  ok: {cmd: python -c \"print('bonjour')\"}\n"
        "  ko: {cmd: python -c \"raise SystemExit('Aucune image trouvée')\"}\n",
        encoding="utf-8",
    )
    assert "bonjour" in stages.run_stage("ok", log=lambda _: None, dvc_file=tmp_path / "dvc.yaml")
    with pytest.raises(StageError) as exc:
        stages.run_stage("ko", log=lambda _: None, dvc_file=tmp_path / "dvc.yaml")
    assert exc.value.returncode == 1 and not exc.value.retryable


def test_quality_gate(tmp_path):
    path = tmp_path / "test.json"
    path.write_text(json.dumps({"test_accuracy": 0.97, "test_roc_auc": 0.99}))
    assert quality_gate(path, 0.9, 0.9)["test_accuracy"] == 0.97
    with pytest.raises(QualityGateError, match="rejeté"):
        quality_gate(path, 0.99, 0.9)
    with pytest.raises(QualityGateError, match="introuvable"):
        quality_gate(tmp_path / "absent.json")


def test_record_event(tmp_path):
    path = stages.record_event("failures", {"flow": "x"}, folder=tmp_path)
    assert json.loads(path.read_text())["flow"] == "x"
