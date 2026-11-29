"""Flows Prefect : reprises, erreurs définitives, contrôle qualité, étapes non critiques, Continuous Training.

Exécutés par la CI (Prefect installé) avec un serveur Prefect temporaire ; ignorés si Prefect est absent.
"""

import json
from pathlib import Path

import pytest

from src.orchestration.stages import StageError

prefect = pytest.importorskip("prefect")


@pytest.fixture(scope="module")
def harness():
    from prefect.testing.utilities import prefect_test_harness

    with prefect_test_harness():
        yield


@pytest.fixture()
def fake_pipeline(tmp_path, monkeypatch, harness):
    """Remplace l'exécution réelle des étapes par une version qui écrit les fichiers attendus."""
    from src.orchestration import flows

    monkeypatch.chdir(tmp_path)
    calls, behaviour = [], {"accuracy": 0.97, "fail": {}}

    def fake_run_stage(stage, env=None, log=print, dvc_file="dvc.yaml"):
        calls.append(stage)
        if stage in behaviour["fail"]:
            raise StageError(stage, 1, behaviour["fail"][stage])
        Path("metrics").mkdir(exist_ok=True)
        files = {
            "train": {"model": "baseline", "val_f1": 0.95, "run_id": "abc"},
            "evaluate": {"test_accuracy": behaviour["accuracy"], "test_roc_auc": 0.99},
            "export": {"onnx_cpu_p50_ms": 12.0},
            "register": {"version": 3, "aliases": ["staging", "production"]},
        }
        name = {"train": "train", "evaluate": "test", "export": "export", "register": "registry"}.get(stage)
        if name:
            Path(f"metrics/{name}.json").write_text(json.dumps(files[stage]))
        return "ok"

    monkeypatch.setattr(flows, "run_stage", fake_run_stage)
    for name in ("prepare", "train", "evaluate", "export", "register", "reference", "explain"):
        monkeypatch.setattr(flows, name, getattr(flows, name).with_options(retry_delay_seconds=0))
    return flows, calls, behaviour


def test_training_flow_retries_transient_failure(fake_pipeline):
    flows, calls, _ = fake_pipeline
    summary = flows.training_pipeline(params_file="p.yaml", simulate_transient_failure=["register"])
    assert summary["test_accuracy"] == 0.97 and summary["registry"]["version"] == 3
    assert calls == ["prepare", "train", "evaluate", "reference", "explain", "export", "register"]
    assert Path("reports/pipeline/runs.jsonl").exists()  # hook on_completion


def test_definitive_error_is_not_retried(fake_pipeline):
    flows, calls, behaviour = fake_pipeline
    behaviour["fail"]["prepare"] = "SystemExit: Aucune image trouvée"
    state = flows.training_pipeline(params_file="p.yaml", return_state=True)
    assert state.is_failed()
    assert calls == ["prepare"]  # une seule tentative malgré retries=1
    failure = json.loads(Path("reports/pipeline/failures.jsonl").read_text().splitlines()[-1])
    assert failure["flow"] == "deepguard-entrainement"  # hook on_failure


def test_transient_error_is_retried_then_fails(fake_pipeline):
    flows, calls, behaviour = fake_pipeline
    behaviour["fail"]["register"] = "requests.exceptions.ConnectionError: dagshub.com"
    state = flows.training_pipeline(params_file="p.yaml", return_state=True)
    assert state.is_failed()
    assert calls.count("register") == 4  # 1 tentative + 3 reprises


def test_quality_gate_blocks_registration(fake_pipeline):
    flows, calls, behaviour = fake_pipeline
    behaviour["accuracy"] = 0.55
    state = flows.training_pipeline(params_file="p.yaml", return_state=True)
    assert state.is_failed()
    assert "register" not in calls and "export" not in calls


def test_non_critical_failure_does_not_stop_pipeline(fake_pipeline):
    flows, calls, behaviour = fake_pipeline
    behaviour["fail"]["explain"] = "RuntimeError: carte d'attention"
    summary = flows.training_pipeline(params_file="p.yaml")
    assert summary["registry"]["version"] == 3
    failures = [json.loads(x) for x in Path("reports/pipeline/failures.jsonl").read_text().splitlines()]
    assert failures[-1]["task"] == "explain" and failures[-1]["critical"] is False


@pytest.mark.parametrize("status,retrains", [("drift", True), ("ok", False), ("insufficient_data", False)])
def test_monitoring_flow_triggers_continuous_training(fake_pipeline, monkeypatch, status, retrains):
    flows, _, _ = fake_pipeline
    import src.monitoring.drift as drift

    report = {
        "status": status,
        "n_current": 200,
        "drift_share": 0.6 if status == "drift" else 0.0,
        "features": {"brightness": {"p_value": 0.001, "psi": 0.4, "drift": status == "drift"}},
    }
    monkeypatch.setattr(drift, "run_drift_check", lambda **kw: report)
    monkeypatch.setattr(flows, "training_pipeline", lambda **kw: {"retrained_with": kw["params_file"]})
    result = flows.monitoring_flow(retrain_params_file="configs/params.demo.yaml")
    assert result["drift"]["status"] == status
    assert (result["retraining"] is not None) == retrains
