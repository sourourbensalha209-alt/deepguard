"""Flows Prefect de DeepGuard.

    python -m src.orchestration.flows demo        # entraînement de démonstration (CPU, quelques minutes)
    python -m src.orchestration.flows train       # pipeline complet (params.yaml)
    python -m src.orchestration.flows monitor     # surveillance de la dérive (+ réentraînement si dérive)
    python -m src.orchestration.serve             # déploiements planifiés, visibles dans l'interface Prefect

Gestion des erreurs, étape par étape :
- reprises automatiques (`retries`) avec délais croissants, mais SEULEMENT pour les erreurs transitoires
  (réseau, serveur MLflow, mémoire GPU) : `retry_condition_fn` lit le classement de StageError ;
- délai maximum par étape (`timeout_seconds`) : une étape bloquée est arrêtée et marquée en échec ;
- contrôle qualité (quality gate) : un modèle sous le seuil est rejeté, jamais enregistré ni déployé ;
- étape non critique (cartes d'attention) : son échec est journalisé sans arrêter le pipeline ;
- hooks `on_failure` / `on_completion` : journal JSONL + alerte webhook optionnelle (ALERT_WEBHOOK_URL).
"""

import json
import os
import sys
import urllib.request
from pathlib import Path

from prefect import flow, get_run_logger, task
from prefect.artifacts import create_markdown_artifact
from prefect.runtime import flow_run as current_flow_run
from prefect.runtime import task_run as current_task_run

from src.orchestration.stages import QualityGateError, StageError, quality_gate, record_event, run_stage

DEMO_PARAMS = "configs/params.demo.yaml"


# --------------------------------------------------------------------------- gestion des erreurs


def retry_only_transient(task, task_run, state) -> bool:
    """retry_condition_fn : réessaie une erreur transitoire, abandonne tout de suite une erreur définitive."""
    try:
        state.result()
    except (StageError, QualityGateError) as exc:
        return bool(getattr(exc, "retryable", False))
    except Exception:
        return True  # erreur inconnue : on laisse une chance
    return False


def _maybe_simulate(stage: str, simulate: list[str] | None):
    """Démonstration : fait échouer la 1re tentative d'une étape pour montrer la reprise automatique."""
    if simulate and stage in simulate and current_task_run.run_count <= 1:
        raise StageError(stage, 1, "Simulated transient failure (démonstration des reprises)", retryable=True)


def _send_alert(text: str):
    url = os.getenv("ALERT_WEBHOOK_URL")  # Slack, Teams, Discord… (facultatif)
    if not url:
        return
    try:
        data = json.dumps({"text": text}).encode()
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=10)
    except Exception as exc:  # l'alerte ne doit jamais masquer l'erreur d'origine
        print(f"[alerte] envoi impossible : {exc}", file=sys.stderr)


def on_flow_failure(flow, flow_run, state):
    message = f"DeepGuard : le flow « {flow.name} » ({flow_run.name}) a échoué : {state.message}"
    record_event(
        "failures",
        {"flow": flow.name, "run": flow_run.name, "state": state.type.value, "message": state.message},
    )
    _send_alert(message)


def on_flow_completion(flow, flow_run, state):
    record_event("runs", {"flow": flow.name, "run": flow_run.name, "state": state.type.value})


# --------------------------------------------------------------------------- tâches (une par étape DVC)


def _run(stage, params_file, simulate):
    logger = get_run_logger()
    _maybe_simulate(stage, simulate)
    env = {"DEEPGUARD_PARAMS": params_file}
    # Sans serveur MLflow configuré : base SQLite locale (mlflow ui --backend-store-uri sqlite:///mlflow.db)
    env.setdefault("MLFLOW_TRACKING_URI", os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    return run_stage(stage, env=env, log=logger.info)


@task(
    name="prepare",
    retries=1,
    retry_delay_seconds=10,
    retry_condition_fn=retry_only_transient,
    timeout_seconds=1800,
)
def prepare(params_file: str, simulate: list[str] | None = None):
    return _run("prepare", params_file, simulate)


@task(
    name="train",
    retries=2,
    retry_delay_seconds=[30, 120],
    retry_condition_fn=retry_only_transient,
    timeout_seconds=4 * 3600,
)
def train(params_file: str, simulate: list[str] | None = None):
    _run("train", params_file, simulate)
    return json.loads(Path("metrics/train.json").read_text(encoding="utf-8"))


@task(
    name="evaluate",
    retries=1,
    retry_delay_seconds=30,
    retry_condition_fn=retry_only_transient,
    timeout_seconds=3600,
)
def evaluate(params_file: str, simulate: list[str] | None = None):
    _run("evaluate", params_file, simulate)
    return json.loads(Path("metrics/test.json").read_text(encoding="utf-8"))


@task(name="quality-gate", retries=0)
def gate(min_accuracy: float, min_auc: float):
    result = quality_gate(min_accuracy=min_accuracy, min_auc=min_auc)
    get_run_logger().info(f"Contrôle qualité réussi : {result}")
    return result


@task(name="monitoring-reference", retries=0, timeout_seconds=1800)
def reference(params_file: str, simulate: list[str] | None = None):
    return _run("reference", params_file, simulate)


@task(name="explain", retries=0, timeout_seconds=1800)
def explain(params_file: str, simulate: list[str] | None = None):
    return _run("explain", params_file, simulate)


@task(
    name="export-onnx",
    retries=1,
    retry_delay_seconds=30,
    retry_condition_fn=retry_only_transient,
    timeout_seconds=1800,
)
def export(params_file: str, simulate: list[str] | None = None):
    _run("export", params_file, simulate)
    return json.loads(Path("metrics/export.json").read_text(encoding="utf-8"))


@task(
    name="register-mlflow",
    retries=3,
    retry_delay_seconds=[10, 30, 90],
    retry_condition_fn=retry_only_transient,
    timeout_seconds=900,
)
def register(params_file: str, simulate: list[str] | None = None):
    _run("register", params_file, simulate)
    return json.loads(Path("metrics/registry.json").read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- flows


@flow(
    name="deepguard-entrainement",
    log_prints=True,
    on_failure=[on_flow_failure],
    on_completion=[on_flow_completion],
)
def training_pipeline(
    params_file: str = "params.yaml",
    min_accuracy: float = 0.9,
    min_auc: float = 0.9,
    register_model: bool = True,
    heatmaps: bool = True,
    simulate_transient_failure: list[str] | None = None,
):
    """prepare → train → evaluate → contrôle qualité → référence, cartes (non critiques) → export → MLflow"""
    logger = get_run_logger()
    sim = simulate_transient_failure
    prepare(params_file, sim)
    train_metrics = train(params_file, sim)
    test_metrics = evaluate(params_file, sim)
    gate(min_accuracy, min_auc)  # lève QualityGateError : le flow s'arrête, rien n'est enregistré

    # Étapes non critiques : leur échec est journalisé, le pipeline continue
    optional = [("monitoring-reference", reference)] + ([("explain", explain)] if heatmaps else [])
    for name, step in optional:
        state = step(params_file, sim, return_state=True)
        if state.is_failed():
            logger.warning(f"Étape non critique « {name} » en échec : le pipeline continue.")
            record_event(
                "failures",
                {
                    "flow": "deepguard-entrainement",
                    "task": name,
                    "critical": False,
                    "message": str(state.message),
                },
            )

    export_metrics = export(params_file, sim)
    registry = register(params_file, sim) if register_model else {"skipped": True}

    summary = {
        "params_file": params_file,
        "model": train_metrics.get("model"),
        "val_f1": train_metrics.get("val_f1"),
        "test_accuracy": test_metrics.get("test_accuracy"),
        "test_roc_auc": test_metrics.get("test_roc_auc"),
        "onnx_cpu_p50_ms": export_metrics.get("onnx_cpu_p50_ms"),
        "registry": registry,
    }
    create_markdown_artifact(
        key="deepguard-resultats",
        description="Résultats de l'exécution du pipeline",
        markdown="## DeepGuard : résultats\n\n| Mesure | Valeur |\n|---|---|\n"
        + "\n".join(f"| {k} | {v} |" for k, v in summary.items()),
    )
    record_event("trainings", {"run": current_flow_run.name, **summary})
    return summary


@task(name="detect-drift", retries=1, retry_delay_seconds=10)
def detect_drift(window: int, alpha: float, share_threshold: float):
    from src.monitoring.drift import run_drift_check

    return run_drift_check(window=window, alpha=alpha, share_threshold=share_threshold)


@flow(
    name="deepguard-surveillance",
    log_prints=True,
    on_failure=[on_flow_failure],
    on_completion=[on_flow_completion],
)
def monitoring_flow(
    window: int = 500,
    alpha: float = 0.01,
    share_threshold: float = 0.5,
    retrain_on_drift: bool = True,
    retrain_params_file: str = "params.yaml",
):
    """Continuous Training : mesure la dérive des dernières prédictions ; si dérive, réentraîne."""
    logger = get_run_logger()
    report = detect_drift(window, alpha, share_threshold)
    rows = "\n".join(
        f"| {f} | {r['p_value']:.4f} | {r['psi']:.3f} | {'oui' if r['drift'] else 'non'} |"
        for f, r in report.get("features", {}).items()
    )
    create_markdown_artifact(
        key="deepguard-derive",
        description="Dérive des données (test de Kolmogorov-Smirnov + PSI)",
        markdown=f"## Dérive : {report['status']}\n\nPrédictions analysées : {report.get('n_current', 0)} ; "
        f"part des variables en dérive : {report.get('drift_share', 0):.0%}\n\n"
        "| Variable | p-value KS | PSI | Dérive |\n|---|---|---|---|\n" + rows,
    )
    if report["status"] == "drift" and retrain_on_drift:
        logger.warning("Dérive détectée : réentraînement automatique (Continuous Training).")
        record_event("ct_triggers", {"reason": "drift", "drift_share": report.get("drift_share")})
        return {"drift": report, "retraining": training_pipeline(params_file=retrain_params_file)}
    logger.info(f"Pas de réentraînement : statut {report['status']}.")
    return {"drift": report, "retraining": None}


def demo_training(simulate=("register",)):
    """Démonstration rapide : petit modèle, petits jeux, reprise simulée sur l'étape register."""
    return training_pipeline(
        params_file=DEMO_PARAMS, min_accuracy=0.6, min_auc=0.65, simulate_transient_failure=list(simulate)
    )


if __name__ == "__main__":
    action = sys.argv[1] if len(sys.argv) > 1 else "demo"
    if action == "demo":
        print(demo_training())
    elif action == "train":
        print(training_pipeline())
    elif action == "monitor":
        print(monitoring_flow(retrain_params_file=DEMO_PARAMS))
    else:
        raise SystemExit("usage : python -m src.orchestration.flows [demo|train|monitor]")
