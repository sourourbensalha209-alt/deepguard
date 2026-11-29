"""Importe dans MLflow les expériences entraînées sur Kaggle (GPU T4), à partir des résultats téléchargés.

    python scripts/import_kaggle_runs.py --runs C:/Users/<toi>/resultats-kaggle/reports/runs

Chaque dossier `<expérience>_s<graine>/` (rangé par notebooks/kaggle_train.ipynb) devient un run MLflow dans
l'expérience « deepguard-kaggle » : hyperparamètres, métriques (validation, test, généralisation), courbes par
époque (perte d'entraînement et de validation, F1) et robustesse. Les runs portent le tag `source=kaggle` :
ce sont les VRAIS résultats du projet, simplement rejoués dans le serveur MLflow (les runs d'origine étaient
enregistrés localement sur la machine Kaggle).

Le serveur visé est MLFLOW_TRACKING_URI (ex. http://localhost:5000 ou le MLflow de DagsHub).
"""

import argparse
import json
import re
from pathlib import Path

import mlflow

# Hyperparamètres de chaque expérience (dictionnaire HP du notebook Kaggle)
HP = {
    "baseline": dict(model="baseline", epochs=10, batch_size=128, lr=1e-3, augment="basic"),
    "efficientnet": dict(model="efficientnet", epochs=3, batch_size=64, lr=1e-4, augment="basic"),
    "vit": dict(model="vit", epochs=3, batch_size=32, lr=3e-5, augment="basic"),
    "vit_scale": dict(model="vit", epochs=3, batch_size=32, lr=3e-5, augment="scale"),
}
COMMON = dict(
    img_size=224, optimizer="AdamW", scheduler="cosine", train_limit=20000, val_limit=4000, test_limit=4000
)
CADRAGE = ["recadrage 80 %", "recadrage 60 %", "dézoom 80 %", "décalage 10 %"]


def _read(folder: Path, name: str):
    path = folder / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def metric_key(name: str) -> str:
    """Nom de métrique MLflow valide : 'recadrage 60 %' -> 'robust_recadrage_60'."""
    clean = re.sub(r"[^0-9a-zA-Z]+", "_", name.replace("é", "e").replace("σ", "sigma")).strip("_").lower()
    return f"robust_{clean}"


def run_payload(folder: Path):
    m = re.fullmatch(r"(.+)_s(\d+)", folder.name)
    if not m or m.group(1) not in HP:
        return None
    tag, seed = m.group(1), int(m.group(2))
    train, test = _read(folder, "train.json") or {}, _read(folder, "test.json") or {}
    history, robust = _read(folder, "history.json") or {}, _read(folder, "robustness.json")
    metrics = {
        k: float(v) for k, v in {**train, **test}.items() if isinstance(v, int | float) and k != "seed"
    }
    if robust:
        res = robust["results"]
        metrics.update({metric_key(k): float(v["accuracy"]) for k, v in res.items()})
        metrics["robust_cadrage_moyen"] = sum(res[k]["accuracy"] for k in CADRAGE) / len(CADRAGE)
    params = {**HP[tag], **COMMON, "seed": seed}
    tags = {
        "source": "kaggle",
        "gpu": "T4",
        "experience": tag,
        "kaggle_run_id": train.get("run_id", ""),
        "git_sha": train.get("git_sha", ""),
    }
    return {
        "name": folder.name,
        "params": params,
        "metrics": metrics,
        "tags": tags,
        "epochs": history.get("epochs", []),
        "steps": history.get("steps", []),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True, help="dossier reports/runs téléchargé depuis Kaggle")
    ap.add_argument("--experiment", default="deepguard-kaggle")
    args = ap.parse_args()

    mlflow.set_experiment(args.experiment)
    existing = {r.data.tags.get("mlflow.runName") for r in mlflow.search_runs(output_format="list")}
    for folder in sorted(Path(args.runs).iterdir()):
        payload = run_payload(folder) if folder.is_dir() else None
        if not payload:
            continue
        if payload["name"] in existing:
            print(f"déjà importé : {payload['name']}")
            continue
        with mlflow.start_run(run_name=payload["name"]):
            mlflow.set_tags(payload["tags"])
            mlflow.log_params(payload["params"])
            mlflow.log_metrics(payload["metrics"])
            for e in payload["epochs"]:  # courbes par époque, visibles dans l'onglet « Model metrics »
                step = int(e["epoch"])
                mlflow.log_metrics({f"epoch_{k}": float(v) for k, v in e.items() if k != "epoch"}, step=step)
            for i, s in enumerate(payload["steps"]):
                mlflow.log_metric("train_loss_step", float(s["train_loss"]), step=i)
        print(f"importé : {payload['name']} ({len(payload['metrics'])} métriques)")


if __name__ == "__main__":
    main()
