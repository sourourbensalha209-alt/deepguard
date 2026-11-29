"""Exécution des étapes du pipeline et classement des erreurs (sans dépendance à Prefect, donc testable).

Chaque étape est la commande déclarée dans dvc.yaml : DVC et Prefect exécutent exactement le même code.
"""

import json
import os
import shlex
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import yaml

STAGES = ["prepare", "train", "evaluate", "reference", "explain", "export", "register"]

# Erreurs « déterministes » : réessayer ne servirait à rien (données absentes, code ou configuration faux).
NON_RETRYABLE = (
    "Aucune image trouvée",
    "FileNotFoundError",
    "ModuleNotFoundError",
    "ImportError",
    "KeyError",
    "Modèle inconnu",
    "SyntaxError",
    "QualityGateError",
)
# Erreurs « transitoires » : réseau, serveur MLflow/DagsHub indisponible, mémoire GPU saturée.
TRANSIENT = (
    "ConnectionError",
    "ConnectTimeout",
    "ReadTimeout",
    "Temporary failure",
    "503",
    "502",
    "429",
    "CUDA out of memory",
    "Simulated transient failure",
)


class StageError(RuntimeError):
    """Échec d'une étape. `retryable` indique si une nouvelle tentative a une chance de réussir."""

    def __init__(self, stage, returncode, output, retryable=None):
        self.stage = stage
        self.returncode = returncode
        self.output = output
        self.retryable = is_retryable(output) if retryable is None else retryable
        kind = (
            "transitoire, nouvelle tentative possible"
            if self.retryable
            else "définitive, pas de nouvelle tentative"
        )
        super().__init__(f"Étape « {stage} » en échec (code {returncode}, erreur {kind}) :\n{tail(output)}")


class QualityGateError(RuntimeError):
    """Le modèle n'atteint pas le seuil de qualité : il ne doit pas être enregistré ni déployé."""

    retryable = False


def is_retryable(output: str) -> bool:
    """Classe une erreur d'après la sortie de la commande. Par défaut (erreur inconnue) : on réessaie."""
    if any(marker in output for marker in NON_RETRYABLE):
        return False
    return True


def tail(text: str, n: int = 25) -> str:
    return "\n".join(text.strip().splitlines()[-n:])


def stage_command(stage: str, dvc_file: str = "dvc.yaml") -> list[str]:
    """Commande d'une étape lue dans dvc.yaml (source unique de vérité), avec l'interpréteur courant."""
    stages = yaml.safe_load(Path(dvc_file).read_text(encoding="utf-8"))["stages"]
    if stage not in stages:
        raise KeyError(f"Étape inconnue : {stage} (étapes : {', '.join(stages)})")
    cmd = shlex.split(stages[stage]["cmd"])
    if cmd and cmd[0] in ("python", "python3"):
        cmd[0] = sys.executable
    return cmd


def run_stage(stage: str, env: dict | None = None, log=print, dvc_file: str = "dvc.yaml") -> str:
    """Lance l'étape ; lève StageError (avec son classement) si la commande échoue."""
    cmd = stage_command(stage, dvc_file)
    log(f"$ {' '.join(cmd)}")
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env={**os.environ, "PYTHONUTF8": "1", **(env or {})},
    )
    output = (proc.stdout or "") + (proc.stderr or "")
    for line in tail(output, 15).splitlines():
        log(line)
    if proc.returncode != 0:
        raise StageError(stage, proc.returncode, output)
    return output


def quality_gate(metrics_path="metrics/test.json", min_accuracy=0.9, min_auc=0.9) -> dict:
    """Contrôle qualité avant enregistrement : bloque un modèle moins bon que les seuils."""
    path = Path(metrics_path)
    if not path.exists():
        raise QualityGateError(
            f"QualityGateError : {metrics_path} introuvable (l'évaluation a-t-elle tourné ?)"
        )
    metrics = json.loads(path.read_text(encoding="utf-8"))
    acc, auc = float(metrics.get("test_accuracy", 0)), float(metrics.get("test_roc_auc", 0))
    if acc < min_accuracy or auc < min_auc:
        raise QualityGateError(
            f"QualityGateError : exactitude {acc:.3f} (seuil {min_accuracy}) "
            f"ou AUC {auc:.3f} (seuil {min_auc}) "
            "insuffisante : modèle rejeté, le registre n'est pas modifié."
        )
    return {"test_accuracy": acc, "test_roc_auc": auc, "min_accuracy": min_accuracy, "min_auc": min_auc}


def record_event(kind: str, payload: dict, folder="reports/pipeline") -> Path:
    """Journal JSONL des exécutions et des échecs du pipeline (en plus de l'interface Prefect)."""
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{kind}.jsonl"
    with path.open("a", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {"time": datetime.now(UTC).isoformat(timespec="seconds"), **payload}, ensure_ascii=False
            )
        )
        f.write("\n")
    return path
