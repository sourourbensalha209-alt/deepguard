"""Détection de dérive des données et des prédictions : python -m src.monitoring.drift [--window 500]

Compare les dernières prédictions de l'API (logs/predictions.jsonl) à la référence construite sur le jeu
de validation (reports/monitoring/reference.csv, voir src/monitoring/reference.py).

Pour chaque variable (luminosité, contraste, netteté, saturation, P(fake), confiance) :
- test de Kolmogorov-Smirnov à deux échantillons : dérive si p-value < alpha ;
- PSI (Population Stability Index) : < 0,1 stable, 0,1-0,25 modéré, > 0,25 fort.
Dérive globale si la part des variables en dérive dépasse `share_threshold`.

Sorties :
- reports/monitoring/drift_summary.json : lu par l'API et exposé à Prometheus (alerte DataDrift) ;
- reports/monitoring/drift_history.jsonl : historique ;
- reports/monitoring/drift_report.html : rapport Evidently (si Evidently est installé).
"""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

FEATURES = ["brightness", "contrast", "sharpness", "saturation", "p_fake", "confidence"]
OUT_DIR = Path("reports/monitoring")
REFERENCE = OUT_DIR / "reference.csv"
PREDICTION_LOG = Path("logs/predictions.jsonl")


def load_current(path=PREDICTION_LOG, window=500) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=FEATURES)
    lines = path.read_text(encoding="utf-8").splitlines()[-window:]
    rows = [json.loads(line) for line in lines if line.strip()]
    return pd.DataFrame(rows)


def psi(reference, current, bins=10) -> float:
    """Population Stability Index sur des intervalles définis par les quantiles de la référence."""
    reference, current = np.asarray(reference, float), np.asarray(current, float)
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref = np.histogram(reference, edges)[0] / len(reference)
    cur = np.histogram(current, edges)[0] / len(current)
    ref, cur = np.clip(ref, 1e-4, None), np.clip(cur, 1e-4, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def detect_drift(
    reference: pd.DataFrame, current: pd.DataFrame, alpha=0.01, share_threshold=0.5, min_samples=30
):
    features = [f for f in FEATURES if f in reference.columns and f in current.columns]
    result = {
        "time": datetime.now(UTC).isoformat(timespec="seconds"),
        "n_reference": int(len(reference)),
        "n_current": int(len(current)),
        "alpha": alpha,
        "share_threshold": share_threshold,
        "features": {},
    }
    if len(current) < min_samples or not features:
        result.update(status="insufficient_data", drift_share=0.0, dataset_drift=False)
        return result
    for f in features:
        ref, cur = reference[f].dropna().to_numpy(float), current[f].dropna().to_numpy(float)
        stat, p_value = ks_2samp(ref, cur)
        result["features"][f] = {
            "statistic": round(float(stat), 4),
            "p_value": float(p_value),
            "psi": round(psi(ref, cur), 4),
            "reference_mean": round(float(ref.mean()), 4),
            "current_mean": round(float(cur.mean()), 4),
            "drift": bool(p_value < alpha),
        }
    share = sum(r["drift"] for r in result["features"].values()) / len(result["features"])
    result.update(
        drift_share=round(share, 3),
        dataset_drift=bool(share >= share_threshold),
        status="drift" if share >= share_threshold else "ok",
    )
    return result


def evidently_report(reference: pd.DataFrame, current: pd.DataFrame, path: Path):
    """Rapport HTML Evidently (facultatif) ; compatible avec l'API récente (0.7) et l'ancienne (0.4)."""
    cols = [f for f in FEATURES if f in reference.columns and f in current.columns]
    ref, cur = reference[cols], current[cols]
    try:
        try:
            from evidently import Report
            from evidently.presets import DataDriftPreset

            Report([DataDriftPreset()]).run(reference_data=ref, current_data=cur).save_html(str(path))
        except ImportError:
            from evidently.metric_preset import DataDriftPreset
            from evidently.report import Report

            report = Report(metrics=[DataDriftPreset()])
            report.run(reference_data=ref, current_data=cur)
            report.save_html(str(path))
        return str(path)
    except Exception as exc:  # le rapport visuel est un bonus : il ne doit pas casser la surveillance
        print(f"[info] Rapport Evidently non généré : {exc}")
        return None


def run_drift_check(
    window=500, alpha=0.01, share_threshold=0.5, reference=REFERENCE, log=PREDICTION_LOG, out_dir=OUT_DIR
):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not Path(reference).exists():
        raise FileNotFoundError(
            f"{reference} introuvable : construis la référence avec `python -m src.monitoring.reference`."
        )
    ref = pd.read_csv(reference)
    cur = load_current(log, window)
    summary = detect_drift(ref, cur, alpha=alpha, share_threshold=share_threshold)
    if summary["status"] != "insufficient_data":
        summary["evidently_report"] = evidently_report(ref, cur, out_dir / "drift_report.html")
    (out_dir / "drift_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (out_dir / "drift_history.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({k: summary[k] for k in ("time", "status", "drift_share", "n_current")}) + "\n")
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--window", type=int, default=500, help="nombre de dernières prédictions analysées")
    ap.add_argument("--alpha", type=float, default=0.01)
    ap.add_argument("--share-threshold", type=float, default=0.5)
    args = ap.parse_args()
    summary = run_drift_check(args.window, args.alpha, args.share_threshold)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
