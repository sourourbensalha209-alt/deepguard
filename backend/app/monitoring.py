"""Monitoring de l'API : journal structuré des prédictions et métriques Prometheus du modèle.

- Chaque prédiction est ajoutée à un fichier JSONL (PREDICTION_LOG) : verdict, probabilité, latence et
  caractéristiques de l'image (luminosité, contraste, netteté, saturation, taille). L'image elle-même n'est
  JAMAIS enregistrée. Ce journal alimente la détection de dérive (src/monitoring/drift.py, flow Prefect).
- Métriques Prometheus du modèle : distribution de P(fake) et de la confiance, temps d'inférence,
  version du modèle, et résultat du dernier test de dérive (lu dans DRIFT_SUMMARY).
"""

import json
import logging
import os
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path

from prometheus_client import REGISTRY, Gauge, Histogram
from prometheus_client.core import GaugeMetricFamily

log = logging.getLogger("deepguard")
BASE = Path(__file__).resolve().parent.parent  # backend/ en local, /app dans Docker
DEFAULT_LOG = BASE.parent / "logs" / "predictions.jsonl"
DEFAULT_DRIFT = BASE.parent / "reports" / "monitoring" / "drift_summary.json"

PROB_FAKE = Histogram(
    "deepguard_prob_fake",
    "Distribution de P(fake) rendue par le modèle",
    buckets=[i / 10 for i in range(1, 11)],
)
CONFIDENCE = Histogram(
    "deepguard_confidence", "Confiance de la classe prédite", buckets=[0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0]
)
INFERENCE = Histogram(
    "deepguard_inference_seconds",
    "Temps de traitement d'une image (détection du visage + modèle)",
    buckets=[0.05, 0.1, 0.2, 0.3, 0.5, 1, 2, 5],
)
BRIGHTNESS = Histogram(
    "deepguard_image_brightness",
    "Luminosité moyenne des images reçues (0-1)",
    buckets=[i / 10 for i in range(1, 11)],
)
MODEL_INFO = Gauge("deepguard_model_info", "Modèle chargé (valeur 1)", ["version", "architecture", "demo"])
LOG_ERRORS = Gauge("deepguard_prediction_log_errors", "Écritures du journal de prédictions en échec")


class PredictionLog:
    """Ajout thread-safe d'une ligne JSON par prédiction. Une erreur d'écriture ne bloque jamais l'API."""

    def __init__(self):
        self._lock = threading.Lock()

    @property
    def path(self) -> Path:
        return Path(os.getenv("PREDICTION_LOG", DEFAULT_LOG))

    def write(self, record: dict) -> None:
        record = {
            "time": datetime.now(UTC).isoformat(timespec="milliseconds"),
            "id": uuid.uuid4().hex[:12],
            **record,
        }
        try:
            with self._lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError as exc:
            LOG_ERRORS.inc()
            log.warning("Journal des prédictions non écrit (%s) : %s", self.path, exc)


prediction_log = PredictionLog()


def observe(p_fake: float, confidence: float, seconds: float, brightness: float) -> None:
    PROB_FAKE.observe(p_fake)
    CONFIDENCE.observe(confidence)
    INFERENCE.observe(seconds)
    BRIGHTNESS.observe(brightness)


def set_model_info(meta: dict) -> None:
    MODEL_INFO.clear()
    MODEL_INFO.labels(
        version=str(meta.get("version") or meta.get("git_sha") or "inconnue"),
        architecture=str(meta.get("architecture", "inconnue")),
        demo=str(bool(meta.get("demo", False))).lower(),
    ).set(1)


class DriftCollector:
    """Expose à chaque scrape Prometheus le dernier résultat du test de dérive (fichier JSON)."""

    def collect(self):
        path = Path(os.getenv("DRIFT_SUMMARY", DEFAULT_DRIFT))
        detected = GaugeMetricFamily("deepguard_drift_detected", "1 si le dernier test conclut à une dérive")
        share = GaugeMetricFamily("deepguard_drift_share", "Part des variables en dérive (0-1)")
        age = GaugeMetricFamily(
            "deepguard_drift_last_check_timestamp", "Date du dernier test (secondes Unix)"
        )
        feature = GaugeMetricFamily(
            "deepguard_drift_feature", "1 si la variable a dérivé au dernier test", labels=["feature"]
        )
        pvalue = GaugeMetricFamily(
            "deepguard_drift_pvalue", "p-value du test de Kolmogorov-Smirnov", labels=["feature"]
        )
        try:
            summary = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return  # aucun test de dérive encore lancé : pas de métrique (l'alerte ne se déclenche pas)
        detected.add_metric([], 1.0 if summary.get("status") == "drift" else 0.0)
        share.add_metric([], float(summary.get("drift_share", 0.0)))
        try:
            age.add_metric([], datetime.fromisoformat(summary["time"]).timestamp())
        except (KeyError, ValueError):
            pass
        for name, r in summary.get("features", {}).items():
            feature.add_metric([name], 1.0 if r.get("drift") else 0.0)
            pvalue.add_metric([name], float(r.get("p_value", 1.0)))
        yield from (detected, share, age, feature, pvalue)


REGISTRY.register(DriftCollector())
