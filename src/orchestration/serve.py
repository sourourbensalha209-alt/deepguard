"""Déploiements Prefect planifiés de DeepGuard : python -m src.orchestration.serve

Prérequis : un serveur Prefect (`prefect server start`, interface sur http://127.0.0.1:4200)
et `prefect config set PREFECT_API_URL=http://127.0.0.1:4200/api`.

Ce processus reste ouvert : il exécute les flows à l'heure prévue, ou quand on clique sur « Run »
dans l'interface Prefect (onglet Deployments).
"""

from prefect import serve

from src.orchestration.flows import DEMO_PARAMS, monitoring_flow, training_pipeline


def deployments():
    return [
        # Réentraînement périodique (CT planifié) : chaque lundi à 3 h, configuration réelle (GPU conseillé)
        training_pipeline.to_deployment(
            name="entrainement-hebdomadaire",
            cron="0 3 * * 1",
            parameters={"params_file": "params.yaml"},
            tags=["deepguard", "ct"],
            description="Pipeline complet DVC (prepare → … → registre MLflow), réentraînement hebdomadaire.",
        ),
        # Démonstration en quelques minutes sur CPU, avec une panne simulée pour montrer les reprises
        training_pipeline.to_deployment(
            name="entrainement-demo",
            parameters={
                "params_file": DEMO_PARAMS,
                "min_accuracy": 0.6,
                "min_auc": 0.65,
                "simulate_transient_failure": ["register"],
            },
            tags=["deepguard", "demo"],
            description="Même pipeline sur un petit sous-ensemble (configs/params.demo.yaml).",
        ),
        # Surveillance quotidienne de la dérive ; réentraîne automatiquement si dérive (CT sur événement)
        monitoring_flow.to_deployment(
            name="surveillance-quotidienne",
            cron="0 6 * * *",
            parameters={"window": 150, "retrain_params_file": DEMO_PARAMS},
            tags=["deepguard", "monitoring", "ct"],
            description="Test de dérive (KS + PSI, rapport Evidently) sur les dernières prédictions.",
        ),
    ]


if __name__ == "__main__":
    serve(*deployments())
