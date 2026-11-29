# Guide MLOps de DeepGuard : installation et démonstration pas à pas (Windows / PowerShell)

Ce guide suit les 8 points de la validation MLOps. Toutes les commandes se lancent depuis la racine du dépôt
(`C:\Users\<toi>\deepguard-git`). Prévoir environ **10 Go d'espace disque libre** (PyTorch, images Docker, données).

## 0. Installation (une seule fois)

```powershell
cd C:\Users\<toi>\deepguard-git
git pull
python -m venv .venv
.venv\Scripts\Activate.ps1          # si refusé : Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-train.txt -r requirements-mlops.txt -r requirements-dev.txt
```

À chaque nouveau terminal : `.venv\Scripts\Activate.ps1`.

## 1. Présentation générale

Schéma d'architecture : section « Architecture » du README. Fil conducteur de la démo :
**données (DVC) → entraînement orchestré (Prefect) → suivi (MLflow) → registre → déploiement (CI/CD) → prédiction → monitoring → réentraînement (CT)**.

## 2. Versioning du code et des données (Git + DVC)

1. Sur Kaggle, lancer `notebooks/kaggle_export_subset.ipynb` (sans GPU), télécharger `data_subset.zip` (environ 1 Go).
2. Puis :
   ```powershell
   Expand-Archive $HOME\Downloads\data_subset.zip -DestinationPath data\raw -Force
   dvc add data/raw
   git add data/raw.dvc data/.gitignore
   dvc remote modify origin --local auth basic
   dvc remote modify origin --local user sourourbensalha209-alt
   dvc remote modify origin --local password <TOKEN_DAGSHUB>
   dvc push
   git commit -m "data: versionnage du sous-ensemble de 28 000 images (DVC)" ; git push
   ```
3. À montrer : `dvc dag` (graphe du pipeline), `data/raw.dvc` (empreinte des données), `dvc.yaml` + `params.yaml`,
   l'onglet « Data » du dépôt DagsHub, l'historique Git et les Pull Requests.

## 3 et 4. MLflow : expériences et Model Registry

```powershell
docker compose --profile mlops up -d mlflow              # serveur MLflow : http://localhost:5000
$env:MLFLOW_TRACKING_URI = "http://localhost:5000"

# Les 8 entraînements réels faits sur Kaggle (paramètres, métriques, courbes par époque, robustesse)
python scripts/import_kaggle_runs.py --runs C:\Users\<toi>\resultats-kaggle\reports\runs

# Enregistrer le modèle déployé (ViT scale) dans le registre : version 1, alias staging + production
Copy-Item C:\Users\<toi>\resultats-kaggle\reports\runs\vit_scale_s42\train.json metrics\train.json
Copy-Item C:\Users\<toi>\resultats-kaggle\reports\runs\vit_scale_s42\test.json metrics\test.json
python -m src.models.register
```

À montrer dans http://localhost:5000 :
- expérience **deepguard-kaggle** : sélectionner les runs → **Compare** (lr, epochs, augment contre val_f1,
  test_accuracy, robust_cadrage_moyen) ; graphiques `epoch_val_loss`, `epoch_val_f1` ;
- onglet **Models** → `deepguard` : versions, alias `staging` / `production`, tags (val_f1, architecture, git_sha).
  Règle de promotion (`src/models/register.py`) : une nouvelle version reçoit `staging` ; elle ne passe en
  `production` que si son F1 de validation est au moins aussi bon que celui de la version en production.
  Après l'étape 5, la version 2 (modèle de démo, moins bon) reste en `staging` : le registre protège la production.

## 5. Orchestration (Prefect)

Terminal 1 :
```powershell
prefect server start                                    # interface : http://127.0.0.1:4200
```
Terminal 2 :
```powershell
.venv\Scripts\Activate.ps1
prefect config set PREFECT_API_URL=http://127.0.0.1:4200/api
$env:MLFLOW_TRACKING_URI = "http://localhost:5000"
python -m src.data.prepare                              # listes train/val/test (params.yaml) pour la référence
python -m src.orchestration.serve                       # laisse ce terminal ouvert
```

Dans l'interface Prefect → **Deployments** :
1. `entrainement-demo` → **Run** → **Quick run**. Dans **Runs**, ouvrir l'exécution : graphe des tâches,
   journaux, puis la tâche `register-mlflow` qui **échoue une première fois (panne simulée) et réussit à la reprise**.
   Onglet **Artifacts** : tableau des résultats.
2. Erreur **définitive** : `entrainement-demo` → **Run** → **Custom run** → `params_file` =
   `configs/params.panne.yaml`. `prepare` échoue immédiatement, **sans nouvelle tentative** ; le flow est
   « Failed » ; `reports/pipeline/failures.jsonl` contient l'échec (hook `on_failure`).
3. **Contrôle qualité** : Custom run avec `min_accuracy` = 0.999 : le flow s'arrête après l'évaluation,
   le modèle n'est ni exporté ni enregistré.

Code à expliquer : `src/orchestration/flows.py` (décorateurs `@task(retries=…, retry_delay_seconds=…,
retry_condition_fn=…, timeout_seconds=…)`, `quality-gate`, étapes non critiques avec `return_state=True`, hooks)
et `src/orchestration/stages.py` (classement des erreurs transitoires / définitives).

## 6. Continuous Integration

GitHub → **Actions** → `CI tests` : jobs API, interface, pipeline ML + MLOps. Tests :
`backend/tests/` (endpoints, erreurs 400/413/503, monitoring), `tests/test_pipeline.py` (pipeline complet sur données
synthétiques), `tests/test_flows.py` (reprises, erreurs définitives, contrôle qualité, CT), `tests/test_monitoring.py`
(dérive), `tests/test_deploy.py` (rollback), `tests/test_analysis.py`.

## 7. CD et CT

- **CD sur GitHub** : `Docker build` publie les images sur GHCR, puis `CD (staging puis production)` les déploie en
  staging, lance les tests de fumée, et promeut en production (approbation configurable dans
  Settings → Environments → production).
- **CD en local** (arrêter d'abord la stack de dev : `docker compose down`) :
  ```powershell
  python scripts/deploy.py promote --tag v1 --local        # construit, staging :8100, tests, puis prod :8000
  python scripts/deploy.py deploy --env prod --tag version-inexistante   # échec → rollback automatique vers v1
  python scripts/deploy.py status                           # historique des déploiements
  ```
- **CT** : réentraînement planifié (`entrainement-hebdomadaire`) et sur dérive (`surveillance-quotidienne`, étape 8).

## 8. Monitoring

```powershell
docker compose --profile monitoring up -d --build        # API :8000, interface :3000, Prometheus :9090, Grafana :3001
python -m src.monitoring.reference --preds C:\Users\<toi>\resultats-kaggle\reports\runs\vit_scale_s42\preds_val.csv
python scripts/simulate_traffic.py --n 150                # trafic normal
```
Prefect → `surveillance-quotidienne` → **Run** : statut `ok`, pas de réentraînement.
```powershell
python scripts/simulate_traffic.py --n 150 --mode drift   # images sombres, floues, recadrées
```
Prefect → `surveillance-quotidienne` → **Run** : statut `drift` → **le flow lance automatiquement
`deepguard-entrainement`** (Continuous Training).

À montrer :
- Grafana http://localhost:3001 → tableau de bord « DeepGuard » : système (disponibilité, latence, erreurs, CPU,
  mémoire), modèle (verdicts, P(fake), confiance, sans visage), dérive (par variable) ;
- Prometheus http://localhost:9090/alerts : `DeepGuardDataDrift` en rouge ; règles dans `monitoring/alert_rules.yml` ;
- `reports/monitoring/drift_report.html` (rapport Evidently) et `logs/predictions.jsonl` (journal structuré).

## Scénario de démonstration (10 minutes)

| Min. | Étape | Où |
|---|---|---|
| 0-1 | Idée, objectifs, architecture | README (schéma) |
| 1-2 | Git + DVC : `dvc dag`, `data/raw.dvc`, DagsHub | terminal, navigateur |
| 2-4 | MLflow : comparaison des runs, Model Registry | http://localhost:5000 |
| 4-6 | Prefect : run réussi avec reprise, run en échec définitif, code des retries | http://127.0.0.1:4200, VS Code |
| 6-7 | CI/CD : workflows verts, staging → prod, rollback | GitHub Actions, terminal |
| 7-8 | Prédiction en direct | http://localhost:3000 |
| 8-10 | Monitoring : trafic dérivé → alerte → réentraînement automatique | Grafana, Prometheus, Prefect |
