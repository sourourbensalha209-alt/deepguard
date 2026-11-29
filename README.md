# DeepGuard

![CI tests](https://github.com/sourourbensalha209-alt/deepguard/actions/workflows/ci-tests.yml/badge.svg)
![Docker build](https://github.com/sourourbensalha209-alt/deepguard/actions/workflows/docker-build.yml/badge.svg)
![CD](https://github.com/sourourbensalha209-alt/deepguard/actions/workflows/cd.yml/badge.svg)

Détection de **visages générés par IA** (deepfakes : réel vs StyleGAN) avec explication visuelle de la décision, servie
par une application web et industrialisée avec un cycle de vie MLOps complet.

Projet de module **Deep Learning Avancé**, **Axe 4 : Vision Transformers** (benchmark ViT-B/16 contre une baseline CNN et
EfficientNet-V2-S, Attention Rollout affichée dans le frontend), TEK-UP University 2026-2027.
Réalisé par Sourour Ben Salha et Ghaith Aouissaoui, encadré par M. Haythem Ghazouani.

![Interface DeepGuard](docs/img/ui-accueil.png)

## Où voir quoi

| Je corrige… | Je regarde | Fichiers |
|---|---|---|
| **Deep Learning Avancé** (modélisation, rigueur scientifique, full-stack) | Trois architectures comparées, ViT (patchs, embeddings de position, auto-attention), métriques, explicabilité, export ONNX + quantification, API et interface | `src/`, `params.yaml`, `notebooks/kaggle_train.ipynb`, `backend/`, `frontend/`, `docs/rapport/` (Partie A) |
| **MLOps** | Pipeline reproductible DVC, MLflow et Model Registry, orchestration Prefect (reprises, gestion des échecs, CT), CI/CD/CT GitHub Actions (staging → prod, rollback), monitoring système + modèle (Prometheus, Grafana, dérive Evidently) | `dvc.yaml`, `params.yaml`, `configs/`, `src/orchestration/`, `src/monitoring/`, `src/models/register.py`, `.github/workflows/`, `scripts/deploy.py`, `docker-compose*.yml`, `monitoring/`, `tests/`, `docs/GUIDE_MLOPS.md` |

L'historique Git (commits et Pull Requests) montre la contribution de chacun dans les deux parties.

## Démarrage rapide (sans entraînement)

Prérequis : Docker Desktop.

```bash
docker-compose up --build        # ou : docker compose up --build
```

- Interface : http://localhost:3000
- API et documentation Swagger : http://localhost:8000/docs

Tant qu'aucun modèle entraîné n'existe dans `models/`, l'API charge un **modèle de démonstration aux poids aléatoires**.
L'interface l'indique par un bandeau : ses résultats n'ont aucune valeur. Il sert à vérifier que toute la chaîne
fonctionne. Pour de vrais résultats, voir « Entraîner un vrai modèle ».

Avec le modèle entraîné (343 Mo), le chargement de l'API prend jusqu'à 4 minutes : `docker-compose.override.yml` laisse
ce délai au démarrage (healthcheck) pour que `docker-compose up` ne s'arrête pas trop tôt.

Test de fumée de l'application lancée : `pip install httpx pillow && python scripts/smoke_test.py`.

### Sans Docker (développement)

```bash
python -m venv .venv
source .venv/Scripts/activate            # Windows (Git Bash) ; Linux/Mac : source .venv/bin/activate
pip install -r backend/requirements-dev.txt
uvicorn app.main:app --app-dir backend --reload          # API sur :8000

cd frontend && npm install && npm run dev                # interface sur :3000 (dans un 2e terminal)
```

## Conformité au cahier des charges

| Exigence du guide | Où / comment | État |
|---|---|---|
| Axe 4 : stratégie de patchification et embeddings de position | ViT-B/16 : grille 14x14 = 196 patchs + token CLS, embeddings de position appris `(1, 197, 768)`, journalisés dans MLflow (`describe_vit`, `src/models/architecture.py`) | Fait |
| Axe 4 : matrices d'attention (Attention Rollout) affichées dans le frontend | `src/utils/gradcam.py`, exportées DANS l'ONNX (`ViTWithRollout`, sortie `cam`), calque affiché avec curseur de comparaison | Fait (test CI sur ViT tiny) |
| Benchmark contre une baseline CNN | `notebooks/kaggle_train.ipynb` : baseline CNN, EfficientNet-V2-S, ViT-B/16 | Fait : test 83,6 % / 97,1 % / **99,7 %** (ViT `scale` : 99,85 %) (voir « Résultats ») |
| Métriques, généralisation | accuracy, F1, ROC-AUC, matrice de confusion, 2e dataset (`src/models/evaluate.py`) | Fait : la généralisation échoue (53 %), limite documentée |
| Export ONNX + ONNX Runtime, quantification | `src/models/export_onnx.py` : parité PyTorch/ONNX, latence, INT8 (`src/utils/quantize.py`) | Fait (INT8 testé sur le modèle de démo) |
| FastAPI : `/health` (GPU, version), `/model/metadata`, `/predict`, `/predict/visualize`, Pydantic, 400 / 503 | `backend/app/` | Fait (12 tests) |
| Frontend : drag & drop, galerie, webcam, barres de probabilité animées, latence client + serveur | `frontend/src/` | Fait. **Galerie : lancer `scripts/export_samples.py`** |
| DVC : données brutes + checkpoints | `dvc add data/raw` (sous-ensemble de 28 000 images utilisé, crée `data/raw.dvc`), `dvc.yaml`, `dvc push` | **À exécuter** (remote DagsHub déclaré) |
| MLflow : tracking + Model Registry (Staging / Production) | `src/models/train.py`, `src/models/register.py` : alias `staging` et `production` (les « stages » sont dépréciés par MLflow) | Fait (registre testé) |
| Docker multi-stage + `docker-compose up --build` | `backend/Dockerfile`, `frontend/Dockerfile`, `docker-compose.yml` | Fait (non exécuté dans l'environnement de rédaction : voir la CI) |
| CI : lint, tests unitaires et d'intégration à chaque push | `.github/workflows/ci-tests.yml` (ruff, oxlint, pytest : API, pipeline, flows Prefect, dérive, déploiement), `docker-build.yml` (stack complète + test de fumée) | Fait |
| CD : images Docker, registre, staging → prod, rollback | `docker-build.yml` (images publiées sur GHCR), `cd.yml` + `scripts/deploy.py` (staging, tests de fumée, promotion en prod, rollback automatique) | Fait |
| Orchestration (Prefect) : flows, planification, gestion des erreurs | `src/orchestration/` : flow d'entraînement (reprises sur erreurs transitoires seulement, délais maximum, contrôle qualité, étapes non critiques, hooks d'échec) et flow de surveillance | Fait |
| CT : réentraînement automatique | Planifié (Prefect, chaque lundi) et sur dérive (flow de surveillance → flow d'entraînement → registre si meilleur) | Fait |
| Monitoring : logs structurés, métriques, dérive, alertes | `backend/app/monitoring.py` (journal JSONL, métriques modèle), `src/monitoring/drift.py` (KS + PSI + rapport Evidently), `monitoring/alert_rules.yml`, tableau de bord Grafana provisionné | Fait |
| Rapport LaTeX, README, `rapport_technique.pdf` | `docs/rapport/rapport_technique.tex`, ce README | Rédigé avec les résultats ; captures MLOps à ajouter |

## Architecture

```mermaid
flowchart LR
  U[Utilisateur] --> F["Frontend React :3000"]
  F -->|"POST /predict/visualize"| A["API FastAPI :8000"]
  A --> M["Modèle ONNX Runtime"]
  A -->|"journal JSONL"| L[("logs/predictions.jsonl")]
  A -->|"/metrics"| PR["Prometheus :9090 + alertes"] --> G["Grafana :3001"]
  subgraph Orchestration["Prefect :4200"]
    P[prepare] --> T[train] --> E[evaluate] --> Q{"contrôle qualité"} --> X["export ONNX"] --> R["register"]
    S["surveillance : dérive KS + PSI + Evidently"] -->|"dérive → CT"| P
  end
  D["Données (DVC → DagsHub)"] --> P
  L --> S
  S -->|"drift_summary.json"| A
  T -.->|"runs"| ML[("MLflow")]
  R -.->|"staging / production"| ML
  GH["GitHub Actions : CI → images GHCR → CD staging → prod (rollback)"] --> A
```

| Composant | Rôle |
|---|---|
| `frontend/` | React + Vite + Tailwind : `Dropzone`, `Webcam`, `HeatmapCanvas`, `ProbabilityChart`, `Samples`, `services/api.js` |
| `backend/` | API FastAPI : validation, recadrage du visage (OpenCV), inférence ONNX Runtime, métriques Prometheus |
| `src/data/` | Dataset PyTorch, transformations, listes de fichiers (`prepare.py`) |
| `src/models/` | Architectures, entraînement, évaluation, export ONNX, enregistrement MLflow |
| `src/utils/` | CAM et Attention Rollout (`gradcam.py`), quantification, métriques, configuration |
| `dvc.yaml` | Pipeline `prepare → train → evaluate → reference / explain / export → register` |
| `src/orchestration/` | Flows Prefect : entraînement (reprises, contrôle qualité, hooks d'échec) et surveillance (CT) |
| `src/monitoring/` | Caractéristiques d'image, référence, détection de dérive (KS, PSI, Evidently) |
| `monitoring/` | Prometheus (collecte + règles d'alerte), Grafana (source et tableau de bord provisionnés) |
| `scripts/deploy.py` | Déploiement staging → prod avec tests de fumée et rollback |
| `backend/demo_model/` | Modèle de démonstration (poids aléatoires), utilisé tant qu'aucun modèle entraîné n'existe |

### Endpoints de l'API

| Méthode | Route | Description |
|---|---|---|
| GET | `/health` | État du serveur, GPU disponible, fournisseurs ONNX Runtime, version du modèle, modèle de démo ou non |
| GET | `/model/metadata` | Nom, architecture, classes, métriques de validation et de test, version Git |
| POST | `/predict` | Image → verdict (`REAL` / `FAKE`), probabilité, temps de calcul |
| POST | `/predict/visualize` | Idem + calque de chaleur PNG (à superposer à la région `face_box`) |
| GET | `/metrics` | Métriques Prometheus : système (requêtes, latence, CPU, mémoire) et modèle (verdicts, P(fake), confiance, temps d'inférence, dérive) |

Erreurs : 400 si le fichier n'est pas une image valide, 413 si l'image est trop lourde, 503 si aucun modèle n'est chargé.

## Entraîner un vrai modèle

Le GPU gratuit de Kaggle suffit. Tout est dans `notebooks/kaggle_train.ipynb`.

1. **Données.** Sur Kaggle, ajoute `xhlulu/140k-real-and-fake-faces` (entraînement) et
   `ciplab/real-and-fake-face-detection` (généralisation). Les « fake » du second sont des visages retouchés, pas
   générés par un GAN : une baisse de performance est attendue et doit être analysée dans le rapport.
2. **DagsHub (MLflow + stockage DVC).** Connecte ce dépôt GitHub à DagsHub et génère un token.
   - MLflow : `https://dagshub.com/sourourbensalha209-alt/deepguard.mlflow` (secret Kaggle `DAGSHUB_TOKEN`).
   - DVC : le remote est déjà dans `.dvc/config`. Ajoute tes identifiants **en local uniquement** :
     ```bash
     dvc remote modify origin --local auth basic
     dvc remote modify origin --local user sourourbensalha209-alt
     dvc remote modify origin --local password <TON_TOKEN>
     ```
3. **Lancer le notebook** (GPU + Internet) : comparaison des trois modèles, évaluation du gagnant, heatmaps, export ONNX,
   puis `deepguard_outputs.zip`.
4. **Récupérer les résultats** : dézippe `deepguard_outputs.zip` dans un dossier **séparé** (son `params.yaml` contient des
   chemins Kaggle), copie dans le dépôt les dossiers `checkpoints/`, `data/processed/`, `models/`, `metrics/` et `reports/`,
   mets dans `params.yaml` (section `train`) les hyperparamètres du modèle retenu (par exemple `model: vit`, `epochs: 3`,
   `batch_size: 32`, `lr: 3e-5`), puis :
   ```bash
   dvc commit -f prepare train evaluate explain export   # enregistre ces sorties dans dvc.lock (pas « register » : voir 6)
   dvc push                                              # envoie modèle et rapports sur DagsHub
   git add dvc.lock params.yaml metrics && git commit -m "feat: modèle entraîné" && git push
   docker-compose up --build        # l'API charge models/deepguard.onnx automatiquement
   ```
5. **Versionner le jeu de données brut.** Le jeu complet (environ 4 Go) reste sur Kaggle ; on versionne le sous-ensemble de
   28 000 images réellement utilisé (la graine est fixée : `prepare` retrouve exactement les mêmes listes).
   Lance `notebooks/kaggle_export_subset.ipynb` sur Kaggle (sans GPU), télécharge `data_subset.zip`, dézippe-le dans `data/raw/`
   (chemin attendu : `data/raw/real_vs_fake/real-vs-fake/train/...`), puis :
   ```bash
   dvc add data/raw && git add data/raw.dvc data/.gitignore
   dvc push
   ```
   `prepare` dépend désormais de `data/raw` : `dvc dag` montre `data/raw.dvc → prepare → train → …`.
6. **Suivi MLflow et registre de modèles.** Les runs faits sur Kaggle sont dans `mlflow.db` (dossier `deepguard/` de l'Output
   de la version, à placer dans `kaggle_mlflow/`). Depuis la racine du dépôt (PowerShell) :
   ```powershell
   mkdir mlflow-data
   python scripts/mlflow_migrate.py --source sqlite:///kaggle_mlflow/mlflow.db --dest sqlite:///mlflow-data/mlflow.db
   $env:MLFLOW_TRACKING_URI = "sqlite:///mlflow-data/mlflow.db"
   python -m src.models.register            # nouvelle version : alias staging (+ production si meilleure)
   dvc commit -f register                   # puis enregistre cette étape dans dvc.lock
   mlflow ui --backend-store-uri sqlite:///mlflow-data/mlflow.db --port 5000     # http://localhost:5000
   ```
   Le même script envoie les runs sur DagsHub : `--dest https://dagshub.com/<utilisateur>/deepguard.mlflow`, avec les variables
   `MLFLOW_TRACKING_USERNAME` et `MLFLOW_TRACKING_PASSWORD` (token). Pour récupérer plus tard la version « production » :
   `python scripts/pull_registry_model.py`.
7. **Galerie d'exemples** : `python scripts/export_samples.py` copie 4 images du jeu de test dans
   `frontend/public/samples/` (à committer, ce sont de petits fichiers).

Le ViT est exporté avec son **Attention Rollout** calculé dans le graphe ONNX ; un CNN l'est avec sa **CAM**
(pour une tête « pooling global + couche linéaire », Grad-CAM équivaut à CAM, calculable sans gradient). Dans les deux
cas l'API reçoit une sortie `cam` et le frontend affiche le calque avec le même code.

### Pipeline en local (sur un mini-échantillon)

```bash
pip install torch torchvision                      # voir pytorch.org pour ta machine
pip install -r requirements-train.txt -r requirements-dev.txt
dvc dag                  # graphe du pipeline
dvc repro                # prepare -> train -> evaluate -> explain -> export
dvc metrics show         # métriques du pipeline
mlflow ui                # suivi local des runs : http://localhost:5000
```

Pour tester vite, dans `params.yaml` : `train_limit: 200`, `val_limit: 100`, `test_limit: 100`, `model: baseline`,
`epochs: 1`. L'étape `register` nécessite un serveur MLflow ; lance `dvc repro evaluate explain export` si tu n'en as pas.

## Résultats

Entraînement de graine 42 (EfficientNet et ViT : aussi graines 1 et 2), sur 20 000 images d'entraînement, 4 000 de validation et 4 000 de test
(sur 100 000 / 20 000 / 20 000 disponibles). Sources : `metrics/*.json`, MLflow, `reports/`. Détails et analyse : rapport.

| Modèle | Accuracy (val) | F1 (val) | ROC-AUC (val) | Accuracy (test) | Généralisation (2e dataset) | Latence ONNX p50 | INT8 (taille, écart de proba) |
|---|---|---|---|---|---|---|---|
| Baseline CNN | 0,840 | 0,842 | 0,919 | 0,836 | 0,539 | 14,5 ms | 0,40 Mo, 0,0002 (plus lent) |
| EfficientNet-V2-S | 0,968 | 0,968 | 0,996 | 0,971 | 0,525 | 44,0 ms | 22,9 Mo, 0,0001 (plus lent) |
| ViT-B/16 | **0,998** | **0,998** | **1,000** | 0,997 | 0,529 | 193,3 ms | 86,9 Mo (au lieu de 343), 0,059, 26 % plus rapide |
| **ViT-B/16 `scale`** | **0,998** | **0,998** | **1,000** | **0,999** | 0,530 | idem | idem |

Erreurs sur 4 000 images de test : ViT `scale` 6, ViT 11, EfficientNet 115, baseline 656. Les ViT battent les CNN de façon
significative (McNemar, p < 10⁻⁴) et stable sur trois graines (ViT : 99,6 ± 0,1 %). Les deux ViT sont équivalents sur le test
(p = 0,23), mais le ViT `scale` (recadrages aléatoires à l'entraînement) résiste bien mieux au cadrage : 98,0 % contre 83,3 %
en moyenne sur quatre recadrages, 1 000 images (au prix d'une moindre robustesse à la compression JPEG). C'est le modèle
recommandé. Sur le second jeu de données
(photos réelles retouchées), les trois modèles ne font pas mieux que répondre toujours « réel » (53,0 %, AUC proche de 0,5) :
ils détectent les visages générés par StyleGAN, pas les retouches ni les images d'autres générateurs.

## Analyses complémentaires (rigueur scientifique)

Toutes lancées par la section 8 de `notebooks/kaggle_train.ipynb`, à partir des prédictions image par image rangées dans
`reports/runs/<expérience>_s<graine>/`. Chaque script écrit sa figure dans `docs/rapport/figures/` et son tableau dans
`docs/rapport/generated/`, inclus automatiquement par le rapport (aucun chiffre recopié à la main).

| Question | Script | Sortie |
|---|---|---|
| Les écarts entre modèles sont-ils significatifs ? | `python -m src.analysis.stats` | IC 95 % bootstrap, test de McNemar, moyenne ± écart-type sur plusieurs graines |
| Les probabilités affichées sont-elles fiables ? | `python -m src.analysis.calibration` | ECE, NLL, Brier, diagramme de fiabilité, temperature scaling |
| Y a-t-il du sur-apprentissage ? | `python -m src.analysis.learning_curves` | Pertes d'entraînement et de validation, F1 par époque |
| Le modèle dépend-il du cadrage ? L'augmentation `scale` aide-t-elle ? | `python -m src.analysis.robustness` | Exactitude sous 10 dégradations, 1 000 images de test |
| Qu'a appris le ViT ? | `python -m src.analysis.vit_internals` | Similarité des embeddings de position, distance d'attention par couche et par tête |

## Tests, CI/CD/CT et qualité

```bash
cd backend && pytest                       # API, monitoring : faux modèle + modèle de démo ONNX réel
pytest tests -q                            # pipeline, flows Prefect, dérive, déploiement, analyses
ruff check . && ruff format --check .      # lint Python (équivalent flake8 + black)
cd frontend && npm run lint && npm run build
```

| Workflow | Déclenchement | Ce qu'il fait |
|---|---|---|
| `ci-tests.yml` (CI) | chaque push / PR | lint ; tests de l'API ; pipeline complet sur données synthétiques ; flows Prefect (reprises, erreurs définitives, contrôle qualité, CT) ; dérive ; déploiement |
| `docker-build.yml` | chaque push / PR | stack `docker compose` complète + test de fumée ; images publiées sur GHCR (`latest`, `sha-xxxxxxx`) depuis `main` |
| `cd.yml` (CD) | après `docker-build` sur `main`, ou à la main | staging (port 8100) → tests de fumée → production, **rollback automatique** si une vérification échoue |
| Prefect (CT) | chaque lundi, ou dès qu'une dérive est détectée | réentraînement → contrôle qualité → registre MLflow (promu en `production` seulement s'il est au moins aussi bon) |

Environnements : **dev** = `docker-compose.yml` (images construites depuis le code) ; **staging** et **prod** =
`docker-compose.deploy.yml` piloté par `scripts/deploy.py` (version d'image précise, historique dans
`reports/deploy/state.json`). Rollback manuel : `python scripts/deploy.py rollback --env prod`.

## Orchestration (Prefect)

```bash
pip install -r requirements-mlops.txt
prefect server start                                          # interface : http://127.0.0.1:4200
prefect config set PREFECT_API_URL=http://127.0.0.1:4200/api  # (autre terminal)
python -m src.orchestration.serve                             # 3 déploiements planifiés, lançables depuis l'interface
```

| Déploiement | Planification | Rôle |
|---|---|---|
| `entrainement-hebdomadaire` | lundi 3 h | pipeline complet (`params.yaml`) |
| `entrainement-demo` | à la demande | même pipeline en quelques minutes sur CPU (`configs/params.demo.yaml`), avec une panne simulée de `register` pour montrer la reprise |
| `surveillance-quotidienne` | tous les jours 6 h | test de dérive sur les dernières prédictions ; si dérive, lance le réentraînement (CT) |

Gestion des erreurs (`src/orchestration/flows.py`, `stages.py`) :
- **reprises ciblées** : `retries` + délais croissants, et `retry_condition_fn` qui ne réessaie que les erreurs
  transitoires (réseau, serveur MLflow, mémoire GPU) ; une erreur définitive (données absentes, code faux) échoue tout de suite ;
- **délais maximum** (`timeout_seconds`) par étape ;
- **contrôle qualité** : un modèle sous les seuils (exactitude, AUC) arrête le flow avant l'export et le registre ;
- **étapes non critiques** (référence du monitoring, cartes d'attention) : échec journalisé, le pipeline continue ;
- **hooks** `on_failure` / `on_completion` : `reports/pipeline/*.jsonl` + alerte webhook facultative (`ALERT_WEBHOOK_URL`).

## Monitoring

```bash
docker-compose --profile monitoring up --build    # API, interface, Prometheus :9090, Grafana :3001
python scripts/simulate_traffic.py --n 150 --mode drift     # trafic de démonstration
python -m src.orchestration.flows monitor                   # test de dérive (+ réentraînement si dérive)
```

| Niveau | Mesures | Où |
|---|---|---|
| Système | disponibilité, requêtes/s, erreurs 5xx, latence p50/p95/p99, CPU, mémoire | Grafana « DeepGuard », alertes `DeepGuardAPIDown`, `HighErrorRate`, `HighLatency`, `HighMemory` |
| Modèle | verdicts, part de FAKE, distribution de P(fake), confiance moyenne, images sans visage, temps d'inférence, version chargée | Grafana, alertes `FakeRatioShift`, `LowConfidence`, `NoFaceRate` |
| Données | dérive de la luminosité, du contraste, de la netteté, de la saturation, de P(fake) et de la confiance (KS + PSI), rapport Evidently | `reports/monitoring/`, métriques `deepguard_drift_*`, alerte `DataDrift` |

Chaque prédiction est journalisée dans `logs/predictions.jsonl` (verdict, probabilité, latence, caractéristiques de
l'image ; jamais l'image). La référence est construite sur la validation : `python -m src.monitoring.reference`.
Sans étiquettes en production, la qualité est suivie par des signaux indirects (confiance, part de FAKE, dérive).

Test de charge : `pip install -r tests/load/requirements.txt && locust -f tests/load/locustfile.py --host http://localhost:8000`.

Guide pas à pas de la démonstration MLOps : [docs/GUIDE_MLOPS.md](docs/GUIDE_MLOPS.md).

## Check-list de soutenance (démo live, sans slides)

1. `docker-compose up --build`, puis ouvrir http://localhost:3000 : dépôt d'une image, exemple de la galerie, webcam.
2. Montrer le curseur de comparaison (carte d'attention), les barres de probabilité et les deux latences.
3. http://localhost:8000/docs : `/health` (GPU, version), `/model/metadata`, `/predict/visualize`.
4. MLflow : historique des runs, comparaison des 3 modèles, Model Registry (alias `staging` / `production`).
5. DVC : `dvc dag`, `dvc status`, `data/raw.dvc`, `dvc push` ; GitHub Actions au vert.
6. Revue de code : `src/models/architecture.py`, `src/utils/gradcam.py`, `backend/app/inference.py`, `ViTWithRollout`.

## Limites et éthique

- Entraîné sur des visages FFHQ (réels) et StyleGAN (générés) : les images de modèles de diffusion récents ne sont pas couvertes.
- Entraînement sur 20 000 des 100 000 images disponibles, 3 époques, sans recherche d'hyperparamètres.
- Aucune généralisation aux retouches ni aux images de modèles de diffusion (second jeu : 53 %, AUC 0,49) ; le ViT d'origine dépend du cadrage (corrigé en grande partie par la variante `scale`) ; ses probabilités sont bien calibrées en distribution, pas sur des images très différentes.
- Une photo de webcam diffère des images d'entraînement (éclairage, compression, cadrage) : la précision réelle peut être inférieure.
- Les cartes d'attention indiquent où le modèle a regardé, pas une preuve de falsification.
- Un modèle peut se tromper : ne pas utiliser un verdict seul comme preuve.
- Les images envoyées sont analysées en mémoire et ne sont pas conservées.
- Les photos de la galerie viennent du dataset FFHQ / StyleGAN : respecter sa licence et ne jamais committer de photos de personnes sans leur accord.

## Structure du dépôt

```
deepguard/
|-- .github/workflows/        # ci-tests.yml, docker-build.yml, cd.yml
|-- .dvc/  dvc.yaml  params.yaml  configs/params.demo.yaml
|-- data/                     # versionné par DVC (data/raw.dvc), jamais sur Git
|-- src/
|   |-- data/                 # dataset.py, prepare.py
|   |-- models/               # architecture.py, train.py, evaluate.py, export_onnx.py, register.py
|   |-- utils/                # gradcam.py (CAM + Attention Rollout), quantize.py, metrics.py, config.py
|   |-- orchestration/        # flows Prefect (stages.py, flows.py, serve.py)
|   |-- monitoring/           # features.py, reference.py, drift.py
|   `-- analysis/             # statistiques, calibration, robustesse, analyse du ViT
|-- backend/                  # FastAPI : app/{main,schemas,inference}.py, tests/, Dockerfile, demo_model/
|-- frontend/                 # React : src/{components,services}, Dockerfile
|-- notebooks/kaggle_train.ipynb
|-- tests/                    # pipeline ML, quantification, registre ; load/ (Locust)
|-- scripts/                  # deploy (CD + rollback), simulate_traffic, smoke_test, pull_registry_model…
|-- monitoring/  mlflow/      # Prometheus + règles d'alerte, Grafana provisionné, serveur MLflow
|-- docs/rapport/             # rapport LaTeX
`-- docker-compose.yml
```

## Licence

MIT. Voir `LICENSE`.
