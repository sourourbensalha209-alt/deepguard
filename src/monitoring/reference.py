"""Construit la référence de monitoring à partir du jeu de validation : python -m src.monitoring.reference

Pour N images de validation : caractéristiques d'image (même fonction que l'API) + P(fake) et confiance du
modèle (reports/preds_val.csv, écrit par src/models/evaluate.py). Sortie : reports/monitoring/reference.csv.
C'est la distribution « normale » à laquelle on compare les prédictions de production.
"""

import argparse
from pathlib import Path

import pandas as pd
from PIL import Image

from src.monitoring.drift import REFERENCE
from src.monitoring.features import image_features
from src.utils.config import load_params


def build_reference(n=1000, preds="reports/preds_val.csv", split_csv="data/processed/val.csv", out=REFERENCE):
    params = load_params()
    root = Path(params["data_dir"])
    if Path(preds).exists():
        df = pd.read_csv(preds)
    else:
        print(f"[info] {preds} absent : référence sans P(fake) (lance d'abord l'évaluation).")
        df = pd.read_csv(split_csv)
    df = df.sample(min(n, len(df)), random_state=params["seed"]).reset_index(drop=True)
    rows = []
    for _, r in df.iterrows():
        feats = image_features(Image.open(root / r["path"]))
        if "p_fake" in r:
            feats.update(p_fake=float(r["p_fake"]), confidence=float(max(r["p_fake"], 1 - r["p_fake"])))
        rows.append(feats)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"{out} : {len(rows)} images de référence")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--preds", default="reports/preds_val.csv")
    args = ap.parse_args()
    build_reference(args.n, args.preds)
