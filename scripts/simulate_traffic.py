"""Simule du trafic de production sur l'API, pour la démonstration du monitoring et de la dérive.

    python scripts/simulate_traffic.py --n 150                 # images de test normales : pas de dérive
    python scripts/simulate_traffic.py --n 150 --mode drift    # images assombries, floues, recadrées : dérive

Les images viennent du jeu de test (data/processed/test.csv). Sans données locales, des images
synthétiques sont envoyées (elles provoquent une dérive, ce qui est attendu).
Ensuite : python -m src.orchestration.flows monitor   (ou le déploiement « surveillance-quotidienne »)
"""

import argparse
import io
import random
import sys
from pathlib import Path

import httpx
from PIL import Image, ImageEnhance, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def drift(img: Image.Image, rng: random.Random) -> Image.Image:
    """Conditions de production différentes de l'entraînement : sombre, flou, cadrage serré."""
    w, h = img.size
    c = rng.uniform(0.55, 0.7)
    img = img.crop((int(w * (1 - c) / 2), int(h * (1 - c) / 2), int(w * (1 + c) / 2), int(h * (1 + c) / 2)))
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.35, 0.55))
    return img.filter(ImageFilter.GaussianBlur(rng.uniform(1.5, 3)))


def load_images(n: int, rng: random.Random):
    try:
        import pandas as pd

        from src.utils.config import load_params

        root = Path(load_params()["data_dir"])
        df = pd.read_csv("data/processed/test.csv").sample(n, random_state=rng.randint(0, 10_000))
        return [Image.open(root / p).convert("RGB") for p in df["path"]]
    except Exception as exc:
        print(f"[info] Jeu de test local indisponible ({exc}) : images synthétiques.")
        return [Image.effect_noise((256, 256), rng.uniform(20, 80)).convert("RGB") for _ in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--mode", choices=["normal", "drift"], default="normal")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    counts = {"REAL": 0, "FAKE": 0, "erreurs": 0}
    with httpx.Client(timeout=60) as client:
        for i, img in enumerate(load_images(args.n, rng), 1):
            if args.mode == "drift":
                img = drift(img, rng)
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=90)
            r = client.post(
                f"{args.api}/predict", files={"file": (f"img{i}.jpg", buf.getvalue(), "image/jpeg")}
            )
            if r.status_code == 200:
                counts[r.json()["label"]] += 1
            else:
                counts["erreurs"] += 1
            if i % 25 == 0:
                print(f"{i}/{args.n} envoyées : {counts}")
    print(f"Terminé ({args.mode}) : {counts}")


if __name__ == "__main__":
    main()
