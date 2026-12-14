"""Crée un petit jeu d'images SYNTHÉTIQUES de démonstration, sans téléchargement (environ 15 Mo).

    python scripts/make_demo_data.py   # -> data/raw/real_vs_fake/real-vs-fake/{train,valid,test}/{fake,real}

Même arborescence que le vrai jeu « 140k Real and Fake Faces », pour faire tourner le pipeline,
l'orchestration Prefect, DVC et le monitoring sur une machine sans GPU ni place pour les 28 000 vraies images.
Les « fausses » images portent un motif de grille régulier, à la manière des artefacts de suréchantillonnage
des GAN ; les « vraies » sont lisses. Les vrais résultats (ViT-B/16, 99,85 %) viennent de l'entraînement
Kaggle sur les vraies images (voir MLflow, expérience deepguard-kaggle).
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path("data/raw/real_vs_fake/real-vs-fake")
SPLITS = {"train": 300, "valid": 100, "test": 100}  # images par classe


def face(rng, size=256):
    """Fond doux aléatoire + visage stylisé (ovale, yeux, bouche) aux couleurs variées."""
    bg = rng.integers(40, 220, (4, 4, 3), dtype=np.uint8)
    img = Image.fromarray(bg).resize((size, size), Image.BICUBIC)
    d = ImageDraw.Draw(img)
    skin = tuple(int(c) for c in rng.integers([150, 100, 80], [240, 200, 170]))
    cx, cy = size // 2 + rng.integers(-12, 12), size // 2 + rng.integers(-8, 12)
    w, h = rng.integers(70, 95), rng.integers(95, 120)
    d.ellipse([cx - w, cy - h, cx + w, cy + h], fill=skin)
    eye = tuple(int(c) for c in rng.integers(10, 90, 3))
    for dx in (-w // 2.5, w // 2.5):
        d.ellipse([cx + dx - 10, cy - 25, cx + dx + 10, cy - 12], fill=eye)
    d.arc([cx - 30, cy + 25, cx + 30, cy + 55], 20, 160, fill=(120, 40, 50), width=5)
    return img.filter(ImageFilter.GaussianBlur(1.2))


def gan_artifact(img, rng):
    """Grille périodique de faible amplitude (motif « damier » typique du suréchantillonnage)."""
    arr = np.asarray(img, dtype=np.int16)
    period = 16
    yy, xx = np.mgrid[: arr.shape[0], : arr.shape[1]]
    grid = (((yy // (period // 2)) + (xx // (period // 2))) % 2) * 2 - 1
    arr = arr + (grid * rng.integers(8, 14))[..., None]
    return Image.fromarray(np.clip(arr, 0, 255).astype("uint8"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    total = 0
    for split, n in SPLITS.items():
        for cls in ("fake", "real"):
            folder = ROOT / split / cls
            folder.mkdir(parents=True, exist_ok=True)
            for i in range(n):
                img = face(rng)
                if cls == "fake":
                    img = gan_artifact(img, rng)
                img.save(folder / f"{cls}_{i:04d}.jpg", quality=95)
                total += 1
    print(f"{total} images créées dans {ROOT}")


if __name__ == "__main__":
    main()
