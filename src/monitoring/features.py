"""Caractéristiques simples d'une image, suivies pour détecter une dérive des données.

ATTENTION : backend/app/features.py est une copie de ce fichier (l'image Docker de l'API n'embarque pas src/).
tests/test_monitoring.py vérifie que les deux fichiers restent identiques.
"""

import numpy as np
from PIL import Image

FEATURE_SIZE = 128  # taille commune : les valeurs ne dépendent pas de la résolution d'origine


def image_features(img: Image.Image) -> dict:
    """Luminosité, contraste, netteté et saturation (0-1, sauf la netteté), plus la taille d'origine."""
    width, height = img.size
    rgb = np.asarray(
        img.convert("RGB").resize((FEATURE_SIZE, FEATURE_SIZE), Image.BILINEAR), dtype=np.float32
    )
    gray = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    lap = 4 * gray[1:-1, 1:-1] - gray[:-2, 1:-1] - gray[2:, 1:-1] - gray[1:-1, :-2] - gray[1:-1, 2:]
    return {
        "brightness": round(float(gray.mean() / 255), 5),
        "contrast": round(float(gray.std() / 255), 5),
        "sharpness": round(float(lap.var() / 255), 5),  # variance du laplacien : faible = image floue
        "saturation": round(float((rgb.max(-1) - rgb.min(-1)).mean() / 255), 5),
        "width": int(width),
        "height": int(height),
    }
