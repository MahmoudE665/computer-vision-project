"""Classical baseline: HSV histograms + LBP + GLCM features with a kNN classifier."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
from PIL import Image
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from sklearn.metrics import f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data import SEED, Dataset, load_dataset, load_image, set_seed

FEATURE_SIZE = 128
HSV_BINS = 32
LBP_POINTS = 8
GLCM_LEVELS = 32
GLCM_PROPS = ("contrast", "dissimilarity", "homogeneity", "energy", "correlation")
K_CANDIDATES = (1, 3, 5, 7, 9)


def extract_features(image: Image.Image) -> np.ndarray:
    """Turn a leaf image into a fixed-length colour and texture vector.

    The vector holds a normalised histogram per HSV channel, a uniform LBP
    histogram, and GLCM statistics at two distances averaged over four angles.
    """
    resized = image.convert("RGB").resize((FEATURE_SIZE, FEATURE_SIZE), Image.BILINEAR)
    hsv = np.asarray(resized.convert("HSV"))
    features: list[np.ndarray] = []
    for channel in range(3):
        hist, _ = np.histogram(hsv[..., channel], bins=HSV_BINS, range=(0, 256))
        features.append(hist / hist.sum())

    gray = np.asarray(resized.convert("L"))
    lbp = local_binary_pattern(gray, P=LBP_POINTS, R=1, method="uniform")
    hist, _ = np.histogram(lbp, bins=LBP_POINTS + 2, range=(0, LBP_POINTS + 2))
    features.append(hist / hist.sum())

    quantised = (gray // (256 // GLCM_LEVELS)).astype(np.uint8)
    glcm = graycomatrix(
        quantised,
        distances=[1, 2],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=GLCM_LEVELS,
        symmetric=True,
        normed=True,
    )
    for prop in GLCM_PROPS:
        features.append(graycoprops(glcm, prop).mean(axis=1))
    return np.concatenate(features).astype(np.float32)


def featurize(paths: Sequence[Path]) -> np.ndarray:
    """Extract features for many image files."""
    return np.stack([extract_features(load_image(path)) for path in paths])


def train_knn(dataset: Dataset, k_candidates: Sequence[int] = K_CANDIDATES) -> dict:
    """Fit kNN on the training split, picking k by validation macro-F1."""
    train_x, val_x = featurize(dataset.train.paths), featurize(dataset.val.paths)
    best: tuple[float, int, Pipeline] | None = None
    for k in (k for k in k_candidates if k <= len(train_x)):
        model = Pipeline(
            [
                ("scale", StandardScaler()),
                ("knn", KNeighborsClassifier(n_neighbors=k, weights="distance")),
            ]
        )
        model.fit(train_x, dataset.train.labels)
        score = f1_score(dataset.val.labels, model.predict(val_x), average="macro")
        if best is None or score > best[0]:
            best = (float(score), k, model)
    if best is None:
        raise ValueError("No valid k for this training set")
    return {
        "model": best[2],
        "k": best[1],
        "val_macro_f1": best[0],
        "class_names": dataset.class_names,
        "seed": dataset.seed,
        "fingerprint": dataset.fingerprint(),
    }


def main(argv: Sequence[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--crops", nargs="+", help="keep only these PlantVillage crops")
    parser.add_argument("--out", default="models/knn.joblib")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)

    set_seed(args.seed)
    artifact = train_knn(load_dataset(args.data_dir, args.crops, args.seed))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, out)
    print(f"kNN: best k={artifact['k']} val macro-F1={artifact['val_macro_f1']:.4f} -> {out}")


if __name__ == "__main__":
    main()
