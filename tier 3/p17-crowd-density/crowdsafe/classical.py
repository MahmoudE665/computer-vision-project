"""Classical baselines (Weeks 4 and 14): no deep learning.

1. Texture regression. Split the image into 32 x 32 cells. Describe each cell with edge density (Canny),
   gradient energy (Sobel), a uniform-LBP histogram, brightness, colourfulness and "dark spots" (heads).
   Learn the cell's head count with ridge regression. Crowds look denser and finer far away, so the
   perspective-normalised version also gives the regression the expected head size at the cell (from the camera
   calibration), and the features divided by it (Chan, Liang & Vasconcelos 2008 normalise features this way).
2. Blob counting. Laplacian-of-Gaussian blobs on the darkened image (heads are small dark discs from above), with
   the threshold tuned on the training split.
"""
from __future__ import annotations

import cv2
import numpy as np

CELL = 32


def cell_features(img: np.ndarray, head_radius: np.ndarray | None = None, perspective: bool = True) -> np.ndarray:
    """Feature matrix (rows x cols x F) for the 32 x 32 cells of an RGB image."""
    from skimage.feature import local_binary_pattern
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 60, 160) > 0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    mag = np.sqrt(gx * gx + gy * gy)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    med = cv2.medianBlur(gray, 15).astype(np.int16)
    dark = (med - gray.astype(np.int16)) > 35
    lbp = local_binary_pattern(gray, 8, 1, "uniform").astype(np.int32)
    h, w = gray.shape
    R, C = h // CELL, w // CELL
    feats = []
    for r in range(R):
        row = []
        for c in range(C):
            sl = (slice(r * CELL, (r + 1) * CELL), slice(c * CELL, (c + 1) * CELL))
            lh = np.bincount(lbp[sl].ravel(), minlength=10)[:10] / (CELL * CELL)
            f = [edges[sl].mean(), mag[sl].mean() / 255.0, gray[sl].mean() / 255.0, gray[sl].std() / 255.0,
                 hsv[sl][..., 1].mean() / 255.0, dark[sl].mean()] + list(lh)
            row.append(f)
        feats.append(row)
    F = np.array(feats, np.float32)
    if perspective and head_radius is not None:
        rr = head_radius[CELL // 2::CELL, CELL // 2::CELL][:R, :C]
        rr = np.maximum(rr, 0.5)[..., None]
        scale = (CELL / (2 * rr)) ** 2          # how many head discs fit in the cell
        F = np.concatenate([F, F * scale, scale, 1.0 / rr], axis=2)
    return F


def cell_targets(gt8: np.ndarray) -> np.ndarray:
    """Stride-8 ground truth -> head count per 32 x 32 cell."""
    k = CELL // 8
    h, w = gt8.shape
    return gt8[: h // k * k, : w // k * k].reshape(h // k, k, w // k, k).sum(axis=(1, 3))


def to_stride8(cells: np.ndarray, shape8: tuple[int, int]) -> np.ndarray:
    """Spread each 32 x 32 cell's count evenly over its 4 x 4 stride-8 cells."""
    k = CELL // 8
    out = np.zeros(shape8, np.float32)
    up = np.repeat(np.repeat(cells / (k * k), k, axis=0), k, axis=1)
    out[: up.shape[0], : up.shape[1]] = up
    return out


class TextureRegressor:
    def __init__(self, perspective: bool = True, alpha: float = 1.0):
        self.perspective = perspective
        self.alpha = alpha

    def fit(self, imgs, gts8, head_radii=None):
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        X, y = [], []
        for i, (im, g) in enumerate(zip(imgs, gts8)):
            F = cell_features(im, None if head_radii is None else head_radii[i], self.perspective)
            T = cell_targets(g)
            r, c = min(F.shape[0], T.shape[0]), min(F.shape[1], T.shape[1])
            X.append(F[:r, :c].reshape(-1, F.shape[2]))
            y.append(T[:r, :c].ravel())
        self.model = make_pipeline(StandardScaler(), Ridge(alpha=self.alpha)).fit(np.concatenate(X), np.concatenate(y))
        return self

    def predict_map(self, img, shape8, head_radius=None) -> np.ndarray:
        F = cell_features(img, head_radius, self.perspective)
        cells = np.clip(self.model.predict(F.reshape(-1, F.shape[2])).reshape(F.shape[:2]), 0, None)
        return to_stride8(cells, shape8)


def log_blobs(img: np.ndarray, threshold: float = 0.08, max_sigma: float = 5.0) -> np.ndarray:
    from skimage.feature import blob_log
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    inv = np.clip(cv2.GaussianBlur(gray, (0, 0), 6) - gray, 0, 1)   # dark spots brighter than surroundings
    blobs = blob_log(inv, min_sigma=1.0, max_sigma=max_sigma, num_sigma=5, threshold=threshold)
    return blobs[:, :2] if len(blobs) else np.zeros((0, 2))


class BlobCounter:
    def __init__(self, thresholds=(0.02, 0.04, 0.06, 0.08, 0.12)):
        self.thresholds = thresholds
        self.threshold = thresholds[0]

    def fit(self, imgs, gts8):
        counts = np.array([g.sum() for g in gts8])
        best = None
        for t in self.thresholds:
            pred = np.array([len(log_blobs(im, t)) for im in imgs])
            mae = float(np.mean(np.abs(pred - counts)))
            if best is None or mae < best[0]:
                best = (mae, t)
        self.threshold = best[1]
        return self

    def predict_map(self, img, shape8, head_radius=None) -> np.ndarray:
        out = np.zeros(shape8, np.float32)
        for y, x in log_blobs(img, self.threshold):
            yi, xi = int(y) // 8, int(x) // 8
            if 0 <= yi < shape8[0] and 0 <= xi < shape8[1]:
                out[yi, xi] += 1
        return out
