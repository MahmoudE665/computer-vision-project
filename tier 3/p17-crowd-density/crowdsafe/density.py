"""Ground-truth density maps from head points: every head becomes a small blob that sums to 1, so the map
integrates to the count. Three ways to choose the blob size (one of the experiments):

  fixed        the same sigma everywhere (ShanghaiTech Part B practice, sigma = 15 px at 1024 x 768)
  adaptive     geometry-adaptive: sigma = beta x mean distance to the k nearest heads (Zhang et al. 2016, MCNN)
  perspective  sigma proportional to the head size the camera geometry predicts at that pixel (needs calibration)
"""
from __future__ import annotations

import numpy as np

KERNELS = ("fixed", "adaptive", "perspective")


def _gaussian_patch(sigma: float) -> np.ndarray:
    r = max(int(np.ceil(3 * sigma)), 1)
    x = np.arange(-r, r + 1, dtype=np.float32)
    g = np.exp(-(x ** 2) / (2 * sigma * sigma))
    k = np.outer(g, g)
    return k / k.sum()


def density_map(points: np.ndarray, shape: tuple[int, int], kernel: str = "adaptive", sigma: float = 4.0,
                beta: float = 0.3, k: int = 3, head_radius: np.ndarray | None = None,
                persp_scale: float = 0.8, sigma_range=(1.0, 20.0)) -> np.ndarray:
    """Density (people per pixel) for head points (N x 2, x/y in pixels). Each blob is renormalised inside the
    image, so the map sums to the number of heads inside it."""
    h, w = shape
    out = np.zeros((h, w), np.float32)
    pts = np.asarray(points, np.float32).reshape(-1, 2)
    pts = pts[(pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)]
    if len(pts) == 0:
        return out
    if kernel == "fixed":
        sig = np.full(len(pts), float(sigma))
    elif kernel == "adaptive":
        if len(pts) > 1:
            from scipy.spatial import cKDTree
            kk = min(k + 1, len(pts))
            d, _ = cKDTree(pts).query(pts, kk)
            sig = beta * d[:, 1:].mean(axis=1)
        else:
            sig = np.full(1, float(sigma))
    elif kernel == "perspective":
        if head_radius is None:
            raise ValueError("the perspective kernel needs the head-radius map (camera calibration)")
        r = head_radius[np.clip(pts[:, 1].astype(int), 0, h - 1), np.clip(pts[:, 0].astype(int), 0, w - 1)]
        sig = persp_scale * np.where(r > 0, r, sigma)
    else:
        raise ValueError(f"kernel must be one of {KERNELS}")
    sig = np.clip(sig, *sigma_range)
    cache: dict = {}
    for (x, y), s in zip(pts, sig):
        key = round(float(s) * 4) / 4
        if key not in cache:
            cache[key] = _gaussian_patch(key)
        g = cache[key]
        r = g.shape[0] // 2
        xi, yi = int(round(x)), int(round(y))
        x0, x1 = max(xi - r, 0), min(xi + r + 1, w)
        y0, y1 = max(yi - r, 0), min(yi + r + 1, h)
        patch = g[y0 - (yi - r):y1 - (yi - r), x0 - (xi - r):x1 - (xi - r)]
        tot = patch.sum()
        if tot > 0:
            out[y0:y1, x0:x1] += patch / tot
    return out


def sum_pool(d: np.ndarray, s: int) -> np.ndarray:
    """Down-sample a density map by s, keeping the count (the image size must be a multiple of s)."""
    h, w = d.shape
    return d[: h // s * s, : w // s * s].reshape(h // s, s, w // s, s).sum(axis=(1, 3))


def game(pred: np.ndarray, gt: np.ndarray, level: int) -> float:
    """Grid Average Mean absolute Error (Guerrero-Gomez-Olmedo et al. 2015): split the image into 4^level
    cells and add up the absolute count error of every cell. GAME(0) is the plain count error; higher levels
    also punish putting the right number of people in the wrong place."""
    n = 2 ** level
    h, w = gt.shape
    err = 0.0
    ys = np.linspace(0, h, n + 1).astype(int)
    xs = np.linspace(0, w, n + 1).astype(int)
    for i in range(n):
        for j in range(n):
            err += abs(float(pred[ys[i]:ys[i + 1], xs[j]:xs[j + 1]].sum()) - float(gt[ys[i]:ys[i + 1], xs[j]:xs[j + 1]].sum()))
    return err
