"""Canvas computation, inverse warping, gain compensation and blending.

Inverse warping: for every *destination* canvas pixel we apply the inverse
homography to find where it comes from in the source image and sample there
with ``cv2.remap``. Unlike forward splatting this leaves no holes.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np

logger = logging.getLogger(__name__)

MAX_CANVAS_PIXELS = 120_000_000  # guard against runaway homographies


@dataclass
class WarpedImage:
    """One input image resampled onto the shared panorama canvas."""

    index: int
    image: np.ndarray  # (H, W, 3) uint8 resampled pixels (only meaningful where mask > 0)
    mask: np.ndarray  # (H, W) uint8, 255 where the source image really covers the canvas


def compute_canvas(
    homographies: dict[int, np.ndarray], sizes: dict[int, tuple[int, int]]
) -> tuple[np.ndarray, tuple[int, int]]:
    """Return a translation ``T`` and canvas ``(width, height)`` that contain every warped image.

    Raises:
        ValueError: if the canvas would exceed :data:`MAX_CANVAS_PIXELS`.
    """
    pts = []
    for idx, H in homographies.items():
        w, h = sizes[idx]
        corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float64).reshape(-1, 1, 2)
        pts.append(cv2.perspectiveTransform(corners, H).reshape(-1, 2))
    allpts = np.vstack(pts)
    x_min, y_min = np.floor(allpts.min(axis=0)).astype(int)
    x_max, y_max = np.ceil(allpts.max(axis=0)).astype(int)
    width, height = int(x_max - x_min), int(y_max - y_min)
    if width * height > MAX_CANVAS_PIXELS:
        raise ValueError(
            f"Canvas {width}x{height} is implausibly large; a homography is probably degenerate."
        )
    T = np.array([[1, 0, -x_min], [0, 1, -y_min], [0, 0, 1]], np.float64)
    return T, (width, height)


def inverse_warp(
    image: np.ndarray,
    H_to_canvas: np.ndarray,
    canvas_size: tuple[int, int],
    margin: int = 2,
    strip_rows: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Inverse-warp ``image`` onto a canvas.

    Only the footprint's bounding box (plus ``margin`` pixels) is sampled, and
    rows are processed in strips to bound memory use. The coverage mask is
    computed analytically from the inverse-mapped coordinates.

    Returns:
        ``(warped, mask)``: uint8 image and uint8 coverage mask (0 / 255).
    """
    cw, ch = canvas_size
    h, w = image.shape[:2]
    warped = np.zeros((ch, cw, 3), np.uint8)
    mask = np.zeros((ch, cw), np.uint8)

    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float64).reshape(-1, 1, 2)
    proj = cv2.perspectiveTransform(corners, H_to_canvas).reshape(-1, 2)
    x0 = max(int(np.floor(proj[:, 0].min())) - margin, 0)
    x1 = min(int(np.ceil(proj[:, 0].max())) + margin, cw)
    y0 = max(int(np.floor(proj[:, 1].min())) - margin, 0)
    y1 = min(int(np.ceil(proj[:, 1].max())) + margin, ch)
    if x1 <= x0 or y1 <= y0:
        return warped, mask

    Hinv = np.linalg.inv(H_to_canvas)
    xs = np.arange(x0, x1, dtype=np.float64)
    for ys0 in range(y0, y1, strip_rows):
        ys1 = min(ys0 + strip_rows, y1)
        gx, gy = np.meshgrid(xs, np.arange(ys0, ys1, dtype=np.float64))
        den = Hinv[2, 0] * gx + Hinv[2, 1] * gy + Hinv[2, 2]
        safe = np.where(np.abs(den) < 1e-12, 1e-12, den)
        map_x = ((Hinv[0, 0] * gx + Hinv[0, 1] * gy + Hinv[0, 2]) / safe).astype(np.float32)
        map_y = ((Hinv[1, 0] * gx + Hinv[1, 1] * gy + Hinv[1, 2]) / safe).astype(np.float32)
        inside = (den > 0) & (map_x >= 0) & (map_x <= w - 1) & (map_y >= 0) & (map_y <= h - 1)
        warped[ys0:ys1, x0:x1] = cv2.remap(
            image, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
        )
        mask[ys0:ys1, x0:x1] = inside.astype(np.uint8) * 255
    return warped, mask


def warp_all(
    images: dict[int, np.ndarray],
    homographies: dict[int, np.ndarray],
    margin: int = 2,
) -> tuple[list[WarpedImage], tuple[int, int]]:
    """Warp every image that has a homography onto one shared canvas."""
    sizes = {i: (images[i].shape[1], images[i].shape[0]) for i in homographies}
    T, canvas_size = compute_canvas(homographies, sizes)
    logger.info("Canvas size: %d x %d", *canvas_size)
    warped = []
    for idx, H in homographies.items():
        img, msk = inverse_warp(images[idx], T @ H, canvas_size, margin=margin)
        warped.append(WarpedImage(idx, img, msk))
    return warped, canvas_size


def compute_gains(
    warped: list[WarpedImage], sigma_n: float = 10.0, sigma_g: float = 0.1
) -> np.ndarray:
    """Per-image exposure gains (Brown & Lowe least squares on overlap means)."""
    n = len(warped)
    grays = [cv2.cvtColor(w.image, cv2.COLOR_BGR2GRAY).astype(np.float64) for w in warped]
    masks = [w.mask > 0 for w in warped]
    alpha, beta = 1.0 / sigma_n**2, 1.0 / sigma_g**2
    A = np.zeros((n, n))
    b = np.zeros(n)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            ov = masks[i] & masks[j]
            N = float(ov.sum())
            if N == 0:
                continue
            Iij, Iji = grays[i][ov].mean(), grays[j][ov].mean()
            A[i, i] += N * (alpha * Iij * Iij + beta)
            A[i, j] -= N * alpha * Iij * Iji
            b[i] += N * beta
    for i in range(n):  # isolated images keep gain 1
        if A[i, i] == 0:
            A[i, i], b[i] = 1.0, 1.0
    return np.linalg.solve(A, b)


def apply_gains(warped: list[WarpedImage], gains: np.ndarray) -> list[WarpedImage]:
    """Scale each warped image by its gain (saturating uint8 arithmetic)."""
    return [
        WarpedImage(w.index, cv2.convertScaleAbs(w.image, alpha=float(g)), w.mask)
        for w, g in zip(warped, gains)
    ]


def feather_weights(warped: list[WarpedImage]) -> list[np.ndarray]:
    """Distance-to-footprint-edge weights: large in the centre, 0 at the border."""
    weights = []
    for w in warped:
        padded = cv2.copyMakeBorder(w.mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        dist = cv2.distanceTransform(padded, cv2.DIST_L2, 3)[1:-1, 1:-1]
        weights.append(dist.astype(np.float32))
    return weights


def blend_feather(warped: list[WarpedImage]) -> np.ndarray:
    """Weighted average with distance-transform (feather) weights."""
    if not warped:
        raise ValueError("Nothing to blend.")
    weights = feather_weights(warped)
    acc = np.zeros(warped[0].image.shape, np.float32)
    wsum = np.zeros(warped[0].mask.shape, np.float32)
    for w, wt in zip(warped, weights):
        acc += w.image.astype(np.float32) * wt[..., None]
        wsum += wt
    out = acc / np.maximum(wsum, 1e-6)[..., None]
    out[wsum <= 0] = 0
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def _gaussian_pyramid(img: np.ndarray, levels: int) -> list[np.ndarray]:
    pyr = [img]
    for _ in range(levels):
        pyr.append(cv2.pyrDown(pyr[-1]))
    return pyr


def _laplacian_pyramid(img: np.ndarray, levels: int) -> list[np.ndarray]:
    gp = _gaussian_pyramid(img, levels)
    lp = []
    for k in range(levels):
        size = (gp[k].shape[1], gp[k].shape[0])
        lp.append(gp[k] - cv2.pyrUp(gp[k + 1], dstsize=size))
    lp.append(gp[levels])
    return lp


def fill_outside_mask(image: np.ndarray, mask: np.ndarray, levels: int) -> np.ndarray:
    """Smoothly extrapolate ``image`` beyond ``mask`` with push-pull (pyramid) filling.

    Without this, the zeros outside an image's footprint leak into the coarse
    Laplacian levels and show up as dark halos along seams.
    """
    m = (mask > 0).astype(np.float32)
    acc = [image.astype(np.float32) * m[..., None]]
    wts = [m]
    for _ in range(levels):
        acc.append(cv2.pyrDown(acc[-1]))
        wts.append(cv2.pyrDown(wts[-1]))
    # Coarsest level: unknown pixels take the mean colour of the known ones.
    known = wts[-1] > 1e-6
    norm = acc[-1] / np.maximum(wts[-1], 1e-6)[..., None]
    fallback = norm[known].mean(axis=0) if known.any() else np.zeros(norm.shape[-1], np.float32)
    filled = np.where(known[..., None], norm, fallback)
    for k in range(levels - 1, -1, -1):
        size = (acc[k].shape[1], acc[k].shape[0])
        up = cv2.pyrUp(filled.astype(np.float32), dstsize=size)
        w = np.clip(wts[k], 0.0, 1.0)[..., None]
        norm_k = acc[k] / np.maximum(wts[k], 1e-6)[..., None]
        filled = norm_k * w + up * (1.0 - w)
    return filled.astype(np.float32)


def seam_masks(warped: list[WarpedImage]) -> list[np.ndarray]:
    """Winner-take-all masks: each canvas pixel belongs to the image whose centre is closest."""
    weights = np.stack(feather_weights(warped))
    winner = np.argmax(weights, axis=0)
    covered = weights.max(axis=0) > 0
    return [((winner == k) & covered).astype(np.float32) for k in range(len(warped))]


def blend_multiband(warped: list[WarpedImage], bands: int = 5) -> np.ndarray:
    """Burt & Adelson multi-band blending.

    Low frequencies are mixed over wide transition zones (hiding exposure
    differences) while high frequencies switch sharply at the seam (avoiding
    ghosted double edges).
    """
    if not warped:
        raise ValueError("Nothing to blend.")
    h, w = warped[0].mask.shape
    bands = int(max(1, min(bands, np.floor(np.log2(max(min(h, w), 2))) - 2)))
    pad_h = (-h) % (2**bands)
    pad_w = (-w) % (2**bands)

    def pad(a: np.ndarray) -> np.ndarray:
        return cv2.copyMakeBorder(a, 0, pad_h, 0, pad_w, cv2.BORDER_REPLICATE)

    seams = seam_masks(warped)
    acc: list[np.ndarray] | None = None
    wacc: list[np.ndarray] | None = None
    for wimg, seam in zip(warped, seams):
        filled = fill_outside_mask(pad(wimg.image), pad(wimg.mask), bands)
        lp = _laplacian_pyramid(filled, bands)
        gp = _gaussian_pyramid(pad(seam), bands)
        if acc is None:
            acc = [np.zeros_like(level) for level in lp]
            wacc = [np.zeros_like(level) for level in gp]
        for k in range(bands + 1):
            acc[k] += lp[k] * gp[k][..., None]
            wacc[k] += gp[k]
    assert acc is not None and wacc is not None
    levels = [a / np.maximum(wt, 1e-6)[..., None] for a, wt in zip(acc, wacc)]
    out = levels[-1]
    for k in range(bands - 1, -1, -1):
        size = (levels[k].shape[1], levels[k].shape[0])
        out = cv2.pyrUp(out, dstsize=size) + levels[k]
    out = out[:h, :w]
    coverage = np.zeros((h, w), bool)
    for wimg in warped:
        coverage |= wimg.mask > 0
    out[~coverage] = 0
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def crop_to_valid(panorama: np.ndarray, coverage: np.ndarray) -> np.ndarray:
    """Trim fully-empty border rows and columns."""
    rows = np.where(coverage.any(axis=1))[0]
    cols = np.where(coverage.any(axis=0))[0]
    if rows.size == 0 or cols.size == 0:
        return panorama
    return panorama[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
