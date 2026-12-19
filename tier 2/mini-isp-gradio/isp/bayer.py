"""Bayer-domain processing: black-level correction, CFA masks, mosaicing and demosaicing.

All functions operate on 2-D single-channel colour-filter-array (CFA) images and
return ``float32`` arrays. Demosaicing returns an ``(H, W, 3)`` linear RGB image.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

BayerPattern = Literal["RGGB", "BGGR", "GRBG", "GBRG"]
DemosaicMethod = Literal["bilinear", "malvar"]

BAYER_PATTERNS: tuple[str, ...] = ("RGGB", "BGGR", "GRBG", "GBRG")
DEMOSAIC_METHODS: tuple[str, ...] = ("bilinear", "malvar")


def _validate_pattern(pattern: str) -> str:
    pattern = pattern.upper()
    if pattern not in BAYER_PATTERNS:
        raise ValueError(f"Unknown Bayer pattern {pattern!r}; expected one of {BAYER_PATTERNS}")
    return pattern


def cfa_masks(shape: tuple[int, int], pattern: BayerPattern | str = "RGGB") -> dict[str, np.ndarray]:
    """Return boolean masks marking which pixels carry each colour.

    Args:
        shape: ``(height, width)`` of the CFA image.
        pattern: 2x2 tile layout read left-to-right, top-to-bottom (e.g. ``"RGGB"``).

    Returns:
        Dict with keys ``"R"``, ``"G"``, ``"B"`` mapping to boolean arrays of ``shape``.
    """
    pattern = _validate_pattern(pattern)
    h, w = shape
    masks = {c: np.zeros((h, w), dtype=bool) for c in "RGB"}
    for idx, colour in enumerate(pattern):
        dy, dx = divmod(idx, 2)
        masks[colour][dy::2, dx::2] = True
    return masks


def subtract_black_level(raw: np.ndarray, black_level: float, white_level: float, clip: bool = True) -> np.ndarray:
    """Subtract the sensor black level and normalise to ``[0, 1]``.

    ``out = (raw - black_level) / (white_level - black_level)``

    Args:
        raw: Raw CFA values (any numeric dtype), shape ``(H, W)``.
        black_level: Sensor pedestal (value recorded for zero light).
        white_level: Saturation value of the sensor / ADC.
        clip: Clamp the result to ``[0, 1]`` (removes negative noise below black).

    Returns:
        Normalised ``float32`` CFA image.
    """
    if white_level <= black_level:
        raise ValueError("white_level must be greater than black_level")
    out = (raw.astype(np.float32) - np.float32(black_level)) / np.float32(white_level - black_level)
    return np.clip(out, 0.0, 1.0) if clip else out


def mosaic(rgb: np.ndarray, pattern: BayerPattern | str = "RGGB") -> np.ndarray:
    """Sample an ``(H, W, 3)`` RGB image through a Bayer CFA (inverse of demosaicing).

    Args:
        rgb: Linear RGB image.
        pattern: Bayer tile layout.

    Returns:
        ``(H, W)`` CFA image with the same dtype as ``rgb``.
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("rgb must have shape (H, W, 3)")
    masks = cfa_masks(rgb.shape[:2], pattern)
    out = np.zeros(rgb.shape[:2], dtype=rgb.dtype)
    for ch, colour in enumerate("RGB"):
        out[masks[colour]] = rgb[..., ch][masks[colour]]
    return out


def colorize_cfa(cfa: np.ndarray, pattern: BayerPattern | str = "RGGB") -> np.ndarray:
    """Visualise a CFA image by tinting each pixel with the colour of its filter.

    Args:
        cfa: Normalised ``(H, W)`` CFA image.
        pattern: Bayer tile layout.

    Returns:
        ``(H, W, 3)`` float32 image (still linear) where each pixel only has its own channel.
    """
    masks = cfa_masks(cfa.shape, pattern)
    out = np.zeros((*cfa.shape, 3), dtype=np.float32)
    for ch, colour in enumerate("RGB"):
        out[..., ch] = np.where(masks[colour], cfa, 0.0)
    return out


def convolve2d(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """2-D correlation with reflect padding, implemented with shifted adds (numpy only).

    ``reflect`` padding keeps the CFA parity intact at the borders, so a padded pixel
    always has the same colour filter as the pixel it mirrors.

    Args:
        image: ``(H, W)`` float image.
        kernel: Odd-sized ``(kh, kw)`` kernel.

    Returns:
        Filtered ``float32`` image of shape ``(H, W)``.
    """
    kh, kw = kernel.shape
    if kh % 2 == 0 or kw % 2 == 0:
        raise ValueError("kernel dimensions must be odd")
    ph, pw = kh // 2, kw // 2
    padded = np.pad(image.astype(np.float32), ((ph, ph), (pw, pw)), mode="reflect")
    h, w = image.shape
    out = np.zeros((h, w), dtype=np.float32)
    for i in range(kh):
        for j in range(kw):
            k = kernel[i, j]
            if k != 0:
                out += np.float32(k) * padded[i : i + h, j : j + w]
    return out


_K_G_BILINEAR = np.array([[0, 1, 0], [1, 4, 1], [0, 1, 0]], dtype=np.float32) / 4.0
_K_RB_BILINEAR = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=np.float32) / 4.0


def demosaic_bilinear(cfa: np.ndarray, pattern: BayerPattern | str = "RGGB") -> np.ndarray:
    """Bilinear demosaicing: each missing sample is the mean of its same-colour neighbours.

    Args:
        cfa: Normalised ``(H, W)`` CFA image.
        pattern: Bayer tile layout.

    Returns:
        ``(H, W, 3)`` float32 linear RGB image.
    """
    masks = cfa_masks(cfa.shape, pattern)
    cfa = cfa.astype(np.float32)
    out = np.empty((*cfa.shape, 3), dtype=np.float32)
    for ch, colour in enumerate("RGB"):
        kernel = _K_G_BILINEAR if colour == "G" else _K_RB_BILINEAR
        out[..., ch] = convolve2d(cfa * masks[colour], kernel)
    return out


# Malvar, He & Cutler (2004), "High-quality linear interpolation for demosaicing
# of Bayer-patterned color images". All kernels are scaled by 1/8.
_K_G_AT_RB = (
    np.array(
        [[0, 0, -1, 0, 0], [0, 0, 2, 0, 0], [-1, 2, 4, 2, -1], [0, 0, 2, 0, 0], [0, 0, -1, 0, 0]],
        dtype=np.float32,
    )
    / 8.0
)
# Colour at a green pixel whose same-colour neighbours are left/right (same row).
_K_ROW = (
    np.array(
        [[0, 0, 0.5, 0, 0], [0, -1, 0, -1, 0], [-1, 4, 5, 4, -1], [0, -1, 0, -1, 0], [0, 0, 0.5, 0, 0]],
        dtype=np.float32,
    )
    / 8.0
)
_K_COL = _K_ROW.T.copy()
# Red at a blue pixel, or blue at a red pixel.
_K_DIAG = (
    np.array(
        [[0, 0, -1.5, 0, 0], [0, 2, 0, 2, 0], [-1.5, 0, 6, 0, -1.5], [0, 2, 0, 2, 0], [0, 0, -1.5, 0, 0]],
        dtype=np.float32,
    )
    / 8.0
)


def demosaic_malvar(cfa: np.ndarray, pattern: BayerPattern | str = "RGGB") -> np.ndarray:
    """Gradient-corrected linear demosaicing (Malvar-He-Cutler).

    Uses 5x5 kernels that add a Laplacian correction from the known channel, which
    removes most of the zipper / colour-fringe artefacts of plain bilinear interpolation.

    Args:
        cfa: Normalised ``(H, W)`` CFA image.
        pattern: Bayer tile layout.

    Returns:
        ``(H, W, 3)`` float32 linear RGB image (may slightly overshoot ``[0, 1]``).
    """
    masks = cfa_masks(cfa.shape, pattern)
    cfa = cfa.astype(np.float32)
    r_rows = np.broadcast_to(masks["R"].any(axis=1, keepdims=True), cfa.shape)
    b_rows = np.broadcast_to(masks["B"].any(axis=1, keepdims=True), cfa.shape)
    g_in_r_row = masks["G"] & r_rows
    g_in_b_row = masks["G"] & b_rows

    g_est = convolve2d(cfa, _K_G_AT_RB)
    row_est = convolve2d(cfa, _K_ROW)
    col_est = convolve2d(cfa, _K_COL)
    diag_est = convolve2d(cfa, _K_DIAG)

    red = np.where(masks["R"], cfa, 0.0)
    red = np.where(g_in_r_row, row_est, red)
    red = np.where(g_in_b_row, col_est, red)
    red = np.where(masks["B"], diag_est, red)

    blue = np.where(masks["B"], cfa, 0.0)
    blue = np.where(g_in_b_row, row_est, blue)
    blue = np.where(g_in_r_row, col_est, blue)
    blue = np.where(masks["R"], diag_est, blue)

    green = np.where(masks["G"], cfa, g_est)
    return np.stack([red, green, blue], axis=-1).astype(np.float32)


def demosaic(
    cfa: np.ndarray, pattern: BayerPattern | str = "RGGB", method: DemosaicMethod | str = "malvar"
) -> np.ndarray:
    """Demosaic a CFA image with the chosen method.

    Args:
        cfa: Normalised ``(H, W)`` CFA image.
        pattern: Bayer tile layout.
        method: ``"bilinear"`` or ``"malvar"``.

    Returns:
        ``(H, W, 3)`` float32 linear RGB image. Negative overshoot is clipped to 0; values
        above 1 are kept so that white-balance gains applied on the mosaic are not lost.
    """
    if cfa.ndim != 2:
        raise ValueError("cfa must be a 2-D array")
    if method == "bilinear":
        rgb = demosaic_bilinear(cfa, pattern)
    elif method == "malvar":
        rgb = demosaic_malvar(cfa, pattern)
    else:
        raise ValueError(f"Unknown demosaic method {method!r}; expected one of {DEMOSAIC_METHODS}")
    return np.maximum(rgb, 0.0)
