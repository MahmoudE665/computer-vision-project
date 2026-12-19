"""Colour processing in linear RGB: white-balance gains and 3x3 colour-correction matrices."""

from __future__ import annotations

import numpy as np

from isp.bayer import cfa_masks

#: Example camera-RGB -> linear-sRGB matrix. Rows sum to 1 so neutral greys stay neutral.
#: It is the inverse of the channel cross-talk used by ``scripts/generate_sample_bayer.py``.
SENSOR_CROSSTALK = np.array([[0.80, 0.15, 0.05], [0.10, 0.80, 0.10], [0.05, 0.20, 0.75]], dtype=np.float64)
DEFAULT_CCM: np.ndarray = np.linalg.inv(SENSOR_CROSSTALK).astype(np.float32)


def _as_gains(gains: np.ndarray | tuple[float, float, float] | list[float]) -> np.ndarray:
    arr = np.asarray(gains, dtype=np.float32).reshape(-1)
    if arr.shape != (3,):
        raise ValueError("white-balance gains must have exactly 3 values (R, G, B)")
    if np.any(arr <= 0):
        raise ValueError("white-balance gains must be positive")
    return arr


def apply_white_balance(rgb: np.ndarray, gains: np.ndarray | tuple[float, float, float] | list[float]) -> np.ndarray:
    """Multiply each channel of a linear RGB image by its white-balance gain.

    Args:
        rgb: ``(H, W, 3)`` linear RGB image.
        gains: Per-channel multipliers ``(R, G, B)``; usually ``G == 1``.

    Returns:
        White-balanced ``float32`` image (not clipped, so highlights can exceed 1).
    """
    return rgb.astype(np.float32) * _as_gains(gains)[None, None, :]


def apply_white_balance_cfa(
    cfa: np.ndarray, gains: np.ndarray | tuple[float, float, float] | list[float], pattern: str = "RGGB"
) -> np.ndarray:
    """Apply white-balance gains directly on a Bayer mosaic (before demosaicing).

    Real ISPs usually do this: it makes the three colour planes similar in level, which
    is an assumption of gradient-corrected demosaicers such as Malvar-He-Cutler.

    Args:
        cfa: Normalised ``(H, W)`` CFA image.
        gains: Per-channel multipliers ``(R, G, B)``.
        pattern: Bayer tile layout.

    Returns:
        ``float32`` CFA image (not clipped).
    """
    g = _as_gains(gains)
    gain_map = np.zeros(cfa.shape, dtype=np.float32)
    for colour, mask in cfa_masks(cfa.shape, pattern).items():
        gain_map[mask] = g["RGB".index(colour)]
    return cfa.astype(np.float32) * gain_map


def gray_world_gains_cfa(cfa: np.ndarray, pattern: str = "RGGB", percentile_clip: float = 99.0) -> np.ndarray:
    """Grey-world gains estimated straight from the Bayer mosaic (see :func:`gray_world_gains`)."""
    masks = cfa_masks(cfa.shape, pattern)
    limit = np.percentile(cfa[masks["G"]], percentile_clip)
    means = []
    for colour in "RGB":
        vals = cfa[masks[colour]].astype(np.float64)
        kept = vals[vals <= limit]
        means.append(kept.mean() if kept.size else vals.mean())
    m = np.maximum(np.asarray(means), 1e-6)
    return (m[1] / m).astype(np.float32)


def gray_world_gains(rgb: np.ndarray, percentile_clip: float = 99.0) -> np.ndarray:
    """Estimate white-balance gains assuming the scene averages to grey.

    Pixels brighter than ``percentile_clip`` (on the green channel) are ignored so
    clipped highlights do not bias the estimate.

    Args:
        rgb: ``(H, W, 3)`` linear RGB image.
        percentile_clip: Exclude pixels above this percentile of green.

    Returns:
        ``float32`` gains ``(R, G, B)`` normalised so that ``G == 1``.
    """
    flat = rgb.reshape(-1, 3).astype(np.float64)
    limit = np.percentile(flat[:, 1], percentile_clip)
    keep = flat[:, 1] <= limit
    means = flat[keep].mean(axis=0) if keep.any() else flat.mean(axis=0)
    means = np.maximum(means, 1e-6)
    return (means[1] / means).astype(np.float32)


def white_patch_gains(rgb: np.ndarray, patch: tuple[slice, slice]) -> np.ndarray:
    """Compute gains that make a known neutral patch grey.

    Args:
        rgb: ``(H, W, 3)`` linear RGB image.
        patch: ``(row_slice, col_slice)`` selecting a region known to be neutral.

    Returns:
        ``float32`` gains ``(R, G, B)`` with ``G == 1``.
    """
    means = np.maximum(rgb[patch].reshape(-1, 3).mean(axis=0), 1e-6)
    return (means[1] / means).astype(np.float32)


def blend_ccm(ccm: np.ndarray, strength: float) -> np.ndarray:
    """Interpolate between the identity matrix and ``ccm``.

    Args:
        ccm: ``3x3`` colour-correction matrix.
        strength: ``0`` gives identity, ``1`` gives ``ccm``.

    Returns:
        Blended ``float32`` 3x3 matrix.
    """
    ccm = np.asarray(ccm, dtype=np.float32)
    if ccm.shape != (3, 3):
        raise ValueError("ccm must be 3x3")
    s = np.float32(np.clip(strength, 0.0, 1.0))
    return (1 - s) * np.eye(3, dtype=np.float32) + s * ccm


def apply_color_matrix(rgb: np.ndarray, ccm: np.ndarray) -> np.ndarray:
    """Apply a 3x3 colour-correction matrix: ``out[p] = ccm @ rgb[p]`` for every pixel.

    Args:
        rgb: ``(H, W, 3)`` linear RGB image.
        ccm: ``3x3`` matrix mapping camera RGB to output (e.g. linear sRGB).

    Returns:
        ``float32`` image clipped to ``[0, inf)``.
    """
    ccm = np.asarray(ccm, dtype=np.float32)
    if ccm.shape != (3, 3):
        raise ValueError("ccm must be 3x3")
    out = np.einsum("hwc,kc->hwk", rgb.astype(np.float32), ccm, optimize=True)
    return np.maximum(out, 0.0)
