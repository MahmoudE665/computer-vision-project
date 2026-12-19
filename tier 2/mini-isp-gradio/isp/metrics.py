"""Image-quality metrics comparing an ISP output with a reference rendering."""

from __future__ import annotations

import numpy as np
from skimage.metrics import structural_similarity


def _to_float(img: np.ndarray) -> np.ndarray:
    if img.dtype == np.uint8:
        return img.astype(np.float64) / 255.0
    return img.astype(np.float64)


def _check_pair(a: np.ndarray, b: np.ndarray) -> None:
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")


def psnr(img: np.ndarray, ref: np.ndarray) -> float:
    """Peak signal-to-noise ratio in dB (data range 1.0; uint8 inputs are scaled by 1/255).

    Returns ``inf`` for identical images.
    """
    _check_pair(img, ref)
    mse = float(np.mean((_to_float(img) - _to_float(ref)) ** 2))
    return float("inf") if mse == 0 else 10.0 * np.log10(1.0 / mse)


def ssim(img: np.ndarray, ref: np.ndarray) -> float:
    """Mean structural similarity (Gaussian-weighted, per channel, data range 1.0)."""
    _check_pair(img, ref)
    a, b = _to_float(img), _to_float(ref)
    return float(
        structural_similarity(
            a,
            b,
            data_range=1.0,
            channel_axis=2 if a.ndim == 3 else None,
            gaussian_weights=True,
            sigma=1.5,
            use_sample_covariance=False,
        )
    )


def abs_diff_heatmap(img: np.ndarray, ref: np.ndarray, gain: float = 4.0) -> np.ndarray:
    """Return a uint8 heat map of the per-pixel absolute error (amplified by ``gain``)."""
    _check_pair(img, ref)
    err = np.abs(_to_float(img) - _to_float(ref))
    err = err.mean(axis=2) if err.ndim == 3 else err
    t = np.clip(err * gain, 0.0, 1.0)
    # Simple black -> red -> yellow -> white ramp.
    r = np.clip(3 * t, 0, 1)
    g = np.clip(3 * t - 1, 0, 1)
    b = np.clip(3 * t - 2, 0, 1)
    return (np.stack([r, g, b], axis=-1) * 255 + 0.5).astype(np.uint8)
