"""Tone mapping (exposure + gamma / sRGB transfer curve) and histogram statistics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

GammaMode = Literal["srgb", "power", "linear"]
GAMMA_MODES: tuple[str, ...] = ("srgb", "power", "linear")


def apply_exposure(rgb: np.ndarray, ev: float) -> np.ndarray:
    """Scale linear values by ``2 ** ev`` (exposure compensation in stops)."""
    return rgb.astype(np.float32) * np.float32(2.0**ev)


def srgb_encode(linear: np.ndarray) -> np.ndarray:
    """Apply the IEC 61966-2-1 sRGB opto-electronic transfer function.

    Args:
        linear: Linear-light values; clipped to ``[0, 1]`` first.

    Returns:
        Display-referred ``float32`` values in ``[0, 1]``.
    """
    x = np.clip(linear.astype(np.float32), 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055).astype(np.float32)


def srgb_decode(encoded: np.ndarray) -> np.ndarray:
    """Inverse of :func:`srgb_encode` (sRGB-encoded ``[0, 1]`` -> linear light)."""
    x = np.clip(encoded.astype(np.float32), 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4)).astype(np.float32)


def apply_gamma(linear: np.ndarray, mode: GammaMode | str = "srgb", gamma: float = 2.2) -> np.ndarray:
    """Encode linear light for display.

    Args:
        linear: Linear RGB image.
        mode: ``"srgb"`` (piecewise sRGB curve), ``"power"`` (``x ** (1/gamma)``) or
            ``"linear"`` (clip only).
        gamma: Exponent used when ``mode == "power"``.

    Returns:
        ``float32`` display-referred image in ``[0, 1]``.
    """
    if mode == "srgb":
        return srgb_encode(linear)
    x = np.clip(linear.astype(np.float32), 0.0, 1.0)
    if mode == "power":
        if gamma <= 0:
            raise ValueError("gamma must be positive")
        return np.power(x, np.float32(1.0 / gamma))
    if mode == "linear":
        return x
    raise ValueError(f"Unknown gamma mode {mode!r}; expected one of {GAMMA_MODES}")


def to_uint8(img: np.ndarray) -> np.ndarray:
    """Convert a ``[0, 1]`` float image to ``uint8`` with rounding."""
    return (np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


@dataclass
class HistogramStats:
    """Per-channel histogram and summary statistics of an image in ``[0, 1]``."""

    bins: np.ndarray
    counts: dict[str, np.ndarray]
    mean: dict[str, float] = field(default_factory=dict)
    std: dict[str, float] = field(default_factory=dict)
    p01: dict[str, float] = field(default_factory=dict)
    p50: dict[str, float] = field(default_factory=dict)
    p99: dict[str, float] = field(default_factory=dict)
    clipped_low: dict[str, float] = field(default_factory=dict)
    clipped_high: dict[str, float] = field(default_factory=dict)

    def as_rows(self) -> list[list[str | float]]:
        """Return a table (one row per channel) suitable for a UI dataframe."""
        return [
            [
                ch,
                round(self.mean[ch], 4),
                round(self.std[ch], 4),
                round(self.p01[ch], 4),
                round(self.p50[ch], 4),
                round(self.p99[ch], 4),
                round(100 * self.clipped_low[ch], 3),
                round(100 * self.clipped_high[ch], 3),
            ]
            for ch in self.counts
        ]


HISTOGRAM_COLUMNS: list[str] = ["channel", "mean", "std", "p1", "median", "p99", "% black", "% clipped"]


def histogram_stats(img: np.ndarray, n_bins: int = 256) -> HistogramStats:
    """Compute per-channel histograms and statistics.

    Args:
        img: ``(H, W)`` or ``(H, W, 3)`` image with values nominally in ``[0, 1]``.
        n_bins: Number of histogram bins over ``[0, 1]``.

    Returns:
        :class:`HistogramStats`. Channels are named ``R, G, B`` (or ``Y`` for 2-D input).
    """
    data = img[..., None] if img.ndim == 2 else img
    names = ["Y"] if data.shape[-1] == 1 else ["R", "G", "B"]
    bins = np.linspace(0.0, 1.0, n_bins + 1, dtype=np.float32)
    stats = HistogramStats(bins=bins, counts={})
    eps = 0.5 / 255.0
    for ch, name in enumerate(names):
        values = data[..., ch].astype(np.float32).ravel()
        clipped = np.clip(values, 0.0, 1.0)
        stats.counts[name] = np.histogram(clipped, bins=bins)[0]
        stats.mean[name] = float(values.mean())
        stats.std[name] = float(values.std())
        p01, p50, p99 = np.percentile(values, [1, 50, 99])
        stats.p01[name], stats.p50[name], stats.p99[name] = float(p01), float(p50), float(p99)
        stats.clipped_low[name] = float(np.mean(values <= eps))
        stats.clipped_high[name] = float(np.mean(values >= 1.0 - eps))
    return stats
