"""Quantitative metrics for judging an HDR fusion against a single exposure."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from hdr.radiance import BoolArray, luminance


@dataclass(frozen=True)
class ClipStats:
    """Fractions (0-1) of pixels that are blown out, crushed, or either."""

    highlight: float
    shadow: float

    @property
    def total(self) -> float:
        return self.highlight + self.shadow

    def as_dict(self) -> dict[str, float]:
        return {**asdict(self), "total": self.total}


def clip_masks(image: NDArray[np.uint8], low: int = 5, high: int = 250) -> tuple[BoolArray, BoolArray]:
    """Highlight mask (brightest channel >= ``high``) and shadow mask (<= ``low``)."""
    zmax = image.max(axis=2)
    return zmax >= high, zmax <= low


def clipped_fraction(image: NDArray[np.uint8], low: int = 5, high: int = 250) -> ClipStats:
    """Share of pixels that carry no recoverable detail in an 8-bit image."""
    hi, lo = clip_masks(image, low, high)
    return ClipStats(highlight=float(hi.mean()), shadow=float(lo.mean()))


def reduction_pct(before: float, after: float) -> float:
    """Relative reduction in percent (100 = fully removed)."""
    return 0.0 if before <= 0 else 100.0 * (before - after) / before


def dynamic_range_stops(
    linear_rgb: NDArray, mask: BoolArray | None = None, lo_pct: float = 0.1, hi_pct: float = 99.9
) -> float:
    """Robust dynamic range ``log2(P_hi / P_lo)`` of positive luminance values.

    Args:
        linear_rgb: Linear radiance (HDR map or a linearised single exposure).
        mask: Optional pixels to include, e.g. only the unclipped pixels of an
            8-bit frame, so that the result is its *usable* dynamic range.
        lo_pct: Lower percentile (robust "darkest").
        hi_pct: Upper percentile (robust "brightest").
    """
    lum = luminance(linear_rgb)
    if mask is not None:
        lum = lum[mask]
    lum = lum[lum > 0]
    if lum.size == 0:
        return 0.0
    lo, hi = np.percentile(lum, [lo_pct, hi_pct])
    return float(np.log2(hi / max(lo, 1e-12)))


def local_contrast(image: NDArray[np.uint8], mask: BoolArray | None = None) -> float:
    """Mean absolute Laplacian of the 8-bit luma: a proxy for visible detail."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    if mask is not None:
        if not mask.any():
            return 0.0
        return float(lap[mask].mean())
    return float(lap.mean())


def log2_rmse(hdr: NDArray, reference: NDArray, mask: BoolArray | None = None) -> float:
    """RMSE in stops between the luminance of two radiance maps."""
    a = np.log2(np.maximum(luminance(hdr), 1e-9))
    b = np.log2(np.maximum(luminance(reference), 1e-9))
    err = (a - b) ** 2
    if mask is not None:
        err = err[mask]
    return float(np.sqrt(err.mean())) if err.size else 0.0


def fraction_within(hdr: NDArray, reference: NDArray, stops: float = 0.5, mask: BoolArray | None = None) -> float:
    """Share of pixels whose luminance is within ``stops`` of the reference radiance."""
    a = np.log2(np.maximum(luminance(hdr), 1e-9))
    b = np.log2(np.maximum(luminance(reference), 1e-9))
    ok = np.abs(a - b) <= stops
    if mask is not None:
        ok = ok[mask]
    return float(ok.mean()) if ok.size else 0.0


def tonal_levels(image: NDArray[np.uint8], mask: BoolArray | None = None) -> int:
    """Number of distinct 8-bit luma values inside ``mask``.

    A blown-out sky or a crushed cave collapses to a handful of levels; once the
    detail is recovered the same pixels span many levels.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    values = gray[mask] if mask is not None else gray.ravel()
    return int(np.unique(values).size)


def erode_mask(mask: BoolArray, px: int = 5) -> BoolArray:
    """Shrink a mask so edge pixels (bordering other regions) are left out."""
    kernel = np.ones((px, px), np.uint8)
    return cv2.erode(mask.astype(np.uint8), kernel).astype(bool)
