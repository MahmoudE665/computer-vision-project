"""Gamma linearisation and weighted Debevec-style radiance merging.

Each bracketed frame ``Z_i`` (display-encoded, 8-bit) is first mapped back to
linear sensor response ``f^-1(Z_i)`` by undoing the gamma curve. Dividing by the
exposure time ``t_i`` gives an independent estimate of scene radiance. The
estimates are blended with a per-pixel confidence weight ``w(Z_i)`` that favours
mid-tones and rejects saturated or noise-floor pixels::

    E(x) = sum_i w(Z_i(x)) * f^-1(Z_i(x)) / t_i  /  sum_i w(Z_i(x))

This is the merge step of Debevec & Malik (1997) with a known (gamma) response
curve instead of a recovered one.
"""

from __future__ import annotations

from typing import Callable, Literal, Sequence, Union

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float32]
BoolArray = NDArray[np.bool_]
Gamma = Union[float, Literal["srgb"]]
WeightName = Literal["hat", "gaussian"]

_EPS = 1e-8
# Rec. 709 / sRGB luminance coefficients (images are RGB, channel-last).
_LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def to_unit(image: NDArray) -> FloatArray:
    """Convert an integer or float image to float32 in ``[0, 1]``.

    Args:
        image: ``uint8``, ``uint16`` or floating-point array.

    Returns:
        A float32 array with the same shape, clipped to ``[0, 1]``.
    """
    if image.dtype == np.uint8:
        return image.astype(np.float32) / 255.0
    if image.dtype == np.uint16:
        return image.astype(np.float32) / 65535.0
    return np.clip(image.astype(np.float32), 0.0, 1.0)


def linearize(image: NDArray, gamma: Gamma = 2.2) -> FloatArray:
    """Undo display gamma, returning linear (radiometric) values in ``[0, 1]``.

    Args:
        image: Display-encoded image (``uint8``/``uint16``/float in ``[0, 1]``).
        gamma: Power-law exponent (e.g. ``2.2``) or ``"srgb"`` for the exact
            piecewise sRGB transfer function.

    Returns:
        Linear float32 image with the same shape.
    """
    z = to_unit(image)
    if gamma == "srgb":
        return np.where(z <= 0.04045, z / 12.92, ((z + 0.055) / 1.055) ** 2.4).astype(np.float32)
    if float(gamma) <= 0:
        raise ValueError(f"gamma must be positive, got {gamma}")
    return np.power(z, float(gamma), dtype=np.float32)


def delinearize(linear: NDArray, gamma: Gamma = 2.2) -> FloatArray:
    """Inverse of :func:`linearize`: apply display gamma to linear values."""
    x = np.clip(linear.astype(np.float32), 0.0, 1.0)
    if gamma == "srgb":
        return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055).astype(np.float32)
    return np.power(x, 1.0 / float(gamma), dtype=np.float32)


def luminance(rgb: NDArray) -> FloatArray:
    """Relative luminance (Rec. 709) of a channel-last RGB array."""
    return (rgb.astype(np.float32) @ _LUMA).astype(np.float32)


def hat_weight(z: NDArray) -> FloatArray:
    """Debevec's triangular weight: 0 at the extremes, 1 at mid-grey."""
    return (1.0 - np.abs(2.0 * z - 1.0)).astype(np.float32)


def gaussian_weight(z: NDArray, sigma: float = 0.2) -> FloatArray:
    """Gaussian "well-exposedness" weight centred on mid-grey (Mertens et al.)."""
    return np.exp(-((z - 0.5) ** 2) / (2.0 * sigma**2)).astype(np.float32)


WEIGHTS: dict[str, Callable[[NDArray], FloatArray]] = {
    "hat": hat_weight,
    "gaussian": gaussian_weight,
}


def _validate(images: Sequence[NDArray], exposure_times: Sequence[float]) -> None:
    if len(images) < 2:
        raise ValueError("need at least two exposures to merge")
    if len(images) != len(exposure_times):
        raise ValueError(f"{len(images)} images but {len(exposure_times)} exposure times")
    shape = images[0].shape
    if len(shape) != 3 or shape[2] != 3:
        raise ValueError(f"expected HxWx3 RGB images, got shape {shape}")
    for img in images[1:]:
        if img.shape != shape:
            raise ValueError(f"all frames must share a shape: {img.shape} != {shape}")
    if any(t <= 0 for t in exposure_times):
        raise ValueError("exposure times must be positive")


def merge_radiance(
    images: Sequence[NDArray],
    exposure_times: Sequence[float],
    gamma: Gamma = 2.2,
    weight: WeightName = "hat",
    masks: Sequence[BoolArray | None] | None = None,
    low: float = 0.02,
    high: float = 0.98,
    snr_weighting: bool = True,
) -> FloatArray:
    """Merge an exposure bracket into a linear HDR radiance map.

    Args:
        images: Display-encoded RGB frames (``HxWx3``), any order.
        exposure_times: Exposure time in seconds for each frame.
        gamma: Camera/display gamma used to linearise (see :func:`linearize`).
        weight: Confidence weighting, ``"hat"`` (Debevec) or ``"gaussian"``.
        masks: Optional per-frame boolean ``HxW`` masks; ``True`` pixels are
            excluded from the merge (used for ghost removal).
        low: Encoded values ``<= low`` are treated as noise floor (weight 0).
        high: If *any* channel is ``>= high`` the whole pixel is treated as
            saturated. Rejecting all channels together avoids hue shifts when
            only the red channel of bright desert sand clips.
        snr_weighting: Multiply the weight by the (relative) exposure time.
            Dividing a short exposure by its tiny ``t`` amplifies its sensor
            noise, so longer exposures give lower-variance radiance estimates
            (Robertson et al. 2003). Without this, read noise in the short
            frames leaks into deep shadows and biases them bright.

    Returns:
        Float32 ``HxWx3`` radiance map in "linear value per second" units.
        Pixels with no trustworthy sample fall back to the least-clipped frame.
    """
    _validate(images, exposure_times)
    if weight not in WEIGHTS:
        raise ValueError(f"unknown weight {weight!r}; choose from {sorted(WEIGHTS)}")
    if masks is not None and len(masks) != len(images):
        raise ValueError("masks must have one entry per image")
    weight_fn = WEIGHTS[weight]
    t_max = float(max(exposure_times))

    h, w, _ = images[0].shape
    num = np.zeros((h, w, 3), dtype=np.float32)
    den = np.zeros((h, w, 3), dtype=np.float32)
    best_dist = np.full((h, w), np.inf, dtype=np.float32)
    best_val = np.zeros((h, w, 3), dtype=np.float32)

    for i, (img, t) in enumerate(zip(images, exposure_times)):
        z = to_unit(img)
        estimate = linearize(z, gamma) / np.float32(t)
        wt = weight_fn(z)
        if snr_weighting:
            wt *= np.float32(t / t_max)
        zmax = z.max(axis=2)
        wt[zmax >= high] = 0.0  # saturated pixel: reject all channels
        wt[z <= low] = 0.0  # noise floor: reject per channel
        excluded = masks[i] if masks is not None else None
        if excluded is not None:
            wt[excluded] = 0.0
        num += wt * estimate
        den += wt

        # Fallback candidate: the frame whose brightest channel is closest to mid-grey.
        dist = np.abs(zmax - 0.5)
        if excluded is not None:
            dist = dist + excluded.astype(np.float32) * 10.0
        better = dist < best_dist
        best_dist[better] = dist[better]
        best_val[better] = estimate[better]

    hdr = np.where(den < 1e-6, best_val, num / np.maximum(den, _EPS))
    return hdr.astype(np.float32)
