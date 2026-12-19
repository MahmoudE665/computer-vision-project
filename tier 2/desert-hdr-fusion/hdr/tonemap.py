"""Global tone-mapping operators that bring an HDR radiance map back to 8-bit.

Both operators work on luminance only and re-apply colour with the classic
``C_out = (C_in / L_in) ** s * L_out`` rule (Schlick), so hues are preserved
while the luminance range is compressed.

* :func:`reinhard` – Reinhard et al. (2002) photographic operator, global
  version with a burn-out ("white point") term.
* :func:`drago` – Drago et al. (2003) adaptive logarithmic mapping.

Global curves are nearly linear in deep shadows, so a cave 12 stops below the
sunlit sand still lands on black. :func:`compress_base` is an optional
Durand & Dorsey (2002)-style pre-stage: log-luminance is split into an
edge-preserving *base* (guided filter, He et al. 2010) and a *detail* layer;
only the base is compressed to ``base_stops`` of range, so local texture
(sand ripples, rock strata) keeps its contrast while the large-scale
sun/shadow range is squeezed into what Reinhard/Drago can display.
"""

from __future__ import annotations

from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray

from hdr.radiance import FloatArray, Gamma, delinearize, luminance

UInt8Array = NDArray[np.uint8]
Method = Literal["reinhard", "drago"]

_EPS = 1e-6


def log_average(lum: NDArray) -> float:
    """Geometric mean luminance ``exp(mean(log(eps + L)))`` (the scene "key")."""
    return float(np.exp(np.mean(np.log(_EPS + lum.astype(np.float64)))))


def _recolor(hdr: NDArray, lum: NDArray, lum_display: NDArray, saturation: float) -> FloatArray:
    ratio = hdr / np.maximum(lum, _EPS)[..., None]
    return (np.power(np.maximum(ratio, 0.0), saturation) * lum_display[..., None]).astype(np.float32)


def encode_display(linear: NDArray, gamma: Gamma = 2.2) -> UInt8Array:
    """Gamma-encode linear display values in ``[0, 1]`` and quantise to ``uint8``."""
    encoded = delinearize(np.clip(linear, 0.0, 1.0), gamma)
    return np.clip(np.round(encoded * 255.0), 0, 255).astype(np.uint8)


def reinhard(
    hdr: NDArray,
    key: float = 0.18,
    white: float | None = None,
    saturation: float = 0.9,
    gamma: Gamma = 2.2,
) -> UInt8Array:
    """Reinhard global photographic tone mapping.

    Args:
        hdr: Linear ``HxWx3`` radiance map.
        key: Target middle-grey ("key value"); 0.18 is a normal exposure.
        white: Smallest scaled luminance mapped to pure white. ``None`` uses the
            scene maximum so nothing burns out.
        saturation: Colour saturation exponent ``s``.
        gamma: Display gamma for the final encoding.

    Returns:
        Tone-mapped ``uint8`` RGB image.
    """
    lum = luminance(hdr)
    scaled = key / max(log_average(lum), _EPS) * lum
    l_white = float(scaled.max()) if white is None else float(white)
    l_white = max(l_white, _EPS)
    display = scaled * (1.0 + scaled / l_white**2) / (1.0 + scaled)
    return encode_display(_recolor(hdr, lum, display, saturation), gamma)


def drago(
    hdr: NDArray,
    bias: float = 0.85,
    saturation: float = 0.9,
    gamma: Gamma = 2.2,
    exposure: float = 1.0,
) -> UInt8Array:
    """Drago adaptive logarithmic tone mapping.

    Args:
        hdr: Linear ``HxWx3`` radiance map.
        bias: Bias parameter ``b`` in ``(0, 1)``; lower values brighten shadows.
        saturation: Colour saturation exponent ``s``.
        gamma: Display gamma for the final encoding.
        exposure: Multiplier applied after normalising by the log-average.

    Returns:
        Tone-mapped ``uint8`` RGB image.
    """
    if not 0.0 < bias < 1.0:
        raise ValueError("bias must be in (0, 1)")
    lum = luminance(hdr)
    lw = exposure * lum / max(log_average(lum), _EPS)
    lw_max = max(float(lw.max()), _EPS)
    exponent = np.log(bias) / np.log(0.5)
    display = (
        (1.0 / np.log10(1.0 + lw_max))
        * np.log(1.0 + lw)
        / np.log(2.0 + 8.0 * np.power(lw / lw_max, exponent))
    )
    return encode_display(_recolor(hdr, lum, display.astype(np.float32), saturation), gamma)


def guided_filter(guide: NDArray, src: NDArray, radius: int, eps: float) -> FloatArray:
    """Edge-preserving guided filter (He et al. 2010) using box filters, O(N)."""
    ksize = (2 * radius + 1, 2 * radius + 1)

    def mean(x: NDArray) -> NDArray:
        return cv2.boxFilter(x, -1, ksize, borderType=cv2.BORDER_REFLECT)

    guide = guide.astype(np.float32)
    src = src.astype(np.float32)
    mean_i, mean_p = mean(guide), mean(src)
    var_i = mean(guide * guide) - mean_i * mean_i
    cov_ip = mean(guide * src) - mean_i * mean_p
    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i
    return (mean(a) * guide + mean(b)).astype(np.float32)


def compress_base(
    hdr: NDArray,
    base_stops: float = 7.0,
    radius: int | None = None,
    eps: float = 1.0,
    detail_boost: float = 1.0,
) -> FloatArray:
    """Compress the large-scale luminance range while keeping local detail.

    Args:
        hdr: Linear ``HxWx3`` radiance map.
        base_stops: Range (in stops) the base layer is squeezed into, measured
            between its 0.5th and 99.5th percentiles.
        radius: Guided-filter radius in pixels (default: 3% of the image diagonal).
        eps: Guided-filter regulariser in stops^2. Variations smaller than
            ``sqrt(eps)`` stops are treated as detail, larger ones as edges.
        detail_boost: Multiplier for the detail layer (1 = unchanged).

    Returns:
        Linear radiance map with the same hues and a compressed luminance range.
    """
    lum = luminance(hdr)
    log_lum = np.log2(np.maximum(lum, _EPS)).astype(np.float32)
    if radius is None:
        h, w = log_lum.shape
        radius = max(2, int(0.03 * float(np.hypot(h, w))))
    base = guided_filter(log_lum, log_lum, radius, eps)
    detail = log_lum - base
    lo, hi = np.percentile(base, [0.5, 99.5])
    scale = min(1.0, base_stops / max(float(hi - lo), _EPS))
    new_log = (base - hi) * scale + hi + detail_boost * detail
    new_lum = np.power(2.0, new_log).astype(np.float32)
    return (hdr * (new_lum / np.maximum(lum, _EPS))[..., None]).astype(np.float32)


def tonemap(
    hdr: NDArray,
    method: Method = "reinhard",
    local: bool = False,
    base_stops: float = 7.0,
    **kwargs: float,
) -> UInt8Array:
    """Tone-map with :func:`reinhard` or :func:`drago`.

    Args:
        hdr: Linear radiance map.
        method: ``"reinhard"`` or ``"drago"``.
        local: Run :func:`compress_base` first so deep shadows stay visible.
        base_stops: Target base range for ``local`` mode.
        **kwargs: Passed to the chosen operator.
    """
    if local:
        hdr = compress_base(hdr, base_stops=base_stops)
    if method == "reinhard":
        return reinhard(hdr, **kwargs)
    if method == "drago":
        return drago(hdr, **kwargs)
    raise ValueError(f"unknown tone-mapping method {method!r}")
