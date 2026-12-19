"""End-to-end ISP pipeline that records every intermediate stage and its runtime.

Stage order (all after black level are linear-light until the last step)::

    raw CFA -> black-level correction -> demosaic -> white balance -> colour matrix -> gamma
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from isp.bayer import colorize_cfa, demosaic, subtract_black_level
from isp.color import (
    DEFAULT_CCM,
    apply_color_matrix,
    apply_white_balance,
    apply_white_balance_cfa,
    blend_ccm,
    gray_world_gains,
    gray_world_gains_cfa,
)
from isp.tone import apply_exposure, apply_gamma, srgb_encode, to_uint8

WhiteBalanceMode = Literal["metadata", "gray_world", "manual", "off"]
WB_MODES: tuple[str, ...] = ("metadata", "gray_world", "manual", "off")

STAGE_LABELS: dict[str, str] = {
    "raw": "1. Raw Bayer (black-level corrected)",
    "demosaic": "2. Demosaiced",
    "white_balance": "3. White balanced",
    "color_matrix": "4. Colour corrected (CCM)",
    "gamma": "5. Gamma / tone (final)",
}


@dataclass
class ISPParams:
    """User-tunable pipeline parameters."""

    black_level: float = 64.0
    white_level: float = 4095.0
    pattern: str = "RGGB"
    demosaic_method: str = "malvar"
    wb_mode: str = "metadata"
    wb_gains: tuple[float, float, float] = (1.0, 1.0, 1.0)
    """Gains used for ``wb_mode == "metadata"`` or ``"manual"``."""
    wb_in_cfa: bool = False
    """Apply WB on the Bayer mosaic *before* demosaicing (what most hardware ISPs do)."""
    ccm_enabled: bool = True
    ccm: np.ndarray = field(default_factory=lambda: DEFAULT_CCM.copy())
    ccm_strength: float = 1.0
    exposure_ev: float = 0.0
    gamma_mode: str = "srgb"
    gamma: float = 2.2


@dataclass
class ISPResult:
    """Output of :func:`run_pipeline`."""

    stages: dict[str, np.ndarray]
    """Float arrays per stage: ``raw`` is 2-D, the rest are ``(H, W, 3)``."""
    timings_ms: dict[str, float]
    applied_wb_gains: np.ndarray
    output: np.ndarray
    """Final ``uint8`` sRGB image."""

    @property
    def total_ms(self) -> float:
        """Sum of all stage runtimes in milliseconds."""
        return float(sum(self.timings_ms.values()))


def run_pipeline(raw: np.ndarray, params: ISPParams | None = None) -> ISPResult:
    """Run the full ISP on a raw CFA frame.

    Args:
        raw: ``(H, W)`` raw sensor values (e.g. 12-bit integers stored as ``uint16``).
        params: Pipeline parameters; defaults to :class:`ISPParams`.

    Returns:
        :class:`ISPResult` with every intermediate stage, timings and the final image.
    """
    p = params or ISPParams()
    if raw.ndim != 2:
        raise ValueError("raw must be a 2-D CFA image")
    stages: dict[str, np.ndarray] = {}
    timings: dict[str, float] = {}

    t0 = time.perf_counter()
    cfa = subtract_black_level(raw, p.black_level, p.white_level)
    timings["black_level"] = (time.perf_counter() - t0) * 1e3
    stages["raw"] = cfa

    if p.wb_mode not in WB_MODES:
        raise ValueError(f"Unknown white-balance mode {p.wb_mode!r}; expected one of {WB_MODES}")

    def _gains(image: np.ndarray, on_cfa: bool) -> np.ndarray:
        if p.wb_mode in ("metadata", "manual"):
            return np.asarray(p.wb_gains, dtype=np.float32)
        if p.wb_mode == "gray_world":
            return gray_world_gains_cfa(image, p.pattern) if on_cfa else gray_world_gains(image)
        return np.ones(3, dtype=np.float32)

    if p.wb_in_cfa:
        # Variant: BLC -> WB (on mosaic) -> demosaic. The "white_balance" stage then shows
        # the demosaiced, already-balanced image so the stage list stays the same.
        t0 = time.perf_counter()
        gains = _gains(cfa, on_cfa=True)
        balanced_cfa = apply_white_balance_cfa(cfa, gains, p.pattern)
        timings["white_balance"] = (time.perf_counter() - t0) * 1e3
        t0 = time.perf_counter()
        rgb = demosaic(balanced_cfa, p.pattern, p.demosaic_method)
        timings["demosaic"] = (time.perf_counter() - t0) * 1e3
        stages["demosaic"] = demosaic(cfa, p.pattern, p.demosaic_method)  # unbalanced view, for display only
        stages["white_balance"] = rgb
    else:
        t0 = time.perf_counter()
        rgb = demosaic(cfa, p.pattern, p.demosaic_method)
        timings["demosaic"] = (time.perf_counter() - t0) * 1e3
        stages["demosaic"] = rgb

        t0 = time.perf_counter()
        gains = _gains(rgb, on_cfa=False)
        rgb = apply_white_balance(rgb, gains)
        timings["white_balance"] = (time.perf_counter() - t0) * 1e3
        stages["white_balance"] = rgb

    t0 = time.perf_counter()
    if p.ccm_enabled:
        rgb = apply_color_matrix(rgb, blend_ccm(p.ccm, p.ccm_strength))
    timings["color_matrix"] = (time.perf_counter() - t0) * 1e3
    stages["color_matrix"] = rgb

    t0 = time.perf_counter()
    out = apply_gamma(apply_exposure(rgb, p.exposure_ev), p.gamma_mode, p.gamma)
    timings["gamma"] = (time.perf_counter() - t0) * 1e3
    stages["gamma"] = out

    return ISPResult(stages=stages, timings_ms=timings, applied_wb_gains=gains, output=to_uint8(out))


def stage_preview(
    result: ISPResult,
    stage: str,
    pattern: str = "RGGB",
    preview_gamma: bool = False,
    raw_view: str = "grayscale",
) -> np.ndarray:
    """Convert one pipeline stage to a displayable ``uint8`` RGB image.

    Args:
        result: Output of :func:`run_pipeline`.
        stage: Key of ``result.stages``.
        pattern: Bayer pattern (only used to colourise the raw stage).
        preview_gamma: If True, linear stages are shown through the sRGB curve so they
            are easier to inspect; if False they are shown as-is (true linear values).
        raw_view: ``"grayscale"`` or ``"colorized"`` rendering for the raw CFA.

    Returns:
        ``(H, W, 3)`` uint8 image.
    """
    img = result.stages[stage]
    if stage == "raw":
        img = colorize_cfa(img, pattern) if raw_view == "colorized" else np.repeat(img[..., None], 3, axis=2)
    if stage != "gamma" and preview_gamma:
        img = srgb_encode(img)
    return to_uint8(img)
