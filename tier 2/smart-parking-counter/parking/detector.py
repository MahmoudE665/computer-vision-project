"""Per-bay occupancy classification.

Two complementary cues are measured inside every bay polygon:

1. **MOG2 foreground ratio** - the fraction of bay pixels that a Gaussian-mixture
   background model (``cv2.createBackgroundSubtractorMOG2``) flags as foreground.
   MOG2's built-in shadow detector labels darker-but-similar-chroma pixels as
   *shadow* (value 127); those are ignored, so a passing cloud or tree shadow
   does not count as a car.
2. **Canny edge density** - the fraction of bay pixels that are Canny edges, minus
   a per-bay baseline for the empty asphalt. Cars are full of hard edges
   (windows, roof, bumpers); soft, blurred shadows are not. Edge density also
   keeps seeing a car that has been parked long enough for MOG2 to start
   absorbing it into the background.

Each cue is normalised by its own threshold (1.0 = "occupied" for that cue
alone). The ``hybrid`` method takes their weighted average::

    score = w * fg_ratio / fg_threshold + (1 - w) * edge_delta / edge_threshold
    occupied = score >= 1

and a :class:`TemporalSmoother` applies a sliding-window majority vote per bay so
a single noisy frame (a shadow edge, a car driving past) cannot flip the state.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Literal, Sequence

import cv2
import numpy as np

from parking.calibration import Bay, build_masks

Method = Literal["hybrid", "mog2", "edge"]


@dataclass
class DetectorConfig:
    """Tunable parameters for :class:`OccupancyDetector`.

    Attributes:
        method: ``"hybrid"`` (default), ``"mog2"`` (foreground only) or ``"edge"``
            (edge density only).
        warmup_frames: Frames used to learn the background model and edge
            baselines before classifications are reported. The lot should be
            empty or mostly empty during warm-up.
        mog2_history: MOG2 ``history`` parameter.
        mog2_var_threshold: MOG2 ``varThreshold`` (squared Mahalanobis distance).
        mog2_shadow_threshold: MOG2 ``shadowThreshold`` (tau). A pixel darker than
            the background but brighter than ``tau * background`` (with similar
            chroma) is labelled shadow; lower values catch deeper shadows.
        learning_rate: MOG2 learning rate after warm-up, applied *selectively*:
            pixels inside bays currently classified as occupied are replaced by
            the background estimate before learning, so parked cars are never
            absorbed while free asphalt keeps adapting (healing shadows that were
            present during warm-up, slow lighting drift, etc.). ``0`` freezes
            the model entirely.
        blur_ksize: Odd Gaussian-blur kernel applied before both cues
            (suppresses sensor noise and asphalt texture).
        canny_low: Lower Canny hysteresis threshold.
        canny_high: Upper Canny hysteresis threshold.
        fg_threshold: Foreground ratio at which the MOG2 cue alone says "occupied".
        edge_threshold: Edge-density increase at which the edge cue alone says
            "occupied".
        fg_weight: Weight ``w`` of the MOG2 cue in the hybrid score (0..1).
        erode_px: Pixels to shrink each bay mask by (avoids painted lines).
        smoothing_window: Length of the majority-vote window (frames).
        baseline_adapt: EMA rate for the edge baseline while a bay is free.
    """

    method: Method = "hybrid"
    warmup_frames: int = 30
    mog2_history: int = 500
    mog2_var_threshold: float = 25.0
    mog2_shadow_threshold: float = 0.5
    learning_rate: float = 0.005
    blur_ksize: int = 5
    canny_low: int = 50
    canny_high: int = 150
    fg_threshold: float = 0.3
    edge_threshold: float = 0.02
    fg_weight: float = 0.5
    erode_px: int = 4
    smoothing_window: int = 7
    baseline_adapt: float = 0.01

    def __post_init__(self) -> None:
        if self.method not in ("hybrid", "mog2", "edge"):
            raise ValueError(f"Unknown method {self.method!r}; use 'hybrid', 'mog2' or 'edge'")
        if self.blur_ksize < 1 or self.blur_ksize % 2 == 0:
            raise ValueError("blur_ksize must be a positive odd integer")
        if not 0.0 <= self.fg_weight <= 1.0:
            raise ValueError("fg_weight must lie in [0, 1]")
        if self.smoothing_window < 1:
            raise ValueError("smoothing_window must be >= 1")
        if not 0.0 < self.mog2_shadow_threshold <= 1.0:
            raise ValueError("mog2_shadow_threshold must lie in (0, 1]")
        if self.fg_threshold <= 0 or self.edge_threshold <= 0:
            raise ValueError("fg_threshold and edge_threshold must be > 0")

    @classmethod
    def from_dict(cls, data: dict[str, object] | None) -> "DetectorConfig":
        """Build a config from a (possibly partial) mapping, ignoring unknown keys."""
        data = data or {}
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**known)  # type: ignore[arg-type]


@dataclass(frozen=True)
class BayReading:
    """Measurements and decisions for one bay on one frame."""

    bay_id: str
    fg_ratio: float
    edge_density: float
    edge_delta: float
    score: float
    raw_occupied: bool
    occupied: bool


class TemporalSmoother:
    """Sliding-window majority vote, kept independently for each key.

    A bay only changes state when more than half of the last ``window`` raw
    decisions disagree with its current state. Exact ties keep the previous
    state, which adds a little hysteresis.
    """

    def __init__(self, window: int = 9) -> None:
        if window < 1:
            raise ValueError("window must be >= 1")
        self.window = window
        self._history: dict[str, deque[bool]] = {}
        self._state: dict[str, bool] = {}

    def update(self, key: str, raw: bool) -> bool:
        """Push a raw decision for ``key`` and return the smoothed state."""
        hist = self._history.setdefault(key, deque(maxlen=self.window))
        hist.append(bool(raw))
        votes = sum(hist)
        n = len(hist)
        prev = self._state.get(key, False)
        if votes * 2 > n:
            state = True
        elif votes * 2 < n:
            state = False
        else:
            state = prev
        self._state[key] = state
        return state

    def state(self, key: str) -> bool:
        """Current smoothed state for ``key`` (``False`` if never seen)."""
        return self._state.get(key, False)

    def reset(self) -> None:
        """Forget all history."""
        self._history.clear()
        self._state.clear()


@dataclass
class _BayStats:
    mask: np.ndarray
    area: int
    baseline_samples: list[float] = field(default_factory=list)
    baseline: float | None = None


class OccupancyDetector:
    """Classifies every bay as free/occupied, frame by frame.

    Example:
        >>> det = OccupancyDetector(bays, frame.shape, DetectorConfig())
        >>> readings = det.update(frame)
        >>> det.ready, readings["A1"].occupied
    """

    def __init__(self, bays: Sequence[Bay], frame_shape: Sequence[int], config: DetectorConfig | None = None) -> None:
        if not bays:
            raise ValueError("At least one bay is required")
        self.bays = list(bays)
        self.config = config or DetectorConfig()
        self.frame_shape = (int(frame_shape[0]), int(frame_shape[1]))
        masks = build_masks(self.bays, self.frame_shape, self.config.erode_px)
        self._stats: dict[str, _BayStats] = {}
        for bay_id, m in masks.items():
            area = int(np.count_nonzero(m))
            if area == 0:
                raise ValueError(f"Bay {bay_id!r} has an empty mask (outside frame or eroded away)")
            self._stats[bay_id] = _BayStats(mask=m, area=area)
        self._mog2 = cv2.createBackgroundSubtractorMOG2(
            history=self.config.mog2_history,
            varThreshold=self.config.mog2_var_threshold,
            detectShadows=True,
        )
        self._mog2.setShadowThreshold(self.config.mog2_shadow_threshold)
        # Un-eroded (slightly dilated) masks: never learn any part of a parked car.
        self._learn_masks = {
            b.id: cv2.dilate(b.mask(self.frame_shape), np.ones((9, 9), np.uint8)) for b in self.bays
        }
        self.smoother = TemporalSmoother(self.config.smoothing_window)
        self.frames_seen = 0
        self.last_foreground: np.ndarray | None = None
        self.last_edges: np.ndarray | None = None

    @property
    def ready(self) -> bool:
        """``True`` once the warm-up period is over and readings are meaningful."""
        return self.frames_seen > self.config.warmup_frames

    def _ratio(self, binary: np.ndarray, stats: _BayStats) -> float:
        return float(cv2.countNonZero(cv2.bitwise_and(binary, stats.mask))) / stats.area

    def update(self, frame: np.ndarray) -> dict[str, BayReading]:
        """Process one BGR frame and return a reading per bay id.

        During warm-up every bay is reported as free and the edge baselines are
        being collected; check :attr:`ready` before trusting the result.
        """
        if frame.shape[:2] != self.frame_shape:
            raise ValueError(f"Frame shape {frame.shape[:2]} != calibrated shape {self.frame_shape}")
        cfg = self.config
        k = cfg.blur_ksize
        blurred = cv2.GaussianBlur(frame, (k, k), 0)
        warming = self.frames_seen < cfg.warmup_frames
        if warming:
            fg = self._mog2.apply(blurred, learningRate=-1.0)
        else:
            # Measure against a frozen model, then learn selectively (see config).
            fg = self._mog2.apply(blurred, learningRate=0.0)
            if cfg.learning_rate > 0:
                self._selective_learn(blurred)
        # 255 = foreground, 127 = shadow -> keep true foreground only.
        _, fg_bin = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)
        fg_bin = cv2.morphologyEx(fg_bin, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, cfg.canny_low, cfg.canny_high)
        self.last_foreground, self.last_edges = fg_bin, edges
        self.frames_seen += 1

        readings: dict[str, BayReading] = {}
        for bay in self.bays:
            st = self._stats[bay.id]
            fg_ratio = self._ratio(fg_bin, st)
            edge_density = self._ratio(edges, st)
            if warming:
                st.baseline_samples.append(edge_density)
                readings[bay.id] = BayReading(bay.id, fg_ratio, edge_density, 0.0, 0.0, False, False)
                continue
            if st.baseline is None:
                st.baseline = float(np.median(st.baseline_samples)) if st.baseline_samples else edge_density
            # Empty asphalt is the low-edge state: drop the baseline immediately if
            # we see less texture than expected (e.g. a car was present in warm-up).
            st.baseline = min(st.baseline, edge_density)
            edge_delta = max(0.0, edge_density - st.baseline)
            score = self._score(fg_ratio, edge_delta)
            raw = score >= 1.0
            smoothed = self.smoother.update(bay.id, raw)
            if not smoothed:
                st.baseline += cfg.baseline_adapt * (edge_density - st.baseline)
            readings[bay.id] = BayReading(bay.id, fg_ratio, edge_density, edge_delta, score, raw, smoothed)
        return readings

    def _selective_learn(self, blurred: np.ndarray) -> None:
        """Update MOG2 with occupied bays masked out by the current background."""
        occupied = [b.id for b in self.bays if self.smoother.state(b.id)]
        sample = blurred
        if occupied:
            bg = self._mog2.getBackgroundImage()
            if bg is not None and bg.shape == blurred.shape:
                sample = blurred.copy()
                for bay_id in occupied:
                    m = self._learn_masks[bay_id]
                    cv2.copyTo(bg, m, sample)
        self._mog2.apply(sample, learningRate=self.config.learning_rate)

    def _score(self, fg_ratio: float, edge_delta: float) -> float:
        cfg = self.config
        fg_term = fg_ratio / cfg.fg_threshold
        edge_term = edge_delta / cfg.edge_threshold
        if cfg.method == "mog2":
            return fg_term
        if cfg.method == "edge":
            return edge_term
        return cfg.fg_weight * fg_term + (1.0 - cfg.fg_weight) * edge_term
