"""Tests for parking.detector."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from parking.calibration import Bay
from parking.detector import DetectorConfig, OccupancyDetector, TemporalSmoother
from tests.conftest import draw_car, noisy


# --------------------------------------------------------------------------- smoother
def test_smoother_majority_vote() -> None:
    s = TemporalSmoother(window=5)
    seq = [True, False, True, True, False, False, False]
    out = [s.update("a", v) for v in seq]
    # 1/1 True -> T; 1/2 tie -> keep T; 2/3 -> T; 3/4 -> T; 3/5 -> T; 2/5 -> F; 1/5 -> F
    assert out == [True, True, True, True, True, False, False]


def test_smoother_ignores_single_frame_glitch() -> None:
    s = TemporalSmoother(window=7)
    for _ in range(7):
        s.update("bay", False)
    assert s.update("bay", True) is False  # one noisy frame cannot flip it
    assert s.state("bay") is False


def test_smoother_keys_are_independent() -> None:
    s = TemporalSmoother(window=3)
    s.update("a", True)
    s.update("b", False)
    assert s.state("a") and not s.state("b")
    s.reset()
    assert not s.state("a")


def test_smoother_window_validation() -> None:
    with pytest.raises(ValueError):
        TemporalSmoother(0)


# --------------------------------------------------------------------------- config
def test_config_validation() -> None:
    with pytest.raises(ValueError):
        DetectorConfig(method="cnn")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        DetectorConfig(blur_ksize=4)
    with pytest.raises(ValueError):
        DetectorConfig(fg_weight=1.5)
    cfg = DetectorConfig.from_dict({"method": "edge", "unknown_key": 1})
    assert cfg.method == "edge"


def test_detector_rejects_bad_inputs(asphalt: np.ndarray, two_bays: list[Bay]) -> None:
    with pytest.raises(ValueError):
        OccupancyDetector([], asphalt.shape)
    with pytest.raises(ValueError):
        OccupancyDetector([Bay("off", ((1000, 1000), (1010, 1000), (1010, 1010)))], asphalt.shape)
    det = OccupancyDetector(two_bays, asphalt.shape)
    with pytest.raises(ValueError):
        det.update(np.zeros((10, 10, 3), np.uint8))


# --------------------------------------------------------------------------- behaviour
def _warm(det: OccupancyDetector, frame: np.ndarray, rng: np.random.Generator) -> None:
    while not det.ready:
        det.update(noisy(frame, rng))


@pytest.mark.parametrize("method", ["hybrid", "mog2", "edge"])
def test_detects_parked_car(asphalt: np.ndarray, two_bays: list[Bay], method: str) -> None:
    rng = np.random.default_rng(1)
    det = OccupancyDetector(two_bays, asphalt.shape, DetectorConfig(method=method, warmup_frames=10,
                                                                    smoothing_window=5))
    _warm(det, asphalt, rng)
    with_car = draw_car(asphalt, 60, 75)  # inside bay "L"
    readings = {}
    for _ in range(10):
        readings = det.update(noisy(with_car, rng))
    assert readings["L"].occupied, readings["L"]
    assert not readings["R"].occupied, readings["R"]


def test_parked_car_not_absorbed_over_time(asphalt: np.ndarray, two_bays: list[Bay]) -> None:
    """Selective learning must keep a long-parked car occupied."""
    rng = np.random.default_rng(2)
    det = OccupancyDetector(two_bays, asphalt.shape, DetectorConfig(warmup_frames=10, learning_rate=0.05))
    _warm(det, asphalt, rng)
    with_car = draw_car(asphalt, 60, 75)
    for _ in range(300):
        r = det.update(noisy(with_car, rng))
    assert r["L"].occupied
    assert r["L"].fg_ratio > 0.2  # MOG2 still sees it after 300 frames


def test_soft_shadow_is_not_a_car(asphalt: np.ndarray, two_bays: list[Bay]) -> None:
    rng = np.random.default_rng(3)
    det = OccupancyDetector(two_bays, asphalt.shape, DetectorConfig(warmup_frames=10))
    _warm(det, asphalt, rng)
    shade = np.full(asphalt.shape[:2], 255, np.uint8)
    cv2.ellipse(shade, (200, 130), (90, 70), 0, 0, 360, 150, -1)
    shade = cv2.GaussianBlur(shade, (0, 0), 12)
    shadowed = cv2.multiply(asphalt, cv2.merge([shade] * 3), scale=1 / 255)
    for _ in range(12):
        r = det.update(noisy(shadowed, rng))
    assert not r["R"].occupied, r["R"]
    assert r["R"].edge_delta < det.config.edge_threshold


def test_flickering_shadow_is_smoothed(asphalt: np.ndarray, two_bays: list[Bay]) -> None:
    """Short bursts of a hard-edged shadow (2 of every 7 frames) must never flip the smoothed state.

    The raw per-frame classifier *does* fire on those frames - that is exactly
    what the sliding-window majority vote is there to absorb.
    """
    rng = np.random.default_rng(4)
    det = OccupancyDetector(two_bays, asphalt.shape, DetectorConfig(warmup_frames=10, smoothing_window=9))
    _warm(det, asphalt, rng)
    dark = asphalt.copy()
    cv2.rectangle(dark, (190, 70), (270, 190), (0, 0, 0), -1)
    dark = cv2.addWeighted(asphalt, 0.45, dark, 0.55, 0)
    states, raw = [], []
    for i in range(42):
        r = det.update(noisy(dark if i % 7 in (3, 4) else asphalt, rng))
        states.append(r["R"].occupied)
        raw.append(r["R"].raw_occupied)
    assert any(raw)          # the flicker really does fool single frames
    assert not any(states)   # ...but never the smoothed output


def test_readings_during_warmup_are_free(asphalt: np.ndarray, two_bays: list[Bay]) -> None:
    det = OccupancyDetector(two_bays, asphalt.shape, DetectorConfig(warmup_frames=5))
    r = det.update(draw_car(asphalt, 60, 75))
    assert not det.ready
    assert not r["L"].occupied and r["L"].score == 0.0
