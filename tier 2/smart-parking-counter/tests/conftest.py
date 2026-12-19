"""Shared pytest fixtures."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from parking.calibration import Bay  # noqa: E402


@pytest.fixture
def asphalt() -> np.ndarray:
    """A 240x320 textured asphalt frame (deterministic)."""
    rng = np.random.default_rng(0)
    noise = cv2.GaussianBlur(rng.normal(0, 1, (240, 320)).astype(np.float32), (0, 0), 1.2)
    g = np.clip(95 + 6 * noise, 0, 255).astype(np.uint8)
    return cv2.merge([g, g, g])


@pytest.fixture
def two_bays() -> list[Bay]:
    """Two side-by-side rectangular bays."""
    return [
        Bay("L", ((40, 60), (140, 60), (140, 200), (40, 200))),
        Bay("R", ((180, 60), (280, 60), (280, 200), (180, 200))),
    ]


def noisy(frame: np.ndarray, rng: np.random.Generator, sigma: float = 2.5) -> np.ndarray:
    """Add Gaussian sensor noise to a frame."""
    return np.clip(frame.astype(np.int16) + rng.normal(0, sigma, frame.shape).astype(np.int16), 0, 255).astype(np.uint8)


def draw_car(frame: np.ndarray, x0: int, y0: int) -> np.ndarray:
    """Draw a simple textured 'car' (body, windows, lights) onto a copy of ``frame``."""
    out = frame.copy()
    cv2.rectangle(out, (x0, y0), (x0 + 60, y0 + 110), (40, 40, 190), -1)
    cv2.rectangle(out, (x0 + 8, y0 + 25), (x0 + 52, y0 + 40), (30, 30, 30), -1)
    cv2.rectangle(out, (x0 + 10, y0 + 45), (x0 + 50, y0 + 80), (90, 90, 230), -1)
    cv2.rectangle(out, (x0 + 8, y0 + 85), (x0 + 52, y0 + 98), (30, 30, 30), -1)
    cv2.rectangle(out, (x0 + 4, y0 + 2), (x0 + 14, y0 + 6), (230, 240, 250), -1)
    return out
