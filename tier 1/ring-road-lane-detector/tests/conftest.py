"""Shared fixtures: a tiny synthetic road image and a short generated clip pair."""

from __future__ import annotations

import os

import cv2
import numpy as np
import pytest

from tests.generate_mock_video import generate_clip


@pytest.fixture
def road_image() -> np.ndarray:
    """960x540 dark road with two bright, symmetric lane lines meeting near the top."""
    img = np.full((540, 960, 3), 70, np.uint8)
    cv2.line(img, (120, 513), (440, 330), (255, 255, 255), 8)
    cv2.line(img, (840, 513), (520, 330), (255, 255, 255), 8)
    return img


@pytest.fixture(scope="session")
def clip_pair(tmp_path_factory: pytest.TempPathFactory) -> tuple[str, str]:
    """Generate 40-frame day and night clips once for the whole test session."""
    d = tmp_path_factory.mktemp("clips")
    day, night = os.path.join(d, "day.mp4"), os.path.join(d, "night.mp4")
    generate_clip(day, night=False, n_frames=40, seed=1)
    generate_clip(night, night=True, n_frames=40, seed=1)
    return day, night
