"""Shared pytest fixtures."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "tests"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import create_synthetic_bracket  # noqa: E402


@pytest.fixture(scope="session")
def synthetic_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A small (320x214) synthetic desert bracket with object motion."""
    out = tmp_path_factory.mktemp("synthetic")
    create_synthetic_bracket.generate(out, width=320, height=214, motion=4.0, seed=3)
    return out


def bracket_from_radiance(radiance: np.ndarray, times: list[float], gamma: float = 2.2) -> list[np.ndarray]:
    """Noise-free 8-bit captures of a radiance map (for exact-value tests)."""
    frames = []
    for t in times:
        encoded = np.power(np.clip(radiance * t, 0, 1), 1 / gamma)
        frames.append(np.round(encoded * 255).astype(np.uint8))
    return frames
