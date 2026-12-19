"""Shared fixtures: a small synthetic scene generated once per test session."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from tests.generate_mock_panoramas import generate_mock_set, paint_campus_canvas


@pytest.fixture(scope="session")
def mock_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Four shuffled 640x480 views with 40% overlap."""
    out = tmp_path_factory.mktemp("mock")
    generate_mock_set(out, n_views=4, overlap=0.4, view_size=(640, 480), seed=11)
    return out


@pytest.fixture(scope="session")
def mock_views(mock_dir: Path) -> tuple[list[np.ndarray], list[str], dict]:
    """Loaded views (alphabetical = shuffled order), names and ground truth."""
    paths = sorted(mock_dir.glob("campus_view_*.png"))
    images = [cv2.imread(str(p)) for p in paths]
    truth = json.loads((mock_dir / "ground_truth.json").read_text())
    return images, [p.stem for p in paths], truth


@pytest.fixture(scope="session")
def textured() -> np.ndarray:
    """A 400x600 textured patch for unit tests."""
    return paint_campus_canvas(900, 600, seed=3)[100:500, 150:750].copy()
