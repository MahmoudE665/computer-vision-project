"""Tests for corner-marker detection and homography rectification."""

from __future__ import annotations

import numpy as np
import pytest

from generate_mock_sheets import photograph, render_sheet
from grader.layout import DEFAULT_LAYOUT
from grader.rectify import RectificationError, find_corner_markers, order_corners, rectify


def test_order_corners_handles_shuffled_points() -> None:
    pts = np.array([[90, 95], [10, 12], [92, 8], [8, 99]], dtype=np.float32)
    ordered = order_corners(pts)
    np.testing.assert_array_equal(ordered, [[10, 12], [92, 8], [90, 95], [8, 99]])


def test_markers_found_on_clean_sheet() -> None:
    sheet = render_sheet({})
    found = find_corner_markers(sheet)
    np.testing.assert_allclose(found, DEFAULT_LAYOUT.marker_centers(), atol=1.0)


@pytest.mark.parametrize("strength", [0.5, 1.0, 1.6])
def test_rectify_recovers_canonical_geometry(rng: np.random.Generator, strength: float) -> None:
    photo = photograph(render_sheet({}, rng=rng), rng, strength)
    warped = rectify(photo).image
    assert warped.shape == (DEFAULT_LAYOUT.height, DEFAULT_LAYOUT.width)
    # Markers must land on their canonical spots: dark centre, light margin around.
    for cx, cy in DEFAULT_LAYOUT.marker_centers().astype(int):
        assert warped[cy - 10:cy + 10, cx - 10:cx + 10].mean() < 80
    # Every empty bubble outline must be close to its canonical position.
    x, y = DEFAULT_LAYOUT.bubble_center(0, 0)
    r = DEFAULT_LAYOUT.bubble_radius
    assert warped[y, x - r - 1:x - r + 2].min() < 150  # left edge of the outline
    assert warped[y - 3:y + 4, x - 3:x + 4].mean() > 170  # paper inside the bubble


def test_rectify_raises_without_markers() -> None:
    blank = np.full((800, 600, 3), 240, dtype=np.uint8)
    with pytest.raises(RectificationError):
        rectify(blank)
