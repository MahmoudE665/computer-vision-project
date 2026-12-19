"""Tests for parking.calibration."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from parking.calibration import Bay, build_masks, draw_bays, load_bays, save_bays


def test_bay_requires_three_points() -> None:
    with pytest.raises(ValueError):
        Bay("X", ((0, 0), (1, 1)))


def test_bay_requires_id() -> None:
    with pytest.raises(ValueError):
        Bay("", ((0, 0), (1, 0), (1, 1)))


def test_round_trip(tmp_path: Path, two_bays: list[Bay]) -> None:
    p = tmp_path / "nested" / "bays.json"
    save_bays(two_bays, p, frame_size=(320, 240))
    data = json.loads(p.read_text())
    assert data["frame_size"] == [320, 240]
    assert load_bays(p) == two_bays


def test_load_rejects_duplicates(tmp_path: Path) -> None:
    poly = [[0, 0], [10, 0], [10, 10]]
    p = tmp_path / "b.json"
    p.write_text(json.dumps({"bays": [{"id": "A", "polygon": poly}, {"id": "A", "polygon": poly}]}))
    with pytest.raises(ValueError, match="duplicate"):
        load_bays(p)


def test_load_rejects_empty_and_bad_points(tmp_path: Path) -> None:
    p = tmp_path / "b.json"
    p.write_text(json.dumps({"bays": []}))
    with pytest.raises(ValueError):
        load_bays(p)
    p.write_text(json.dumps({"bays": [{"id": "A", "polygon": [[0, 0], [1], [2, 2]]}]}))
    with pytest.raises(ValueError):
        load_bays(p)


def test_mask_area_and_erosion(two_bays: list[Bay]) -> None:
    m = two_bays[0].mask((240, 320))
    assert m.dtype == np.uint8 and m.shape == (240, 320)
    full = int(np.count_nonzero(m))
    assert abs(full - 101 * 141) < 200  # filled rectangle incl. border
    eroded = int(np.count_nonzero(two_bays[0].mask((240, 320), erode_px=5)))
    assert eroded < full
    masks = build_masks(two_bays, (240, 320))
    assert set(masks) == {"L", "R"}
    assert not np.any(masks["L"] & masks["R"])


def test_centroid(two_bays: list[Bay]) -> None:
    assert two_bays[0].centroid == (90, 130)


def test_draw_bays_colours(asphalt: np.ndarray, two_bays: list[Bay]) -> None:
    out = draw_bays(asphalt, two_bays, {"L": True, "R": False})
    assert out.shape == asphalt.shape
    left = out[100, 60].astype(int)
    right = out[100, 200].astype(int)
    assert left[2] > left[1]   # red-tinted (BGR)
    assert right[1] > right[2]  # green-tinted
    assert not np.array_equal(asphalt, out)
