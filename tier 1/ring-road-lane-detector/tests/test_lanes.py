"""Unit tests for pipeline.lanes."""

import math

import numpy as np
import pytest

from pipeline.lanes import (
    departure_warning,
    detect_segments,
    ema_line,
    fit_lane_line,
    initial_state,
    lane_offset,
    process_frame,
    segment_slope,
    separate_segments,
    update_state,
    vehicle_edge_density,
    x_at,
)


def test_segment_slope() -> None:
    assert segment_slope((0, 0, 10, 10)) == 1.0
    assert segment_slope((0, 10, 10, 0)) == -1.0
    assert math.isinf(segment_slope((5, 0, 5, 10)))


def test_separate_segments_by_slope_and_side() -> None:
    segs = [
        (100, 500, 300, 350),   # left lane: negative slope, left half
        (860, 500, 660, 350),   # right lane: positive slope, right half
        (100, 400, 400, 402),   # near-horizontal -> rejected
        (700, 500, 900, 350),   # negative slope but right half -> rejected
        (480, 300, 480, 500),   # vertical -> rejected
    ]
    left, right = separate_segments(segs, 960)
    assert left == [segs[0]] and right == [segs[1]]


def test_fit_lane_line_recovers_exact_line() -> None:
    # x = -2*y + 1200 sampled by two segments
    segs = [(1200 - 2 * 500, 500, 1200 - 2 * 450, 450), (1200 - 2 * 400, 400, 1200 - 2 * 350, 350)]
    m, b = fit_lane_line(segs)
    assert m == pytest.approx(-2.0, abs=1e-6) and b == pytest.approx(1200.0, abs=1e-4)
    assert fit_lane_line([]) is None
    assert fit_lane_line([(0, 100, 50, 100)]) is None  # no vertical extent


def test_ema_line_behaviour() -> None:
    assert ema_line(None, (1.0, 2.0), 0.3) == (1.0, 2.0)
    assert ema_line((1.0, 2.0), None, 0.3) == (1.0, 2.0)
    m, b = ema_line((0.0, 0.0), (10.0, 20.0), 0.25)
    assert (m, b) == pytest.approx((2.5, 5.0))


def test_update_state_drops_lane_after_misses() -> None:
    s = update_state(initial_state(), (1.0, 0.0), (2.0, 0.0), 0.5, max_missed=2)
    for _ in range(3):
        s = update_state(s, None, (2.0, 0.0), 0.5, max_missed=2)
    assert s["left"] is None and s["left_miss"] == 3
    assert s["right"] == (2.0, 0.0) and s["right_miss"] == 0


def test_lane_offset_sign_and_warning() -> None:
    left, right = (0.0, 200.0), (0.0, 700.0)   # vertical lines, centre 450
    center, off, ratio = lane_offset(left, right, 500, 960)
    assert center == 450 and off == 30 and ratio == pytest.approx(30 / 500)
    assert departure_warning(0.2, 0.15) == "DRIFTING RIGHT"
    assert departure_warning(-0.2, 0.15) == "DRIFTING LEFT"
    assert departure_warning(0.05, 0.15) == ""


def test_vehicle_edge_density_prefers_vertical_structure() -> None:
    poly = np.array([[(100, 200), (100, 100), (300, 100), (300, 200)]], np.int32)
    horiz = np.zeros((300, 400), np.uint8)
    horiz[150, 100:300] = 255
    vert = np.zeros((300, 400), np.uint8)
    vert[110:190, 150] = 255
    vert[110:190, 250] = 255
    d_h, _ = vehicle_edge_density(horiz, poly)
    d_v, bbox = vehicle_edge_density(vert, poly)
    assert d_h == 0.0 and d_v > 0.005
    assert bbox == (150, 110, 250, 189)
    # Lookup above the polygon finds structure that rises above the road patch
    tall = np.zeros((300, 400), np.uint8)
    tall[40:95, 200] = 255
    assert vehicle_edge_density(tall, poly)[0] == 0.0
    assert vehicle_edge_density(tall, poly, lookup_px=70)[0] > 0.0


def test_detect_segments_on_blank_is_empty() -> None:
    assert detect_segments(np.zeros((100, 100), np.uint8)) == []


def test_process_frame_detects_both_lanes(road_image: np.ndarray) -> None:
    annotated, state, rec = process_frame(road_image, initial_state(), 7)
    assert rec["left_detected"] and rec["right_detected"]
    assert rec["frame"] == 7 and annotated.shape == road_image.shape
    assert abs(rec["offset_px"]) < 15 and rec["warning"] == ""
    assert state["left"][0] < 0 < state["right"][0]  # x = m*y + b: left leans in
    assert x_at(state["left"], 513) == pytest.approx(120, abs=10)


def test_process_frame_warns_when_shifted(road_image: np.ndarray) -> None:
    shifted = np.roll(road_image, -60, axis=1)  # lanes move left => car sits right of centre
    shifted[:, -60:] = 70
    _, _, rec = process_frame(shifted, initial_state(), config={"departure_threshold": 0.05},
                              annotate=False)
    assert rec["offset_px"] == pytest.approx(60, abs=12)
    assert rec["warning"] == "DRIFTING RIGHT"
