"""Unit tests for pipeline.metrics."""

import math
import os

import pytest

from pipeline.metrics import (
    both_lanes_rate,
    detection_rate,
    format_table,
    jitter,
    locked_rate,
    mean_abs_error,
    plot_comparison,
    summarize_run,
    vehicle_scores,
)


def _rec(i: int, l: bool, r: bool, c: float | None, veh: bool = False) -> dict:
    return {"frame": i, "left_detected": l, "right_detected": r, "lane_center_x": c,
            "raw_center_x": c, "left_x": c, "right_x": c, "warning": "", "vehicle_ahead": veh}


RECS = [_rec(0, True, True, 100.0), _rec(1, True, False, 102.0, True),
        _rec(2, False, False, None), _rec(3, True, True, 101.0, True)]


def test_rates() -> None:
    assert detection_rate(RECS, "left_detected") == 0.75
    assert both_lanes_rate(RECS) == 0.5
    assert locked_rate(RECS) == 0.75
    assert detection_rate([], "x") == 0.0


def test_jitter_ignores_gaps() -> None:
    assert jitter([100.0, 102.0, None, 101.0]) == 2.0
    assert math.isnan(jitter([None, 5.0, None]))


def test_mae_and_vehicle_scores() -> None:
    assert mean_abs_error([1.0, None, 4.0], [2.0, 9.0, 2.0]) == 1.5
    recall, false_rate = vehicle_scores(RECS, [1, 2])
    assert recall == 0.5 and false_rate == 0.5


def test_summarize_and_table() -> None:
    s = summarize_run(RECS, elapsed_s=0.5, truth_center=[100, 100, 100, 100], truth_vehicle_frames=[3])
    assert s["frames"] == 4 and s["fps"] == 8.0
    assert s["center_mae_px"] == pytest.approx(1.0)
    assert s["vehicle_recall"] == 1.0
    table = format_table({"day": s, "night": summarize_run([], 0.0)})
    assert "Both lanes %" in table and "| day" in table and "n/a" in table


def test_plot_comparison_writes_png(tmp_path) -> None:
    s = summarize_run(RECS, 0.5, [100, 100, 100, 100])
    out = plot_comparison((RECS, s), (RECS, s), str(tmp_path / "c.png"), [100, 100, 100, 100])
    assert os.path.getsize(out) > 10_000
