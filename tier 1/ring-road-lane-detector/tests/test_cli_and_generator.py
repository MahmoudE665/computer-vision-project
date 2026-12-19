"""End-to-end tests: synthetic generator + click CLI (process and evaluate)."""

import json
import os

import cv2
import pytest
from click.testing import CliRunner

from run_video import cli
from tests.generate_mock_video import H, W, camera_offset, render_frame, truth_lane_center


def test_truth_is_centred_at_t0() -> None:
    assert camera_offset(0.0) == 0.0
    assert truth_lane_center(0.0) == pytest.approx(W / 2)


def test_generated_clips_and_truth(clip_pair: tuple[str, str]) -> None:
    for path in clip_pair:
        cap = cv2.VideoCapture(path)
        assert cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 40
        ok, frame = cap.read()
        assert ok and frame.shape == (H, W, 3)
        truth = json.load(open(os.path.splitext(path)[0] + "_truth.json"))
        assert len(truth["lane_center_x"]) == 40


def test_night_is_darker_than_day() -> None:
    import numpy as np
    rng = np.random.default_rng(0)
    assert render_frame(10, True, rng).mean() < 0.5 * render_frame(10, False, rng).mean()


def test_cli_process(clip_pair: tuple[str, str], tmp_path) -> None:
    out_vid, out_csv, frames = tmp_path / "a.mp4", tmp_path / "a.csv", tmp_path / "frames"
    res = CliRunner().invoke(cli, ["process", clip_pair[0], "-o", str(out_vid), "--csv", str(out_csv),
                                   "--frames-dir", str(frames), "--every", "20"])
    assert res.exit_code == 0, res.output
    assert "Both lanes %" in res.output
    assert out_vid.exists() and out_csv.exists() and len(list(frames.iterdir())) == 2


def test_cli_evaluate(clip_pair: tuple[str, str], tmp_path) -> None:
    res = CliRunner().invoke(cli, ["evaluate", "--day", clip_pair[0], "--night", clip_pair[1],
                                   "--out-dir", str(tmp_path)])
    assert res.exit_code == 0, res.output
    assert "| day" in res.output and "| night" in res.output
    assert (tmp_path / "day_night_comparison.png").exists()
    summary = json.load(open(tmp_path / "summary.json"))
    assert summary["summaries"]["day"]["both_rate"] > 0.8  # day must be easy


def test_cli_rejects_missing_file() -> None:
    res = CliRunner().invoke(cli, ["process", "nope.mp4"])
    assert res.exit_code != 0
