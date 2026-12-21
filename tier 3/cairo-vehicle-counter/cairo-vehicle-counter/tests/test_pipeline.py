"""Unit and end-to-end tests. None of them needs network access."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from torchvision import models

import main as cli
from tests.generate_mock_traffic import render_crops, render_video
from traffic.bg_subtractor import CentroidTracker, Detection, MotionDetector
from traffic.classifier import CLASS_NAMES, VehicleClassifier, build_model, preprocess
from traffic.counter import LineCounter
from traffic.pipeline import Settings, process_video
from traffic.speed import Calibration, estimate_speed_kmh
from train_classifier import train


@pytest.fixture(scope="module")
def scene(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("scene")
    render_video(root, per_lane=2, seed=3)
    render_crops(root / "crops", per_class=8, seed=4)
    return root


def test_detector_finds_a_new_object() -> None:
    detector = MotionDetector()
    empty = np.full((120, 160, 3), 100, np.uint8)
    for _ in range(20):
        assert detector.detect(empty) == []
    frame = empty.copy()
    frame[30:70, 50:80] = 230
    (box,) = detector.detect(frame)
    assert abs(box.centroid[0] - 65) <= 3 and abs(box.centroid[1] - 50) <= 3


def test_tracker_keeps_ids_and_expires_tracks() -> None:
    tracker = CentroidTracker(max_distance=30, max_missed=2)
    for frame in range(5):
        tracks = tracker.update(
            [Detection(10, 10 * frame, 20, 20), Detection(100, 200 - 10 * frame, 20, 20)], frame
        )
        assert sorted(t.track_id for t in tracks) == [1, 2]
    for frame in range(5, 8):
        tracker.update([], frame)
    assert not tracker.tracks
    assert tracker.update([Detection(0, 0, 5, 5)], 8)[0].track_id == 3


def test_counter_counts_once_and_respects_segment() -> None:
    counter = LineCounter((0, 100), (200, 100))
    assert counter.check(1, (50, 90)) is None
    assert counter.check(1, (50, 100)) is None  # exactly on the line
    assert counter.check(1, (50, 110)) == "forward"
    assert counter.check(1, (50, 90)) is None  # jitter back is ignored
    assert counter.check(2, (60, 120)) is None
    assert counter.check(2, (60, 80)) == "backward"
    counter.check(3, (300, 90))
    assert counter.check(3, (300, 110)) is None  # beyond the end of the segment
    with pytest.raises(ValueError):
        LineCounter((1, 1), (1, 1))


def test_speed_from_calibration_points() -> None:
    calibration = Calibration.from_points(
        [(0, 0), (100, 0), (100, 100), (0, 100)], [(0, 0), (10, 0), (10, 10), (0, 10)]
    )
    samples = [(f, (50.0, 5.0 * f)) for f in range(12)]  # 0.5 m per frame
    assert estimate_speed_kmh(samples, calibration, fps=30) == pytest.approx(54.0, rel=1e-6)
    assert estimate_speed_kmh(samples[:3], calibration, fps=30) is None
    with pytest.raises(ValueError):
        Calibration(np.zeros((3, 3)))


def test_preprocess_shape_and_offline_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    assert preprocess(np.zeros((90, 20, 3), np.uint8)).shape == (3, 112, 112)
    real = models.resnet18

    def offline(weights=None):
        if weights is not None:
            raise OSError("no network")
        return real(weights=None)

    monkeypatch.setattr(models, "resnet18", offline)
    model, loaded = build_model(4)
    assert not loaded and all(p.requires_grad for p in model.parameters())


def test_backbone_is_frozen_when_weights_load(monkeypatch: pytest.MonkeyPatch) -> None:
    real = models.resnet18
    monkeypatch.setattr(models, "resnet18", lambda weights=None: real(weights=None))
    model, loaded = build_model(4)
    assert loaded
    assert [n for n, p in model.named_parameters() if p.requires_grad] == [
        "fc.weight",
        "fc.bias",
    ]


def test_train_and_reload(scene: Path, tmp_path: Path) -> None:
    out = tmp_path / "model.pt"
    meta = train(scene / "crops", out, epochs=1, batch_size=8, pretrained=False)
    assert meta["class_names"] == list(CLASS_NAMES)
    classifier = VehicleClassifier(out)
    label, confidence = classifier.classify([np.zeros((50, 30, 3), np.uint8)])
    assert label in CLASS_NAMES and 0.25 <= confidence <= 1.0
    assert classifier.classify([]) == ("unclassified", 0.0)
    assert torch.load(out, weights_only=True)["pretrained"] is False


def test_end_to_end_counts_and_speeds(scene: Path, tmp_path: Path) -> None:
    summary = cli.main(
        [
            "--video", str(scene / "traffic.mp4"),
            "--calibration", str(scene / "calibration.json"),
            "--ground-truth", str(scene / "ground_truth.json"),
            "--line", "0", "260", "640", "260",
            "--weights", str(_untrained(tmp_path)),
            "--out-dir", str(tmp_path / "out"),
        ]
    )  # fmt: skip
    result = summary["evaluation"]
    assert (result["matched"], result["missed"], result["false_counts"]) == (8, 0, 0)
    assert result["speed_mae_kmh"] < 2.0
    for name in ("traffic_output.png", "class_counts.png", "events.csv", "summary.json"):
        assert (tmp_path / "out" / name).stat().st_size > 0


def test_busy_lanes_do_not_split_long_vehicles(tmp_path: Path) -> None:
    truth = render_video(tmp_path, per_lane=8, seed=42)
    settings = Settings(line=((0, 260), (640, 260)))
    result = process_video(tmp_path / "traffic.mp4", settings=settings)
    assert len(result.events) == len(truth["crossings"])


def test_cli_rejects_missing_weights(scene: Path) -> None:
    with pytest.raises(SystemExit):
        cli.main(["--video", str(scene / "traffic.mp4"), "--weights", "nope.pt"])


def _untrained(folder: Path) -> Path:
    """Save an untrained checkpoint: counting must not depend on the classifier."""
    model, _ = build_model(len(CLASS_NAMES), pretrained=False)
    path = folder / "untrained.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "class_names": list(CLASS_NAMES),
            "input_size": 112,
            "pretrained": False,
        },
        path,
    )
    return path
