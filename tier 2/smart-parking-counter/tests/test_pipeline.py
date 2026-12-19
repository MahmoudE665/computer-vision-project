"""End-to-end test: generate a short synthetic clip and run the full monitor on it."""

from __future__ import annotations

import json
from pathlib import Path

import cv2

import run_monitor
from tests.generate_mock_parking import generate


def test_end_to_end(tmp_path: Path) -> None:
    summary = generate(tmp_path / "v.mp4", tmp_path / "bays.json", tmp_path / "gt.csv",
                       duration=24.0, fps=10, seed=3)
    assert summary["frames"] == 240 and summary["bays"] == 10

    cfg = run_monitor.load_config(Path(run_monitor.ROOT) / "config.yaml")
    cfg["input"].update(video="v.mp4", bays="bays.json", ground_truth="gt.csv", max_frames=None)
    cfg["logging"].update(csv="logs/o.csv", sqlite="logs/o.db")
    cfg["output"].update(results_dir="results", chart="results/chart.png", metrics="results/metrics.json",
                         snapshot_time_s=15.0, annotated_video="results/annotated.mp4")
    res = run_monitor.run(cfg, base=tmp_path)

    assert res.frames == 240
    assert res.evaluated_frames > 200
    assert res.metrics["bay_accuracy"] >= 0.85
    for key in ("snapshot", "chart", "csv", "sqlite", "metrics"):
        assert Path(res.outputs[key]).exists(), key
    assert cv2.imread(res.outputs["snapshot"]) is not None
    assert (tmp_path / "results" / "annotated.mp4").stat().st_size > 0
    metrics = json.loads(Path(res.outputs["metrics"]).read_text())
    assert metrics["pipeline_fps"] > 0


def test_cli_main(tmp_path: Path, capsys: object) -> None:
    generate(tmp_path / "data" / "v.mp4", tmp_path / "config" / "bays.json", tmp_path / "data" / "gt.csv",
             duration=8.0, fps=10, seed=5)
    cfg_text = (Path(run_monitor.ROOT) / "config.yaml").read_text()
    cfg_text = (cfg_text.replace("data/mock_parking.mp4", "data/v.mp4")
                .replace("data/mock_ground_truth.csv", "data/gt.csv")
                .replace("snapshot_time_s: 31.0", "snapshot_time_s: 5.0"))
    (tmp_path / "config.yaml").write_text(cfg_text)
    assert run_monitor.main(["--config", str(tmp_path / "config.yaml"), "--method", "edge"]) == 0
    assert (tmp_path / "results" / "occupancy_chart.png").exists()
