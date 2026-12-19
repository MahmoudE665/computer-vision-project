"""End-to-end test: generate sheets, grade them with the CLI, evaluate accuracy."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from typer.testing import CliRunner

from generate_mock_sheets import generate_dataset
from main import app

runner = CliRunner()


def test_grade_and_evaluate_end_to_end(tmp_path: Path) -> None:
    info = generate_dataset(tmp_path / "mock", n_students=12, seed=3)
    out, samples = tmp_path / "output", tmp_path / "results"

    res = runner.invoke(app, ["grade", str(info["sheets_dir"]), "--key", str(info["answer_key"]),
                              "--out", str(out), "--samples", str(samples)])
    assert res.exit_code == 0, res.output

    rows = list(csv.DictReader((out / "gradebook.csv").open()))
    assert len(rows) == 12
    report = json.loads((out / "item_analysis.json").read_text())
    assert len(report["items"]) == 20
    assert all(0 <= it["facility_index"] <= 1 for it in report["items"])

    truth = json.loads(Path(info["ground_truth"]).read_text())
    expected_flagged = {sid for sid, t in truth.items() if t["expected_flags"]}
    flagged = {r["student_id"] for r in rows if r["needs_review"] == "yes"}
    assert flagged == expected_flagged
    assert len(list((out / "review").glob("*_review.png"))) == len(expected_flagged)
    assert (samples / "graded_sample.png").exists() and (samples / "flagged_sample.png").exists()

    res = runner.invoke(app, ["evaluate", str(out), "--truth", str(info["ground_truth"]),
                              "--key", str(info["answer_key"])])
    assert res.exit_code == 0, res.output
    metrics = json.loads((out / "evaluation.json").read_text())
    assert metrics["decision_accuracy"] >= 0.99
    assert metrics["flag_recall"] == 1.0 and metrics["flag_precision"] == 1.0
    assert metrics["exact_score_match_rate"] == 1.0


def test_grade_reports_missing_images(tmp_path: Path) -> None:
    (tmp_path / "empty").mkdir()
    key = tmp_path / "k.json"
    key.write_text(json.dumps({"answers": ["A"] * 20}))
    res = runner.invoke(app, ["grade", str(tmp_path / "empty"), "--key", str(key)])
    assert res.exit_code == 1
