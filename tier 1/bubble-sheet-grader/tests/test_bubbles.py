"""Tests for bubble detection, fill ratios and ambiguity flagging."""

from __future__ import annotations

import numpy as np
import pytest

from generate_mock_sheets import photograph, render_sheet
from grader.bubbles import DetectionConfig, classify, fill_ratio, read_sheet, snap_to_detected
from grader.layout import DEFAULT_LAYOUT
from grader.rectify import rectify


def _read(marks, rng, strength=1.0):
    return read_sheet(rectify(photograph(render_sheet(marks, rng=rng), rng, strength)).image)


def test_fill_ratio_extremes() -> None:
    binary = np.zeros((50, 50), dtype=np.uint8)
    assert fill_ratio(binary, (25, 25), 10) == 0.0
    binary[:] = 255
    assert fill_ratio(binary, (25, 25), 10) == 1.0


def test_snap_to_detected_respects_tolerance() -> None:
    template = np.array([[10, 10], [100, 100]], dtype=np.float32)
    detected = np.array([[12, 11], [140, 140]], dtype=np.float32)
    centers, matched = snap_to_detected(template, detected, tolerance=5)
    assert matched.tolist() == [True, False]
    np.testing.assert_allclose(centers, [[12, 11], [100, 100]])


@pytest.mark.parametrize(
    "fills, expected",
    [
        ([0.0, 0.98, 0.01, 0.0, 0.0], "answered"),
        ([0.0, 0.0, 0.0, 0.0, 0.0], "blank"),
        ([0.97, 0.0, 0.95, 0.0, 0.0], "multiple"),
        ([0.0, 0.96, 0.0, 0.5, 0.0], "ambiguous"),
        ([0.0, 0.0, 0.45, 0.0, 0.0], "ambiguous"),
    ],
)
def test_classify(fills: list[float], expected: str) -> None:
    _, _, status = classify(fills, "ABCDE", DetectionConfig())
    assert status == expected


def test_config_validation() -> None:
    with pytest.raises(ValueError):
        DetectionConfig(fill_threshold=0.3, partial_threshold=0.5)
    with pytest.raises(ValueError):
        DetectionConfig(block_size=50)


def test_reads_every_answer_on_distorted_sheet(rng: np.random.Generator) -> None:
    answers = rng.integers(0, 5, DEFAULT_LAYOUT.num_questions)
    marks = {q: [(int(o), "full")] for q, o in enumerate(answers)}
    reading = _read(marks, rng, strength=1.3)
    assert reading.detection_rate > 0.95
    assert [q.response for q in reading.questions] == [DEFAULT_LAYOUT.options[o] for o in answers]
    assert reading.flagged_questions == []


def test_multi_partial_and_blank_are_not_silently_graded(rng: np.random.Generator) -> None:
    marks = {q: [(0, "full")] for q in range(DEFAULT_LAYOUT.num_questions)}
    marks[3] = [(1, "full"), (2, "full")]  # double mark
    marks[7] = [(4, "full"), (0, "partial")]  # full mark next to a partial
    marks[11] = [(2, "partial")]  # lone faint mark
    del marks[15]  # blank
    reading = _read(marks, rng)
    by_q = {q.question: q for q in reading.questions}
    assert by_q[4].status == "multiple" and by_q[4].response == "B|C"
    assert by_q[8].status == "ambiguous" and by_q[8].partial == ["A"]
    assert by_q[12].status == "ambiguous"
    assert by_q[16].status == "blank" and not by_q[16].flagged
    assert reading.flagged_questions == [4, 8, 12]
