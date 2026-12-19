"""Tests for scoring, item analysis and export."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from grader.analytics import (
    AnswerKey,
    StudentResult,
    item_analysis,
    write_gradebook_csv,
    write_json,
)


def _result(sid: str, responses: list[str], key: AnswerKey, flagged: set[int] = frozenset()) -> StudentResult:
    statuses, correct = [], []
    for i, (r, k) in enumerate(zip(responses, key.answers), start=1):
        if i in flagged:
            statuses.append("multiple")
            correct.append(None)
        else:
            statuses.append("answered" if r else "blank")
            correct.append(r == k)
    return StudentResult(sid, responses, statuses, correct, {q: "test" for q in flagged})


@pytest.fixture
def small_key() -> AnswerKey:
    return AnswerKey(answers=("A", "B", "C"), options="ABCD", title="Toy")


def test_answer_key_load_formats(tmp_path: Path) -> None:
    p = tmp_path / "k.json"
    p.write_text(json.dumps({"answers": {"1": "b", "2": "c"}, "options": "abcd"}))
    key = AnswerKey.load(p)
    assert key.answers == ("B", "C") and key.options == "ABCD"
    with pytest.raises(ValueError):
        AnswerKey(answers=("Z",))


def test_flagged_questions_are_provisional(small_key: AnswerKey) -> None:
    r = _result("s1", ["A", "B|C", "C"], small_key, flagged={2})
    assert r.score == 2 and r.needs_review and r.flagged_questions == [2]
    assert r.percent == pytest.approx(200 / 3)


def test_facility_and_discrimination(small_key: AnswerKey) -> None:
    results = [
        _result("top1", ["A", "B", "C"], small_key),
        _result("top2", ["A", "B", "D"], small_key),
        _result("mid", ["A", "D", "D"], small_key),
        _result("low1", ["A", "C", ""], small_key),
        _result("low2", ["B", "B|D", "D"], small_key, flagged={2}),
    ]
    report = item_analysis(results, small_key, group_frac=0.4)
    items = {it["question"]: it for it in report["items"]}
    assert items[1]["facility_index"] == pytest.approx(0.8)
    # Q2: flagged response excluded -> 2 correct out of 4 valid
    assert items[2]["facility_index"] == pytest.approx(0.5)
    assert items[2]["valid_responses"] == 4 and items[2]["flagged_for_review"] == 1
    assert items[3]["facility_index"] == pytest.approx(0.2) and items[3]["difficulty"] == "hard"
    assert items[3]["blank"] == 1 and items[3]["option_counts"]["D"] == 3
    assert items[3]["most_popular_distractor"] == "D"
    # Top students get Q2 right, bottom do not -> positive discrimination
    assert items[2]["discrimination_index"] > 0
    s = report["summary"]
    assert s["students"] == 5 and s["sheets_needing_review"] == 1 and s["questions_flagged_total"] == 1
    assert s["max_score"] == 3 and s["min_score"] == 0


def test_kr20_is_high_for_consistent_responses() -> None:
    key = AnswerKey(answers=tuple("ABCDABCDAB"), options="ABCD")
    results = []
    for n_right in range(11):  # perfect Guttman pattern
        resp = [key.answers[i] if i < n_right else "D" if key.answers[i] != "D" else "A" for i in range(10)]
        results.append(_result(f"s{n_right}", resp, key))
    kr20 = item_analysis(results, key)["summary"]["kr20_reliability"]
    assert kr20 is not None and kr20 > 0.9


def test_empty_results(small_key: AnswerKey) -> None:
    assert item_analysis([], small_key)["summary"]["students"] == 0


def test_exports(tmp_path: Path, small_key: AnswerKey) -> None:
    results = [_result("s1", ["A", "B", "D"], small_key), _result("s2", ["A", "", "C"], small_key, {3})]
    csv_path = write_gradebook_csv(results, tmp_path / "out" / "gradebook.csv")
    rows = list(csv.DictReader(csv_path.open()))
    assert rows[0]["score"] == "2" and rows[0]["Q3"] == "D"
    assert rows[1]["needs_review"] == "yes" and rows[1]["flagged_questions"] == "3"
    assert rows[1]["blank"] == "1"
    report = item_analysis(results, small_key)
    loaded = json.loads(write_json(report, tmp_path / "r.json").read_text())
    assert np.isclose(loaded["items"][0]["facility_index"], 1.0)
