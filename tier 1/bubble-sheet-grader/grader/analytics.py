"""Scoring against an answer key, item analysis and report export.

Item analysis follows classical test theory:

* **Facility index** ``p`` - proportion of valid responses that are correct
  (high = easy). Flagged responses are excluded until a human resolves them.
* **Discrimination index** ``D`` - facility in the top 27% of students minus
  facility in the bottom 27%, ranked by total score.
* **Corrected point-biserial** - correlation between getting the item right and
  the student's score on the *other* items.
* **KR-20** - internal-consistency reliability of the whole test.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from grader.bubbles import SheetReading


@dataclass(frozen=True)
class AnswerKey:
    """Correct answers for an exam.

    Attributes:
        answers: Correct option letter per question, in question order.
        options: Valid option letters.
        title: Optional exam title for reports.
    """

    answers: tuple[str, ...]
    options: str = "ABCDE"
    title: str = "Exam"

    def __post_init__(self) -> None:
        bad = [a for a in self.answers if a not in self.options]
        if bad:
            raise ValueError(f"answer key contains letters not in {self.options!r}: {bad}")

    @property
    def num_questions(self) -> int:
        """Number of questions in the key."""
        return len(self.answers)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AnswerKey:
        """Build a key from ``{"answers": [...], "options": "ABCDE", "title": ...}``."""
        answers = data["answers"]
        if isinstance(answers, dict):  # also accept {"1": "B", "2": "D", ...}
            answers = [answers[str(i)] for i in range(1, len(answers) + 1)]
        return cls(
            answers=tuple(str(a).upper() for a in answers),
            options=str(data.get("options", "ABCDE")).upper(),
            title=str(data.get("title", "Exam")),
        )

    @classmethod
    def load(cls, path: str | Path) -> AnswerKey:
        """Load an answer key from a JSON file."""
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass
class StudentResult:
    """Score and per-question outcome for one student sheet.

    ``correct[i]`` is True/False for machine-graded questions and None for
    questions held back for manual review.
    """

    student_id: str
    responses: list[str]
    statuses: list[str]
    correct: list[bool | None]
    review_reasons: dict[int, str]

    @property
    def score(self) -> int:
        """Number of machine-confirmed correct answers (provisional if flagged)."""
        return sum(1 for c in self.correct if c)

    @property
    def max_score(self) -> int:
        """Maximum possible score."""
        return len(self.correct)

    @property
    def percent(self) -> float:
        """Score as a percentage of the maximum."""
        return 100.0 * self.score / self.max_score if self.max_score else 0.0

    @property
    def flagged_questions(self) -> list[int]:
        """1-based question numbers awaiting manual review."""
        return [i + 1 for i, c in enumerate(self.correct) if c is None]

    @property
    def needs_review(self) -> bool:
        """True when any question on this sheet is flagged."""
        return bool(self.flagged_questions)

    @property
    def blank_count(self) -> int:
        """Number of questions left blank."""
        return sum(1 for s in self.statuses if s == "blank")


def score_sheet(student_id: str, reading: SheetReading, key: AnswerKey) -> StudentResult:
    """Compare a sheet reading with the answer key.

    Flagged questions are neither marked right nor wrong: they are set to None
    so the score is explicitly provisional instead of silently wrong.
    """
    if len(reading.questions) != key.num_questions:
        raise ValueError(
            f"sheet has {len(reading.questions)} questions but key has {key.num_questions}"
        )
    correct: list[bool | None] = []
    reasons: dict[int, str] = {}
    for q, answer in zip(reading.questions, key.answers):
        if q.flagged:
            correct.append(None)
            reasons[q.question] = q.reason
        else:
            correct.append(q.status == "answered" and q.response == answer)
    return StudentResult(
        student_id=student_id,
        responses=[q.response for q in reading.questions],
        statuses=[q.status for q in reading.questions],
        correct=correct,
        review_reasons=reasons,
    )


def _difficulty_label(p: float | None) -> str:
    if p is None:
        return "n/a"
    if p >= 0.8:
        return "easy"
    if p <= 0.3:
        return "hard"
    return "moderate"


def item_analysis(
    results: list[StudentResult], key: AnswerKey, group_frac: float = 0.27
) -> dict[str, Any]:
    """Compute test-level summary statistics and per-question item statistics.

    Args:
        results: Scored student sheets.
        key: The answer key.
        group_frac: Fraction of students in the upper/lower discrimination groups.

    Returns:
        A JSON-serialisable report with ``summary`` and ``items`` sections.
    """
    n_students, k = len(results), key.num_questions
    if n_students == 0:
        return {"summary": {"students": 0}, "items": []}

    # matrix[s, i] = 1 correct, 0 wrong/blank, nan flagged
    matrix = np.array(
        [[np.nan if c is None else float(c) for c in r.correct] for r in results], dtype=float
    )
    totals = np.nan_to_num(matrix).sum(axis=1)
    order = np.argsort(-totals, kind="stable")
    n_group = max(1, int(round(group_frac * n_students)))
    upper, lower = order[:n_group], order[-n_group:]

    items: list[dict[str, Any]] = []
    for i in range(k):
        col = matrix[:, i]
        valid = ~np.isnan(col)
        n_valid = int(valid.sum())
        p = float(col[valid].mean()) if n_valid else None

        def group_p(idx: np.ndarray) -> float | None:
            vals = col[idx][~np.isnan(col[idx])]
            return float(vals.mean()) if len(vals) else None

        pu, pl = group_p(upper), group_p(lower)
        disc = None if pu is None or pl is None else round(pu - pl, 3)

        rest = totals - np.nan_to_num(col)
        pbis = None
        if n_valid > 2 and np.std(col[valid]) > 0 and np.std(rest[valid]) > 0:
            pbis = round(float(np.corrcoef(col[valid], rest[valid])[0, 1]), 3)

        counts = {opt: 0 for opt in key.options}
        blanks = flagged = 0
        for r in results:
            status, resp = r.statuses[i], r.responses[i]
            if status in ("multiple", "ambiguous"):
                flagged += 1
            elif status == "blank":
                blanks += 1
            else:
                counts[resp] += 1
        distractors = {o: c for o, c in counts.items() if o != key.answers[i]}
        top_distractor = max(distractors, key=lambda o: distractors[o]) if distractors else None

        notes: list[str] = []
        if disc is not None and disc < 0:
            notes.append("negative discrimination - check the key")
        elif disc is not None and disc < 0.2:
            notes.append("low discrimination")
        if p is not None and p <= 0.3:
            notes.append("very hard")
        unused = [o for o, c in distractors.items() if c == 0]
        if unused:
            notes.append(f"non-functioning distractor(s): {', '.join(unused)}")

        items.append(
            {
                "question": i + 1,
                "key": key.answers[i],
                "facility_index": None if p is None else round(p, 3),
                "difficulty": _difficulty_label(p),
                "discrimination_index": disc,
                "point_biserial": pbis,
                "valid_responses": n_valid,
                "option_counts": counts,
                "most_popular_distractor": top_distractor if top_distractor and distractors[top_distractor] else None,
                "blank": blanks,
                "flagged_for_review": flagged,
                "notes": notes,
            }
        )

    # KR-20 with flagged responses treated as 0 (provisional)
    filled = np.nan_to_num(matrix)
    pq = filled.mean(axis=0) * (1 - filled.mean(axis=0))
    var_total = totals.var(ddof=0)
    kr20 = float(k / (k - 1) * (1 - pq.sum() / var_total)) if k > 1 and var_total > 0 else None

    facilities = [it["facility_index"] for it in items if it["facility_index"] is not None]
    summary = {
        "title": key.title,
        "students": n_students,
        "questions": k,
        "mean_score": round(float(totals.mean()), 2),
        "median_score": round(float(np.median(totals)), 2),
        "std_score": round(float(totals.std(ddof=0)), 2),
        "min_score": int(totals.min()),
        "max_score": int(totals.max()),
        "mean_percent": round(float(100 * totals.mean() / k), 1),
        "kr20_reliability": None if kr20 is None else round(kr20, 3),
        "mean_facility": round(float(np.mean(facilities)), 3) if facilities else None,
        "sheets_needing_review": sum(r.needs_review for r in results),
        "questions_flagged_total": int(np.isnan(matrix).sum()),
        "hardest_questions": [it["question"] for it in sorted(
            (it for it in items if it["facility_index"] is not None),
            key=lambda it: it["facility_index"])[:3]],
        "easiest_questions": [it["question"] for it in sorted(
            (it for it in items if it["facility_index"] is not None),
            key=lambda it: -it["facility_index"])[:3]],
        "difficulty_breakdown": {
            label: sum(1 for it in items if it["difficulty"] == label)
            for label in ("easy", "moderate", "hard")
        },
    }
    return {"summary": summary, "items": items}


def write_gradebook_csv(results: list[StudentResult], path: str | Path) -> Path:
    """Write one row per student with score, review status and raw responses."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    k = max((r.max_score for r in results), default=0)
    header = [
        "student_id", "score", "max_score", "percent", "blank",
        "needs_review", "flagged_questions",
    ] + [f"Q{i}" for i in range(1, k + 1)]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        for r in results:
            writer.writerow(
                [r.student_id, r.score, r.max_score, f"{r.percent:.1f}", r.blank_count,
                 "yes" if r.needs_review else "no",
                 ";".join(str(q) for q in r.flagged_questions)]
                + r.responses
            )
    return path


def write_json(data: Any, path: str | Path) -> Path:
    """Write ``data`` as pretty-printed UTF-8 JSON, creating parent folders."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return path
