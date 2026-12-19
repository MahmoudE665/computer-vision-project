"""Visual overlays for graded sheets and manual-review sheets."""

from __future__ import annotations

import cv2
import numpy as np

from grader.analytics import AnswerKey, StudentResult
from grader.bubbles import QuestionReading, SheetReading

GREEN = (40, 170, 40)
RED = (30, 30, 230)
YELLOW = (0, 210, 255)
ORANGE = (0, 140, 255)
GRAY = (150, 150, 150)


def _box(img: np.ndarray, center: tuple[int, int], radius: int, color: tuple[int, int, int], t: int = 3) -> None:
    pad = radius + 5
    cx, cy = center
    cv2.rectangle(img, (cx - pad, cy - pad), (cx + pad, cy + pad), color, t)


def _label(img: np.ndarray, text: str, org: tuple[int, int], color: tuple[int, int, int], scale: float = 0.55) -> None:
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 4, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def _header(img: np.ndarray, lines: list[tuple[str, tuple[int, int, int]]]) -> None:
    y = 290
    for text, color in lines:
        _label(img, text, (110, y), color, 0.62)
        y += 28


def _bubble(q: QuestionReading, option: str):
    return next(b for b in q.bubbles if b.option == option)


def annotate_graded(gray: np.ndarray, reading: SheetReading, result: StudentResult, key: AnswerKey) -> np.ndarray:
    """Draw green (correct), red (wrong) and orange (needs review) boxes.

    When a student's answer is wrong or blank, the key's bubble gets a thin green
    outline so the right answer is visible at a glance.
    """
    img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for q, answer, correct in zip(reading.questions, key.answers, result.correct):
        key_bubble = _bubble(q, answer)
        if correct is None:
            for opt in q.marked + q.partial:
                _box(img, _bubble(q, opt).center, q.bubbles[0].radius, ORANGE)
            last = q.bubbles[-1]
            _label(img, "REVIEW", (last.center[0] + 26, last.center[1] + 6), ORANGE, 0.5)
            continue
        if q.status == "answered":
            chosen = _bubble(q, q.marked[0])
            _box(img, chosen.center, chosen.radius, GREEN if correct else RED)
        if not correct:
            _box(img, key_bubble.center, key_bubble.radius, GREEN, 1)
    status = "PROVISIONAL - needs review" if result.needs_review else "final"
    _header(img, [
        (f"{result.student_id}: {result.score}/{result.max_score} ({result.percent:.0f}%)", (20, 20, 20)),
        (f"status: {status}", ORANGE if result.needs_review else GREEN),
    ])
    return img


def annotate_review(gray: np.ndarray, reading: SheetReading, result: StudentResult) -> np.ndarray:
    """Highlight flagged questions for a human marker.

    * Red boxes: fully marked bubbles in a multiple-mark question, or the full
      mark that sits next to a partial one.
    * Yellow boxes: partial, faint or half-erased marks.
    Unflagged questions are dimmed with a gray outline so the eye goes straight
    to the problems.
    """
    img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    notes_y = max(b.center[1] for q in reading.questions for b in q.bubbles) + 70
    for q in reading.questions:
        if not q.flagged:
            continue
        r = q.bubbles[0].radius
        for opt in q.marked:
            _box(img, _bubble(q, opt).center, r, RED)
        for opt in q.partial:
            _box(img, _bubble(q, opt).center, r, YELLOW)
        _label(img, f"Q{q.question}: {q.reason}", (150, notes_y), RED, 0.55)
        notes_y += 26
    _header(img, [
        (f"MANUAL REVIEW - {result.student_id}", RED),
        (f"flagged: {', '.join('Q' + str(n) for n in result.flagged_questions)}", (20, 20, 20)),
        ("red = full mark in conflict   yellow = partial/faint mark", (90, 90, 90)),
    ])
    return img
