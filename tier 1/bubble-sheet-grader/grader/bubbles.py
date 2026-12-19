"""Bubble detection and filled-ratio scoring on a rectified sheet.

Pipeline: adaptive threshold -> bubble contour detection -> snap each canonical
bubble position to its detected contour -> measure the dark-pixel ratio inside
the bubble -> classify each question as answered, blank, multiple or ambiguous.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import cv2
import numpy as np

from grader.layout import DEFAULT_LAYOUT, SheetLayout

Status = Literal["answered", "blank", "multiple", "ambiguous"]
FLAGGED_STATUSES: frozenset[str] = frozenset({"multiple", "ambiguous"})


@dataclass(frozen=True)
class DetectionConfig:
    """Tunable thresholds for bubble reading.

    Attributes:
        fill_threshold: Fill ratio at or above which a bubble counts as marked.
        partial_threshold: Fill ratio at or above which an unmarked bubble is a
            partial/faint mark that a human should look at.
        inner_ratio: Radius of the sampling disc relative to the bubble radius;
            keeps the printed outline out of the measurement.
        block_size: Neighbourhood size for adaptive thresholding (odd, larger
            than a bubble so filled interiors stay foreground).
        threshold_c: Constant subtracted from the local mean in thresholding.
        snap_tolerance: Max distance (in bubble radii) to snap a canonical
            bubble position onto a detected contour.
    """

    fill_threshold: float = 0.75
    partial_threshold: float = 0.20
    inner_ratio: float = 0.7
    block_size: int = 51
    threshold_c: int = 10
    snap_tolerance: float = 0.6

    def __post_init__(self) -> None:
        if not 0 < self.partial_threshold < self.fill_threshold <= 1:
            raise ValueError("need 0 < partial_threshold < fill_threshold <= 1")
        if self.block_size % 2 == 0 or self.block_size < 3:
            raise ValueError("block_size must be an odd integer >= 3")


@dataclass
class Bubble:
    """One measured bubble on the rectified sheet."""

    question: int  # 1-based
    option: str
    center: tuple[int, int]
    radius: int
    fill_ratio: float
    detected: bool  # True if snapped to a detected contour


@dataclass
class QuestionReading:
    """Interpretation of one question's row of bubbles."""

    question: int  # 1-based
    bubbles: list[Bubble]
    marked: list[str]
    partial: list[str]
    status: Status

    @property
    def flagged(self) -> bool:
        """True when the question must go to manual review."""
        return self.status in FLAGGED_STATUSES

    @property
    def response(self) -> str:
        """Machine-readable response: a letter, '' for blank, 'A|C' for multiple, '?' otherwise."""
        if self.status == "answered":
            return self.marked[0]
        if self.status == "blank":
            return ""
        if self.status == "multiple":
            return "|".join(self.marked)
        return "?"

    @property
    def reason(self) -> str:
        """Human-readable explanation for a flag (empty if not flagged)."""
        if self.status == "multiple":
            return f"multiple marks: {', '.join(self.marked)}"
        if self.status == "ambiguous":
            parts = []
            if self.marked:
                parts.append(f"marked {', '.join(self.marked)}")
            parts.append(f"partial/faint {', '.join(self.partial)}")
            return "; ".join(parts)
        return ""


@dataclass
class SheetReading:
    """All question readings for a single sheet."""

    questions: list[QuestionReading]
    binary: np.ndarray = field(repr=False)
    detection_rate: float = 1.0

    @property
    def flagged_questions(self) -> list[int]:
        """1-based numbers of questions that need manual review."""
        return [q.question for q in self.questions if q.flagged]


def binarize(gray: np.ndarray, config: DetectionConfig = DetectionConfig()) -> np.ndarray:
    """Adaptive-threshold a rectified sheet so ink is 255 and paper is 0."""
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    return cv2.adaptiveThreshold(
        blur,
        255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY_INV,
        config.block_size,
        config.threshold_c,
    )


def detect_bubble_contours(binary: np.ndarray, layout: SheetLayout = DEFAULT_LAYOUT) -> np.ndarray:
    """Find roughly circular, bubble-sized contours.

    Returns:
        Array of shape (N, 2) with the centre of each bubble-like contour.
    """
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    diameter = 2 * layout.bubble_radius
    centers: list[tuple[float, float]] = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if not (0.7 * diameter <= w <= 1.45 * diameter and 0.7 * diameter <= h <= 1.45 * diameter):
            continue
        if not 0.7 <= w / h <= 1.4:
            continue
        centers.append((x + w / 2.0, y + h / 2.0))
    return np.array(centers, dtype=np.float32).reshape(-1, 2)


def snap_to_detected(
    template: np.ndarray, detected: np.ndarray, tolerance: float
) -> tuple[np.ndarray, np.ndarray]:
    """Snap template bubble centres to the nearest detected contour centre.

    Args:
        template: Canonical centres, shape (K, 2).
        detected: Detected contour centres, shape (N, 2).
        tolerance: Max snapping distance in pixels.

    Returns:
        (centres, matched) where centres has shape (K, 2) and matched is a bool mask.
    """
    if len(detected) == 0:
        return template.copy(), np.zeros(len(template), dtype=bool)
    dists = np.linalg.norm(template[:, None, :] - detected[None, :, :], axis=2)
    nearest = dists.argmin(axis=1)
    best = dists[np.arange(len(template)), nearest]
    matched = best <= tolerance
    centers = np.where(matched[:, None], detected[nearest], template)
    return centers, matched


def fill_ratio(binary: np.ndarray, center: tuple[float, float], radius: float) -> float:
    """Fraction of ink pixels inside a disc of ``radius`` around ``center``."""
    cx, cy = int(round(center[0])), int(round(center[1]))
    r = int(np.ceil(radius))
    h, w = binary.shape
    x0, x1 = max(cx - r, 0), min(cx + r + 1, w)
    y0, y1 = max(cy - r, 0), min(cy + r + 1, h)
    roi = binary[y0:y1, x0:x1]
    yy, xx = np.ogrid[y0:y1, x0:x1]
    mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius**2
    total = int(mask.sum())
    return float((roi[mask] > 0).sum() / total) if total else 0.0


def classify(fills: list[float], options: str, config: DetectionConfig) -> tuple[list[str], list[str], Status]:
    """Turn a row of fill ratios into marked/partial option lists and a status."""
    marked = [options[i] for i, f in enumerate(fills) if f >= config.fill_threshold]
    partial = [
        options[i] for i, f in enumerate(fills) if config.partial_threshold <= f < config.fill_threshold
    ]
    if len(marked) > 1:
        status: Status = "multiple"
    elif partial:
        status = "ambiguous"  # faint mark, half-erasure or stray stroke
    elif len(marked) == 1:
        status = "answered"
    else:
        status = "blank"
    return marked, partial, status


def read_sheet(
    rectified: np.ndarray,
    layout: SheetLayout = DEFAULT_LAYOUT,
    config: DetectionConfig = DetectionConfig(),
) -> SheetReading:
    """Read every question on a rectified grayscale sheet.

    Args:
        rectified: Grayscale image already warped onto ``layout``.
        layout: Canonical sheet layout.
        config: Detection thresholds.

    Returns:
        A :class:`SheetReading` with one :class:`QuestionReading` per question.
    """
    binary = binarize(rectified, config)
    detected = detect_bubble_contours(binary, layout)
    template = layout.bubble_centers().reshape(-1, 2)
    centers, matched = snap_to_detected(
        template, detected, config.snap_tolerance * layout.bubble_radius
    )
    centers = centers.reshape(layout.num_questions, layout.num_options, 2)
    matched = matched.reshape(layout.num_questions, layout.num_options)
    sample_r = config.inner_ratio * layout.bubble_radius

    questions: list[QuestionReading] = []
    for q in range(layout.num_questions):
        bubbles = [
            Bubble(
                question=q + 1,
                option=layout.options[o],
                center=(int(round(centers[q, o, 0])), int(round(centers[q, o, 1]))),
                radius=layout.bubble_radius,
                fill_ratio=fill_ratio(binary, tuple(centers[q, o]), sample_r),
                detected=bool(matched[q, o]),
            )
            for o in range(layout.num_options)
        ]
        marked, partial, status = classify([b.fill_ratio for b in bubbles], layout.options, config)
        questions.append(QuestionReading(q + 1, bubbles, marked, partial, status))

    return SheetReading(questions=questions, binary=binary, detection_rate=float(matched.mean()))
