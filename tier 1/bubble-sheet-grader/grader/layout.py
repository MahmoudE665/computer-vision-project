"""Canonical geometry of the bubble sheet.

The generator draws sheets from this layout and the grader rectifies every scan
back onto it, so both sides of the pipeline agree on where each bubble lives.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SheetLayout:
    """Pixel geometry of the canonical (rectified) answer sheet.

    Attributes:
        width: Canonical sheet width in pixels.
        height: Canonical sheet height in pixels.
        marker_size: Side length of each solid square corner marker.
        marker_margin: Gap between the sheet edge and each corner marker.
        num_questions: Number of questions on the sheet.
        options: Option letters, in left-to-right bubble order.
        columns: Number of question columns.
        bubble_radius: Radius of each printed bubble.
        option_spacing: Horizontal distance between neighbouring bubbles.
        row_spacing: Vertical distance between question rows.
        grid_top: Y coordinate of the first row of bubbles.
        column_x: X coordinate of the first bubble in each column.
    """

    width: int = 1000
    height: int = 1150
    marker_size: int = 56
    marker_margin: int = 36
    num_questions: int = 20
    options: str = "ABCDE"
    columns: int = 2
    bubble_radius: int = 16
    option_spacing: int = 50
    row_spacing: int = 54
    grid_top: int = 420
    column_x: tuple[int, ...] = (230, 650)

    def __post_init__(self) -> None:
        if len(self.column_x) != self.columns:
            raise ValueError("column_x must have one entry per column")
        if self.num_questions < 1 or len(self.options) < 2:
            raise ValueError("a sheet needs at least one question and two options")

    @property
    def num_options(self) -> int:
        """Number of answer options per question."""
        return len(self.options)

    @property
    def questions_per_column(self) -> int:
        """Number of question rows in each column."""
        return math.ceil(self.num_questions / self.columns)

    def marker_centers(self) -> np.ndarray:
        """Return the canonical marker centres ordered TL, TR, BR, BL (float32, 4x2)."""
        half = self.marker_size / 2
        m = self.marker_margin
        w, h = self.width, self.height
        return np.array(
            [
                [m + half, m + half],
                [w - m - half, m + half],
                [w - m - half, h - m - half],
                [m + half, h - m - half],
            ],
            dtype=np.float32,
        )

    def bubble_center(self, question: int, option: int) -> tuple[int, int]:
        """Return the canonical centre of a bubble.

        Args:
            question: Zero-based question index.
            option: Zero-based option index.
        """
        col, row = divmod(question, self.questions_per_column)
        x = self.column_x[col] + option * self.option_spacing
        y = self.grid_top + row * self.row_spacing
        return x, y

    def bubble_centers(self) -> np.ndarray:
        """Return all canonical bubble centres as an array of shape (Q, O, 2)."""
        centers = np.zeros((self.num_questions, self.num_options, 2), dtype=np.float32)
        for q in range(self.num_questions):
            for o in range(self.num_options):
                centers[q, o] = self.bubble_center(q, o)
        return centers


DEFAULT_LAYOUT = SheetLayout()
