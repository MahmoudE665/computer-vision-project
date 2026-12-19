"""End-to-end grading of a single sheet image."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2

from grader.analytics import AnswerKey, StudentResult, score_sheet
from grader.bubbles import DetectionConfig, SheetReading, read_sheet
from grader.layout import DEFAULT_LAYOUT, SheetLayout
from grader.rectify import RectifiedSheet, rectify

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


@dataclass
class GradedSheet:
    """Everything produced while grading one image."""

    path: Path
    rectified: RectifiedSheet
    reading: SheetReading
    result: StudentResult


def list_sheet_images(folder: str | Path) -> list[Path]:
    """Return the sheet images in ``folder`` sorted by file name."""
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def grade_image(
    path: str | Path,
    key: AnswerKey,
    layout: SheetLayout = DEFAULT_LAYOUT,
    config: DetectionConfig = DetectionConfig(),
    student_id: str | None = None,
) -> GradedSheet:
    """Rectify, read and score one sheet image.

    Args:
        path: Image file of one student's answer sheet.
        key: Answer key to grade against.
        layout: Canonical sheet layout.
        config: Bubble detection thresholds.
        student_id: Student identifier; defaults to the file stem.

    Raises:
        FileNotFoundError: If the image cannot be read.
        grader.rectify.RectificationError: If the corner markers are missing.
    """
    path = Path(path)
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"could not read image: {path}")
    rectified = rectify(image, layout)
    reading = read_sheet(rectified.image, layout, config)
    result = score_sheet(student_id or path.stem, reading, key)
    return GradedSheet(path=path, rectified=rectified, reading=reading, result=result)
