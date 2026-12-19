"""Automated bubble-sheet exam grader.

Modules:
    layout:    canonical sheet geometry shared by generator and grader
    rectify:   corner-marker detection and homography rectification
    bubbles:   adaptive thresholding, bubble detection and fill-ratio reading
    analytics: scoring, item analysis (facility / discrimination) and export
    annotate:  graded and manual-review overlays
    pipeline:  one-call grading of a sheet image
"""

from grader.analytics import AnswerKey, StudentResult, item_analysis, score_sheet
from grader.bubbles import DetectionConfig, SheetReading, read_sheet
from grader.layout import DEFAULT_LAYOUT, SheetLayout
from grader.rectify import RectificationError, rectify

__all__ = [
    "AnswerKey",
    "DEFAULT_LAYOUT",
    "DetectionConfig",
    "RectificationError",
    "SheetLayout",
    "SheetReading",
    "StudentResult",
    "item_analysis",
    "read_sheet",
    "rectify",
    "score_sheet",
]

__version__ = "1.0.0"
