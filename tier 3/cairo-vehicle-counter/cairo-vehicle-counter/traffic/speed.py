"""Speed from frame-to-frame displacement and a pixel-to-ground calibration matrix."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np


class Calibration:
    """A 3x3 matrix mapping image pixels to metres on the road plane."""

    def __init__(self, matrix: np.ndarray) -> None:
        matrix = np.asarray(matrix, dtype=np.float64)
        if matrix.shape != (3, 3) or abs(np.linalg.det(matrix)) < 1e-12:
            raise ValueError("Calibration matrix must be an invertible 3x3 matrix")
        self.matrix = matrix

    @classmethod
    def from_points(cls, pixels: Sequence, meters: Sequence) -> "Calibration":
        """Fit a homography from four or more pixel/ground point pairs."""
        src = np.asarray(pixels, dtype=np.float64)
        dst = np.asarray(meters, dtype=np.float64)
        if src.shape != dst.shape or len(src) < 4:
            raise ValueError("Need at least four matching pixel and metre points")
        matrix, _ = cv2.findHomography(src, dst)
        if matrix is None:
            raise ValueError("Could not fit a homography: are three points collinear?")
        return cls(matrix)

    @classmethod
    def load(cls, path: str | Path) -> "Calibration":
        """Read JSON holding ``matrix``, or ``pixel_points`` with ``meter_points``."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if "matrix" in data:
            return cls(data["matrix"])
        return cls.from_points(data["pixel_points"], data["meter_points"])

    def to_ground(self, points: Sequence) -> np.ndarray:
        """Convert pixel points (N, 2) to ground coordinates in metres."""
        array = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(array, self.matrix).reshape(-1, 2)


def estimate_speed_kmh(
    samples: Sequence[tuple[int, tuple[float, float]]],
    calibration: Calibration,
    fps: float,
    window: int = 5,
) -> float | None:
    """Median speed over a track.

    Args:
        samples: ``(frame_index, pixel_point)`` pairs in frame order.
        calibration: Pixel-to-ground mapping.
        fps: Frame rate of the video (not the processing rate).
        window: Samples spanned by each displacement, which damps box jitter.

    Returns:
        Speed in km/h, or ``None`` if the track is too short.
    """
    if fps <= 0:
        raise ValueError("fps must be positive")
    if len(samples) <= window:
        return None
    frames = np.array([s[0] for s in samples])
    ground = calibration.to_ground([s[1] for s in samples])
    distances = np.linalg.norm(ground[window:] - ground[:-window], axis=1)
    seconds = (frames[window:] - frames[:-window]) / fps
    return float(np.median(distances / seconds) * 3.6)
