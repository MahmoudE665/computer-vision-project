"""MOG2 motion detection, morphological cleanup and centroid tracking."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class Detection:
    """An axis-aligned bounding box around one moving blob."""

    x: int
    y: int
    w: int
    h: int

    @property
    def centroid(self) -> tuple[float, float]:
        """Box centre."""
        return (self.x + self.w / 2, self.y + self.h / 2)

    @property
    def ground_point(self) -> tuple[float, float]:
        """Bottom-centre, the best single estimate of road contact."""
        return (self.x + self.w / 2, float(self.y + self.h))

    def touches_edge(self, width: int, height: int, margin: int = 2) -> bool:
        """Whether the box is probably cut off by the frame border."""
        return (
            self.x <= margin
            or self.y <= margin
            or self.x + self.w >= width - margin
            or self.y + self.h >= height - margin
        )


class MotionDetector:
    """Find moving blobs with MOG2 background subtraction."""

    def __init__(
        self,
        min_area: int = 250,
        history: int = 500,
        var_threshold: float = 32.0,
        kernel_size: int = 5,
        background_ratio: float = 0.6,
    ) -> None:
        self.min_area = min_area
        self.subtractor = cv2.createBackgroundSubtractorMOG2(
            history=history, varThreshold=var_threshold, detectShadows=True
        )
        # OpenCV's default (0.9) lets the paint colour of frequent vehicles count as
        # background in a busy lane, which splits long vehicles into pieces.
        self.subtractor.setBackgroundRatio(background_ratio)
        self.open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.close_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
        )

    def mask(self, frame: np.ndarray) -> np.ndarray:
        """Binary foreground mask with shadows and speckle removed."""
        raw = self.subtractor.apply(frame)
        _, binary = cv2.threshold(raw, 200, 255, cv2.THRESH_BINARY)  # shadows are 127
        opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, self.open_kernel)
        return cv2.morphologyEx(opened, cv2.MORPH_CLOSE, self.close_kernel, iterations=2)

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Update the background model and return boxes for moving objects."""
        contours, _ = cv2.findContours(
            self.mask(frame), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        boxes = [
            Detection(*cv2.boundingRect(c)) for c in contours if cv2.contourArea(c) >= self.min_area
        ]
        return sorted(boxes, key=lambda d: (d.y, d.x))


@dataclass
class Track:
    """One object followed across frames."""

    track_id: int
    detection: Detection
    history: list[tuple[int, Detection]] = field(default_factory=list)
    missed: int = 0

    @property
    def hits(self) -> int:
        """Number of frames in which the object was detected."""
        return len(self.history)

    def predict(self, frame_index: int) -> tuple[float, float]:
        """Constant-velocity estimate of the centroid at ``frame_index``."""
        cx, cy = self.detection.centroid
        if len(self.history) < 2:
            return (cx, cy)
        (f0, d0), (f1, d1) = self.history[-min(5, len(self.history))], self.history[-1]
        steps = (frame_index - f1) / max(f1 - f0, 1)
        return (
            cx + (d1.centroid[0] - d0.centroid[0]) * steps,
            cy + (d1.centroid[1] - d0.centroid[1]) * steps,
        )


class CentroidTracker:
    """Match detections to tracks by predicted centroid distance."""

    def __init__(self, max_distance: float = 50.0, max_missed: int = 8) -> None:
        self.max_distance = max_distance
        self.max_missed = max_missed
        self.tracks: dict[int, Track] = {}
        self._next_id = 1

    def update(self, detections: list[Detection], frame_index: int) -> list[Track]:
        """Advance one frame and return the tracks detected in this frame."""
        ids = list(self.tracks)
        matched_tracks: set[int] = set()
        matched_detections: set[int] = set()
        updated: list[Track] = []

        if ids and detections:
            predicted = np.array([self.tracks[i].predict(frame_index) for i in ids])
            observed = np.array([d.centroid for d in detections])
            cost = np.linalg.norm(predicted[:, None] - observed[None], axis=2)
            gated = np.where(cost <= self.max_distance, cost, 1e6)
            for row, col in zip(*linear_sum_assignment(gated)):
                if cost[row, col] > self.max_distance:
                    continue
                track = self.tracks[ids[row]]
                track.detection, track.missed = detections[col], 0
                track.history.append((frame_index, detections[col]))
                matched_tracks.add(ids[row])
                matched_detections.add(col)
                updated.append(track)

        for track_id in ids:
            if track_id not in matched_tracks:
                self.tracks[track_id].missed += 1
                if self.tracks[track_id].missed > self.max_missed:
                    del self.tracks[track_id]

        for index, detection in enumerate(detections):
            if index not in matched_detections:
                track = Track(self._next_id, detection, [(frame_index, detection)])
                self.tracks[self._next_id] = track
                updated.append(track)
                self._next_id += 1
        return updated
