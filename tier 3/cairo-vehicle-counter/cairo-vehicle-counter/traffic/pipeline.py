"""Connect detection, tracking, classification, counting and speed estimation."""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch

from traffic.bg_subtractor import CentroidTracker, MotionDetector, Track
from traffic.classifier import VehicleClassifier
from traffic.counter import LineCounter, Point
from traffic.speed import Calibration, estimate_speed_kmh

SEED = 42
MAX_CROPS = 7


def set_seed(seed: int = SEED) -> None:
    """Seed every random number generator used here."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    cv2.setRNGSeed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


@dataclass
class Event:
    """One counted vehicle."""

    frame: int
    track_id: int
    label: str
    confidence: float
    direction: str
    speed_kmh: float | None
    x: float
    y: float


@dataclass
class Result:
    """Outcome of processing one video."""

    events: list[Event] = field(default_factory=list)
    totals: dict[str, int] = field(default_factory=dict)
    frames: int = 0
    video_fps: float = 0.0
    processing_fps: float = 0.0
    width: int = 0
    height: int = 0
    snapshot: np.ndarray | None = None


@dataclass
class Settings:
    """Tunable options. Pixel values depend on the camera's view."""

    line: tuple[Point, Point] | None = None  # default: horizontal mid-frame
    min_area: int = 250
    max_distance: float = 50.0
    max_missed: int = 8
    min_hits: int = 3
    warmup: int = 30
    fps: float | None = None


def annotate(
    frame: np.ndarray,
    tracks: list[Track],
    counter: LineCounter,
    info: dict[int, Event],
) -> np.ndarray:
    """Draw boxes, the counting line and running tallies."""
    canvas = frame.copy()
    start = tuple(int(v) for v in counter.start)
    end = tuple(int(v) for v in counter.end)
    cv2.line(canvas, start, end, (0, 255, 255), 2)

    def text(value: str, origin: tuple[int, int], scale: float = 0.45) -> None:
        (w, h), base = cv2.getTextSize(value, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        x, y = origin
        cv2.rectangle(canvas, (x - 2, y - h - 2), (x + w + 2, y + base), (0, 0, 0), -1)
        cv2.putText(canvas, value, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1)

    for track in tracks:
        box, event = track.detection, info.get(track.track_id)
        color = (0, 200, 0) if event else (0, 140, 255)
        cv2.rectangle(canvas, (box.x, box.y), (box.x + box.w, box.y + box.h), color, 2)
        label = f"#{track.track_id}"
        if event:
            label += f" {event.label}"
            if event.speed_kmh is not None:
                label += f" {event.speed_kmh:.0f}km/h"
        text(label, (box.x, max(12, box.y - 5)))
    for row, (name, count) in enumerate(sorted(counter.totals.items())):
        text(f"{name}: {count}", (10, 20 + 18 * row), 0.55)
    return canvas


def process_video(
    video: str | Path,
    calibration: Calibration | None = None,
    classifier: VehicleClassifier | None = None,
    settings: Settings | None = None,
    save_video: str | Path | None = None,
    save_crops: str | Path | None = None,
) -> Result:
    """Run the full pipeline over a video file."""
    settings = settings or Settings()
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video}")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = settings.fps or capture.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        capture.release()
        raise ValueError("The video reports no frame rate; pass --fps")

    line = settings.line or ((0.0, height / 2), (float(width), height / 2))
    detector = MotionDetector(min_area=settings.min_area)
    tracker = CentroidTracker(settings.max_distance, settings.max_missed)
    counter = LineCounter(*line)
    crops: dict[int, list[np.ndarray]] = {}
    info: dict[int, Event] = {}
    result = Result(video_fps=float(fps), width=width, height=height)
    best_score = (-1, -1)
    writer = None
    if save_video:
        Path(save_video).parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(save_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
        )
    if save_crops:
        Path(save_crops).mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        detections = detector.detect(frame)
        tracks = tracker.update(detections, index) if index >= settings.warmup else []

        for track in tracks:
            box = track.detection
            samples = crops.setdefault(track.track_id, [])
            if track.hits % 3 == 0 and not box.touches_edge(width, height):
                samples.append(frame[box.y : box.y + box.h, box.x : box.x + box.w].copy())
                del samples[:-MAX_CROPS]  # keep the most recent views
            direction = counter.check(track.track_id, box.centroid)
            # A track that is too young is likely noise.
            if direction is None or track.hits < settings.min_hits:
                continue
            if not samples:
                samples = [frame[box.y : box.y + box.h, box.x : box.x + box.w].copy()]
            label, confidence = (
                classifier.classify(samples) if classifier else ("unclassified", 0.0)
            )
            counter.add(label, direction)
            event = Event(
                index, track.track_id, label, confidence, direction, None, *box.centroid
            )
            info[track.track_id] = event
            result.events.append(event)
            if save_crops:
                for n, crop in enumerate(samples):
                    cv2.imwrite(str(Path(save_crops) / f"track{track.track_id:04d}_{n}.png"), crop)

        # Refine each counted vehicle's speed while it is fully in view.
        if calibration:
            for track in tracks:
                if track.track_id in info:
                    points = [
                        (f, d.ground_point)
                        for f, d in track.history
                        if not d.touches_edge(width, height)
                    ]
                    speed = estimate_speed_kmh(points, calibration, fps)
                    if speed is not None:
                        info[track.track_id].speed_kmh = speed

        # Keep the frame showing the most counted vehicles, then the latest tallies.
        score = (sum(t.track_id in info for t in tracks), len(result.events))
        if writer or score >= best_score:
            drawn = annotate(frame, tracks, counter, info)
            if score >= best_score:
                best_score, result.snapshot = score, drawn
            if writer:
                writer.write(drawn)
        index += 1

    result.frames = index
    result.processing_fps = index / max(time.perf_counter() - started, 1e-9)
    result.totals = dict(counter.totals)
    capture.release()
    if writer:
        writer.release()
    return result
