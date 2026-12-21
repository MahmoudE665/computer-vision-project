"""Generate a synthetic junction video, its ground truth and training crops.

The scene is a flat top-down drawing: there is no perspective, occlusion between
lanes, stop-and-go traffic or night. Results on it only show that the code works.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

WIDTH, HEIGHT, FPS = 640, 480, 30
METERS_PER_PIXEL = 0.08
LINE_Y = 260
LANES = ((170, 1), (260, 1), (380, -1), (470, -1))  # x centre, direction (+1 is down)
SIZES = {"car": (30, 56), "bus": (38, 136), "truck": (38, 100), "motorcycle": (16, 32)}
CLASSES = tuple(sorted(SIZES))
COLORS = ((40, 40, 200), (200, 120, 30), (60, 160, 60), (30, 200, 230), (235, 235, 235))
EMPTY_FRAMES = 60


@dataclass(frozen=True)
class Vehicle:
    """A vehicle moving at constant speed along a lane."""

    label: str
    x: int
    direction: int
    speed: float  # pixels per frame
    start: int
    color: tuple[int, int, int]

    def centre_y(self, frame: int) -> float:
        """Vertical centre at a frame; it starts just outside the image."""
        length = SIZES[self.label][1]
        start_y = -length / 2 if self.direction > 0 else HEIGHT + length / 2
        return start_y + self.direction * self.speed * (frame - self.start)

    def visible(self, frame: int) -> bool:
        """Whether any part is inside the frame."""
        half = SIZES[self.label][1] / 2
        return frame >= self.start and -half < self.centre_y(frame) < HEIGHT + half


def draw_vehicle(
    image: np.ndarray, label: str, x: int, y: float, direction: int, color: tuple
) -> None:
    """Draw one vehicle, centred at (x, y), with a class-specific shape."""
    width, length = SIZES[label]
    left, top = x - width // 2, int(round(y - length / 2))
    right, bottom = left + width, top + length
    glass, dark = (90, 70, 50), (25, 25, 25)

    def box(x0: int, y0: int, x1: int, y1: int, fill: tuple) -> None:
        cv2.rectangle(image, (x0, y0), (x1, y1), fill, -1)

    def from_front(a: int, b: int) -> tuple[int, int]:
        return (bottom - b, bottom - a) if direction > 0 else (top + a, top + b)

    if label == "motorcycle":
        box(x - 3, top, x + 3, bottom, dark)
        cv2.ellipse(image, (x, top + length // 2), (width // 2, 8), 0, 0, 360, color, -1)
        cv2.circle(image, (x, top + length // 2), 4, dark, -1)
        return
    if label == "truck":
        cab0, cab1 = from_front(0, 24)
        box(left + 3, cab0, right - 3, cab1, color)
        win0, win1 = from_front(4, 12)
        box(left + 7, win0, right - 7, win1, glass)
        cargo0, cargo1 = from_front(28, length)
        box(left, cargo0, right, cargo1, (170, 185, 195))
        cv2.rectangle(image, (left, cargo0), (right, cargo1), dark, 2)
        link0, link1 = from_front(24, 28)
        box(x - 4, link0, x + 4, link1, dark)
        return
    cv2.rectangle(image, (left + 2, top), (right - 2, bottom), color, -1)
    cv2.rectangle(image, (left, top + 4), (right, bottom - 4), color, -1)
    if label == "bus":
        for offset in range(12, length - 16, 20):
            box(left + 3, top + offset, left + 9, top + offset + 13, glass)
            box(right - 9, top + offset, right - 3, top + offset + 13, glass)
        for offset in (36, 90):
            box(x - 7, top + offset, x + 7, top + offset + 14, (200, 200, 200))
    else:
        for a, b in ((14, 24), (38, 46)):
            y0, y1 = from_front(a, b)
            box(left + 5, y0, right - 5, y1, glass)


def make_background(rng: np.random.Generator) -> np.ndarray:
    """A junction: main road top to bottom with a side road joining from the right."""
    image = np.full((HEIGHT, WIDTH, 3), (110, 150, 165), np.uint8)
    cv2.rectangle(image, (120, 0), (520, HEIGHT), (95, 95, 95), -1)
    cv2.rectangle(image, (520, 60), (WIDTH, 150), (95, 95, 95), -1)
    cv2.rectangle(image, (312, 0), (328, HEIGHT), (80, 140, 120), -1)
    for x in (215, 425):
        for y in range(0, HEIGHT, 50):
            cv2.line(image, (x, y), (x, y + 24), (220, 220, 220), 2)
    noise = rng.normal(0, 4, image.shape)
    return np.clip(image + noise, 0, 255).astype(np.uint8)


def schedule(rng: np.random.Generator, per_lane: int) -> list[Vehicle]:
    """Plan traffic with one speed per lane, so vehicles never overlap."""
    total = per_lane * len(LANES)
    labels = [CLASSES[i % len(CLASSES)] for i in range(total)]
    rng.shuffle(labels)
    vehicles = []
    for lane, (x, direction) in enumerate(LANES):
        speed = float(rng.uniform(3.5, 6.5))
        frame = EMPTY_FRAMES + int(rng.integers(0, 40))
        for label in labels[lane * per_lane : (lane + 1) * per_lane]:
            color = COLORS[int(rng.integers(len(COLORS)))]
            vehicles.append(Vehicle(label, x, direction, speed, frame, color))
            frame += int((SIZES[label][1] + rng.uniform(70, 150)) / speed)
    return vehicles


def render_video(out_dir: Path, per_lane: int = 8, seed: int = 42) -> dict:
    """Write ``traffic.mp4``, ``ground_truth.json`` and ``calibration.json``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    background = make_background(rng)
    vehicles = schedule(rng, per_lane)
    last = max(
        v.start + int((HEIGHT + SIZES[v.label][1]) / v.speed) + 2 for v in vehicles
    )
    writer = cv2.VideoWriter(
        str(out_dir / "traffic.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT)
    )
    if not writer.isOpened():
        raise RuntimeError("OpenCV could not open an MP4 writer")
    for frame in range(last + 15):
        image = background.copy()
        for v in vehicles:
            if v.visible(frame):
                draw_vehicle(image, v.label, v.x, v.centre_y(frame), v.direction, v.color)
        noisy = image + rng.normal(0, 2, image.shape)  # sensor noise
        writer.write(np.clip(noisy, 0, 255).astype(np.uint8))
    writer.release()

    crossings = []
    for v in vehicles:
        length = SIZES[v.label][1]
        start_y = -length / 2 if v.direction > 0 else HEIGHT + length / 2
        frame = v.start + int(np.ceil(abs(LINE_Y - start_y) / v.speed))
        crossings.append(
            {
                "label": v.label,
                "frame": frame,
                "x": v.x,
                "direction": "forward" if v.direction > 0 else "backward",
                "speed_kmh": v.speed * METERS_PER_PIXEL * FPS * 3.6,
            }
        )
    truth = {"line": [0, LINE_Y, WIDTH, LINE_Y], "crossings": crossings}
    (out_dir / "ground_truth.json").write_text(json.dumps(truth, indent=2))
    matrix = [[METERS_PER_PIXEL, 0, 0], [0, METERS_PER_PIXEL, 0], [0, 0, 1]]
    (out_dir / "calibration.json").write_text(json.dumps({"matrix": matrix}))
    return truth


def render_crops(out_dir: Path, per_class: int = 200, seed: int = 7) -> None:
    """Write jittered, noisy training crops, one folder per class."""
    rng = np.random.default_rng(seed)
    background = make_background(rng)
    for label in CLASSES:
        folder = out_dir / label
        folder.mkdir(parents=True, exist_ok=True)
        width, length = SIZES[label]
        for index in range(per_class):
            image = background.copy()
            x = LANES[int(rng.integers(len(LANES)))][0]
            y = float(rng.uniform(100, HEIGHT - 100))
            color = COLORS[int(rng.integers(len(COLORS)))]
            draw_vehicle(image, label, x, y, int(rng.choice((-1, 1))), color)
            image = np.clip(image + rng.normal(0, 5, image.shape), 0, 255).astype(np.uint8)
            pad = rng.integers(-2, 7, size=4)  # imperfect detector boxes
            crop = image[
                max(0, int(y - length / 2) - pad[0]) : int(y + length / 2) + pad[1],
                max(0, x - width // 2 - pad[2]) : x + width // 2 + pad[3],
            ]
            cv2.imwrite(str(folder / f"{index:04d}.png"), crop)


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/mock")
    parser.add_argument("--per-lane", type=int, default=8)
    parser.add_argument("--crops-per-class", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    out = Path(args.out)
    truth = render_video(out, args.per_lane, args.seed)
    render_crops(out / "crops", args.crops_per_class, args.seed + 1)
    print(f"Wrote video with {len(truth['crossings'])} vehicles and training crops to {out}")


if __name__ == "__main__":
    main()
