"""Synthetic parking-lot video generator with ground truth.

Renders a top-down lot (asphalt texture, painted bays, cars with windows and
drop shadows), then warps it through a perspective transform so it looks like a
fixed, angled pole camera. Over the clip:

* cars drive along the aisle, turn and pull into bays, park for a while,
  then back out and leave;
* through-traffic drives the aisle without parking;
* large soft cloud shadows drift across the lot;
* a "tree shadow" patch flickers on and off over two bays (the classic
  false-positive trap for naive background subtraction);
* global brightness wobbles and per-frame sensor noise is added.

It writes three files:

* the video (``.mp4``),
* the bay polygons in image coordinates (``bays.json``, ready for
  :func:`parking.calibration.load_bays`),
* a per-frame ground-truth CSV (``frame_idx, timestamp_s, bay_states``).

Run::

    python tests/generate_mock_parking.py --out data/mock_parking.mp4
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

# Allow ``python tests/generate_mock_parking.py`` from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from parking.logger import encode_states  # noqa: E402

W, H = 640, 480            # output frame size
CW, CH = 640, 520          # canonical top-down canvas
BAY_W, BAY_L = 104, 150    # bay size in canonical px
CAR_W, CAR_L = 62, 118     # car size in canonical px
ROW_TOP_Y = (40, 190)
ROW_BOT_Y = (330, 480)
AISLE_Y = (ROW_TOP_Y[1] + ROW_BOT_Y[0]) // 2
BAY_X0 = 60
N_PER_ROW = 5

# Canonical -> image perspective (far edge narrower, like a camera on a pole).
SRC = np.float32([[0, 0], [CW, 0], [CW, CH], [0, CH]])
DST = np.float32([[95, 28], [545, 28], [632, 472], [8, 472]])
HOMOGRAPHY = cv2.getPerspectiveTransform(SRC, DST)

CAR_COLORS = [
    (40, 40, 200), (200, 80, 30), (235, 235, 235), (30, 30, 30), (150, 150, 155),
    (40, 140, 40), (0, 190, 230), (120, 40, 110), (90, 60, 30), (200, 170, 120),
]


@dataclass
class CanonBay:
    """A bay rectangle in canonical (top-down) coordinates."""

    id: str
    x0: int
    y0: int
    x1: int
    y1: int
    top_row: bool

    @property
    def center(self) -> tuple[float, float]:
        return (self.x0 + self.x1) / 2, (self.y0 + self.y1) / 2

    def contains(self, x: float, y: float) -> bool:
        return self.x0 <= x <= self.x1 and self.y0 <= y <= self.y1

    def image_polygon(self) -> list[list[int]]:
        pts = np.float32([[self.x0, self.y0], [self.x1, self.y0], [self.x1, self.y1], [self.x0, self.y1]])
        img = cv2.perspectiveTransform(pts[None], HOMOGRAPHY)[0]
        return [[int(round(x)), int(round(y))] for x, y in img]


def make_bays() -> list[CanonBay]:
    """Two facing rows of five bays separated by a driving aisle."""
    bays: list[CanonBay] = []
    for row, (y0, y1), top in (("A", ROW_TOP_Y, True), ("B", ROW_BOT_Y, False)):
        for i in range(N_PER_ROW):
            x0 = BAY_X0 + i * BAY_W
            bays.append(CanonBay(f"{row}{i + 1}", x0, y0, x0 + BAY_W, y1, top))
    return bays


def make_background(bays: list[CanonBay], rng: np.random.Generator) -> np.ndarray:
    """Asphalt texture, oil stains and painted bay lines (canonical canvas)."""
    noise = rng.normal(0, 1, (CH // 2, CW // 2)).astype(np.float32)
    noise = cv2.resize(cv2.GaussianBlur(noise, (0, 0), 1.2), (CW, CH))
    base = np.clip(92 + 7 * noise, 0, 255).astype(np.uint8)
    canvas = cv2.merge([base, base, (base * 0.97).astype(np.uint8)])
    for _ in range(14):
        c = (int(rng.integers(0, CW)), int(rng.integers(0, CH)))
        ax = (int(rng.integers(6, 22)), int(rng.integers(4, 14)))
        cv2.ellipse(canvas, c, ax, float(rng.uniform(0, 180)), 0, 360, (70, 70, 72), -1, cv2.LINE_AA)
    canvas = cv2.GaussianBlur(canvas, (3, 3), 0)
    paint = (225, 228, 230)
    for b in bays:
        open_y = b.y1 if b.top_row else b.y0
        closed_y = b.y0 if b.top_row else b.y1
        cv2.line(canvas, (b.x0, closed_y), (b.x1, closed_y), paint, 3, cv2.LINE_AA)
        cv2.line(canvas, (b.x0, b.y0), (b.x0, b.y1), paint, 3, cv2.LINE_AA)
        cv2.line(canvas, (b.x1, b.y0), (b.x1, b.y1), paint, 3, cv2.LINE_AA)
        _ = open_y
    return canvas


def make_car_sprite(color: tuple[int, int, int], rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Draw a top-down car (nose up) and return ``(bgr, mask)``."""
    pad = 4
    h, w = CAR_L + 2 * pad, CAR_W + 2 * pad
    img = np.zeros((h, w, 3), np.uint8)
    mask = np.zeros((h, w), np.uint8)
    body = np.array(color, np.float32)
    dark = tuple(int(v) for v in body * 0.55)
    light = tuple(int(min(255, v * 1.15 + 20)) for v in body)
    glass = (45, 38, 30)
    x0, y0, x1, y1 = pad, pad, w - pad - 1, h - pad - 1
    r = 12
    for m_img, col in ((mask, 255), (img, tuple(int(v) for v in body))):
        cv2.rectangle(m_img, (x0 + r, y0), (x1 - r, y1), col, -1)
        cv2.rectangle(m_img, (x0, y0 + r), (x1, y1 - r), col, -1)
        for cx, cy in ((x0 + r, y0 + r), (x1 - r, y0 + r), (x0 + r, y1 - r), (x1 - r, y1 - r)):
            cv2.circle(m_img, (cx, cy), r, col, -1, cv2.LINE_AA)
    cv2.rectangle(img, (x0 + 2, y0 + 2), (x1 - 2, y1 - 2), dark, 1, cv2.LINE_AA)
    # Windscreen, roof, rear window
    ws = np.array([[x0 + 8, y0 + 34], [x1 - 8, y0 + 34], [x1 - 12, y0 + 50], [x0 + 12, y0 + 50]], np.int32)
    cv2.fillPoly(img, [ws], glass, cv2.LINE_AA)
    cv2.rectangle(img, (x0 + 12, y0 + 52), (x1 - 12, y1 - 32), light, -1)
    cv2.rectangle(img, (x0 + 12, y0 + 52), (x1 - 12, y1 - 32), dark, 1, cv2.LINE_AA)
    rw = np.array([[x0 + 12, y1 - 30], [x1 - 12, y1 - 30], [x1 - 9, y1 - 18], [x0 + 9, y1 - 18]], np.int32)
    cv2.fillPoly(img, [rw], glass, cv2.LINE_AA)
    # Headlights, tail lights, mirrors, bonnet crease
    cv2.rectangle(img, (x0 + 5, y0 + 3), (x0 + 14, y0 + 7), (210, 240, 250), -1)
    cv2.rectangle(img, (x1 - 14, y0 + 3), (x1 - 5, y0 + 7), (210, 240, 250), -1)
    cv2.rectangle(img, (x0 + 5, y1 - 6), (x0 + 14, y1 - 3), (30, 30, 200), -1)
    cv2.rectangle(img, (x1 - 14, y1 - 6), (x1 - 5, y1 - 3), (30, 30, 200), -1)
    cv2.line(img, (w // 2, y0 + 8), (w // 2, y0 + 30), dark, 1, cv2.LINE_AA)
    for mx in (x0 - 3, x1 - 1):
        cv2.rectangle(img, (mx, y0 + 38), (mx + 4, y0 + 44), dark, -1)
        cv2.rectangle(mask, (mx, y0 + 38), (mx + 4, y0 + 44), 255, -1)
    _ = rng
    return img, mask


@dataclass
class Trip:
    """One car's visit: arrive along the aisle, park in ``bay``, leave."""

    bay: CanonBay | None        # None = through-traffic, never parks
    t_arrive: float             # time the car starts entering the frame
    t_leave: float              # time the car starts backing out
    sprite: tuple[np.ndarray, np.ndarray]
    from_left: bool

    AISLE_SPEED = 220.0  # px/s
    PULL_TIME = 1.2      # s

    def pose(self, t: float) -> tuple[float, float, bool] | None:
        """Return ``(cx, cy, vertical)`` in canonical px, or ``None`` if off-screen."""
        if self.bay is None:
            x = -CAR_L + (t - self.t_arrive) * self.AISLE_SPEED
            if not self.from_left:
                x = CW + CAR_L - (t - self.t_arrive) * self.AISLE_SPEED
            if t < self.t_arrive or x < -CAR_L or x > CW + CAR_L:
                return None
            return x, AISLE_Y, False
        bx, by = self.bay.center
        start_x = -CAR_L
        drive_t = (bx - start_x) / self.AISLE_SPEED
        t_turn = self.t_arrive + drive_t
        t_parked = t_turn + self.PULL_TIME
        t_out = self.t_leave + self.PULL_TIME
        if t < self.t_arrive:
            return None
        if t < t_turn:
            return start_x + (t - self.t_arrive) * self.AISLE_SPEED, AISLE_Y, False
        if t < t_parked:
            a = (t - t_turn) / self.PULL_TIME
            a = a * a * (3 - 2 * a)
            return bx, AISLE_Y + a * (by - AISLE_Y), True
        if t < self.t_leave:
            return bx, by, True
        if t < t_out:
            a = (t - self.t_leave) / self.PULL_TIME
            a = a * a * (3 - 2 * a)
            return bx, by + a * (AISLE_Y - by), True
        x = bx + (t - t_out) * self.AISLE_SPEED
        return (x, AISLE_Y, False) if x < CW + CAR_L else None


def plan_trips(bays: list[CanonBay], duration: float, rng: np.random.Generator, empty_start: float) -> list[Trip]:
    """Random but non-overlapping parking sessions per bay, plus through-traffic."""
    trips: list[Trip] = []
    for bay in bays:
        t = empty_start + rng.uniform(0.0, 18.0)
        while t < duration:
            dwell = rng.uniform(9.0, 26.0)
            color = CAR_COLORS[int(rng.integers(len(CAR_COLORS)))]
            trips.append(Trip(bay, t, t + dwell, make_car_sprite(color, rng), True))
            t += dwell + rng.uniform(5.0, 15.0)
    t = rng.uniform(4.0, 9.0)
    while t < duration:
        color = CAR_COLORS[int(rng.integers(len(CAR_COLORS)))]
        trips.append(Trip(None, t, t, make_car_sprite(color, rng), bool(rng.integers(2))))
        t += rng.uniform(6.0, 14.0)
    return trips


def paste(canvas: np.ndarray, sprite: tuple[np.ndarray, np.ndarray], cx: float, cy: float) -> None:
    """Alpha-paste a sprite (with a soft drop shadow) centred at ``(cx, cy)``."""
    img, mask = sprite
    h, w = mask.shape
    for dx, dy, is_shadow in ((5, 6, True), (0, 0, False)):
        x0, y0 = int(round(cx - w / 2)) + dx, int(round(cy - h / 2)) + dy
        sx0, sy0 = max(0, -x0), max(0, -y0)
        ex, ey = min(w, CW - x0), min(h, CH - y0)
        if ex <= sx0 or ey <= sy0:
            continue
        roi = canvas[y0 + sy0:y0 + ey, x0 + sx0:x0 + ex]
        m = mask[sy0:ey, sx0:ex] > 0
        if is_shadow:
            roi[m] = (roi[m] * 0.55).astype(np.uint8)
        else:
            roi[m] = img[sy0:ey, sx0:ex][m]


def shadow_map(t: float, flicker_on: bool, clouds: list[tuple[float, float, float, float, float]]) -> np.ndarray:
    """Multiplicative shadow layer (uint8, 255 = no shadow) in image space, built at 1/4 size."""
    qw, qh = W // 4, H // 4
    sm = np.full((qh, qw), 255, np.uint8)
    for x0, y, vx, rx, ry in clouds:
        cx = ((x0 + vx * t) % (W + 2 * rx)) - rx
        cv2.ellipse(sm, (int(cx / 4), int(y / 4)), (int(rx / 4), int(ry / 4)), 0, 0, 360, 150, -1)
    if flicker_on:
        # Dappled tree shadow over bays A4/A5 (top right).
        for ox, oy, r in ((112, 22, 9), (124, 28, 11), (134, 20, 8), (118, 34, 7)):
            cv2.circle(sm, (ox, oy), r, 135, -1)
    sm = cv2.GaussianBlur(sm, (0, 0), 3.0)
    return cv2.resize(sm, (W, H), interpolation=cv2.INTER_LINEAR)


def generate(
    out_video: str | Path,
    out_bays: str | Path,
    out_truth: str | Path,
    duration: float = 60.0,
    fps: int = 15,
    seed: int = 7,
    empty_start: float = 3.0,
) -> dict[str, object]:
    """Render the clip and write video, bay JSON and ground-truth CSV.

    Returns:
        A summary dict (frame count, bay count, parking sessions, paths).
    """
    rng = np.random.default_rng(seed)
    bays = make_bays()
    background = make_background(bays, rng)
    trips = plan_trips(bays, duration, rng, empty_start)
    clouds = [(float(rng.uniform(0, W)), float(rng.uniform(60, H - 60)), float(rng.uniform(18, 35)),
               float(rng.uniform(110, 170)), float(rng.uniform(60, 100))) for _ in range(2)]

    for p in (out_video, out_bays, out_truth):
        Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(out_bays).write_text(json.dumps(
        {"frame_size": [W, H], "bays": [{"id": b.id, "polygon": b.image_polygon()} for b in bays]}, indent=2
    ) + "\n", encoding="utf-8")

    writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer for {out_video}")
    n_frames = int(round(duration * fps))
    flicker_on = False
    with Path(out_truth).open("w", newline="", encoding="utf-8") as f:
        gt = csv.writer(f)
        gt.writerow(["frame_idx", "timestamp_s", "bay_states"])
        for i in range(n_frames):
            t = i / fps
            canvas = background.copy()
            states = {b.id: False for b in bays}
            parked, moving = [], []
            for trip in trips:
                pose = trip.pose(t)
                if pose is None:
                    continue
                cx, cy, vertical = pose
                (parked if trip.bay is not None and vertical else moving).append((trip, cx, cy, vertical))
                if trip.bay is not None and trip.bay.contains(cx, cy):
                    states[trip.bay.id] = True
            for trip, cx, cy, vertical in parked + moving:
                img, mask = trip.sprite
                if not vertical:
                    img, mask = np.ascontiguousarray(np.rot90(img, -1)), np.ascontiguousarray(np.rot90(mask, -1))
                elif trip.bay is not None and not trip.bay.top_row:
                    img, mask = img[::-1].copy(), mask[::-1].copy()
                paste(canvas, (img, mask), cx, cy)
            frame = cv2.warpPerspective(canvas, HOMOGRAPHY, (W, H), flags=cv2.INTER_LINEAR,
                                        borderMode=cv2.BORDER_CONSTANT, borderValue=(60, 75, 60))
            # Tree shadow toggles in bursts: on for a few frames, off for a few.
            if rng.random() < (0.35 if 12 < t % 20 < 18 else 0.04):
                flicker_on = not flicker_on
            sm = shadow_map(t, flicker_on, clouds)
            frame = cv2.multiply(frame, cv2.merge([sm, sm, sm]), scale=1 / 255)
            gain = 1.0 + 0.04 * np.sin(2 * np.pi * t / 7.0) + rng.normal(0, 0.008)
            frame = cv2.convertScaleAbs(frame, alpha=gain, beta=0)
            noise = rng.normal(0, 3.0, frame.shape).astype(np.int16)
            frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            writer.write(frame)
            gt.writerow([i, round(t, 4), encode_states(states)])
    writer.release()
    return {
        "frames": n_frames,
        "fps": fps,
        "bays": len(bays),
        "parking_sessions": sum(1 for tr in trips if tr.bay is not None and tr.t_arrive < duration),
        "video": str(out_video),
        "bays_json": str(out_bays),
        "ground_truth": str(out_truth),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="data/mock_parking.mp4", help="output video path")
    ap.add_argument("--bays", default="config/bays.json", help="output bay polygon JSON")
    ap.add_argument("--truth", default="data/mock_ground_truth.csv", help="output ground-truth CSV")
    ap.add_argument("--duration", type=float, default=60.0, help="clip length in seconds")
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args(argv)
    summary = generate(args.out, args.bays, args.truth, args.duration, args.fps, args.seed)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
