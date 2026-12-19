"""Synthetic ring-road dashcam clip generator (day and night) with ground truth.

The scene is rendered with a simple pinhole camera over a flat multi-lane road,
so the true ego-lane centre is known analytically for every frame. Each clip is
written alongside a ``*_truth.json`` file used by ``run_video.py evaluate``.

Scene contents
--------------
* 3-lane carriageway: solid left (median) line, dashed lane dividers, solid right edge.
* Camera drifts laterally (sinusoid) so the lane-departure warning fires.
* Gentle road curvature, moving dashes at ~90 km/h.
* A lead vehicle in the ego lane for part of the clip, plus traffic in the next lane.
* Day: overpass shadows across the road. Night: headlight fall-off, sodium street
  lamps, glare and heavier sensor noise.

Usage::

    python tests/generate_mock_video.py --out-dir data --frames 300
"""

from __future__ import annotations

import json
import math
import os
from typing import Any

import click
import cv2
import numpy as np
from numpy.typing import NDArray

Image = NDArray[Any]

W, H = 960, 540
FPS = 25
HORIZON = int(0.58 * H)
FOCAL = 800.0          # px
CAM_HEIGHT = 1.3       # m
LANE_WIDTH = 3.5       # m
SPEED = 25.0           # m/s (90 km/h)
DASH, GAP = 4.0, 6.0   # m (dash length, gap length)
Y_EVAL = 0.95          # must match DEFAULT_PREPROCESS["roi_bottom_y"]


# --------------------------------------------------------------------------- #
# Camera model
# --------------------------------------------------------------------------- #
def camera_offset(t: float) -> float:
    """Lateral camera position (m, + = right of lane centre) at time t."""
    return 0.62 * math.sin(2 * math.pi * t / 8.0) + 0.08 * math.sin(2 * math.pi * t / 2.3)


def curvature(t: float) -> float:
    """Road curvature coefficient (lateral shift = c * Z^2)."""
    return 0.0006 * math.sin(2 * math.pi * t / 12.0)


def project(x_world: float | NDArray, z: float | NDArray, t: float) -> tuple[Any, Any]:
    """Project a road-plane point (lateral X, distance Z) into image (u, v)."""
    xr = x_world + curvature(t) * np.square(z) - camera_offset(t)
    u = W / 2.0 + FOCAL * xr / z
    v = HORIZON + FOCAL * CAM_HEIGHT / z
    return u, v


def z_for_row(v: float) -> float:
    """Distance on the road plane imaged at row v (v > HORIZON)."""
    return FOCAL * CAM_HEIGHT / (v - HORIZON)


def truth_lane_center(t: float) -> float:
    """Ground-truth ego-lane centre x at the evaluation row."""
    z = z_for_row(Y_EVAL * H)
    u, _ = project(0.0, z, t)
    return float(u)


# --------------------------------------------------------------------------- #
# Drawing helpers
# --------------------------------------------------------------------------- #
def _strip(img: Image, x_world: float, z0: float, z1: float, width_m: float,
           colour: tuple[int, int, int], t: float) -> None:
    """Draw a painted strip on the road between distances z0 < z1 (in place)."""
    zs = np.linspace(z0, z1, 8)
    ul, vl = project(x_world - width_m / 2, zs, t)
    ur, vr = project(x_world + width_m / 2, zs, t)
    pts = np.concatenate([np.stack([ul, vl], 1), np.stack([ur, vr], 1)[::-1]])
    cv2.fillPoly(img, [np.round(pts).astype(np.int32)], colour, cv2.LINE_AA)


def _box(img: Image, x_world: float, z: float, t: float, colour: tuple[int, int, int],
         night: bool) -> None:
    """Draw the rear of a vehicle standing at (x_world, z)."""
    u, v = project(x_world, z, t)
    s = FOCAL / z
    w, h = 1.8 * s, 1.45 * s
    x0, x1, y1, y0 = int(u - w / 2), int(u + w / 2), int(v), int(v - h)
    cv2.rectangle(img, (x0, y0), (x1, y1), colour, -1)
    cv2.rectangle(img, (x0 + int(0.12 * w), y0 + int(0.1 * h)),
                  (x1 - int(0.12 * w), y0 + int(0.42 * h)), (25, 25, 30), -1)        # rear window
    cv2.rectangle(img, (x0, y1 - int(0.22 * h)), (x1, y1), (40, 40, 40), -1)          # bumper
    tl = (40, 40, 255) if night else (30, 30, 200)
    for cx in (x0 + int(0.12 * w), x1 - int(0.12 * w)):
        cv2.rectangle(img, (cx - int(0.08 * w), y0 + int(0.5 * h)),
                      (cx + int(0.08 * w), y0 + int(0.62 * h)), tl, -1)
        if night:
            cv2.circle(img, (cx, y0 + int(0.56 * h)), int(0.12 * w), (60, 60, 255), -1, cv2.LINE_AA)


def _sky(night: bool) -> Image:
    sky = np.zeros((H, W, 3), np.uint8)
    top, bot = ((12, 8, 6), (30, 22, 18)) if night else ((235, 200, 150), (250, 235, 215))
    for c in range(3):
        sky[:HORIZON, :, c] = np.linspace(top[c], bot[c], HORIZON, dtype=np.float32)[:, None]
    ground = (20, 22, 20) if night else (95, 130, 100)
    sky[HORIZON:] = ground
    return sky


def _night_light_map() -> Image:
    """Headlight illumination: bright near the car, falling off with distance."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    depth = np.clip((yy - HORIZON) / (H - HORIZON), 0, 1)
    spread = np.exp(-((xx - W / 2) / (W * (0.25 + 0.45 * depth))) ** 2)
    light = 0.12 + 0.88 * (depth ** 1.8) * spread
    light[: HORIZON] = 1.0
    return np.dstack([(np.clip(light, 0, 1) * 255).astype(np.uint8)] * 3)


_STATIC: dict[str, Any] = {}


def render_frame(i: int, night: bool, rng: np.random.Generator) -> Image:
    """Render frame ``i`` of a clip."""
    key = "night" if night else "day"
    if key not in _STATIC:
        _STATIC[key] = _sky(night)
        _STATIC["light"] = _night_light_map()
    t = i / FPS
    img = _STATIC[key].copy()

    # Road surface (4 lanes wide incl. hard shoulder)
    road_c = (58, 58, 62) if night else (105, 105, 108)
    zs = np.array([4.0, 400.0])
    ul, vl = project(-1.5 * LANE_WIDTH - 0.6, zs, t)
    ur, vr = project(1.5 * LANE_WIDTH + 1.5, zs, t)
    road = np.array([[ul[0], vl[0]], [ul[1], vl[1]], [ur[1], vr[1]], [ur[0], vr[0]]])
    cv2.fillPoly(img, [np.round(road).astype(np.int32)], road_c, cv2.LINE_AA)

    # Overpass shadows (day only) — a classic false-edge source
    if not night:
        for z_sh in ((60 - SPEED * t) % 90 + 5, (105 - SPEED * t) % 90 + 5):
            _strip_shadow = img.copy()
            _strip(_strip_shadow, 0.0, z_sh, z_sh + 6, 20.0, (55, 55, 58), t)
            img = cv2.addWeighted(_strip_shadow, 0.6, img, 0.4, 0)

    paint = (150, 150, 150) if night else (240, 240, 240)  # worn paint, no retro-reflection
    phase = (SPEED * t) % (DASH + GAP)
    # Solid median line (left of ego lane neighbour) and solid right road edge
    _strip(img, -1.5 * LANE_WIDTH, 4.0, 150.0, 0.15, paint, t)
    _strip(img, 1.5 * LANE_WIDTH + 0.6, 4.0, 150.0, 0.15, paint, t)
    # Dashed dividers: ego lane boundaries at ±W/2 (+ the far divider)
    for xw in (-LANE_WIDTH / 2, LANE_WIDTH / 2):
        z = 4.0 - phase
        while z < 150:
            z0, z1 = max(z, 4.0), z + DASH
            if z1 > 4.0:
                _strip(img, xw, z0, z1, 0.15, paint, t)
            z += DASH + GAP

    # Traffic: adjacent-lane car drifting past, lead vehicle in ego lane
    z_adj = 18 + 10 * math.sin(2 * math.pi * t / 9.0)
    _box(img, LANE_WIDTH, z_adj, t, (60, 60, 140), night)
    if 4.0 <= t <= 8.5:
        z_lead = 30 - 3.0 * (t - 4.0)
        _box(img, 0.0, z_lead, t, (150, 120, 90), night)

    if night:
        img = cv2.multiply(img, _STATIC["light"], scale=1 / 255)
        # Sodium street lamps along the ring road + glare
        for k in range(4):
            z_lamp = (40 * k - SPEED * t) % 160 + 8
            u, v = project(-1.5 * LANE_WIDTH - 2.5, z_lamp, t)
            vv = int(v - FOCAL * 8 / z_lamp)
            r = max(2, int(FOCAL * 0.6 / z_lamp))
            # Wide glow rendered at quarter resolution, then upscaled (cheap).
            glow: Image = np.zeros((H // 4, W // 4, 3), np.uint8)
            cv2.circle(glow, (int(u) // 4, vv // 4), max(1, r), (40, 110, 200), -1, cv2.LINE_AA)
            glow = cv2.GaussianBlur(glow, (0, 0), r * 0.4 + 1)
            img = cv2.add(img, cv2.resize(glow, (W, H), interpolation=cv2.INTER_LINEAR))
            cv2.circle(img, (int(u), vv), r, (170, 220, 255), -1, cv2.LINE_AA)
        # Oncoming glare blob near horizon on the left
        glare = np.zeros_like(img)
        cv2.circle(glare, (int(W * 0.3), HORIZON + 6), 18, (230, 230, 255), -1, cv2.LINE_AA)
        img = cv2.add(img, cv2.GaussianBlur(glare, (0, 0), 9))

    # Sensor noise: a small bank of pre-drawn noise fields (fast, still random-looking).
    bank_key = f"noise_{key}"
    if bank_key not in _STATIC:
        sigma = 9.0 if night else 3.0
        _STATIC[bank_key] = [rng.normal(0, sigma, img.shape).astype(np.int16) for _ in range(12)]
    noise = _STATIC[bank_key][int(rng.integers(0, 12))]
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def generate_clip(path: str, night: bool, n_frames: int = 300, seed: int = 0) -> dict[str, Any]:
    """Write an MP4 clip and its ground-truth JSON; return the truth dict."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    writer = cv2.VideoWriter(path, cv2.VideoWriter.fourcc(*"mp4v"), FPS, (W, H))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer for {path}")
    rng = np.random.default_rng(seed)
    for i in range(n_frames):
        writer.write(render_frame(i, night, rng))
    writer.release()
    truth = {
        "clip": os.path.basename(path),
        "condition": "night" if night else "day",
        "fps": FPS, "width": W, "height": H, "frames": n_frames,
        "y_eval": Y_EVAL * H,
        "lane_center_x": [round(truth_lane_center(i / FPS), 2) for i in range(n_frames)],
        "lead_vehicle_frames": [i for i in range(n_frames) if 4.0 <= i / FPS <= 8.5],
    }
    with open(os.path.splitext(path)[0] + "_truth.json", "w", encoding="utf-8") as f:
        json.dump(truth, f)
    return truth


@click.command()
@click.option("--out-dir", default="data", show_default=True, help="Where to write the clips.")
@click.option("--frames", default=300, show_default=True, type=int, help="Frames per clip.")
@click.option("--seed", default=7, show_default=True, type=int, help="Noise RNG seed.")
def main(out_dir: str, frames: int, seed: int) -> None:
    """Generate data/day.mp4 and data/night.mp4 (+ *_truth.json)."""
    for name, night in (("day", False), ("night", True)):
        p = os.path.join(out_dir, f"{name}.mp4")
        generate_clip(p, night, frames, seed)
        click.echo(f"wrote {p} ({frames} frames @ {FPS} fps, {W}x{H})")


if __name__ == "__main__":
    main()
