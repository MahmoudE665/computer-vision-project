"""Generate a synthetic, high-contrast desert exposure bracket.

The scene is built in *linear radiance* and then "photographed" five times with
3-stop (+/-3 EV) spacing through a gamma-2.2 camera with read/shot noise and 8-bit
quantisation:

* a blazing sun and bright sky (clips in all but the shortest frames),
* sunlit dunes whose crests and ripples clip in the middle exposure,
* a rock cliff with a deep cave/overhang whose texture is crushed to black,
* a tumbleweed rolling a few pixels between frames (slight object motion).

Outputs (``--out DIR``)::

    DIR/bracket/exp_<i>.png             five frames, shortest to longest
    DIR/bracket/exposures.json          exposure time of every frame (seconds)
    DIR/ground_truth/radiance.npy       true radiance at the middle frame's instant
    DIR/ground_truth/motion_mask.png    pixels covered by the moving object in any frame

Usage::

    python tests/create_synthetic_bracket.py --out data/synthetic
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

EXPOSURE_TIMES: tuple[float, ...] = (1 / 16000, 1 / 2000, 1 / 250, 1 / 30, 1 / 4)  # +/-3 EV AEB
GAMMA = 2.2


def _smooth_noise(rng: np.random.Generator, h: int, w: int, cell: int) -> NDArray[np.float32]:
    """Value noise in [-1, 1] with feature size ``cell`` pixels."""
    small = rng.uniform(-1, 1, (max(2, h // cell + 2), max(2, w // cell + 2))).astype(np.float32)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def _disc(h: int, w: int, cx: float, cy: float, r: float) -> NDArray[np.float32]:
    """Anti-aliased disc coverage in [0, 1]."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    return np.clip(r + 0.5 - dist, 0.0, 1.0)


def build_scene(width: int = 960, height: int = 640, seed: int = 7) -> tuple[NDArray[np.float32], dict]:
    """Static background radiance (H x W x 3) plus parameters for the moving object."""
    rng = np.random.default_rng(seed)
    h, w = height, width
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = xx / w, yy / h
    scene = np.zeros((h, w, 3), np.float32)

    # Sky: deep blue at the zenith to hazy white at the horizon, very bright.
    horizon = 0.42 + 0.03 * np.sin(u * 7.0)
    t = np.clip(v / horizon, 0, 1)[..., None]
    sky = (1 - t) * np.array([0.45, 0.62, 1.0]) * 380 + t * np.array([0.95, 0.93, 0.9]) * 620
    clouds = np.clip(_smooth_noise(rng, h, w, 70) * 0.7 + 0.35 * _smooth_noise(rng, h, w, 18), 0, 1)
    clouds = clouds * np.clip(1.2 - 1.5 * v / 0.42, 0, 1)  # thin cirrus fading towards the horizon
    scene[:] = sky * (1.0 + 0.9 * clouds[..., None]) + (clouds[..., None] * np.array([1.0, 1.0, 1.0]) * 250)

    # Sun with glare halo.
    sun_x, sun_y = 0.80 * w, 0.13 * h
    r = np.sqrt((xx - sun_x) ** 2 + (yy - sun_y) ** 2)
    scene += (np.array([1.0, 0.97, 0.9]) * (6.0e3 * _disc(h, w, sun_x, sun_y, 0.022 * w)
              + 1500.0 * np.exp(-r / (0.03 * w)))[..., None]).astype(np.float32)

    # Dunes: layered sinusoidal ridges, sunlit faces bright, lee sides in shade.
    ground = v > horizon
    ridge_phase = u * 9.0 + 2.5 * np.sin(u * 2.3) + v * 14.0
    slope = np.sin(ridge_phase)
    ripples = 1.0 + 0.10 * np.sin(xx * 0.55 + 6.0 * np.sin(yy * 0.05)) + 0.05 * _smooth_noise(rng, h, w, 6)
    sun_face = np.clip(0.5 + 0.9 * slope, 0.08, 1.15)
    sand = np.array([1.0, 0.76, 0.50]) * (200.0 * sun_face * ripples)[..., None]
    scene = np.where(ground[..., None], sand, scene)

    # Rock cliff on the left with a cave/overhang in deep shadow.
    cliff_edge = 0.36 * w + 0.04 * w * np.sin(v * 9.0) + 0.02 * w * _smooth_noise(rng, h, w, 40)
    cliff = (xx < cliff_edge) & (v > 0.18 + 0.12 * u)
    strata = 1.0 + 0.25 * np.sin(yy * 0.35 + 3 * _smooth_noise(rng, h, w, 30)) + 0.15 * _smooth_noise(rng, h, w, 5)
    rock_lit = np.array([0.78, 0.55, 0.40]) * (120.0 * strata)[..., None]
    scene = np.where(cliff[..., None], rock_lit, scene)

    cave_cx, cave_cy = 0.17 * w, 0.66 * h
    ellipse = ((xx - cave_cx) / (0.15 * w)) ** 2 + ((yy - cave_cy) / (0.24 * h)) ** 2
    cave = cliff & (ellipse < 1.0)
    depth = np.clip(1.0 - ellipse, 0, 1)  # 0 at mouth, 1 deep inside
    bricks = (np.sin(xx * 0.9) > 0.6) | (np.sin(yy * 0.6 + 2 * np.sin(xx * 0.05)) > 0.85)
    cave_texture = (0.7 + 0.6 * strata) * np.where(bricks, 0.4, 1.0)
    cave_rad = np.array([0.62, 0.50, 0.42]) * ((0.06 + 2.4 * (1 - depth) ** 1.6) * cave_texture)[..., None]
    scene = np.where(cave[..., None], cave_rad, scene)

    # Shadow cast by the cliff onto the sand.
    cast = ground & ~cliff & (xx < cliff_edge + 0.10 * w * (v - horizon) / (1 - horizon + 1e-6) + 0.02 * w)
    scene = np.where(cast[..., None], scene * 0.06, scene)

    obj = {"cx": 0.66 * w, "cy": 0.84 * h, "r": 0.032 * w, "radiance": 22.0}
    return scene.astype(np.float32), obj


def draw_object(scene: NDArray[np.float32], obj: dict, dx: float) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Composite the tumbleweed (offset by ``dx`` pixels) onto the scene."""
    h, w = scene.shape[:2]
    cx, cy, r = obj["cx"] + dx, obj["cy"], obj["r"]
    cover = _disc(h, w, cx, cy, r)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    angle = np.arctan2(yy - cy, xx - cx) + dx * 0.05  # it rolls
    rad = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    twigs = 0.55 + 0.45 * np.abs(np.sin(6 * angle)) * (0.6 + 0.4 * np.cos(rad * 0.6))
    color = np.array([0.80, 0.62, 0.42], np.float32) * (obj["radiance"] * twigs)[..., None]
    out = scene * (1 - cover[..., None]) + color * cover[..., None]
    return out.astype(np.float32), cover


def capture(radiance: NDArray[np.float32], exposure: float, rng: np.random.Generator,
            read_noise: float = 0.0008, shot_noise: float = 0.006) -> NDArray[np.uint8]:
    """Simulate a gamma-2.2 camera with noise, clipping and 8-bit quantisation."""
    linear = radiance * exposure
    noisy = linear + rng.normal(0, 1, linear.shape).astype(np.float32) * (
        read_noise + shot_noise * np.sqrt(np.clip(linear, 0, 1)))
    encoded = np.power(np.clip(noisy, 0, 1), 1 / GAMMA)
    return np.clip(np.round(encoded * 255), 0, 255).astype(np.uint8)


def generate(out: Path, width: int = 960, height: int = 640, motion: float = 8.0, seed: int = 7) -> dict:
    """Write the bracket, exposure sidecar and ground truth; return a summary."""
    rng = np.random.default_rng(seed + 1)
    scene, obj = build_scene(width, height, seed)
    bracket_dir, gt_dir = out / "bracket", out / "ground_truth"
    bracket_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)

    n = len(EXPOSURE_TIMES)
    mid = n // 2
    exposures: dict[str, float] = {}
    motion_union = np.zeros((height, width), np.float32)
    for i, t in enumerate(EXPOSURE_TIMES):
        frame_rad, cover = draw_object(scene, obj, dx=(i - mid) * motion)
        motion_union = np.maximum(motion_union, cover)
        image = capture(frame_rad, t, rng)
        name = f"exp_{i}.png"
        cv2.imwrite(str(bracket_dir / name), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        exposures[name] = t
        if i == mid:
            np.save(gt_dir / "radiance.npy", frame_rad)
    (bracket_dir / "exposures.json").write_text(json.dumps(exposures, indent=2))
    mask = cv2.dilate((motion_union > 0.01).astype(np.uint8) * 255, np.ones((5, 5), np.uint8))
    cv2.imwrite(str(gt_dir / "motion_mask.png"), mask)

    lum = scene @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    return {
        "frames": n,
        "size": [width, height],
        "exposure_times": list(EXPOSURE_TIMES),
        "scene_dynamic_range_stops": float(np.log2(lum.max() / lum.min())),
        "motion_px_per_frame": motion,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=Path("data/synthetic"), help="output directory")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=640)
    parser.add_argument("--motion", type=float, default=8.0, help="object motion in pixels per frame")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    summary = generate(args.out, args.width, args.height, args.motion, args.seed)
    print(json.dumps(summary, indent=2))
    print(f"Bracket written to {args.out / 'bracket'}")


if __name__ == "__main__":
    main()
