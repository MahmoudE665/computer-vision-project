#!/usr/bin/env python3
"""Generate a synthetic, richly textured "campus" scene and overlapping views of it.

The script paints a wide canvas (sky, clouds, buildings with windows and
signage, a clock tower, trees, brick path, grass) and cuts N overlapping
views from it. Each view gets a small random perspective tilt, its own
exposure gain, sensor noise and vignetting, so the stitcher has to cope with
the same nuisances as handheld photos. Filenames are shuffled so that
alphabetical order is *not* the spatial order, which exercises the
automatic ordering graph.

Usage:
    python tests/generate_mock_panoramas.py --out data/mock --views 4 --overlap 0.4
"""

from __future__ import annotations

import argparse
import json
import logging
import string
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)

SIGNS = ["LIBRARY", "ENGINEERING", "SCIENCE HALL", "ARTS", "STUDENT UNION", "GYM", "LAB 3", "CAFE"]


def _noise(rng: np.random.Generator, h: int, w: int, scale: int) -> np.ndarray:
    """Smooth value noise in [0, 1] at roughly ``scale`` pixel granularity."""
    small = rng.random((max(2, h // scale), max(2, w // scale))).astype(np.float32)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC).clip(0, 1)


def paint_campus_canvas(width: int = 2400, height: int = 800, seed: int = 7) -> np.ndarray:
    """Paint a deterministic, texture-rich campus scene (BGR uint8)."""
    rng = np.random.default_rng(seed)
    img = np.zeros((height, width, 3), np.float32)
    horizon = int(height * 0.62)

    # Sky gradient + soft clouds.
    t = np.linspace(0, 1, horizon, dtype=np.float32)[:, None]
    sky = np.stack([235 - 60 * t, 200 - 50 * t, 150 - 40 * t], axis=-1) * np.ones((1, width, 1), np.float32)
    clouds = (_noise(rng, horizon, width, 60) * 0.6 + _noise(rng, horizon, width, 18) * 0.4)
    clouds = np.clip((clouds - 0.55) * 3.0, 0, 1)[..., None]
    img[:horizon] = sky * (1 - clouds) + 250 * clouds

    # Grass with multi-scale texture.
    gh = height - horizon
    grass = 0.55 * _noise(rng, gh, width, 3) + 0.45 * _noise(rng, gh, width, 12)
    img[horizon:] = np.stack([40 + 50 * grass, 110 + 80 * grass, 50 + 40 * grass], axis=-1)

    canvas = np.clip(img, 0, 255).astype(np.uint8)

    # Brick path across the lawn.
    py0, py1 = horizon + int(gh * 0.45), horizon + int(gh * 0.75)
    cv2.rectangle(canvas, (0, py0), (width, py1), (95, 110, 150), -1)
    brick_h, brick_w = 14, 34
    for r, y in enumerate(range(py0, py1, brick_h)):
        off = (r % 2) * brick_w // 2
        for x in range(-off, width, brick_w):
            shade = int(rng.integers(-18, 18))
            cv2.rectangle(canvas, (x + 1, y + 1), (x + brick_w - 2, y + brick_h - 2),
                          (85 + shade, 100 + shade, 160 + shade), -1)

    # Buildings with window grids, roofs and signage.
    x = 20
    sign_i = 0
    while x < width - 120:
        bw = int(rng.integers(160, 320))
        bh = int(rng.integers(160, 330))
        top = horizon - bh
        base = tuple(int(c) for c in rng.integers(70, 200, 3))
        cv2.rectangle(canvas, (x, top), (x + bw, horizon), base, -1)
        cv2.rectangle(canvas, (x, top), (x + bw, horizon), (40, 40, 40), 2)
        if rng.random() < 0.5:  # pitched roof
            pts = np.array([[x - 8, top], [x + bw // 2, top - int(rng.integers(30, 70))], [x + bw + 8, top]])
            cv2.fillPoly(canvas, [pts], tuple(int(c) for c in rng.integers(30, 110, 3)))
        ww, wh = int(rng.integers(14, 24)), int(rng.integers(18, 30))
        for wy in range(top + 40, horizon - 40, wh + 14):
            for wx in range(x + 12, x + bw - ww - 6, ww + 12):
                lit = rng.random() < 0.35
                color = (120, 210, 245) if lit else (int(rng.integers(60, 110)),) * 3
                cv2.rectangle(canvas, (wx, wy), (wx + ww, wy + wh), color, -1)
                cv2.line(canvas, (wx + ww // 2, wy), (wx + ww // 2, wy + wh), (30, 30, 30), 1)
        door_w = max(20, bw // 6)
        cv2.rectangle(canvas, (x + bw // 2 - door_w // 2, horizon - 46), (x + bw // 2 + door_w // 2, horizon),
                      (30, 45, 70), -1)
        label = SIGNS[sign_i % len(SIGNS)]
        sign_i += 1
        cv2.rectangle(canvas, (x + 8, top + 8), (x + bw - 8, top + 32), (245, 245, 240), -1)
        cv2.putText(canvas, label, (x + 14, top + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 120), 2, cv2.LINE_AA)
        x += bw + int(rng.integers(30, 90))

    # Clock tower landmark near the middle.
    cx = width // 2 + 40
    cv2.rectangle(canvas, (cx - 45, horizon - 420), (cx + 45, horizon), (90, 120, 160), -1)
    cv2.fillPoly(canvas, [np.array([[cx - 55, horizon - 420], [cx, horizon - 500], [cx + 55, horizon - 420]])],
                 (50, 60, 90))
    cv2.circle(canvas, (cx, horizon - 360), 32, (235, 235, 230), -1)
    cv2.circle(canvas, (cx, horizon - 360), 32, (20, 20, 20), 2)
    for k in range(12):
        a = k * np.pi / 6
        p1 = (int(cx + 26 * np.cos(a)), int(horizon - 360 + 26 * np.sin(a)))
        p2 = (int(cx + 30 * np.cos(a)), int(horizon - 360 + 30 * np.sin(a)))
        cv2.line(canvas, p1, p2, (20, 20, 20), 2, cv2.LINE_AA)
    cv2.line(canvas, (cx, horizon - 360), (cx + 14, horizon - 372), (20, 20, 20), 3, cv2.LINE_AA)
    cv2.line(canvas, (cx, horizon - 360), (cx, horizon - 384), (20, 20, 20), 2, cv2.LINE_AA)

    # Trees: textured canopies on trunks.
    for _ in range(int(width / 110)):
        tx = int(rng.integers(0, width))
        ty = horizon + int(rng.integers(5, 30))
        r = int(rng.integers(28, 55))
        cv2.rectangle(canvas, (tx - 6, ty - r), (tx + 6, ty + 10), (30, 50, 80), -1)
        for _ in range(40):
            ox, oy = rng.normal(0, r * 0.45, 2)
            rr = int(rng.integers(6, 16))
            g = int(rng.integers(90, 170))
            cv2.circle(canvas, (int(tx + ox), int(ty - r - 10 + oy)), rr, (40, g, 40 + g // 4), -1, cv2.LINE_AA)

    # Scattered benches / lamp posts / signs on the lawn for extra structure.
    for _ in range(int(width / 60)):
        lx = int(rng.integers(0, width))
        ly = int(rng.integers(horizon + 10, height - 10))
        kind = rng.integers(0, 3)
        if kind == 0:
            cv2.rectangle(canvas, (lx, ly), (lx + 36, ly + 8), (40, 70, 110), -1)
        elif kind == 1:
            cv2.line(canvas, (lx, ly), (lx, ly - 60), (40, 40, 40), 3)
            cv2.circle(canvas, (lx, ly - 62), 6, (150, 230, 250), -1)
        else:
            cv2.circle(canvas, (lx, ly), int(rng.integers(3, 8)), tuple(int(c) for c in rng.integers(60, 230, 3)), -1)
    return canvas


def render_view(
    canvas: np.ndarray,
    x0: int,
    y0: int,
    size: tuple[int, int],
    rng: np.random.Generator,
    jitter: float = 10.0,
    gain: float = 1.0,
    noise_sigma: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Cut one view with a random perspective jitter, exposure gain, noise and vignette.

    Returns ``(view, H)`` where ``H`` maps canvas pixels into the view.
    """
    w, h = size
    src = np.float32([[x0, y0], [x0 + w, y0], [x0 + w, y0 + h], [x0, y0 + h]])
    dst = np.float32([[0, 0], [w, 0], [w, h], [0, h]]) + rng.uniform(-jitter, jitter, (4, 2)).astype(np.float32)
    H = cv2.getPerspectiveTransform(src, dst)
    view = cv2.warpPerspective(canvas, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r2 = ((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2
    vignette = 1.0 - 0.12 * r2
    out = view.astype(np.float32) * gain * vignette[..., None]
    out += rng.normal(0, noise_sigma, out.shape).astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8), H


def generate_mock_set(
    out_dir: Path,
    n_views: int = 4,
    overlap: float = 0.4,
    view_size: tuple[int, int] = (800, 600),
    seed: int = 7,
) -> dict:
    """Write ``n_views`` shuffled overlapping views plus ``ground_truth.json``.

    Returns the ground-truth dictionary (true left-to-right order, offsets, gains).
    """
    if not 2 <= n_views <= 8:
        raise ValueError("n_views should be between 2 and 8")
    if not 0.1 <= overlap <= 0.9:
        raise ValueError("overlap must be in [0.1, 0.9]")
    rng = np.random.default_rng(seed)
    vw, vh = view_size
    step = int(round(vw * (1 - overlap)))
    canvas_w = vw + step * (n_views - 1) + 80
    canvas_h = vh + 120
    canvas = paint_campus_canvas(canvas_w, canvas_h, seed)

    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("campus_view_*.png"):
        old.unlink()
    letters = list(string.ascii_lowercase[:n_views])
    rng.shuffle(letters)  # filename order != spatial order
    truth = {"canvas_size": [canvas_w, canvas_h], "overlap": overlap, "views": []}
    for k in range(n_views):
        x0 = 40 + k * step
        y0 = 60 + int(rng.integers(-15, 16))
        gain = float(rng.uniform(0.85, 1.15))
        view, H = render_view(canvas, x0, y0, view_size, rng, gain=gain)
        name = f"campus_view_{letters[k]}"
        cv2.imwrite(str(out_dir / f"{name}.png"), view)
        truth["views"].append({
            "name": name, "x0": x0, "y0": y0, "gain": round(gain, 4),
            "H_canvas_to_view": np.round(H, 8).tolist(),
        })
    truth["true_order"] = [v["name"] for v in truth["views"]]
    (out_dir / "ground_truth.json").write_text(json.dumps(truth, indent=2))
    ref_dir = out_dir / "reference"  # kept out of the stitcher's (non-recursive) input listing
    ref_dir.mkdir(exist_ok=True)
    cv2.imwrite(str(ref_dir / "source_canvas.png"), canvas)
    logger.info("Wrote %d views to %s (true order: %s)", n_views, out_dir, " -> ".join(truth["true_order"]))
    return truth


def main(argv: list[str] | None = None) -> int:
    """CLI wrapper around :func:`generate_mock_set`."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=Path("data/mock"))
    p.add_argument("--views", type=int, default=4, help="number of views (3-4 recommended)")
    p.add_argument("--overlap", type=float, default=0.4, help="fractional horizontal overlap")
    p.add_argument("--width", type=int, default=800)
    p.add_argument("--height", type=int, default=600)
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    generate_mock_set(args.out, args.views, args.overlap, (args.width, args.height), args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
