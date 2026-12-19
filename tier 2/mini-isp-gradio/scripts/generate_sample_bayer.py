"""Generate bundled simulated-Bayer samples plus a reference JPEG of the same scene.

The scene is rendered procedurally in linear sRGB (colour-checker patches, a zone
plate, a Siemens star, a hue sweep and a grey ramp), passed through a simple camera
model, and written out as:

* ``<name>_bayer.npy``       -- uint16 12-bit CFA frame (black level 64, white 4095)
* ``<name>_bayer.png``       -- the same frame as a 16-bit greyscale PNG
* ``<name>_meta.json``       -- black/white level, pattern, true WB gains, CCM
* ``<name>_reference.jpg``   -- the ideal sRGB rendering (what a perfect ISP would output)

Camera model: optical blur -> channel cross-talk (inverse of the default CCM) ->
illuminant / sensor channel response -> exposure -> Bayer sampling ->
Poisson shot noise + Gaussian read noise -> black-level offset -> 12-bit quantisation.

Usage::

    python scripts/generate_sample_bayer.py            # writes into samples/
    python scripts/generate_sample_bayer.py --out samples --width 640 --height 480
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from isp.bayer import convolve2d, mosaic
from isp.color import DEFAULT_CCM, SENSOR_CROSSTALK
from isp.tone import srgb_decode, srgb_encode, to_uint8

#: Classic 24-patch colour checker, approximate sRGB 8-bit values.
COLOR_CHECKER_SRGB: list[tuple[int, int, int]] = [
    (115, 82, 68),
    (194, 150, 130),
    (98, 122, 157),
    (87, 108, 67),
    (133, 128, 177),
    (103, 189, 170),
    (214, 126, 44),
    (80, 91, 166),
    (193, 90, 99),
    (94, 60, 108),
    (157, 188, 64),
    (224, 163, 46),
    (56, 61, 150),
    (70, 148, 73),
    (175, 54, 60),
    (231, 199, 31),
    (187, 86, 149),
    (8, 133, 161),
    (243, 243, 242),
    (200, 200, 200),
    (160, 160, 160),
    (122, 122, 121),
    (85, 85, 85),
    (52, 52, 52),
]

#: Raw channel response of the sensor under each illuminant (G normalised to 1).
#: The ISP's correct white-balance gains are the reciprocals.
ILLUMINANTS: dict[str, tuple[float, float, float]] = {
    "daylight": (0.52, 1.0, 0.68),
    "tungsten": (0.78, 1.0, 0.38),
}

BLACK_LEVEL = 64
WHITE_LEVEL = 4095
PATTERN = "RGGB"


def _hsv_to_rgb(h: np.ndarray, s: float, v: float) -> np.ndarray:
    i = np.floor(h * 6).astype(int) % 6
    f = h * 6 - np.floor(h * 6)
    p, q, t = v * (1 - s), v * (1 - f * s), v * (1 - (1 - f) * s)
    v_arr = np.full_like(h, v)
    p_arr = np.full_like(h, p)
    table = [
        (v_arr, t, p_arr),
        (q, v_arr, p_arr),
        (p_arr, v_arr, t),
        (p_arr, q, v_arr),
        (t, p_arr, v_arr),
        (v_arr, p_arr, q),
    ]
    out = np.zeros((*h.shape, 3))
    for k, (r, g, b) in enumerate(table):
        m = i == k
        out[m] = np.stack([r[m], g[m], b[m]], axis=-1)
    return out


def render_scene(height: int = 480, width: int = 640, supersample: int = 2) -> np.ndarray:
    """Render the test scene in **linear** sRGB, values in ``[0, 1]``.

    Args:
        height: Output height (even).
        width: Output width (even).
        supersample: Anti-aliasing factor (rendered larger, then box-downsampled).

    Returns:
        ``(height, width, 3)`` float32 linear image.
    """
    s = supersample
    H, W = height * s, width * s
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64) / s  # coordinates in output pixels
    sy, sx = height / 480.0, width / 640.0

    # Background: soft vertical gradient (sRGB-encoded values, linearised at the end).
    t = yy / height
    img = np.stack([0.22 + 0.18 * t, 0.26 + 0.14 * t, 0.32 + 0.06 * t], axis=-1)

    # Colour checker, 4 rows x 6 columns.
    patch, gapp = 46 * sx, 6 * sx
    x0, y0 = 20 * sx, 20 * sy
    img_board = (xx >= x0 - gapp) & (xx < x0 + 6 * (patch + gapp)) & (yy >= y0 - gapp) & (yy < y0 + 4 * (patch + gapp))
    img[img_board] = (0.10, 0.10, 0.10)
    for idx, rgb in enumerate(COLOR_CHECKER_SRGB):
        r, c = divmod(idx, 6)
        px, py = x0 + c * (patch + gapp), y0 + r * (patch + gapp)
        m = (xx >= px) & (xx < px + patch) & (yy >= py) & (yy < py + patch)
        img[m] = np.asarray(rgb) / 255.0

    # Zone plate (top right): frequency rises with radius -> reveals demosaic aliasing.
    cx, cy, rad = 492 * sx, 118 * sy, 100 * min(sx, sy)
    r2 = (xx - cx) ** 2 + (yy - cy) ** 2
    zone = 0.5 + 0.5 * np.cos(np.pi * r2 / (2.4 * rad))
    m = r2 < rad**2
    img[m] = np.repeat((0.1 + 0.8 * zone[m])[:, None], 3, axis=1)

    # Siemens star (bottom right): 36 spokes.
    cx, cy, rad = 540 * sx, 375 * sy, 85 * min(sx, sy)
    ang = np.arctan2(yy - cy, xx - cx)
    rr = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    m = rr < rad
    spokes = (np.sin(18 * ang) > 0).astype(np.float64)
    img[m] = np.stack([0.85 * spokes[m] + 0.08, 0.85 * spokes[m] + 0.08, 0.85 * spokes[m] + 0.08], axis=-1)

    # Overlapping saturated discs (bottom middle).
    for (dx, dy), col in zip(
        [(0, 0), (40, 0), (20, 34)], [(0.92, 0.12, 0.15), (0.15, 0.75, 0.2), (0.15, 0.3, 0.9)], strict=True
    ):
        cx, cy = (330 + dx) * sx, (330 + dy) * sy
        m = (xx - cx) ** 2 + (yy - cy) ** 2 < (42 * min(sx, sy)) ** 2
        img[m] = 0.55 * img[m] + 0.45 * np.asarray(col)

    # Hue sweep and grey ramp (bottom left).
    band = (xx >= 20 * sx) & (xx < 250 * sx)
    m = band & (yy >= 250 * sy) & (yy < 300 * sy)
    img[m] = _hsv_to_rgb((xx[m] - 20 * sx) / (230 * sx), 0.8, 0.9)
    m = band & (yy >= 310 * sy) & (yy < 350 * sy)
    ramp = (xx[m] - 20 * sx) / (230 * sx)
    img[m] = np.repeat((0.03 + 0.94 * ramp)[:, None], 3, axis=1)
    m = band & (yy >= 360 * sy) & (yy < 400 * sy)
    steps = np.floor((xx[m] - 20 * sx) / (230 * sx) * 10) / 9.0
    img[m] = np.repeat((0.04 + 0.92 * steps)[:, None], 3, axis=1)

    # Fine coloured stripes (bottom left) -> classic false-colour stress test.
    m = band & (yy >= 410 * sy) & (yy < 460 * sy)
    stripes = (np.floor(xx[m] / 1.5) % 2).astype(np.float64)
    img[m] = np.stack([0.2 + 0.6 * stripes, 0.2 + 0.6 * stripes, 0.2 + 0.6 * stripes], axis=-1)

    lin = srgb_decode(np.clip(img, 0, 1).astype(np.float32))
    lin = lin.reshape(height, s, width, s, 3).mean(axis=(1, 3))
    return lin.astype(np.float32)


def optical_blur(lin: np.ndarray, sigma: float = 0.6) -> np.ndarray:
    """Approximate the lens + optical low-pass filter with a small Gaussian blur."""
    ax = np.arange(-2, 3, dtype=np.float32)
    g = np.exp(-(ax**2) / (2 * sigma**2))
    k = np.outer(g, g)
    k /= k.sum()
    return np.stack([convolve2d(lin[..., c], k) for c in range(3)], axis=-1)


def simulate_capture(
    lin_scene: np.ndarray,
    illuminant: tuple[float, float, float],
    exposure: float = 0.92,
    full_well_e: float = 9000.0,
    read_noise_dn: float = 2.0,
    seed: int = 0,
) -> np.ndarray:
    """Turn a linear scene into a noisy 12-bit Bayer frame.

    Args:
        lin_scene: ``(H, W, 3)`` linear sRGB scene (already optically blurred).
        illuminant: Raw channel response (R, G, B) of sensor x light source.
        exposure: Fraction of the sensor range a 100% white reaches on green.
        full_well_e: Electrons at saturation (sets shot-noise strength).
        read_noise_dn: Std-dev of additive read noise in digital numbers.
        seed: RNG seed for reproducibility.

    Returns:
        ``(H, W)`` uint16 frame.
    """
    rng = np.random.default_rng(seed)
    cam = np.einsum("hwc,kc->hwk", lin_scene, SENSOR_CROSSTALK.astype(np.float32))
    cam = cam * np.asarray(illuminant, dtype=np.float32) * exposure
    cfa = np.clip(mosaic(cam, PATTERN), 0, 1)
    electrons = rng.poisson(cfa * full_well_e).astype(np.float64)
    dn = electrons / full_well_e * (WHITE_LEVEL - BLACK_LEVEL) + BLACK_LEVEL
    dn += rng.normal(0.0, read_noise_dn, dn.shape)
    return np.clip(np.round(dn), 0, WHITE_LEVEL).astype(np.uint16)


def write_sample(out_dir: Path, name: str, illuminant_name: str, height: int, width: int, seed: int) -> dict[str, Path]:
    """Render, simulate and save one sample set. Returns the written paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    illum = ILLUMINANTS[illuminant_name]
    exposure = 0.92
    scene = optical_blur(render_scene(height, width))
    raw = simulate_capture(scene, illum, exposure=exposure, seed=seed)

    paths = {
        "npy": out_dir / f"{name}_bayer.npy",
        "png": out_dir / f"{name}_bayer.png",
        "meta": out_dir / f"{name}_meta.json",
        "reference": out_dir / f"{name}_reference.jpg",
    }
    np.save(paths["npy"], raw)
    Image.fromarray(raw).save(paths["png"])
    # The reference is the noise-free scene at the exposure the ISP will reproduce:
    # green white reaches `exposure`, and the ISP output is normalised the same way.
    Image.fromarray(to_uint8(srgb_encode(scene * exposure))).save(paths["reference"], quality=95)
    meta = {
        "description": f"Synthetic test chart under '{illuminant_name}' light (generate_sample_bayer.py, seed={seed})",
        "black_level": BLACK_LEVEL,
        "white_level": WHITE_LEVEL,
        "pattern": PATTERN,
        "wb_gains": [round(1.0 / v, 6) for v in illum],
        "ccm": np.round(DEFAULT_CCM, 6).tolist(),
        "exposure": exposure,
        "height": height,
        "width": width,
    }
    paths["meta"].write_text(json.dumps(meta, indent=2))
    return paths


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "samples", help="output directory")
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)
    if args.height % 2 or args.width % 2:
        parser.error("height and width must be even")
    for name, illum in (("chart_daylight", "daylight"), ("chart_tungsten", "tungsten")):
        paths = write_sample(args.out, name, illum, args.height, args.width, args.seed)
        print(
            f"[{name}] "
            + ", ".join(
                str(p.relative_to(args.out.parent) if p.is_relative_to(args.out.parent) else p) for p in paths.values()
            )
        )


if __name__ == "__main__":
    main()
