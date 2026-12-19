"""Loading raw / simulated-Bayer inputs and their optional JSON metadata sidecars."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from isp.bayer import mosaic
from isp.tone import srgb_decode

DEFAULT_META: dict[str, Any] = {
    "black_level": 64,
    "white_level": 4095,
    "pattern": "RGGB",
    "wb_gains": [1.0, 1.0, 1.0],
}


def load_metadata(path: str | Path) -> dict[str, Any]:
    """Load ``<stem>_meta.json`` (or ``<stem>.json``) next to a raw file, if present.

    For a file called ``scene_bayer.npy`` this looks for ``scene_meta.json``,
    ``scene_bayer_meta.json`` and ``scene_bayer.json``.

    Args:
        path: Path of the raw file.

    Returns:
        Metadata dict merged over :data:`DEFAULT_META`.
    """
    p = Path(path)
    stem = p.stem
    candidates = [p.with_name(f"{stem}_meta.json"), p.with_name(f"{stem}.json")]
    if stem.endswith("_bayer"):
        candidates.insert(0, p.with_name(f"{stem[: -len('_bayer')]}_meta.json"))
    meta = dict(DEFAULT_META)
    for c in candidates:
        if c.exists():
            meta.update(json.loads(c.read_text()))
            break
    return meta


def simulate_bayer_from_rgb(
    rgb8: np.ndarray,
    pattern: str = "RGGB",
    black_level: int = 64,
    white_level: int = 4095,
) -> np.ndarray:
    """Turn an ordinary 8-bit sRGB photo into a simulated 12-bit Bayer frame.

    The image is linearised with the inverse sRGB curve, sampled through the CFA and
    quantised onto ``[black_level, white_level]``. No colour cast or cross-talk is added,
    so neutral white-balance gains and a disabled CCM reproduce the input.

    Args:
        rgb8: ``(H, W, 3)`` uint8 sRGB image.
        pattern: Bayer pattern to sample with.
        black_level: Pedestal added to every pixel.
        white_level: Saturation code.

    Returns:
        ``(H, W)`` uint16 raw frame.
    """
    if rgb8.ndim != 3 or rgb8.shape[2] < 3:
        raise ValueError("expected an (H, W, 3) RGB image")
    lin = srgb_decode(rgb8[..., :3].astype(np.float32) / 255.0)
    h, w = lin.shape[:2]
    lin = lin[: h - h % 2, : w - w % 2]
    cfa = mosaic(lin, pattern)
    return np.round(cfa * (white_level - black_level) + black_level).astype(np.uint16)


def load_raw(path: str | Path) -> tuple[np.ndarray, dict[str, Any]]:
    """Load a raw Bayer frame from ``.npy`` or an image file.

    Supported inputs:

    * ``.npy`` — 2-D array of raw sensor codes.
    * 16-bit or 8-bit **single-channel** PNG/TIFF — treated as a CFA mosaic.
      8-bit data is rescaled to the 12-bit range of the default metadata.
    * Any **RGB** image (JPEG/PNG...) — converted with :func:`simulate_bayer_from_rgb`
      and flagged with ``"simulated_from_rgb": True`` in the metadata.

    Args:
        path: File path.

    Returns:
        ``(raw, metadata)`` where ``raw`` is a 2-D array.
    """
    p = Path(path)
    meta = load_metadata(p)
    if p.suffix.lower() == ".npy":
        raw = np.load(p, allow_pickle=False)
        if raw.ndim != 2:
            raise ValueError(f"{p.name}: expected a 2-D Bayer array, got shape {raw.shape}")
        return raw, meta

    with Image.open(p) as im:
        if im.mode in ("RGB", "RGBA", "P", "CMYK", "LA"):
            rgb8 = np.asarray(im.convert("RGB"))
            meta.update(DEFAULT_META)
            meta.update({"simulated_from_rgb": True, "wb_gains": [1.0, 1.0, 1.0], "ccm_enabled": False})
            return simulate_bayer_from_rgb(rgb8, meta["pattern"], meta["black_level"], meta["white_level"]), meta
        arr = np.asarray(im)
    if arr.ndim != 2:
        raise ValueError(f"{p.name}: unsupported image layout {arr.shape}")
    if arr.dtype == np.uint8:
        scale = (meta["white_level"]) / 255.0
        arr = np.round(arr.astype(np.float32) * scale).astype(np.uint16)
    return arr, meta
