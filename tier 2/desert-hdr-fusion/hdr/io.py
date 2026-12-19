"""Loading exposure brackets and their exposure times.

Exposure times are resolved in this order:

1. explicit values passed on the command line (``--times 1/1000,1/250,...``),
2. an ``exposures.json`` file next to the frames (``{"file.png": 0.004, ...}``),
3. the ``ExposureTime`` EXIF tag of each file (typical for camera JPEGs).
"""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
EXIF_EXPOSURE_TIME = 0x829A  # 33434
EXIF_IFD = 0x8769


def parse_time(value: str | float) -> float:
    """Parse an exposure time such as ``"1/250"``, ``"0.004"`` or ``2``."""
    if isinstance(value, (int, float)):
        t = float(value)
    else:
        text = value.strip().lower().removesuffix("s").strip()
        t = float(Fraction(text))
    if t <= 0:
        raise ValueError(f"exposure time must be positive, got {value!r}")
    return t


def parse_times(spec: str) -> list[float]:
    """Parse a comma-separated list of exposure times."""
    return [parse_time(part) for part in spec.split(",") if part.strip()]


def read_exif_exposure(path: Path) -> float | None:
    """Return the EXIF ``ExposureTime`` in seconds, or ``None`` if absent."""
    try:
        with Image.open(path) as im:
            exif = im.getexif()
            value = exif.get(EXIF_EXPOSURE_TIME) or exif.get_ifd(EXIF_IFD).get(EXIF_EXPOSURE_TIME)
    except (OSError, AttributeError):
        return None
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def list_images(inputs: Sequence[Path]) -> list[Path]:
    """Expand directories into their image files; keep explicit files as given."""
    paths: list[Path] = []
    for item in inputs:
        item = Path(item)
        if item.is_dir():
            paths.extend(sorted(p for p in item.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES))
        else:
            paths.append(item)
    return paths


def resolve_exposure_times(paths: Sequence[Path], times: Sequence[float] | None = None) -> list[float]:
    """Find an exposure time for every path (CLI > exposures.json > EXIF)."""
    if times:
        if len(times) != len(paths):
            raise ValueError(f"got {len(times)} exposure times for {len(paths)} images")
        return [float(t) for t in times]

    resolved: list[float] = []
    sidecars: dict[Path, dict[str, float]] = {}
    for path in paths:
        sidecar = path.parent / "exposures.json"
        if sidecar.exists():
            if sidecar not in sidecars:
                sidecars[sidecar] = json.loads(sidecar.read_text())
            entry = sidecars[sidecar].get(path.name)
            if entry is not None:
                resolved.append(parse_time(entry))
                continue
        exif_time = read_exif_exposure(path)
        if exif_time is None:
            raise ValueError(
                f"no exposure time for {path.name}: pass --times, add exposures.json, "
                "or use files with EXIF ExposureTime"
            )
        resolved.append(exif_time)
    return resolved


def load_rgb(path: Path) -> NDArray[np.uint8]:
    """Read an image as 8-bit RGB (16-bit inputs are scaled down)."""
    data = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if data is None:
        raise FileNotFoundError(f"could not read image {path}")
    if data.dtype == np.uint16:
        data = (data / 257.0).round().astype(np.uint8)
    if data.ndim == 2:
        data = cv2.cvtColor(data, cv2.COLOR_GRAY2BGR)
    if data.shape[2] == 4:
        data = data[:, :, :3]
    return cv2.cvtColor(data, cv2.COLOR_BGR2RGB)


def load_bracket(
    inputs: Sequence[Path], times: Sequence[float] | None = None
) -> tuple[list[NDArray[np.uint8]], list[float], list[Path]]:
    """Load a bracket and return frames sorted from shortest to longest exposure."""
    paths = list_images(inputs)
    if not 2 <= len(paths) <= 9:
        raise ValueError(f"expected 3-5 bracketed frames (2-9 accepted), found {len(paths)}")
    exposure_times = resolve_exposure_times(paths, times)
    order = np.argsort(exposure_times, kind="stable")
    images = [load_rgb(paths[i]) for i in order]
    shape = images[0].shape
    for i, img in zip(order, images):
        if img.shape != shape:
            raise ValueError(f"{paths[i].name} has shape {img.shape}, expected {shape}")
    return images, [exposure_times[i] for i in order], [paths[i] for i in order]


def save_rgb(path: Path, image: NDArray[np.uint8]) -> None:
    """Write an 8-bit RGB image (format from the file suffix)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
        raise OSError(f"failed to write {path}")


def save_hdr(path: Path, hdr: NDArray[np.float32]) -> None:
    """Write a float radiance map as Radiance ``.hdr`` (RGBE)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), cv2.cvtColor(hdr.astype(np.float32), cv2.COLOR_RGB2BGR)):
        raise OSError(f"failed to write {path}")


def format_time(t: float) -> str:
    """Human-friendly shutter speed, e.g. ``1/250 s`` or ``0.5 s``."""
    if t < 1.0:
        return f"1/{round(1.0 / t)} s"
    return f"{t:g} s"
