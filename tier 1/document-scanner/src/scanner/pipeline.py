"""Facade that wires the stages into one scanner, plus batch helpers."""

from __future__ import annotations

import re
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from scanner.edges import EdgeConfig, EdgeDetector
from scanner.enhance import EnhanceMode, Enhancer
from scanner.geometry import CornerConfig, CornerDetector, DetectionMethod, PerspectiveWarper
from scanner.orient import TextOrienter

ImageU8 = NDArray[np.uint8]

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass
class ScanResult:
    """Everything produced while scanning one photo.

    Attributes:
        original: Input photo (BGR).
        corners: ``(4, 2)`` TL/TR/BR/BL corners in original coordinates.
        method: Which detection tier found the corners.
        score: Perimeter edge-support confidence in ``[0, 1]``.
        warped: Rectified colour page.
        enhanced: Final scanned page.
        elapsed_ms: Wall time for the whole pipeline.
        source: File the photo came from, if any.
        rotation: Clockwise rotation (degrees) applied after rectification.
    """

    original: ImageU8
    corners: NDArray[np.float32]
    method: DetectionMethod
    score: float
    warped: ImageU8
    enhanced: ImageU8
    elapsed_ms: float
    source: Path | None = None
    rotation: int = 0


class DocumentScanner:
    """Edge detection -> corner detection -> homography -> enhancement."""

    def __init__(
        self,
        mode: EnhanceMode = EnhanceMode.BW,
        snap_aspect: bool = True,
        auto_orient: bool = True,
        rotate: int = 0,
        edge_config: EdgeConfig | None = None,
        corner_config: CornerConfig | None = None,
    ) -> None:
        """Create a scanner.

        Args:
            mode: Enhancement style for the final page.
            snap_aspect: Snap output to A4 / Letter / ID-1 ratios when close.
            auto_orient: Turn pages whose text lines run vertically by 90 deg.
            rotate: Extra clockwise rotation (0/90/180/270) applied to every
                page, e.g. 180 for photos taken upside down.
            edge_config: Optional edge-stage parameters.
            corner_config: Optional corner-stage parameters.
        """
        self.edges = EdgeDetector(edge_config)
        self.corners = CornerDetector(corner_config)
        self.warper = PerspectiveWarper(snap_aspect=snap_aspect)
        self.enhancer = Enhancer(mode)
        self.orienter = TextOrienter() if auto_orient else None
        if rotate % 90:
            raise ValueError("rotate must be a multiple of 90 degrees")
        self.rotate = rotate % 360

    def scan(self, image: ImageU8, source: Path | None = None) -> ScanResult:
        """Scan one in-memory photo.

        Args:
            image: BGR photo.
            source: Optional path, recorded on the result.

        Returns:
            A :class:`ScanResult`.
        """
        t0 = time.perf_counter()
        edge_map = self.edges.detect(image)
        found = self.corners.detect(edge_map)
        warped = self.warper.warp(image, found.corners)
        rotation = self.rotate
        if self.orienter is not None:
            rotation = (rotation + self.orienter.detect(warped)) % 360
        warped = TextOrienter.rotate(warped, rotation)
        enhanced = self.enhancer.enhance(warped)
        elapsed = (time.perf_counter() - t0) * 1000.0
        return ScanResult(
            original=image,
            corners=found.corners,
            method=found.method,
            score=found.score,
            warped=warped,
            enhanced=enhanced,
            elapsed_ms=elapsed,
            source=source,
            rotation=rotation,
        )

    def scan_file(self, path: str | Path) -> ScanResult:
        """Read a photo from disk (EXIF orientation applied) and scan it.

        Raises:
            FileNotFoundError: If the file cannot be read as an image.
        """
        p = Path(path)
        image = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {p}")
        return self.scan(image, source=p)


def _natural_key(path: Path) -> list[int | str]:
    """Sort key so ``img_2`` comes before ``img_10``."""
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", path.name)]


def iter_images(folder: str | Path) -> Iterator[Path]:
    """Yield image files in ``folder`` in natural sort order (non-recursive)."""
    files = [p for p in Path(folder).iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES]
    yield from sorted(files, key=_natural_key)


def _fit_height(image: ImageU8, height: int) -> ImageU8:
    """Resize to a fixed height, converting grayscale to BGR."""
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    h, w = image.shape[:2]
    new_w = max(1, round(w * height / h))
    interp = cv2.INTER_AREA if height < h else cv2.INTER_CUBIC
    return cv2.resize(image, (new_w, height), interpolation=interp)


def make_preview(result: ScanResult, height: int = 720) -> ImageU8:
    """Side-by-side "before / after" image with the detected quad overlaid.

    Args:
        result: A scan result.
        height: Output height in pixels.

    Returns:
        BGR image: annotated original on the left, scanned page on the right.
    """
    before = result.original.copy()
    h0 = before.shape[0]
    thickness = max(2, h0 // 250)
    quad = result.corners.reshape(-1, 1, 2).astype(np.int32)
    cv2.polylines(before, [quad], True, (60, 220, 60), thickness, cv2.LINE_AA)
    for x, y in result.corners.astype(int):
        cv2.circle(before, (int(x), int(y)), thickness * 4, (40, 40, 255), -1, cv2.LINE_AA)

    left = _fit_height(before, height)
    right = _fit_height(result.enhanced, height)
    gap = np.full((height, 16, 3), 255, dtype=np.uint8)
    canvas = cv2.hconcat([left, gap, right])

    label = f"{result.method.value}  conf={result.score:.2f}  {result.elapsed_ms:.0f} ms"
    if result.rotation:
        label += f"  rot={result.rotation}"
    font_scale = height / 900
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
    cv2.rectangle(canvas, (8, 8), (8 + tw + 16, 8 + th + 18), (30, 30, 30), -1)
    cv2.putText(canvas, label, (16, 8 + th + 8), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 2, cv2.LINE_AA)
    return canvas
