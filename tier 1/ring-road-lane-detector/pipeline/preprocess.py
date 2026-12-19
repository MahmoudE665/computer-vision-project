"""Frame preprocessing: grayscale -> Gaussian blur -> Canny -> trapezoidal ROI mask.

Every function is pure: it takes arrays/parameters and returns new arrays,
never mutating its inputs. That keeps each stage independently testable and
makes the pipeline easy to audit frame by frame.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

#: 8-bit image (H, W) or (H, W, 3). Typed loosely because OpenCV stubs return generic arrays.
Image = NDArray[Any]
#: OpenCV polygon array of shape (1, N, 2), dtype int32.
Polygon = NDArray[np.int32]

#: Default tuning for dashcam footage. Fractions are relative to frame size so
#: the same config works at any resolution.
DEFAULT_PREPROCESS: dict[str, Any] = {
    "blur_kernel": 5,          # odd Gaussian kernel size (pixels)
    "canny_low": 50,           # Canny hysteresis lower threshold
    "canny_high": 150,         # Canny hysteresis upper threshold
    "roi_top_y": 0.60,         # top edge of the trapezoid (fraction of height)
    "roi_bottom_y": 0.95,      # bottom edge, above the dashboard/bonnet
    "roi_top_width": 0.16,     # width of the trapezoid top (fraction of width)
    "roi_bottom_width": 0.90,  # width of the trapezoid bottom (fraction of width)
}


def to_grayscale(frame: Image) -> Image:
    """Convert a BGR (or already single-channel) frame to 8-bit grayscale."""
    if frame.ndim == 2:
        return frame.copy()
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def gaussian_blur(gray: Image, kernel_size: int = 5) -> Image:
    """Suppress sensor noise before gradient computation.

    Args:
        gray: Single-channel image.
        kernel_size: Odd kernel size; even values are bumped up by one.
    """
    k = max(1, int(kernel_size))
    if k % 2 == 0:
        k += 1
    return cv2.GaussianBlur(gray, (k, k), 0)


def canny_edges(blurred: Image, low: int = 50, high: int = 150) -> Image:
    """Return a binary (0/255) edge map using Canny hysteresis thresholds."""
    if low > high:
        low, high = high, low
    return cv2.Canny(blurred, int(low), int(high))


def roi_vertices(
    height: int,
    width: int,
    top_y: float = 0.60,
    bottom_y: float = 0.95,
    top_width: float = 0.16,
    bottom_width: float = 0.90,
) -> Polygon:
    """Build a symmetric trapezoid centred horizontally on the frame.

    Returns:
        Array of shape (1, 4, 2) in OpenCV polygon order:
        bottom-left, top-left, top-right, bottom-right.
    """
    cx = width / 2.0
    yt, yb = int(round(top_y * height)), int(round(bottom_y * height))
    half_t, half_b = top_width * width / 2.0, bottom_width * width / 2.0
    pts = [
        (cx - half_b, yb),
        (cx - half_t, yt),
        (cx + half_t, yt),
        (cx + half_b, yb),
    ]
    return np.array([[(int(round(x)), int(y)) for x, y in pts]], dtype=np.int32)


def apply_roi_mask(edges: Image, vertices: Polygon) -> Image:
    """Zero every pixel outside the polygon; return a new array."""
    mask = np.zeros_like(edges)
    cv2.fillPoly(mask, list(vertices), 255)
    return cv2.bitwise_and(edges, mask)


def preprocess_frame(
    frame: Image, config: dict[str, Any] | None = None
) -> tuple[Image, Image, Polygon]:
    """Run the full preprocessing chain on one frame.

    Args:
        frame: BGR dashcam frame.
        config: Overrides for :data:`DEFAULT_PREPROCESS`.

    Returns:
        ``(edges, masked_edges, roi_polygon)`` — the full Canny map (kept for
        vehicle-edge analysis), the ROI-masked map used for lane finding, and
        the trapezoid used.
    """
    cfg = {**DEFAULT_PREPROCESS, **(config or {})}
    gray = to_grayscale(frame)
    blurred = gaussian_blur(gray, cfg["blur_kernel"])
    edges = canny_edges(blurred, cfg["canny_low"], cfg["canny_high"])
    h, w = edges.shape[:2]
    poly = roi_vertices(
        h, w, cfg["roi_top_y"], cfg["roi_bottom_y"],
        cfg["roi_top_width"], cfg["roi_bottom_width"],
    )
    return edges, apply_roi_mask(edges, poly), poly
