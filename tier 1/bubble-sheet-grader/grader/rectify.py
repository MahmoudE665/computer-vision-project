"""Perspective rectification of scanned or photographed sheets.

Four solid square markers printed in the sheet corners are located, ordered and
mapped onto their canonical positions with a homography, which removes rotation,
skew and perspective from phone photos or crooked scans.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from grader.layout import DEFAULT_LAYOUT, SheetLayout


class RectificationError(RuntimeError):
    """Raised when the four corner markers cannot be found reliably."""


@dataclass
class RectifiedSheet:
    """A sheet warped onto the canonical layout.

    Attributes:
        image: Rectified grayscale image with the canonical width and height.
        homography: 3x3 matrix mapping source pixels to canonical pixels.
        markers: Detected marker centres in the source image (TL, TR, BR, BL).
    """

    image: np.ndarray
    homography: np.ndarray
    markers: np.ndarray


def to_gray(image: np.ndarray) -> np.ndarray:
    """Convert a BGR or BGRA image to single-channel grayscale (no-op for gray)."""
    if image.ndim == 2:
        return image
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def order_corners(points: np.ndarray) -> np.ndarray:
    """Order four points as top-left, top-right, bottom-right, bottom-left.

    Uses the classic sum/difference trick: TL minimises x+y, BR maximises it,
    TR minimises y-x and BL maximises it.
    """
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    s = pts.sum(axis=1)
    d = pts[:, 1] - pts[:, 0]
    ordered = np.array(
        [pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]],
        dtype=np.float32,
    )
    if len({tuple(p) for p in ordered.tolist()}) != 4:
        raise RectificationError("corner markers are degenerate (two corners coincide)")
    return ordered


def find_corner_markers(
    gray: np.ndarray,
    min_area_frac: float = 1e-4,
    max_area_frac: float = 0.02,
) -> np.ndarray:
    """Locate the four solid square corner markers.

    Candidates are dark, solid, convex quadrilaterals. Filled bubbles are rejected
    because a disc does not simplify to four vertices and fills only ~78% of its
    bounding rectangle, and because they are much smaller than the markers.

    Args:
        gray: Grayscale input image.
        min_area_frac: Smallest marker area as a fraction of the image area.
        max_area_frac: Largest marker area as a fraction of the image area.

    Returns:
        Marker centres ordered TL, TR, BR, BL as a float32 array of shape (4, 2).

    Raises:
        RectificationError: If fewer than four markers are found.
    """
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    img_area = float(gray.shape[0] * gray.shape[1])
    candidates: list[tuple[float, float, float]] = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if not (min_area_frac * img_area <= area <= max_area_frac * img_area):
            continue
        (_, _), (rw, rh), _ = cv2.minAreaRect(contour)
        if rw == 0 or rh == 0:
            continue
        aspect = min(rw, rh) / max(rw, rh)
        extent = area / (rw * rh)
        hull_area = cv2.contourArea(cv2.convexHull(contour))
        solidity = area / hull_area if hull_area else 0.0
        if aspect < 0.6 or extent < 0.8 or solidity < 0.95:
            continue
        # A perspective-distorted square is still a convex quadrilateral.
        approx = cv2.approxPolyDP(contour, 0.04 * cv2.arcLength(contour, True), True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue
        m = cv2.moments(contour)
        candidates.append((area, m["m10"] / m["m00"], m["m01"] / m["m00"]))

    if len(candidates) < 4:
        raise RectificationError(f"found {len(candidates)} corner-marker candidates, need 4")

    largest = max(c[0] for c in candidates)
    big = np.array([(x, y) for a, x, y in candidates if a >= 0.45 * largest], dtype=np.float32)
    if len(big) < 4:
        raise RectificationError(f"found {len(big)} marker-sized blobs, need 4")
    return order_corners(big)


def rectify(image: np.ndarray, layout: SheetLayout = DEFAULT_LAYOUT) -> RectifiedSheet:
    """Warp a photographed/scanned sheet onto the canonical layout.

    Args:
        image: BGR or grayscale image of a full answer sheet.
        layout: Canonical layout the markers should map onto.

    Returns:
        The rectified sheet with its homography and detected markers.

    Raises:
        RectificationError: If the markers cannot be located.
    """
    gray = to_gray(image)
    markers = find_corner_markers(gray)
    homography = cv2.getPerspectiveTransform(markers, layout.marker_centers())
    warped = cv2.warpPerspective(
        gray,
        homography,
        (layout.width, layout.height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )
    return RectifiedSheet(image=warped, homography=homography, markers=markers)
