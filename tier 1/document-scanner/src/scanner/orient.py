"""Orientation stage: turn sideways pages so their text lines run horizontally.

Corner ordering guarantees a rectangular page, but not which side is "up":
a card photographed at 60 deg can come out portrait with its text running
vertically. Horizontal text lines make the *row* projection of ink strongly
periodic (ink, gap, ink, gap) while the *column* projection stays flat; if
the columns are the periodic ones, the page is turned a quarter turn.

What this deliberately does **not** do is decide between upright and upside
down. I tested an ascender/descender asymmetry vote for that: it flipped
upright handwritten notes and 9 of 140 upright synthetic pages, so it was
removed. Use ``--rotate 180`` for pages photographed upside down.
"""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray

ImageU8 = NDArray[np.uint8]


class TextOrienter:
    """Detect pages whose text lines run vertically and turn them 90 deg."""

    def __init__(self, margin: float = 1.25, work_width: int = 800) -> None:
        """Create an orienter.

        Args:
            margin: Columns must be this much more periodic than rows before
                the page is turned (guards against blank or photo-only pages).
            work_width: Width the page is resized to for the analysis.
        """
        self.margin = margin
        self.work_width = work_width

    def ink_mask(self, page: ImageU8) -> ImageU8:
        """Binary ink mask (ink = 1) at the working width, border cleared."""
        gray = page if page.ndim == 2 else cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]
        gray = cv2.resize(gray, (self.work_width, max(1, round(h * self.work_width / w))), interpolation=cv2.INTER_AREA)
        block = max(15, (min(gray.shape[:2]) // 20) | 1)
        ink = cv2.adaptiveThreshold(gray, 1, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, block, 15)
        m = max(2, min(ink.shape[:2]) // 40)
        ink[:m, :] = 0
        ink[-m:, :] = 0
        ink[:, :m] = 0
        ink[:, -m:] = 0
        return ink

    @staticmethod
    def periodicity(profile: NDArray[np.floating]) -> float:
        """Relative energy of a projection profile's fine-scale oscillation."""
        p = profile.astype(np.float64)
        if p.mean() <= 0:
            return 0.0
        sigma = max(2.0, len(p) / 40)
        smooth = cv2.GaussianBlur(p.reshape(-1, 1), (1, 0), sigmaX=0, sigmaY=sigma).ravel()
        return float(np.std(p - smooth) / (p.mean() + 1e-9))

    def line_ratio(self, page: ImageU8) -> float:
        """Row periodicity divided by column periodicity (> 1: horizontal text)."""
        ink = self.ink_mask(page)
        return self.periodicity(ink.sum(axis=1)) / (self.periodicity(ink.sum(axis=0)) + 1e-9)

    def detect(self, page: ImageU8) -> int:
        """Clockwise rotation (0 or 90 degrees) that makes text lines horizontal."""
        return 90 if self.line_ratio(page) * self.margin < 1.0 else 0

    @staticmethod
    def rotate(page: ImageU8, degrees: int) -> ImageU8:
        """Rotate clockwise by a multiple of 90 degrees."""
        codes = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
        d = degrees % 360
        if d not in (0, 90, 180, 270):
            raise ValueError("rotation must be a multiple of 90 degrees")
        return page if d == 0 else cv2.rotate(page, codes[d])
