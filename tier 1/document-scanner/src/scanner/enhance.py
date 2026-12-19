"""Enhancement stage: turn a rectified photo into a clean "scanned" page.

Plain ``cv2.adaptiveThreshold`` on a phone photo leaves blotches wherever a
shadow or lighting gradient crosses the page. We therefore *flatten the
illumination first*: estimate the paper's brightness field with a large
morphological closing (which removes the dark ink) followed by a median blur,
then divide the image by that field. After division the paper is uniformly
~255 and ink is dark, so the adaptive threshold only has to separate ink from
paper, not shadow from light.
"""

from __future__ import annotations

from enum import Enum

import cv2
import numpy as np
from numpy.typing import NDArray

ImageU8 = NDArray[np.uint8]


class EnhanceMode(str, Enum):
    """Output style."""

    BW = "bw"          #: Binary black/white via adaptive thresholding (text documents).
    GRAY = "gray"      #: Illumination-flattened grayscale (mixed text + photos).
    COLOR = "color"    #: Illumination-flattened colour (ID cards, receipts with stamps).
    RAW = "raw"        #: Rectified photo with no enhancement.


class Enhancer:
    """Illumination normalisation followed by adaptive thresholding."""

    def __init__(self, mode: EnhanceMode = EnhanceMode.BW, block_fraction: float = 1 / 28, offset_c: int = 24) -> None:
        """Create an enhancer.

        Args:
            mode: Output style.
            block_fraction: Adaptive-threshold neighbourhood as a fraction of
                the page's shorter side (scale-invariant block size).
            offset_c: Constant subtracted from the local mean; higher values
                give a whiter background and thinner strokes. 24 was chosen on
                real phone photos: it removes ink bleeding through from the
                back of notebook paper and speckle from scratched cards while
                keeping pen strokes and small print.
        """
        self.mode = EnhanceMode(mode)
        self.block_fraction = block_fraction
        self.offset_c = offset_c

    @staticmethod
    def background(channel: ImageU8, kernel_fraction: float = 1 / 25) -> ImageU8:
        """Estimate the paper brightness field of a single channel.

        Work is done at quarter resolution because the field is smooth.

        Args:
            channel: Single-channel uint8 image.
            kernel_fraction: Closing kernel as a fraction of the shorter side.
                Small values also flatten large dark areas (good for text,
                where only ink should stay dark); large values keep coloured
                bands and photos intact and remove only lighting.

        Returns:
            Background estimate at the input resolution.
        """
        h, w = channel.shape[:2]
        small = cv2.resize(channel, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
        k = max(3, int(min(small.shape[:2]) * kernel_fraction) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)
        bg = cv2.medianBlur(bg, min(k * 2 + 1, 255) | 1)
        bg = cv2.GaussianBlur(bg, (0, 0), max(1.0, k / 2))
        bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)
        return np.maximum(bg, 1).astype(np.uint8)

    def flatten(self, channel: ImageU8) -> ImageU8:
        """Divide out the illumination field and stretch contrast."""
        flat = cv2.divide(channel, self.background(channel), scale=255)
        return cv2.normalize(flat, None, 0, 255, cv2.NORM_MINMAX)

    def flatten_color(self, page: ImageU8) -> ImageU8:
        """Remove lighting from a colour page without bleaching colour regions.

        One large-scale illumination field is estimated from luminance and
        divided out of every channel. Each channel is then scaled so the paper
        (its 90th percentile) maps to near-white, which also cancels colour
        casts from warm or cool light.
        """
        gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
        bg = self.background(gray, kernel_fraction=1 / 3)
        out = []
        for ch in cv2.split(page):
            flat = cv2.divide(ch, bg, scale=255)
            paper = max(1.0, float(np.percentile(flat, 90)))
            lut = np.clip(np.arange(256, dtype=np.float32) * (245.0 / paper), 0, 255).astype(np.uint8)
            out.append(cv2.LUT(flat, lut))
        return cv2.merge(out)

    def threshold(self, gray_flat: ImageU8) -> ImageU8:
        """Gaussian adaptive threshold with a scale-invariant block size."""
        block = max(11, int(min(gray_flat.shape[:2]) * self.block_fraction) | 1)
        bw = cv2.adaptiveThreshold(
            gray_flat, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, self.offset_c
        )
        return cv2.medianBlur(bw, 3)  # remove isolated salt-and-pepper pixels

    def enhance(self, page: ImageU8) -> ImageU8:
        """Apply the configured enhancement.

        Args:
            page: Rectified BGR (or grayscale) page.

        Returns:
            Grayscale image for ``bw``/``gray`` modes, BGR for ``color``/``raw``.
        """
        if self.mode is EnhanceMode.RAW:
            return page
        if self.mode is EnhanceMode.COLOR and page.ndim == 3:
            return self.flatten_color(page)
        gray = page if page.ndim == 2 else cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
        flat = self.flatten(gray)
        if self.mode is EnhanceMode.GRAY:
            return flat
        return self.threshold(flat)
