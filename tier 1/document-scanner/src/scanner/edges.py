"""Edge extraction stage.

The goal here is *not* a pretty edge map of everything in the photo. It is an
edge map in which the page border dominates and the page *content* (text,
tables, photos on an ID card) has been suppressed, so that the Hough stage
downstream sees four long, strong lines instead of thousands of short ones.

Three tricks do most of the work:

1. **Work at a fixed, small resolution.** Hough voting and contour search are
   far more stable (and ~10x faster) on a 600 px tall image than on a 12 MP
   phone photo. All geometry is scaled back to full resolution afterwards.
2. **Content suppression before Canny.** A light morphological closing
   "paints over" thin dark strokes (text, ruling lines) with paper colour, and
   a median filter removes what remains of either polarity, such as light
   lettering inside a dark header band, while the page outline stays intact.
3. **Two-sensitivity, multi-channel Canny.** A median-derived "auto Canny" on
   grey adapts to dim or bright photos, and a low fixed-threshold Canny on the
   grey, B, G and R channels is OR-ed in. That rescues white paper on a
   light-grey desk (weak grey contrast) and colour-only borders, such as a
   blue ID-card header against a green desk.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

ImageU8 = NDArray[np.uint8]


@dataclass(frozen=True)
class EdgeConfig:
    """Tunable parameters for :class:`EdgeDetector`.

    Attributes:
        work_height: Height (px) the photo is resized to before processing.
        blur_kernel: Odd Gaussian kernel size applied before Canny.
        close_kernel: Size of the elliptical structuring element of the light
            closing that removes thin dark strokes at ``work_height``.
        median_kernel: Median filter size applied after the closing; removes
            remaining fine content of either polarity.
        canny_sigma: Spread around the median used to derive Canny's low and
            high thresholds (0.33 is the classic "auto Canny" value).
        use_color: Also run Canny on each B, G, R channel, so borders that
            differ in colour but not in brightness are found.
        low_threshold: Fixed low Canny threshold for the sensitive pass.
        high_threshold: Fixed high Canny threshold for the sensitive pass.
        dilate_iterations: Dilations used to build the ``support`` mask that
            the corner scorer and contour fallback read (tolerates 1-3 px of
            misalignment between a fitted line and the real edge).
    """

    work_height: int = 600
    blur_kernel: int = 5
    close_kernel: int = 5
    median_kernel: int = 9
    canny_sigma: float = 0.33
    use_color: bool = True
    low_threshold: int = 15
    high_threshold: int = 45
    dilate_iterations: int = 2


@dataclass(frozen=True)
class EdgeMap:
    """Result of edge detection.

    Attributes:
        edges: Thin binary edge image (uint8, 0/255) at working resolution;
            fed to the Hough transform.
        support: Dilated version of ``edges`` used to score candidate
            quadrilaterals and to find contours.
        normal_angle: Per-pixel direction of strongest intensity change
            (radians, in ``(-pi/2, pi/2]``), from a smoothed multi-channel
            structure tensor. Lets the scorer ignore edge pixels whose
            orientation does not match a candidate side (texture, grain).
        scale: Factor that maps working-resolution coordinates back to the
            original image (``original = working * scale``).
        work_shape: ``(height, width)`` of the working image.
    """

    edges: ImageU8
    support: ImageU8
    normal_angle: NDArray[np.float32]
    scale: float
    work_shape: tuple[int, int]


class EdgeDetector:
    """Produce a content-suppressed Canny edge map of a photographed page."""

    def __init__(self, config: EdgeConfig | None = None) -> None:
        """Create a detector.

        Args:
            config: Optional parameters; defaults are tuned for phone photos.
        """
        self.config = config or EdgeConfig()

    def resize(self, image: ImageU8) -> tuple[ImageU8, float]:
        """Downscale ``image`` to the working height.

        Args:
            image: BGR or grayscale image.

        Returns:
            The resized image and the scale factor back to the original.
        """
        h, w = image.shape[:2]
        scale = h / float(self.config.work_height)
        if scale <= 1.0:
            return image.copy(), 1.0
        new_w = max(1, round(w / scale))
        small = cv2.resize(image, (new_w, self.config.work_height), interpolation=cv2.INTER_AREA)
        return small, scale

    @staticmethod
    def auto_canny(channel: ImageU8, sigma: float) -> ImageU8:
        """Run Canny with thresholds derived from the channel's median.

        Args:
            channel: Single-channel uint8 image.
            sigma: Relative spread around the median.

        Returns:
            Binary edge image.
        """
        median = float(np.median(channel))
        lower = int(max(0, (1.0 - sigma) * median))
        upper = int(min(255, (1.0 + sigma) * median))
        # Guard against flat images where both thresholds collapse together.
        upper = max(upper, lower + 30)
        return cv2.Canny(channel, lower, upper, L2gradient=True)

    @staticmethod
    def structure_orientation(channels: list[ImageU8], sigma: float = 2.0) -> NDArray[np.float32]:
        """Edge-normal angle from the multi-channel structure tensor.

        Summing ``gx^2``, ``gy^2`` and ``gx*gy`` over channels before taking the
        angle gives a stable orientation even for borders that only exist in
        colour, and Gaussian smoothing spreads it over the dilated support.

        Args:
            channels: Content-suppressed uint8 channels.
            sigma: Smoothing of the tensor components.

        Returns:
            float32 angle map in radians.
        """
        jxx = jyy = jxy = None
        for ch in channels:
            gx = cv2.Sobel(ch, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(ch, cv2.CV_32F, 0, 1, ksize=3)
            xx, yy, xy = gx * gx, gy * gy, gx * gy
            jxx = xx if jxx is None else jxx + xx
            jyy = yy if jyy is None else jyy + yy
            jxy = xy if jxy is None else jxy + xy
        jxx = cv2.GaussianBlur(jxx, (0, 0), sigma)
        jyy = cv2.GaussianBlur(jyy, (0, 0), sigma)
        jxy = cv2.GaussianBlur(jxy, (0, 0), sigma)
        return (0.5 * cv2.phase(jxx - jyy, 2 * jxy)).astype(np.float32)

    def _suppress_content(self, channel: ImageU8) -> ImageU8:
        """Erase page content (text, ruling lines) while keeping the outline.

        A light closing removes thin dark strokes; a median filter then removes
        what is left of *either* polarity (light lettering inside a dark
        header band, table grid remnants). Unlike a heavy closing, the median
        keeps a dark band wider than half its kernel intact, so the band's
        outer edge, which is the page border, stays continuous.
        """
        k = self.config.close_kernel
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        closed = cv2.morphologyEx(channel, cv2.MORPH_CLOSE, kernel)
        filtered = cv2.medianBlur(closed, self.config.median_kernel | 1)
        b = self.config.blur_kernel | 1
        return cv2.GaussianBlur(filtered, (b, b), 0)

    def detect(self, image: ImageU8) -> EdgeMap:
        """Compute the edge map for a BGR (or grayscale) photo.

        Args:
            image: Input photo.

        Returns:
            An :class:`EdgeMap` at working resolution.
        """
        small, scale = self.resize(image)
        cfg = self.config
        if small.ndim == 2:
            channels = [small]
        else:
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            channels = [gray, *cv2.split(small)] if cfg.use_color else [gray]

        # The lighting-adaptive Canny on gray catches high-contrast borders; the
        # fixed low thresholds on every channel catch faint or colour-only
        # borders (white paper on a light-grey desk, a blue header band on a
        # green desk). False positives are cheap: the Hough scorer rejects
        # lines that are not backed by a full quadrilateral.
        suppressed = [self._suppress_content(c) for c in channels]
        edges = self.auto_canny(suppressed[0], cfg.canny_sigma)
        for ch in suppressed:
            edges = cv2.bitwise_or(edges, cv2.Canny(ch, cfg.low_threshold, cfg.high_threshold, L2gradient=True))

        normal_angle = self.structure_orientation(suppressed)
        support = edges
        if self.config.dilate_iterations > 0:
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            support = cv2.dilate(edges, kernel, iterations=self.config.dilate_iterations)

        return EdgeMap(
            edges=edges,
            support=support,
            normal_angle=normal_angle,
            scale=scale,
            work_shape=(small.shape[0], small.shape[1]),
        )
