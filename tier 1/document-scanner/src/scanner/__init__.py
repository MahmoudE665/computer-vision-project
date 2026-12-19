"""Automatic Document & ID Scanner.

A small, object-oriented computer-vision package that turns angled phone
photos of documents and ID cards into flat, clean, scanner-style pages.

Pipeline::

    EdgeDetector -> CornerDetector -> PerspectiveWarper -> TextOrienter -> Enhancer
    (Canny)         (Hough lines,     (homography +        (turn sideways  (illumination
                     contour           warpPerspective)      pages)          normalisation +
                     fallback)                                               adaptive threshold)

The :class:`DocumentScanner` facade wires these stages together, and
:class:`PdfExporter` collects scanned pages into a single PDF.
"""

from scanner.edges import EdgeConfig, EdgeDetector, EdgeMap
from scanner.enhance import Enhancer, EnhanceMode
from scanner.geometry import (
    CornerConfig,
    CornerDetector,
    CornerResult,
    DetectionMethod,
    PerspectiveWarper,
    order_corners,
)
from scanner.orient import TextOrienter
from scanner.pdf_export import PageSize, PdfExporter
from scanner.pipeline import DocumentScanner, ScanResult, iter_images, make_preview

__version__ = "1.0.0"

__all__ = [
    "CornerConfig",
    "CornerDetector",
    "CornerResult",
    "DetectionMethod",
    "DocumentScanner",
    "EdgeConfig",
    "EdgeDetector",
    "EdgeMap",
    "EnhanceMode",
    "Enhancer",
    "PageSize",
    "PdfExporter",
    "PerspectiveWarper",
    "ScanResult",
    "TextOrienter",
    "__version__",
    "iter_images",
    "make_preview",
    "order_corners",
]
