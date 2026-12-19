"""PDF export stage, built on ``img2pdf``.

``img2pdf`` embeds JPEG data as-is and PNG data losslessly, without
re-encoding through a raster library, so pages keep their full quality and
the PDF stays small. Black-and-white pages are stored as 1-bit PNGs, which
makes a 40-page batch only a few MB.

Pages are encoded as they are added, so memory use stays flat even for a
50-photo batch: we never hold 50 full-resolution arrays at once.
"""

from __future__ import annotations

import io
from enum import Enum
from pathlib import Path

import img2pdf
import numpy as np
from numpy.typing import NDArray
from PIL import Image

ImageU8 = NDArray[np.uint8]


class PageSize(str, Enum):
    """Physical page layout for the PDF."""

    A4 = "a4"
    LETTER = "letter"
    FIT = "fit"  #: Page size equals image size at ``dpi``.


_PAGE_MM: dict[PageSize, tuple[float, float]] = {
    PageSize.A4: (210.0, 297.0),
    PageSize.LETTER: (215.9, 279.4),
}


class PdfExporter:
    """Accumulate scanned pages and write them to one PDF."""

    def __init__(self, page_size: PageSize = PageSize.A4, jpeg_quality: int = 85, dpi: int = 200) -> None:
        """Create an exporter.

        Args:
            page_size: Physical page size; images are fitted inside it and
                auto-rotated to match orientation.
            jpeg_quality: Quality for grayscale/colour pages.
            dpi: Resolution metadata used when ``page_size`` is ``fit``.
        """
        self.page_size = PageSize(page_size)
        self.jpeg_quality = jpeg_quality
        self.dpi = dpi
        self._pages: list[bytes] = []

    def __len__(self) -> int:
        """Number of pages added so far."""
        return len(self._pages)

    def encode(self, page: ImageU8) -> bytes:
        """Encode one page image to bytes suitable for ``img2pdf``.

        Args:
            page: Grayscale or BGR uint8 image.

        Returns:
            PNG bytes for binary pages, JPEG bytes otherwise.
        """
        buf = io.BytesIO()
        if page.ndim == 2:
            values = np.unique(page[:: max(1, page.shape[0] // 64), :: max(1, page.shape[1] // 64)])
            if np.all(np.isin(values, (0, 255))):
                Image.fromarray(page).convert("1", dither=Image.Dither.NONE).save(buf, format="PNG", dpi=(self.dpi, self.dpi))
                return buf.getvalue()
            Image.fromarray(page, mode="L").save(buf, format="JPEG", quality=self.jpeg_quality, dpi=(self.dpi, self.dpi))
            return buf.getvalue()
        rgb = page[:, :, ::-1]  # OpenCV BGR -> RGB
        Image.fromarray(np.ascontiguousarray(rgb)).save(buf, format="JPEG", quality=self.jpeg_quality, dpi=(self.dpi, self.dpi))
        return buf.getvalue()

    def add_page(self, page: ImageU8) -> None:
        """Encode and append a page.

        Args:
            page: Grayscale or BGR uint8 image.
        """
        self._pages.append(self.encode(page))

    def to_bytes(self) -> bytes:
        """Render all pages to PDF bytes.

        Raises:
            ValueError: If no pages were added.
        """
        if not self._pages:
            raise ValueError("No pages to export.")
        if self.page_size is PageSize.FIT:
            return img2pdf.convert(self._pages)
        w_mm, h_mm = _PAGE_MM[self.page_size]
        layout = img2pdf.get_layout_fun(
            (img2pdf.mm_to_pt(w_mm), img2pdf.mm_to_pt(h_mm)),
            fit=img2pdf.FitMode.into,
            auto_orient=True,
        )
        return img2pdf.convert(self._pages, layout_fun=layout)

    def save(self, path: str | Path) -> Path:
        """Write the PDF to ``path`` (parent folders are created).

        Returns:
            The output path.
        """
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(self.to_bytes())
        return out
