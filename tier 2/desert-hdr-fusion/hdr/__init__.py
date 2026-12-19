"""desert-hdr-fusion: multi-exposure HDR fusion for harsh desert lighting.

The package is split into small, testable stages:

* :mod:`hdr.io`        – loading brackets and exposure times (EXIF / JSON / CLI)
* :mod:`hdr.radiance`  – gamma linearisation and weighted Debevec-style merge
* :mod:`hdr.deghost`   – motion detection and ghost masks
* :mod:`hdr.tonemap`   – Reinhard / Drago tone mapping back to 8-bit
* :mod:`hdr.metrics`   – clipping, dynamic range, contrast and error metrics
* :mod:`hdr.visualize` – comparison grids for reports
"""

from hdr.deghost import detect_ghosts
from hdr.radiance import linearize, luminance, merge_radiance
from hdr.tonemap import drago, reinhard, tonemap

__all__ = [
    "detect_ghosts",
    "drago",
    "linearize",
    "luminance",
    "merge_radiance",
    "reinhard",
    "tonemap",
]

__version__ = "1.0.0"
