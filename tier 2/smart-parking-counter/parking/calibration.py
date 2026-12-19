"""Bay region-of-interest (ROI) calibration.

Parking bays are stored as polygons in a small JSON file so the expensive,
human part of the setup (clicking out each bay) happens exactly once per camera::

    {
      "frame_size": [640, 480],
      "bays": [
        {"id": "A1", "polygon": [[40, 60], [120, 60], [130, 200], [30, 200]]},
        ...
      ]
    }

The module also offers an interactive OpenCV editor (:func:`edit_bays`) for
drawing those polygons on a reference frame, and helpers that turn polygons into
binary masks the detector can use.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

Point = tuple[int, int]


@dataclass(frozen=True)
class Bay:
    """A single parking bay described by a closed polygon in pixel coordinates.

    Attributes:
        id: Human-readable bay identifier (e.g. ``"A1"``).
        polygon: Polygon vertices as ``(x, y)`` pixel tuples, at least 3.
    """

    id: str
    polygon: tuple[Point, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("Bay id must be a non-empty string")
        if len(self.polygon) < 3:
            raise ValueError(f"Bay {self.id!r} needs at least 3 polygon points, got {len(self.polygon)}")

    @property
    def points(self) -> np.ndarray:
        """Polygon as an ``(N, 2)`` int32 array, ready for OpenCV drawing calls."""
        return np.asarray(self.polygon, dtype=np.int32)

    @property
    def centroid(self) -> Point:
        """Integer centroid of the polygon's vertices (used for label placement)."""
        c = self.points.mean(axis=0)
        return int(round(c[0])), int(round(c[1]))

    def mask(self, frame_shape: Sequence[int], erode_px: int = 0) -> np.ndarray:
        """Rasterise the polygon into a binary ``uint8`` mask (0 / 255).

        Args:
            frame_shape: ``(height, width[, channels])`` of the target frame.
            erode_px: Pixels to shrink the mask by, which keeps painted bay lines
                and neighbouring cars out of the measurement.

        Returns:
            A ``(height, width)`` mask with 255 inside the bay.
        """
        h, w = int(frame_shape[0]), int(frame_shape[1])
        m = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(m, [self.points], 255)
        if erode_px > 0:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
            m = cv2.erode(m, k)
        return m

    def to_dict(self) -> dict[str, object]:
        """Serialise to the JSON schema used by :func:`save_bays`."""
        return {"id": self.id, "polygon": [list(p) for p in self.polygon]}

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "Bay":
        """Build a :class:`Bay` from one entry of the JSON ``bays`` list."""
        raw = data.get("polygon")
        if not isinstance(raw, list):
            raise ValueError(f"Bay {data.get('id')!r}: 'polygon' must be a list of [x, y] points")
        pts: list[Point] = []
        for p in raw:
            if not (isinstance(p, (list, tuple)) and len(p) == 2):
                raise ValueError(f"Bay {data.get('id')!r}: invalid point {p!r}")
            pts.append((int(p[0]), int(p[1])))
        return cls(id=str(data.get("id", "")), polygon=tuple(pts))


def load_bays(path: str | Path) -> list[Bay]:
    """Load bay polygons from a JSON file.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If the file is malformed or bay ids are duplicated.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    entries = data.get("bays") if isinstance(data, dict) else None
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{path}: expected a non-empty 'bays' list")
    bays = [Bay.from_dict(e) for e in entries]
    ids = [b.id for b in bays]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise ValueError(f"{path}: duplicate bay ids {dupes}")
    return bays


def save_bays(bays: Sequence[Bay], path: str | Path, frame_size: tuple[int, int] | None = None) -> None:
    """Write bay polygons to JSON (creating parent folders as needed).

    Args:
        bays: Bays to persist.
        path: Destination JSON file.
        frame_size: Optional ``(width, height)`` of the calibration frame,
            recorded so a later run can warn about a resolution mismatch.
    """
    out: dict[str, object] = {"bays": [b.to_dict() for b in bays]}
    if frame_size is not None:
        out["frame_size"] = [int(frame_size[0]), int(frame_size[1])]
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


def build_masks(bays: Sequence[Bay], frame_shape: Sequence[int], erode_px: int = 0) -> dict[str, np.ndarray]:
    """Return ``{bay_id: mask}`` for every bay (see :meth:`Bay.mask`)."""
    return {b.id: b.mask(frame_shape, erode_px) for b in bays}


def draw_bays(
    frame: np.ndarray,
    bays: Sequence[Bay],
    states: dict[str, bool] | None = None,
    alpha: float = 0.35,
) -> np.ndarray:
    """Overlay bay polygons on a copy of ``frame``.

    Occupied bays are filled red, free bays green; with ``states=None`` every
    bay is drawn in a neutral yellow (useful during calibration).
    """
    out = frame.copy()
    overlay = frame.copy()
    for b in bays:
        if states is None:
            color = (0, 215, 255)
        else:
            color = (40, 40, 230) if states.get(b.id, False) else (60, 200, 60)
        cv2.fillPoly(overlay, [b.points], color)
        cv2.polylines(out, [b.points], True, color, 2, cv2.LINE_AA)
    cv2.addWeighted(overlay, alpha, out, 1 - alpha, 0, dst=out)
    for b in bays:
        cx, cy = b.centroid
        (tw, th), _ = cv2.getTextSize(b.id, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (cx - tw // 2 - 3, cy - th - 4), (cx + tw // 2 + 3, cy + 4), (20, 20, 20), -1)
        cv2.putText(out, b.id, (cx - tw // 2, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def edit_bays(
    frame: np.ndarray,
    existing: Sequence[Bay] | None = None,
    window: str = "Bay calibration",
) -> list[Bay]:  # pragma: no cover - needs a display
    """Interactively draw bay polygons on ``frame`` with the mouse.

    Controls:
        * Left click - add a vertex to the current polygon.
        * ``n`` / Enter - close the current polygon as a new bay.
        * ``u`` - undo the last vertex (or the last bay if no vertices).
        * ``s`` / Esc - finish and return the bays.

    Requires a GUI-capable OpenCV build (``opencv-python``, not ``-headless``).
    """
    bays: list[Bay] = list(existing or [])
    current: list[Point] = []

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            current.append((x, y))

    cv2.namedWindow(window)
    cv2.setMouseCallback(window, on_mouse)
    while True:
        view = draw_bays(frame, bays)
        for i, p in enumerate(current):
            cv2.circle(view, p, 4, (255, 0, 255), -1)
            if i:
                cv2.line(view, current[i - 1], p, (255, 0, 255), 1, cv2.LINE_AA)
        cv2.putText(view, "click=vertex  n=close bay  u=undo  s=save", (10, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(window, view)
        key = cv2.waitKey(20) & 0xFF
        if key in (ord("n"), 13) and len(current) >= 3:
            bays.append(Bay(id=f"B{len(bays) + 1}", polygon=tuple(current)))
            current.clear()
        elif key == ord("u"):
            if current:
                current.pop()
            elif bays:
                bays.pop()
        elif key in (ord("s"), 27):
            break
    cv2.destroyWindow(window)
    return bays
