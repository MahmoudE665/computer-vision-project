"""Comparison figures: bracket strip, middle exposure vs. fused result, detail crops."""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np
from numpy.typing import NDArray

from hdr.io import format_time
from hdr.metrics import clip_masks

UInt8Array = NDArray[np.uint8]

BACKGROUND = (20, 20, 22)
TEXT = (235, 235, 235)
MUTED = (160, 160, 165)
SHADOW_COLOR = (64, 200, 255)  # RGB cyan
HIGHLIGHT_COLOR = (255, 96, 160)  # RGB magenta
REFERENCE_COLOR = (255, 196, 64)  # RGB amber
FONT = cv2.FONT_HERSHEY_SIMPLEX
LABEL_H = 30
MARGIN = 16


def _resize(image: UInt8Array, width: int) -> UInt8Array:
    h, w = image.shape[:2]
    height = max(1, round(h * width / w))
    interp = cv2.INTER_AREA if width < w else cv2.INTER_LINEAR
    return cv2.resize(image, (width, height), interpolation=interp)


def _text(canvas: UInt8Array, text: str, x: int, y: int, scale: float = 0.55, color=TEXT, thick: int = 1) -> None:
    cv2.putText(canvas, text, (x, y), FONT, scale, color, thick, cv2.LINE_AA)


def _paste(canvas: UInt8Array, image: UInt8Array, x: int, y: int, label: str, sub: str = "") -> int:
    """Paste ``image`` with a label above it; return the bottom y coordinate."""
    _text(canvas, label, x, y + 20, 0.55, TEXT, 1)
    if sub:
        (tw, _), _ = cv2.getTextSize(label, FONT, 0.55, 1)
        _text(canvas, sub, x + tw + 10, y + 20, 0.48, MUTED, 1)
    h, w = image.shape[:2]
    canvas[y + LABEL_H : y + LABEL_H + h, x : x + w] = image
    return y + LABEL_H + h


def best_window(mask: NDArray[np.bool_], size: int) -> tuple[int, int] | None:
    """Top-left corner of the ``size``x``size`` window containing most ``True`` pixels."""
    h, w = mask.shape
    size = min(size, h, w)
    if not mask.any():
        return None
    counts = cv2.boxFilter(mask.astype(np.float32), -1, (size, size), normalize=False, borderType=cv2.BORDER_CONSTANT)
    half = size // 2
    valid = counts[half : h - size + half + 1, half : w - size + half + 1]
    y, x = np.unravel_index(int(np.argmax(valid)), valid.shape)
    return int(y), int(x)


def centered_window(mask: NDArray[np.bool_], zoom: float = 3.0, min_size: int = 96) -> tuple[tuple[int, int], int]:
    """Square window centred on the bounding box of ``mask`` (image centre if empty)."""
    h, w = mask.shape
    if mask.any():
        ys, xs = np.nonzero(mask)
        cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
        extent = max(ys.max() - ys.min(), xs.max() - xs.min()) + 1
    else:
        cy, cx, extent = h / 2, w / 2, min_size
    size = int(min(h, w, max(min_size, zoom * extent)))
    y = int(np.clip(round(cy - size / 2), 0, h - size))
    x = int(np.clip(round(cx - size / 2), 0, w - size))
    return (y, x), size


def _crop(image: UInt8Array, corner: tuple[int, int], size: int) -> UInt8Array:
    y, x = corner
    return image[y : y + size, x : x + size]


def comparison_grid(
    frames: Sequence[UInt8Array],
    exposure_times: Sequence[float],
    fused: UInt8Array,
    reference: int | None = None,
    title: str = "Multi-exposure HDR fusion",
    stats_line: str = "",
    reference_clip_label: str = "",
    fused_clip_label: str = "",
    width: int = 1440,
) -> UInt8Array:
    """Build a report figure: bracket strip, reference vs. fused, and detail crops.

    The crops are chosen automatically as the windows with the most crushed
    shadows and the most blown highlights in the reference (middle) exposure.
    """
    n = len(frames)
    ref = n // 2 if reference is None else reference
    middle = frames[ref]
    h, w = middle.shape[:2]

    thumb_w = (width - (n + 1) * MARGIN) // n
    big_w = (width - 3 * MARGIN) // 2
    crop_w = (width - 5 * MARGIN) // 4
    thumbs = [_resize(f, thumb_w) for f in frames]
    big_ref, big_fused = _resize(middle, big_w), _resize(fused, big_w)

    hi_mask, lo_mask = clip_masks(middle)
    crop_size = max(32, min(h, w) // 4)
    corners = {"shadow": best_window(lo_mask, crop_size), "highlight": best_window(hi_mask, crop_size)}

    header_h = 74 if stats_line else 52
    crops_h = (LABEL_H + crop_w + MARGIN) if any(corners.values()) else 0
    total_h = (
        header_h
        + LABEL_H + thumbs[0].shape[0] + MARGIN
        + LABEL_H + big_ref.shape[0] + MARGIN
        + crops_h
        + MARGIN
    )
    canvas = np.full((total_h, width, 3), BACKGROUND, dtype=np.uint8)
    _text(canvas, title, MARGIN, 34, 0.9, TEXT, 2)
    if stats_line:
        _text(canvas, stats_line, MARGIN, 62, 0.52, MUTED, 1)

    y = header_h
    for i, (thumb, t) in enumerate(zip(thumbs, exposure_times)):
        x = MARGIN + i * (thumb_w + MARGIN)
        label = f"EV{i - ref:+d}  {format_time(t)}"
        bottom = _paste(canvas, thumb, x, y, label, "reference" if i == ref else "")
        if i == ref:
            cv2.rectangle(canvas, (x - 2, y + LABEL_H - 2), (x + thumb_w + 1, bottom + 1), REFERENCE_COLOR, 2)
    y += LABEL_H + thumbs[0].shape[0] + MARGIN

    scale = big_w / w
    for img, (x, label, sub) in (
        (big_ref, (MARGIN, "Middle exposure (single shot)", reference_clip_label)),
        (big_fused, (2 * MARGIN + big_w, "HDR fusion (tone-mapped)", fused_clip_label)),
    ):
        panel = img.copy()
        for kind, color in (("shadow", SHADOW_COLOR), ("highlight", HIGHLIGHT_COLOR)):
            corner = corners[kind]
            if corner is not None:
                cy, cx = corner
                p0 = (round(cx * scale), round(cy * scale))
                p1 = (round((cx + crop_size) * scale), round((cy + crop_size) * scale))
                cv2.rectangle(panel, p0, p1, color, 2, cv2.LINE_AA)
        _paste(canvas, panel, x, y, label, sub)
    y += LABEL_H + big_ref.shape[0] + MARGIN

    col = 0
    for kind, color in (("shadow", SHADOW_COLOR), ("highlight", HIGHLIGHT_COLOR)):
        corner = corners[kind]
        if corner is None:
            continue
        for src, name in ((middle, "middle"), (fused, "fused")):
            x = MARGIN + col * (crop_w + MARGIN)
            crop = cv2.resize(_crop(src, corner, crop_size), (crop_w, crop_w), interpolation=cv2.INTER_NEAREST)
            bottom = _paste(canvas, crop, x, y, f"{kind} detail - {name}")
            cv2.rectangle(canvas, (x - 1, y + LABEL_H - 1), (x + crop_w, bottom), color, 2)
            col += 1
    return canvas


def deghost_comparison(
    plain: UInt8Array,
    deghosted: UInt8Array,
    ghost_union: NDArray[np.bool_],
    width: int = 1440,
) -> UInt8Array:
    """Side-by-side crop of the motion region: naive merge, deghosted merge, mask."""
    h, w = plain.shape[:2]
    corner, size = centered_window(ghost_union)
    mask_rgb = np.zeros_like(plain)
    mask_rgb[ghost_union] = (255, 80, 80)
    overlay = cv2.addWeighted(plain, 0.55, mask_rgb, 0.45, 0)
    panel_w = (width - 4 * MARGIN) // 3
    panels = [
        (plain, "Without --deghost", "ghosting"),
        (deghosted, "With --deghost", "reference position only"),
        (overlay, "Detected motion mask", "union over frames"),
    ]
    total_h = 52 + LABEL_H + panel_w + 2 * MARGIN
    canvas = np.full((total_h, width, 3), BACKGROUND, dtype=np.uint8)
    _text(canvas, "Ghost removal on moving subject (crop)", MARGIN, 34, 0.9, TEXT, 2)
    for i, (img, label, sub) in enumerate(panels):
        crop = cv2.resize(_crop(img, corner, size), (panel_w, panel_w), interpolation=cv2.INTER_LINEAR)
        _paste(canvas, crop, MARGIN + i * (panel_w + MARGIN), 52, label, sub)
    return canvas
