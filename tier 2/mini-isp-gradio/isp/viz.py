"""Small Pillow-based renderers (histogram plot, labelled multi-stage strip).

Kept free of matplotlib so the Space installs quickly.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from isp.tone import HistogramStats

_CHANNEL_COLOURS = {"R": (220, 50, 47), "G": (60, 170, 60), "B": (40, 110, 220), "Y": (90, 90, 90)}


def _font(size: int) -> ImageFont.ImageFont:
    for name in ("DejaVuSans.ttf", "Arial.ttf", "Helvetica.ttc"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def render_histogram(stats: HistogramStats, width: int = 512, height: int = 200, log: bool = False) -> np.ndarray:
    """Draw overlaid per-channel histograms as a ``uint8`` RGB image.

    Args:
        stats: Output of :func:`isp.tone.histogram_stats`.
        width: Image width in pixels.
        height: Image height in pixels.
        log: Use a logarithmic count axis.

    Returns:
        ``(height, width, 3)`` uint8 image.
    """
    img = Image.new("RGB", (width, height), (250, 250, 250))
    draw = ImageDraw.Draw(img, "RGBA")
    pad_l, pad_r, pad_t, pad_b = 8, 8, 8, 20
    pw, ph = width - pad_l - pad_r, height - pad_t - pad_b
    counts = {k: (np.log1p(v) if log else v).astype(np.float64) for k, v in stats.counts.items()}
    peak = max(float(c[1:-1].max()) if c.size > 2 else float(c.max()) for c in counts.values()) or 1.0
    for name, c in counts.items():
        n = c.size
        xs = pad_l + np.arange(n + 1) * pw / n
        ys = pad_t + ph - np.clip(c / peak, 0, 1) * ph
        poly = [(float(xs[0]), float(pad_t + ph))]
        for i in range(n):
            poly += [(float(xs[i]), float(ys[i])), (float(xs[i + 1]), float(ys[i]))]
        poly.append((float(xs[-1]), float(pad_t + ph)))
        col = _CHANNEL_COLOURS.get(name, (90, 90, 90))
        draw.polygon(poly, fill=(*col, 70), outline=(*col, 230))
    draw.line([(pad_l, pad_t + ph), (pad_l + pw, pad_t + ph)], fill=(80, 80, 80))
    font = _font(11)
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        x = pad_l + frac * pw
        draw.line([(x, pad_t + ph), (x, pad_t + ph + 4)], fill=(80, 80, 80))
        label = f"{frac:g}"
        tw = draw.textlength(label, font=font)
        draw.text((min(max(x - tw / 2, 0), width - tw), pad_t + ph + 5), label, fill=(60, 60, 60), font=font)
    return np.asarray(img)


def make_stage_strip(
    images: Sequence[np.ndarray],
    labels: Sequence[str],
    panel_width: int = 360,
    gap: int = 10,
    title: str | None = None,
    arrows: bool = True,
) -> np.ndarray:
    """Lay out stage images left-to-right with captions underneath.

    Args:
        images: ``uint8`` RGB (or 2-D grey) images, all with the same aspect ratio.
        labels: One caption per image.
        panel_width: Width each panel is resized to.
        gap: Spacing between panels in pixels.
        title: Optional title drawn above the panels.
        arrows: Draw small arrows between panels (pipeline order).

    Returns:
        ``uint8`` RGB strip.
    """
    if len(images) != len(labels):
        raise ValueError("images and labels must have the same length")
    panels = []
    for im in images:
        arr = np.repeat(im[..., None], 3, axis=2) if im.ndim == 2 else im
        pil = Image.fromarray(arr.astype(np.uint8))
        h = round(pil.height * panel_width / pil.width)
        panels.append(pil.resize((panel_width, h), Image.Resampling.LANCZOS))
    panel_h = max(p.height for p in panels)
    font = _font(15)
    title_font = _font(19)
    title_h = 36 if title else 0
    caption_h = 30
    width = len(panels) * panel_width + (len(panels) + 1) * gap
    height = title_h + panel_h + caption_h + 2 * gap
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    if title:
        draw.text((gap, gap), title, fill=(20, 20, 20), font=title_font)
    for i, (pnl, label) in enumerate(zip(panels, labels, strict=True)):
        x = gap + i * (panel_width + gap)
        y = gap + title_h
        canvas.paste(pnl, (x, y))
        tw = draw.textlength(label, font=font)
        draw.text((x + (panel_width - tw) / 2, y + panel_h + 7), label, fill=(30, 30, 30), font=font)
        if arrows and i < len(panels) - 1:
            ax = x + panel_width + gap / 2
            ay = y + panel_h / 2
            draw.polygon([(ax - 4, ay - 7), (ax + 4, ay), (ax - 4, ay + 7)], fill=(120, 120, 120))
    return np.asarray(canvas)
