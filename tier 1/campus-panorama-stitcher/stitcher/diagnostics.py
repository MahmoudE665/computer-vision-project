"""Visual diagnostics: RANSAC inlier/outlier match drawings for adjacent pairs."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from stitcher.features import PairMatch

INLIER_COLOR = (80, 220, 60)  # BGR green
OUTLIER_COLOR = (60, 60, 230)  # BGR red
HEADER_H = 44


def _to_bgr(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img[..., :3].copy()


def draw_pair_matches(
    img_a: np.ndarray,
    img_b: np.ndarray,
    match: PairMatch,
    name_a: str,
    name_b: str,
    max_outliers: int = 150,
    max_inliers: int = 400,
    seed: int = 0,
) -> np.ndarray:
    """Draw two images side by side with RANSAC inliers (green) and outliers (red).

    Lines are subsampled (deterministically) so dense matches stay readable,
    but the header always reports the full counts.
    """
    a, b = _to_bgr(img_a), _to_bgr(img_b)
    h = max(a.shape[0], b.shape[0])
    canvas = np.zeros((h + HEADER_H, a.shape[1] + b.shape[1], 3), np.uint8)
    canvas[HEADER_H : HEADER_H + a.shape[0], : a.shape[1]] = a
    canvas[HEADER_H : HEADER_H + b.shape[0], a.shape[1] :] = b
    # Dim the photos slightly so match lines stand out.
    canvas[HEADER_H:] = cv2.addWeighted(canvas[HEADER_H:], 0.75, np.zeros_like(canvas[HEADER_H:]), 0, 0)

    cv2.line(canvas, (a.shape[1], HEADER_H), (a.shape[1], canvas.shape[0]), (255, 255, 255), 3)

    rng = np.random.default_rng(seed)
    offset = np.array([a.shape[1], HEADER_H], np.float32)
    top = np.array([0, HEADER_H], np.float32)
    inl = np.flatnonzero(match.inlier_mask)
    out = np.flatnonzero(~match.inlier_mask)
    if out.size > max_outliers:
        out = rng.choice(out, max_outliers, replace=False)
    if inl.size > max_inliers:
        inl = rng.choice(inl, max_inliers, replace=False)
    for idx, color, thick in ((out, OUTLIER_COLOR, 1), (inl, INLIER_COLOR, 1)):
        for k in idx:
            p = tuple(np.round(match.src_points[k] + top).astype(int))
            q = tuple(np.round(match.dst_points[k] + offset).astype(int))
            cv2.line(canvas, p, q, color, thick, cv2.LINE_AA)
            cv2.circle(canvas, p, 3, color, -1, cv2.LINE_AA)
            cv2.circle(canvas, q, 3, color, -1, cv2.LINE_AA)

    text = (
        f"{name_a} -> {name_b}   inliers {match.num_inliers}/{match.num_matches} "
        f"({100 * match.inlier_ratio:.1f}%)   green=RANSAC inlier  red=rejected"
    )
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], HEADER_H), (32, 32, 32), -1)
    cv2.putText(canvas, text, (12, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (240, 240, 240), 2, cv2.LINE_AA)
    return canvas


def stack_vertically(panels: list[np.ndarray], width: int | None = None, gap: int = 8) -> np.ndarray:
    """Resize panels to a common width and stack them with a small gap."""
    if not panels:
        raise ValueError("No panels to stack.")
    width = width or max(p.shape[1] for p in panels)
    resized = []
    for p in panels:
        scale = width / p.shape[1]
        resized.append(cv2.resize(p, (width, int(round(p.shape[0] * scale))), interpolation=cv2.INTER_AREA))
    spacer = np.full((gap, width, 3), 255, np.uint8)
    out = [resized[0]]
    for r in resized[1:]:
        out += [spacer, r]
    return np.vstack(out)


def write_pair_diagnostics(
    images: dict[int, np.ndarray],
    names: dict[int, str],
    pairs: list[PairMatch],
    out_dir: Path | None,
    combined_path: Path | None,
    combined_width: int = 1400,
) -> list[Path]:
    """Save one diagnostic per adjacent pair plus an optional stacked summary."""
    written: list[Path] = []
    panels = []
    for m in pairs:
        panel = draw_pair_matches(images[m.src], images[m.dst], m, names[m.src], names[m.dst])
        panels.append(panel)
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            path = out_dir / f"pair_{names[m.src]}__{names[m.dst]}.png"
            cv2.imwrite(str(path), panel)
            written.append(path)
    if combined_path is not None and panels:
        combined_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(combined_path), stack_vertically(panels, combined_width))
        written.append(combined_path)
    return written
