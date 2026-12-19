"""Lane finding, temporal smoothing, departure warning and vehicle-edge cues.

Conventions
-----------
* A *segment* is ``(x1, y1, x2, y2)`` in image pixels (y grows downward).
* A *lane line* is ``(m, b)`` with ``x = m * y + b``. Parameterising x by y
  keeps near-vertical lane markings numerically stable.
* Segment slope uses the usual ``dy/dx``: in image coordinates the **left**
  lane boundary has a *negative* slope and the **right** one a *positive* slope.
* Tracker state is a plain ``dict`` (no classes) so it can be logged or
  serialised as-is for auditing.
"""

from __future__ import annotations

from typing import Any, Optional

import cv2
import numpy as np
from numpy.typing import NDArray

from pipeline.preprocess import Image, Polygon, preprocess_frame

Segment = tuple[int, int, int, int]
LaneLine = tuple[float, float]
LaneState = dict[str, Any]
FrameRecord = dict[str, Any]

DEFAULT_LANES: dict[str, Any] = {
    "hough_rho": 1,              # distance resolution (px)
    "hough_theta_deg": 1.0,      # angular resolution (degrees)
    "hough_threshold": 20,       # min votes
    "hough_min_line_len": 20,    # px
    "hough_max_line_gap": 80,    # px — bridges dashed markings
    "min_abs_slope": 0.4,        # reject near-horizontal edges (bumpers, shadows)
    "max_abs_slope": 10.0,       # reject vertical poles / car sides
    "ema_alpha": 0.25,           # weight of the new measurement in the EMA
    "max_missed_frames": 15,     # drop a lane after this many consecutive misses
    "departure_threshold": 0.15, # |offset| / lane width that triggers a warning
    "vehicle_margin": 0.18,      # shrink ego-lane polygon by this lane-width fraction
    "vehicle_lookup": 0.08,      # search this fraction of frame height above the lane
    "vehicle_density_threshold": 0.0003,  # vertical-edge density that flags a vehicle ahead
    "vehicle_min_height": 0.03,  # bbox must span this fraction of frame height
}


# --------------------------------------------------------------------------- #
# Segment detection & separation
# --------------------------------------------------------------------------- #
def detect_segments(masked_edges: Image, config: dict[str, Any] | None = None) -> list[Segment]:
    """Run probabilistic Hough on a masked edge map and return line segments."""
    cfg = {**DEFAULT_LANES, **(config or {})}
    lines = cv2.HoughLinesP(
        masked_edges,
        rho=cfg["hough_rho"],
        theta=np.deg2rad(cfg["hough_theta_deg"]),
        threshold=cfg["hough_threshold"],
        minLineLength=cfg["hough_min_line_len"],
        maxLineGap=cfg["hough_max_line_gap"],
    )
    if lines is None:
        return []
    # OpenCV 4 returns (N, 1, 4); OpenCV 5 may return (N, 4) — normalise both.
    arr = np.asarray(lines).reshape(-1, 4)
    return [(int(a), int(b), int(c), int(d)) for a, b, c, d in arr]


def segment_slope(seg: Segment) -> float:
    """Return ``dy/dx`` for a segment (``inf`` for perfectly vertical)."""
    x1, y1, x2, y2 = seg
    if x2 == x1:
        return float("inf")
    return (y2 - y1) / (x2 - x1)


def separate_segments(
    segments: list[Segment],
    image_width: int,
    min_abs_slope: float = 0.4,
    max_abs_slope: float = 10.0,
) -> tuple[list[Segment], list[Segment]]:
    """Split segments into left / right lane candidates by slope sign.

    A segment is *left* when its slope is negative **and** its midpoint lies in
    the left half of the frame (and mirror for *right*). The position check
    rejects stray edges from the opposite side, e.g. a car's tail-light bar.
    """
    left: list[Segment] = []
    right: list[Segment] = []
    cx = image_width / 2.0
    for seg in segments:
        s = segment_slope(seg)
        if not np.isfinite(s) or not (min_abs_slope <= abs(s) <= max_abs_slope):
            continue
        mid_x = (seg[0] + seg[2]) / 2.0
        if s < 0 and mid_x < cx:
            left.append(seg)
        elif s > 0 and mid_x > cx:
            right.append(seg)
    return left, right


def fit_lane_line(segments: list[Segment]) -> Optional[LaneLine]:
    """Length-weighted least-squares fit of ``x = m*y + b`` through endpoints.

    Returns ``None`` if there is not enough vertical extent to fit a line.
    """
    if not segments:
        return None
    xs: list[float] = []
    ys: list[float] = []
    ws: list[float] = []
    for x1, y1, x2, y2 in segments:
        length = float(np.hypot(x2 - x1, y2 - y1))
        xs += [x1, x2]
        ys += [y1, y2]
        ws += [length, length]
    if np.ptp(ys) < 2:
        return None
    m, b = np.polyfit(np.asarray(ys, float), np.asarray(xs, float), 1, w=np.sqrt(ws))
    return float(m), float(b)


def x_at(line: LaneLine, y: float) -> float:
    """Evaluate a lane line at image row ``y``."""
    return line[0] * y + line[1]


# --------------------------------------------------------------------------- #
# Temporal smoothing
# --------------------------------------------------------------------------- #
def ema_line(prev: Optional[LaneLine], new: Optional[LaneLine], alpha: float) -> Optional[LaneLine]:
    """Exponential moving average of two lane lines (component-wise on m, b).

    * ``new is None`` -> keep ``prev`` (coast through a missed detection).
    * ``prev is None`` -> adopt ``new`` immediately (no lag on first lock).
    """
    if new is None:
        return prev
    if prev is None:
        return new
    a = float(np.clip(alpha, 0.0, 1.0))
    return (a * new[0] + (1 - a) * prev[0], a * new[1] + (1 - a) * prev[1])


def initial_state() -> LaneState:
    """Fresh tracker state for the start of a clip."""
    return {"left": None, "right": None, "left_miss": 0, "right_miss": 0}


def update_state(
    state: LaneState,
    left_raw: Optional[LaneLine],
    right_raw: Optional[LaneLine],
    alpha: float,
    max_missed: int,
) -> LaneState:
    """Return a new state with EMA-smoothed lanes and miss counters updated."""
    new_state: LaneState = {}
    for side, raw in (("left", left_raw), ("right", right_raw)):
        miss = 0 if raw is not None else state[f"{side}_miss"] + 1
        line = ema_line(state[side], raw, alpha)
        if miss > max_missed:
            line = None
        new_state[side] = line
        new_state[f"{side}_miss"] = miss
    return new_state


# --------------------------------------------------------------------------- #
# Lane-departure & vehicle edges
# --------------------------------------------------------------------------- #
def lane_offset(
    left: LaneLine, right: LaneLine, y_eval: float, image_width: int
) -> tuple[float, float, float]:
    """Pixel offset of the camera centre from the estimated lane centre.

    Returns:
        ``(lane_center_x, offset_px, offset_ratio)`` where positive offset means
        the vehicle sits *right* of the lane centre and ``offset_ratio`` is the
        offset divided by the lane width at ``y_eval``.
    """
    xl, xr = x_at(left, y_eval), x_at(right, y_eval)
    center = (xl + xr) / 2.0
    width = max(xr - xl, 1.0)
    offset = image_width / 2.0 - center
    return center, offset, offset / width


def departure_warning(offset_ratio: float, threshold: float) -> str:
    """Return ``""``, ``"DRIFTING LEFT"`` or ``"DRIFTING RIGHT"``."""
    if offset_ratio > threshold:
        return "DRIFTING RIGHT"
    if offset_ratio < -threshold:
        return "DRIFTING LEFT"
    return ""


def ego_lane_polygon(
    left: LaneLine, right: LaneLine, y_top: float, y_bottom: float, margin: float = 0.0
) -> Polygon:
    """Polygon between the two lane lines, optionally shrunk inward by ``margin``
    (a fraction of lane width at each row)."""
    pts = []
    for y in (y_bottom, y_top):
        xl, xr = x_at(left, y), x_at(right, y)
        d = (xr - xl) * margin
        pts.append((xl + d, y))
    for y in (y_top, y_bottom):
        xl, xr = x_at(left, y), x_at(right, y)
        d = (xr - xl) * margin
        pts.append((xr - d, y))
    return np.array([[(int(round(x)), int(round(y))) for x, y in pts]], dtype=np.int32)


def vehicle_edge_density(
    edges: Image, polygon: Polygon, lookup_px: int = 0
) -> tuple[float, Optional[tuple[int, int, int, int]]]:
    """Density of *vertical* edge structure inside the ego-lane polygon, plus its bbox.

    Painted road is nearly edge-free once the lane markings are excluded. Shadow
    bands from overpasses produce long *horizontal* edges, so a morphological
    opening with a 1x5 vertical kernel keeps only vertical runs — vehicle sides,
    tail-light housings, window pillars. A high density therefore means
    *something with upright structure*, typically a vehicle ahead.

    Args:
        edges: Full (un-masked) Canny map.
        polygon: Shrunk ego-lane polygon (where a lead vehicle's tyres can be).
        lookup_px: Also search this many pixels *above* the polygon, because a
            vehicle's body rises above the road patch it stands on (often above
            the horizon line and the ROI top).
    """
    mask = np.zeros_like(edges)
    cv2.fillPoly(mask, list(polygon), 255)
    if lookup_px > 0:
        # Pixel y is included if any polygon pixel lies within lookup_px below it.
        kernel = np.ones((lookup_px + 1, 1), np.uint8)
        mask = cv2.dilate(mask, kernel, anchor=(0, 0))
    area = int(np.count_nonzero(mask))
    if area == 0:
        return 0.0, None
    inside = cv2.bitwise_and(edges, mask)
    vertical = cv2.morphologyEx(inside, cv2.MORPH_OPEN, np.ones((5, 1), np.uint8))
    n = int(np.count_nonzero(vertical))
    if n == 0:
        return 0.0, None
    ys, xs = np.nonzero(vertical)
    return n / area, (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))


# --------------------------------------------------------------------------- #
# Drawing
# --------------------------------------------------------------------------- #
def draw_overlay(frame: Image, record: FrameRecord, state: LaneState, roi: Polygon,
                 edges: Image | None = None, vehicle_margin: float = 0.18) -> Image:
    """Render the annotated frame: ROI, lane fill, lines, offset HUD, warnings."""
    out = frame.copy()
    h, w = out.shape[:2]
    cv2.polylines(out, list(roi), True, (180, 180, 180), 1, cv2.LINE_AA)

    left, right = state["left"], state["right"]
    y_bot, y_top = float(roi[0, 0, 1]), float(roi[0, 1, 1])
    warn = record.get("warning", "")

    if left is not None and right is not None:
        poly = ego_lane_polygon(left, right, y_top, y_bot)
        layer = out.copy()
        cv2.fillPoly(layer, list(poly), (0, 0, 220) if warn else (0, 200, 0))
        out = cv2.addWeighted(layer, 0.30, out, 0.70, 0)
        if edges is not None and record.get("vehicle_ahead"):
            vpoly = ego_lane_polygon(left, right, y_top, y_bot, vehicle_margin)
            if record.get("vehicle_bbox"):
                bx1, by1, bx2, by2 = record["vehicle_bbox"]
                patch = edges[by1:by2 + 1, bx1:bx2 + 1] > 0
                out[by1:by2 + 1, bx1:bx2 + 1][patch] = (0, 255, 255)
                x1, y1, x2, y2 = record["vehicle_bbox"]
                cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(out, "VEHICLE EDGES", (x1, max(15, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)

    for line, colour in ((left, (255, 80, 0)), (right, (0, 140, 255))):
        if line is not None:
            p1 = (int(x_at(line, y_bot)), int(y_bot))
            p2 = (int(x_at(line, y_top)), int(y_top))
            cv2.line(out, p1, p2, colour, 5, cv2.LINE_AA)

    # Centre markers: vehicle (white) and lane centre (green/red)
    yb = int(y_bot)
    cv2.line(out, (w // 2, yb - 25), (w // 2, yb + 5), (255, 255, 255), 2)
    if record.get("lane_center_x") is not None:
        lc = int(record["lane_center_x"])
        cv2.line(out, (lc, yb - 25), (lc, yb + 5), (0, 0, 255) if warn else (0, 255, 0), 2)
        cv2.line(out, (lc, yb - 10), (w // 2, yb - 10), (255, 255, 255), 1)

    # HUD
    cv2.rectangle(out, (0, 0), (w, 34), (20, 20, 20), -1)
    if record.get("offset_px") is not None:
        txt = f"offset {record['offset_px']:+.0f}px ({record['offset_ratio']*100:+.0f}% lane)"
    else:
        txt = "offset n/a (lane not locked)"
    det = f"L{'+' if record['left_detected'] else '-'} R{'+' if record['right_detected'] else '-'}"
    cv2.putText(out, f"frame {record['frame']:04d} | {det} | {txt}", (10, 23),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (235, 235, 235), 1, cv2.LINE_AA)
    if warn:
        (tw, _), _ = cv2.getTextSize(f"LANE DEPARTURE: {warn}", cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
        x0 = (w - tw) // 2
        cv2.rectangle(out, (x0 - 12, 44), (x0 + tw + 12, 84), (0, 0, 200), -1)
        cv2.putText(out, f"LANE DEPARTURE: {warn}", (x0, 74),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return out


# --------------------------------------------------------------------------- #
# One frame, end to end
# --------------------------------------------------------------------------- #
def process_frame(
    frame: Image,
    state: LaneState,
    frame_index: int = 0,
    config: dict[str, Any] | None = None,
    annotate: bool = True,
) -> tuple[Optional[Image], LaneState, FrameRecord]:
    """Full pipeline for a single frame.

    Args:
        frame: BGR frame.
        state: Tracker state from the previous frame (``initial_state()`` at start).
        frame_index: Index used in the record and HUD.
        config: Overrides for both preprocessing and lane settings.
        annotate: Skip drawing when only metrics are needed (faster).

    Returns:
        ``(annotated_frame_or_None, new_state, record)``. ``record`` is a flat,
        JSON-serialisable dict suitable for CSV logging and metrics.
    """
    cfg = {**DEFAULT_LANES, **(config or {})}
    edges, masked, roi = preprocess_frame(frame, cfg)
    h, w = edges.shape[:2]

    segments = detect_segments(masked, cfg)
    left_segs, right_segs = separate_segments(segments, w, cfg["min_abs_slope"], cfg["max_abs_slope"])
    left_raw, right_raw = fit_lane_line(left_segs), fit_lane_line(right_segs)
    new_state = update_state(state, left_raw, right_raw, cfg["ema_alpha"], cfg["max_missed_frames"])

    y_bot, y_top = float(roi[0, 0, 1]), float(roi[0, 1, 1])
    record: FrameRecord = {
        "frame": frame_index,
        "n_segments": len(segments),
        "left_detected": left_raw is not None,
        "right_detected": right_raw is not None,
        "raw_center_x": None,
        "left_x": None, "right_x": None, "lane_center_x": None,
        "offset_px": None, "offset_ratio": None, "warning": "",
        "vehicle_density": 0.0, "vehicle_ahead": False, "vehicle_bbox": None,
    }
    if left_raw is not None and right_raw is not None:
        record["raw_center_x"] = (x_at(left_raw, y_bot) + x_at(right_raw, y_bot)) / 2.0
    L, R = new_state["left"], new_state["right"]
    if L is not None:
        record["left_x"] = x_at(L, y_bot)
    if R is not None:
        record["right_x"] = x_at(R, y_bot)
    if L is not None and R is not None and x_at(R, y_bot) > x_at(L, y_bot):
        center, off, ratio = lane_offset(L, R, y_bot, w)
        record.update(lane_center_x=center, offset_px=off, offset_ratio=ratio,
                      warning=departure_warning(ratio, cfg["departure_threshold"]))
        vpoly = ego_lane_polygon(L, R, y_top, y_bot, cfg["vehicle_margin"])
        dens, bbox = vehicle_edge_density(edges, vpoly, int(cfg["vehicle_lookup"] * h))
        tall_enough = bbox is not None and (bbox[3] - bbox[1]) >= cfg["vehicle_min_height"] * h
        record.update(vehicle_density=dens, vehicle_bbox=bbox,
                      vehicle_ahead=bool(dens >= cfg["vehicle_density_threshold"] and tall_enough))

    annotated = draw_overlay(frame, record, new_state, roi, edges, cfg["vehicle_margin"]) if annotate else None
    return annotated, new_state, record
