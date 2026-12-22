"""Core image-processing functions for MasryCoin Vision.

Pipeline: grayscale/blur -> HoughCircles -> circle feature extraction ->
size + bimetallic appearance classification -> annotated output.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np


DENOMINATIONS = {
    "25 Piastres": 0.25,
    "50 Piastres": 0.50,
    "1 Egyptian Pound": 1.00,
    "Needs Review": 0.0,
}


@dataclass
class CoinDetection:
    coin_id: int
    x: int
    y: int
    radius_px: int
    diameter_mm: Optional[float]
    denomination: str
    confidence: float
    appearance_note: str

    def to_dict(self) -> dict:
        return asdict(self)


def decode_image(image_bytes: bytes) -> np.ndarray:
    """Decode uploaded image bytes into an OpenCV BGR image."""
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("The uploaded file could not be read as an image.")
    return image


def _circle_is_duplicate(candidate: Tuple[int, int, int], accepted: Iterable[Tuple[int, int, int]]) -> bool:
    x, y, r = candidate
    for ax, ay, ar in accepted:
        distance = float(np.hypot(x - ax, y - ay))
        if distance < 0.55 * (r + ar):
            return True
    return False


def detect_circles(
    image_bgr: np.ndarray,
    min_radius: int = 22,
    max_radius: int = 180,
    min_distance: int = 65,
    param1: int = 115,
    param2: int = 32,
    max_processing_width: int = 1400,
) -> List[Tuple[int, int, int]]:
    """Detect coin-like circles using HoughCircles.

    Radius arguments are in original-image pixels. The image is resized only
    for processing, then detections are mapped back to original coordinates.
    """
    if image_bgr is None or image_bgr.size == 0:
        return []

    height, width = image_bgr.shape[:2]
    scale = min(1.0, max_processing_width / float(max(width, height)))
    if scale < 1.0:
        working = cv2.resize(
            image_bgr,
            (int(width * scale), int(height * scale)),
            interpolation=cv2.INTER_AREA,
        )
    else:
        working = image_bgr.copy()

    gray = cv2.cvtColor(working, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    gray = cv2.medianBlur(gray, 5)

    min_r_scaled = max(5, int(round(min_radius * scale)))
    max_r_scaled = max(min_r_scaled + 2, int(round(max_radius * scale)))
    min_dist_scaled = max(10, int(round(min_distance * scale)))

    circles = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=min_dist_scaled,
        param1=param1,
        param2=param2,
        minRadius=min_r_scaled,
        maxRadius=max_r_scaled,
    )

    if circles is None:
        return []

    candidates = [tuple(int(round(v / scale)) for v in circle) for circle in circles[0]]
    # Prefer larger, more complete coin boundaries and suppress duplicate circles.
    candidates.sort(key=lambda item: item[2], reverse=True)
    accepted: List[Tuple[int, int, int]] = []
    for candidate in candidates:
        x, y, r = candidate
        if x - r < 0 or y - r < 0 or x + r >= width or y + r >= height:
            # Border circles are allowed, but crop-based classification has less data.
            pass
        if not _circle_is_duplicate(candidate, accepted):
            accepted.append(candidate)
    return sorted(accepted, key=lambda item: (item[1], item[0]))


def measure_bimetallic_signature(image_bgr: np.ndarray, x: int, y: int, radius: int) -> Tuple[bool, float]:
    """Estimate whether a coin has a visually distinct center and outer ring.

    This is a simple appearance cue, not a guaranteed authentication test.
    The score is based on the LAB-color distance between the center and rim.
    """
    h, w = image_bgr.shape[:2]
    x0, x1 = max(0, x - radius), min(w, x + radius + 1)
    y0, y1 = max(0, y - radius), min(h, y + radius + 1)
    patch = image_bgr[y0:y1, x0:x1]
    if patch.size == 0 or radius < 8:
        return False, 0.0

    yy, xx = np.ogrid[: patch.shape[0], : patch.shape[1]]
    cx, cy = x - x0, y - y0
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    normalized = dist / float(radius)

    # Ignore the extreme edge, which often contains background and highlights.
    center_mask = normalized <= 0.40
    rim_mask = (normalized >= 0.68) & (normalized <= 0.88)
    if center_mask.sum() < 20 or rim_mask.sum() < 20:
        return False, 0.0

    lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).astype(np.float32)
    center_mean = np.mean(lab[center_mask], axis=0)
    rim_mean = np.mean(lab[rim_mask], axis=0)
    color_distance = float(np.linalg.norm(center_mean - rim_mean))

    # A conservative threshold avoids treating every shadowed coin as bimetallic.
    return color_distance >= 22.0, color_distance


def classify_coin(
    diameter_mm: Optional[float],
    is_bimetallic: bool,
    color_distance: float,
    diameter_25p_mm: float = 21.0,
    diameter_50p_mm: float = 25.0,
    tolerance_mm: float = 2.2,
) -> Tuple[str, float, str]:
    """Classify a coin using its calibrated diameter and appearance cue.

    Bimetallic appearance is used as a secondary cue for the one-pound coin.
    Because coin designs and sizes can vary, uncertain cases are sent for review.
    """
    if is_bimetallic:
        confidence = min(0.94, 0.62 + max(0.0, color_distance - 22.0) / 120.0)
        return "1 Egyptian Pound", confidence, f"Distinct center/rim colors (LAB distance {color_distance:.1f})"

    if diameter_mm is None:
        return "Needs Review", 0.0, "Calibration is required for size-based classification"

    distance_25 = abs(diameter_mm - diameter_25p_mm)
    distance_50 = abs(diameter_mm - diameter_50p_mm)

    # Pick the nearest configured reference only when it is clearly closer.
    # A tie or near-tie is sent to manual review instead of being guessed.
    if abs(distance_25 - distance_50) < 0.45:
        return "Needs Review", 0.0, "Diameter is too close to both reference classes"

    if distance_25 <= tolerance_mm and distance_25 < distance_50:
        confidence = max(0.50, 0.93 - (distance_25 / tolerance_mm) * 0.35)
        return "25 Piastres", confidence, f"Diameter match: {diameter_mm:.1f} mm"
    if distance_50 <= tolerance_mm and distance_50 < distance_25:
        confidence = max(0.50, 0.93 - (distance_50 / tolerance_mm) * 0.35)
        return "50 Piastres", confidence, f"Diameter match: {diameter_mm:.1f} mm"

    return "Needs Review", 0.0, f"Diameter {diameter_mm:.1f} mm did not match configured ranges"


def analyze_image(
    image_bgr: np.ndarray,
    pixels_per_mm: Optional[float] = 4.0,
    min_radius: int = 22,
    max_radius: int = 180,
    min_distance: int = 65,
    param1: int = 115,
    param2: int = 32,
    diameter_25p_mm: float = 21.0,
    diameter_50p_mm: float = 25.0,
    tolerance_mm: float = 2.2,
) -> Tuple[List[CoinDetection], np.ndarray]:
    """Run the full detection and classification pipeline."""
    circles = detect_circles(
        image_bgr,
        min_radius=min_radius,
        max_radius=max_radius,
        min_distance=min_distance,
        param1=param1,
        param2=param2,
    )

    detections: List[CoinDetection] = []
    annotated = image_bgr.copy()

    for index, (x, y, radius) in enumerate(circles, start=1):
        bimetallic, color_distance = measure_bimetallic_signature(image_bgr, x, y, radius)
        diameter_mm = (2.0 * radius / pixels_per_mm) if pixels_per_mm and pixels_per_mm > 0 else None
        denomination, confidence, note = classify_coin(
            diameter_mm=diameter_mm,
            is_bimetallic=bimetallic,
            color_distance=color_distance,
            diameter_25p_mm=diameter_25p_mm,
            diameter_50p_mm=diameter_50p_mm,
            tolerance_mm=tolerance_mm,
        )

        detections.append(
            CoinDetection(
                coin_id=index,
                x=x,
                y=y,
                radius_px=radius,
                diameter_mm=round(diameter_mm, 2) if diameter_mm is not None else None,
                denomination=denomination,
                confidence=round(confidence, 2),
                appearance_note=note,
            )
        )

        color = (35, 190, 120) if denomination != "Needs Review" else (30, 165, 245)
        cv2.circle(annotated, (x, y), radius, color, 3)
        cv2.circle(annotated, (x, y), 4, (255, 255, 255), -1)
        label = f"#{index} {denomination}"
        font_scale = max(0.48, min(0.75, radius / 95.0))
        (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
        label_x = max(4, min(x - text_w // 2, annotated.shape[1] - text_w - 4))
        label_y = max(text_h + 6, y - radius - 8)
        cv2.rectangle(
            annotated,
            (label_x - 3, label_y - text_h - 5),
            (label_x + text_w + 3, label_y + baseline + 3),
            (20, 28, 38),
            -1,
        )
        cv2.putText(
            annotated,
            label,
            (label_x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return detections, annotated


def summarize_detections(detections: Iterable[CoinDetection], overrides: Optional[Dict[int, str]] = None) -> dict:
    """Create denomination counts and total value, applying user corrections."""
    overrides = overrides or {}
    counts = {name: 0 for name in DENOMINATIONS if name != "Needs Review"}
    total = 0.0
    review_count = 0
    rows = []

    for detection in detections:
        denomination = overrides.get(detection.coin_id, detection.denomination)
        if denomination not in DENOMINATIONS:
            denomination = "Needs Review"
        if denomination == "Needs Review":
            review_count += 1
            value = 0.0
        else:
            counts[denomination] += 1
            value = DENOMINATIONS[denomination]
            total += value
        rows.append({
            "Coin #": detection.coin_id,
            "Denomination": denomination,
            "Value (EGP)": value,
            "Diameter (mm)": detection.diameter_mm,
            "Confidence": detection.confidence,
            "Review Note": detection.appearance_note,
        })

    return {
        "counts": counts,
        "total": round(total, 2),
        "coin_count": len(rows),
        "review_count": review_count,
        "rows": rows,
    }


def encode_png(image_bgr: np.ndarray) -> bytes:
    success, encoded = cv2.imencode(".png", image_bgr)
    if not success:
        raise ValueError("Could not encode the annotated image.")
    return encoded.tobytes()
