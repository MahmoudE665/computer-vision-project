"""Geometry stage: find the page's four corners and rectify it.

Corner detection runs in two tiers:

**Tier 1 — Hough-line intersection (primary).**
    1. ``cv2.HoughLines`` returns infinite lines ``(rho, theta)`` ranked by votes.
    2. Near-duplicate lines are removed with non-maximum suppression that
       understands the ``(rho, theta) == (-rho, theta - pi)`` wrap-around, and
       at most a few lines are kept per 6 deg orientation bin, so dozens of
       parallel wood-grain or fabric lines cannot crowd out the page borders.
    3. Lines are split into two orientation families by comparing their
       *doubled* angle ``(cos 2θ, sin 2θ)`` with that of the strongest line,
       which treats 1° and 179° as neighbours and is fully deterministic.
    4. Every pair from family A x every pair from family B defines a
       quadrilateral via four line intersections. Each candidate is checked
       for convexity, size and sane interior angles, then scored by how much
       of each side lies on detected edges whose *orientation matches the
       side* (structure-tensor normals), with a preference for larger quads.
    5. The winner is refined outward: a side moves to a parallel line just
       outside it when the neighbouring sides keep running on edges into the
       gap. This recovers the true border of pages and ID cards that have a
       coloured header band, whose inner edge is often the stronger one.

    Because a quad is built from *lines* rather than traced edge pixels, it
    survives a corner hidden by a thumb, a torn corner, or a shadow that
    breaks the outline — cases where contour tracing fails.

**Tier 2 — Contour approximation (fallback).**
    The largest convex 4-vertex polygon from ``cv2.approxPolyDP`` on the edge
    map's external contours, then ``cv2.minAreaRect`` of the largest contour.

If both tiers fail, the full frame is used so batch jobs never crash.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from enum import Enum

import cv2
import numpy as np
from numpy.typing import NDArray

from scanner.edges import EdgeMap

ImageU8 = NDArray[np.uint8]
Points = NDArray[np.float32]

# Known physical aspect ratios (long side / short side).
KNOWN_ASPECTS: dict[str, float] = {
    "A4": math.sqrt(2.0),
    "Letter": 11.0 / 8.5,
    "ID-1 card": 85.60 / 53.98,
}


class DetectionMethod(str, Enum):
    """Which tier produced the corners."""

    HOUGH = "hough"
    CONTOUR = "contour"
    FULL_FRAME = "full_frame"


@dataclass(frozen=True)
class CornerConfig:
    """Parameters for :class:`CornerDetector`.

    Attributes:
        hough_threshold_ratio: Hough vote threshold as a fraction of the
            working image's shorter side.
        max_lines: Lines kept after non-maximum suppression.
        lines_per_family: Strongest lines per orientation family considered
            when enumerating quadrilaterals.
        nms_rho: Lines closer than this (px) and ``nms_theta_deg`` are merged.
        nms_theta_deg: Angular tolerance for non-maximum suppression.
        min_area_ratio: Minimum quad area as a fraction of the image.
        min_side_support: Minimum fraction of each side that must lie on edges.
        min_angle_deg: Smallest interior angle allowed (rejects slivers).
        max_angle_deg: Largest interior angle allowed.
        corner_margin: How far outside the frame a corner may lie, as a
            fraction of the image size.
        orientation_tol_deg: Max angle between an edge pixel's normal and a
            candidate side's normal for the pixel to count as support.
        refine_gap_support: Edge support the neighbouring sides need inside
            the gap before :meth:`CornerDetector.refine_outward` moves a side.
        lines_per_angle_bin: Most lines kept per orientation bin (texture cap).
        angle_bin_deg: Width of those orientation bins.
    """

    hough_threshold_ratio: float = 0.12
    max_lines: int = 40
    lines_per_family: int = 10
    nms_rho: float = 8.0
    nms_theta_deg: float = 8.0
    min_area_ratio: float = 0.04
    min_side_support: float = 0.45
    min_angle_deg: float = 50.0
    max_angle_deg: float = 130.0
    corner_margin: float = 0.03
    orientation_tol_deg: float = 60.0
    refine_gap_support: float = 0.6
    lines_per_angle_bin: int = 4
    angle_bin_deg: float = 6.0


@dataclass(frozen=True)
class CornerResult:
    """Detected page corners.

    Attributes:
        corners: ``(4, 2)`` float32 array in *original* image coordinates,
            ordered top-left, top-right, bottom-right, bottom-left.
        method: Which detection tier succeeded.
        score: Confidence in ``[0, 1]`` (perimeter edge support).
    """

    corners: Points
    method: DetectionMethod
    score: float


def order_corners(points: NDArray[np.floating]) -> Points:
    """Order four points as top-left, top-right, bottom-right, bottom-left.

    Sorting by angle around the centroid (rather than the common
    ``x + y`` / ``x - y`` trick) stays correct for pages rotated close to 45°.

    Args:
        points: Any array reshapeable to ``(4, 2)``.

    Returns:
        A new ``(4, 2)`` float32 array in clockwise order from top-left.
    """
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)
    centre = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - centre[1], pts[:, 0] - centre[0])
    pts = pts[np.argsort(angles)]  # left, top, right, bottom -> clockwise (y down)
    start = int(np.argmin(pts.sum(axis=1)))
    return np.roll(pts, -start, axis=0).astype(np.float32)


def line_intersection(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float] | None:
    """Intersect two lines given in Hesse normal form ``(rho, theta)``.

    Args:
        a: First line.
        b: Second line.

    Returns:
        ``(x, y)`` or ``None`` if the lines are (nearly) parallel.
    """
    r1, t1 = a
    r2, t2 = b
    m = np.array([[math.cos(t1), math.sin(t1)], [math.cos(t2), math.sin(t2)]])
    det = float(np.linalg.det(m))
    if abs(det) < 1e-6:
        return None
    x, y = np.linalg.solve(m, np.array([r1, r2]))
    return float(x), float(y)


def line_through(p: NDArray[np.floating], q: NDArray[np.floating]) -> tuple[float, float]:
    """Hesse normal form ``(rho, theta)`` of the line through two points."""
    d = q - p
    theta = math.atan2(float(d[0]), -float(d[1]))  # normal is d rotated by 90 deg
    rho = float(p[0]) * math.cos(theta) + float(p[1]) * math.sin(theta)
    return rho, theta


def interior_angles(quad: Points) -> NDArray[np.float64]:
    """Interior angles (degrees) of an ordered quadrilateral."""
    angles = np.empty(4)
    for i in range(4):
        p_prev, p, p_next = quad[i - 1], quad[i], quad[(i + 1) % 4]
        v1, v2 = p_prev - p, p_next - p
        cos = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9))
        angles[i] = math.degrees(math.acos(max(-1.0, min(1.0, cos))))
    return angles


class CornerDetector:
    """Locate the four corners of a document in an :class:`EdgeMap`."""

    def __init__(self, config: CornerConfig | None = None) -> None:
        """Create a detector.

        Args:
            config: Optional parameters.
        """
        self.config = config or CornerConfig()

    # ------------------------------------------------------------------ public
    def detect(self, edge_map: EdgeMap) -> CornerResult:
        """Run Hough detection, falling back to contours, then the full frame.

        Args:
            edge_map: Output of :class:`scanner.edges.EdgeDetector`.

        Returns:
            Corners in original-image coordinates.
        """
        h, w = edge_map.work_shape
        found = self._detect_hough(edge_map)
        method = DetectionMethod.HOUGH
        if found is None:
            found = self._detect_contour(edge_map)
            method = DetectionMethod.CONTOUR
        if found is None:
            quad = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
            found = (quad, 0.0)
            method = DetectionMethod.FULL_FRAME

        quad, score = found
        corners = order_corners(quad * edge_map.scale)
        return CornerResult(corners=corners, method=method, score=float(score))

    # ------------------------------------------------------------- Hough tier
    def hough_lines(self, edges: ImageU8) -> list[tuple[float, float]]:
        """Detect and de-duplicate infinite lines.

        The vote threshold is lowered progressively until at least four
        distinct lines are found (or a floor is reached).

        Args:
            edges: Thin binary edge map.

        Returns:
            ``(rho, theta)`` pairs, strongest first.
        """
        short_side = min(edges.shape[:2])
        threshold = int(self.config.hough_threshold_ratio * short_side)
        lines: list[tuple[float, float]] = []
        while threshold >= 25:
            raw = cv2.HoughLines(edges, 1, np.pi / 180, threshold)
            if raw is not None:
                lines = self._diversify(self._suppress(
                    [(float(r), float(t)) for r, t in raw[:, 0, :2]]
                ))
                if len(lines) >= 8:
                    break
            threshold = int(threshold * 0.75)
        return self._diversify(lines)[: self.config.max_lines]

    def _diversify(self, lines: list[tuple[float, float]]) -> list[tuple[float, float]]:
        """Cap how many lines may share one orientation bin.

        Wood grain, fabric weave and blinds produce dozens of long parallel
        lines that out-vote a page's shorter borders and would fill every
        slot. A page contributes at most two lines per direction, so keeping
        only the strongest few per bin loses nothing and lets the page's own
        borders into the candidate list.
        """
        cap = self.config.lines_per_angle_bin
        bin_width = math.radians(self.config.angle_bin_deg)
        counts: dict[int, int] = {}
        kept = []
        for rho, theta in lines:
            b = int(theta // bin_width) % int(round(math.pi / bin_width))
            if counts.get(b, 0) < cap:
                counts[b] = counts.get(b, 0) + 1
                kept.append((rho, theta))
        return kept

    def _suppress(self, lines: list[tuple[float, float]]) -> list[tuple[float, float]]:
        """Greedy non-maximum suppression on ``(rho, theta)`` lines."""
        kept: list[tuple[float, float]] = []
        tol_t = math.radians(self.config.nms_theta_deg)
        for rho, theta in lines:
            duplicate = False
            for kr, kt in kept:
                d_t = abs(theta - kt)
                if d_t < tol_t and abs(rho - kr) < self.config.nms_rho:
                    duplicate = True
                elif math.pi - d_t < tol_t and abs(rho + kr) < self.config.nms_rho:
                    duplicate = True  # same line expressed across the theta wrap
                if duplicate:
                    break
            if not duplicate:
                kept.append((rho, theta))
        return kept

    @staticmethod
    def split_families(lines: list[tuple[float, float]]) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
        """Split lines into two orientation families.

        Args:
            lines: ``(rho, theta)`` pairs in descending strength.

        Returns:
            Two lists, each preserving the input (strength) order.
        """
        if len(lines) < 4:
            return [], []
        # Doubled-angle unit vectors make theta and theta + pi identical, so
        # orientation becomes an ordinary direction. Anchor on the strongest
        # line: lines within 45 deg of it (dot > 0 in doubled space) form
        # family A, the rest family B. Deterministic, unlike k-means seeding.
        doubled = np.array([[math.cos(2 * t), math.sin(2 * t)] for _, t in lines])
        same = doubled @ doubled[0] > 0.0
        fam_a = [ln for ln, s_ in zip(lines, same) if s_]
        fam_b = [ln for ln, s_ in zip(lines, same) if not s_]
        return fam_a, fam_b

    def side_support(self, edge_map: EdgeMap, p0: NDArray[np.floating], p1: NDArray[np.floating]) -> float:
        """Fraction of points along ``p0 -> p1`` lying on edges *of matching orientation*.

        A sample counts only if the support mask is set there **and** the local
        edge normal is within ``orientation_tol_deg`` of the side's normal.
        Without the orientation test, a slanted line through wood grain or
        fabric collects "support" from every texture edge it crosses.

        Args:
            edge_map: Edge stage output.
            p0: Segment start ``(x, y)``.
            p1: Segment end ``(x, y)``.

        Returns:
            Value in ``[0, 1]``; samples outside the image count as misses.
        """
        support, normals = edge_map.support, edge_map.normal_angle
        d = p1 - p0
        length = float(np.linalg.norm(d))
        n = max(20, int(length / 3))
        # Skip the last 6% at each end: corners are often rounded or occluded.
        ts = np.linspace(0.06, 0.94, n)
        xs = np.rint(p0[0] + ts * d[0]).astype(int)
        ys = np.rint(p0[1] + ts * d[1]).astype(int)
        h, w = support.shape[:2]
        inside = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        hits = np.zeros(n, dtype=bool)
        xi, yi = xs[inside], ys[inside]
        side_normal = math.atan2(float(d[0]), -float(d[1]))
        diff = np.abs((normals[yi, xi] - side_normal + np.pi / 2) % np.pi - np.pi / 2)
        hits[inside] = (support[yi, xi] > 0) & (diff < math.radians(self.config.orientation_tol_deg))
        return float(hits.mean())

    def score_quad(self, quad: Points, edge_map: EdgeMap) -> float | None:
        """Validate and score a candidate quadrilateral.

        Args:
            quad: Ordered ``(4, 2)`` corners at working resolution.
            edge_map: Edge stage output.

        Returns:
            A score (higher is better) or ``None`` if the quad is rejected.
        """
        cfg = self.config
        h, w = edge_map.work_shape
        mx, my = cfg.corner_margin * w, cfg.corner_margin * h
        if np.any(quad[:, 0] < -mx) or np.any(quad[:, 0] > w - 1 + mx):
            return None
        if np.any(quad[:, 1] < -my) or np.any(quad[:, 1] > h - 1 + my):
            return None
        if not cv2.isContourConvex(quad.reshape(-1, 1, 2)):
            return None
        area_ratio = float(cv2.contourArea(quad)) / float(w * h)
        if area_ratio < cfg.min_area_ratio:
            return None
        angles = interior_angles(quad)
        if angles.min() < cfg.min_angle_deg or angles.max() > cfg.max_angle_deg:
            return None
        sides = [self.side_support(edge_map, quad[i], quad[(i + 1) % 4]) for i in range(4)]
        if min(sides) < cfg.min_side_support:
            return None
        # Reward consistent support on all four sides, and larger quads: when
        # both the page outline and an inner box (header band, photo, table)
        # are well supported, the outermost one is the page.
        return (0.5 * float(np.mean(sides)) + 0.5 * min(sides)) * area_ratio**0.5

    def _detect_hough(self, edge_map: EdgeMap) -> tuple[Points, float] | None:
        """Tier 1: best-scoring quad from Hough-line intersections."""
        lines = self.hough_lines(edge_map.edges)
        fam_a, fam_b = self.split_families(lines)
        k = self.config.lines_per_family
        fam_a, fam_b = fam_a[:k], fam_b[:k]
        if len(fam_a) < 2 or len(fam_b) < 2:
            return None

        best: tuple[Points, float] | None = None
        best_score = -1.0
        for a1, a2 in itertools.combinations(fam_a, 2):
            for b1, b2 in itertools.combinations(fam_b, 2):
                pts = [line_intersection(a1, b1), line_intersection(a1, b2),
                       line_intersection(a2, b2), line_intersection(a2, b1)]
                if any(p is None for p in pts):
                    continue
                quad = order_corners(np.array(pts, dtype=np.float32))
                score = self.score_quad(quad, edge_map)
                if score is not None and score > best_score:
                    best_score, best = score, (quad, score)
        if best is None:
            return None
        quad = self.refine_outward(best[0], lines, edge_map)
        h, w = edge_map.work_shape
        quad[:, 0] = np.clip(quad[:, 0], 0, w - 1)
        quad[:, 1] = np.clip(quad[:, 1], 0, h - 1)
        # Report the raw perimeter support as the confidence score.
        sides = [self.side_support(edge_map, quad[i], quad[(i + 1) % 4]) for i in range(4)]
        return quad, float(np.mean(sides))

    def refine_outward(self, quad: Points, lines: list[tuple[float, float]], edge_map: EdgeMap) -> Points:
        """Push sides outward onto parallel lines when the evidence says so.

        Documents with a coloured header band, or ID cards with a dark top
        strip, produce two strong parallel edges: the band's inner edge and
        the page's true border. The inner edge often scores better. For each
        side we try every roughly parallel Hough line lying just outside it
        and accept the move only if

        * the new side is itself supported by edges, and
        * both neighbouring sides keep running on edges into the gap
          (true for a band at the page border, false for a random line in
          the background).

        Args:
            quad: Ordered quad at working resolution.
            lines: All Hough lines that were considered.
            edge_map: Edge stage output.

        Returns:
            The (possibly) expanded quad.
        """
        cfg = self.config
        quad = quad.copy()
        tol = math.radians(12.0)
        for _ in range(2):
            changed = False
            for i in range(4):
                a, b = quad[i], quad[(i + 1) % 4]
                prev_pt, next_pt = quad[i - 1], quad[(i + 2) % 4]
                side_rho, side_theta = line_through(a, b)
                adj_a = line_through(prev_pt, a)
                adj_b = line_through(next_pt, b)
                centre = quad.mean(axis=0)
                limit = 0.35 * min(np.linalg.norm(a - prev_pt), np.linalg.norm(b - next_pt))
                best_move: tuple[float, NDArray[np.float32], NDArray[np.float32]] | None = None
                for rho, theta in lines:
                    d_t = abs((theta - side_theta + math.pi / 2) % math.pi - math.pi / 2)
                    if d_t > tol:
                        continue
                    pa = line_intersection((rho, theta), adj_a)
                    pb = line_intersection((rho, theta), adj_b)
                    if pa is None or pb is None:
                        continue
                    na = np.array(pa, dtype=np.float32)
                    nb = np.array(pb, dtype=np.float32)
                    move = 0.5 * (np.linalg.norm(na - a) + np.linalg.norm(nb - b))
                    outward = np.linalg.norm((na + nb) / 2 - centre) > np.linalg.norm((a + b) / 2 - centre)
                    if not outward or move < 4.0 or move > limit:
                        continue
                    if self.side_support(edge_map, na, nb) < cfg.min_side_support:
                        continue
                    if min(self.side_support(edge_map, a, na), self.side_support(edge_map, b, nb)) < cfg.refine_gap_support:
                        continue
                    if best_move is None or move > best_move[0]:
                        best_move = (move, na, nb)
                if best_move is not None:
                    candidate = quad.copy()
                    candidate[i], candidate[(i + 1) % 4] = best_move[1], best_move[2]
                    if self.score_quad(candidate, edge_map) is not None:
                        quad = candidate
                        changed = True
            if not changed:
                break
        return quad

    # ----------------------------------------------------------- contour tier
    def _detect_contour(self, edge_map: EdgeMap) -> tuple[Points, float] | None:
        """Tier 2: largest convex 4-gon from contour approximation."""
        h, w = edge_map.work_shape
        contours, _ = cv2.findContours(edge_map.support, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:8]
        min_area = self.config.min_area_ratio * w * h
        for cnt in contours:
            if cv2.contourArea(cnt) < min_area:
                break
            hull = cv2.convexHull(cnt)
            peri = cv2.arcLength(hull, True)
            for eps in (0.02, 0.03, 0.05):
                approx = cv2.approxPolyDP(hull, eps * peri, True)
                if len(approx) == 4 and cv2.isContourConvex(approx):
                    quad = order_corners(approx.astype(np.float32))
                    sides = [self.side_support(edge_map, quad[i], quad[(i + 1) % 4]) for i in range(4)]
                    return quad, float(np.mean(sides))
        if contours and cv2.contourArea(contours[0]) >= min_area:
            box = cv2.boxPoints(cv2.minAreaRect(contours[0])).astype(np.float32)
            return order_corners(box), 0.25
        return None


class PerspectiveWarper:
    """Rectify a quadrilateral region to a flat, front-on page."""

    def __init__(
        self,
        snap_aspect: bool = True,
        aspect_tolerance: float = 0.08,
        max_side: int = 2200,
        crop_margin: float = 0.012,
    ) -> None:
        """Create a warper.

        Args:
            snap_aspect: Snap the output to a known paper/ID-card ratio when
                the measured ratio is within ``aspect_tolerance``. Perspective
                foreshortening biases measured ratios, so this noticeably
                improves output proportions.
            aspect_tolerance: Relative tolerance for snapping.
            max_side: Cap on the output's long side (px).
            crop_margin: Fraction trimmed from every side after warping, so
                a few pixels of corner error never leave a strip of desk
                (which thresholds into a dashed black border).
        """
        self.snap_aspect = snap_aspect
        self.aspect_tolerance = aspect_tolerance
        self.max_side = max_side
        self.crop_margin = crop_margin

    def output_size(self, corners: Points) -> tuple[int, int]:
        """Estimate the rectified ``(width, height)`` from corner distances.

        Args:
            corners: Ordered TL, TR, BR, BL corners.

        Returns:
            Output width and height in pixels.
        """
        tl, tr, br, bl = corners
        width = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))
        height = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))
        width, height = float(max(width, 1.0)), float(max(height, 1.0))

        if self.snap_aspect:
            long_side, short_side = max(width, height), min(width, height)
            ratio = long_side / short_side
            name, target = min(KNOWN_ASPECTS.items(), key=lambda kv: abs(kv[1] - ratio))
            if abs(target - ratio) / target <= self.aspect_tolerance:
                short_side = long_side / target
                if width >= height:
                    width, height = long_side, short_side
                else:
                    width, height = short_side, long_side

        scale = min(1.0, self.max_side / max(width, height))
        return max(1, round(width * scale)), max(1, round(height * scale))

    def homography(self, corners: Points, size: tuple[int, int]) -> NDArray[np.float64]:
        """3x3 homography mapping ``corners`` onto a ``size`` rectangle."""
        w, h = size
        dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
        return cv2.getPerspectiveTransform(order_corners(corners), dst)

    def warp(self, image: ImageU8, corners: Points) -> ImageU8:
        """Apply the homography with ``cv2.warpPerspective``.

        Args:
            image: Original full-resolution photo.
            corners: Page corners in that photo's coordinates.

        Returns:
            The rectified page.
        """
        size = self.output_size(order_corners(corners))
        matrix = self.homography(corners, size)
        page = cv2.warpPerspective(image, matrix, size, flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        w, h = size
        mx, my = round(w * self.crop_margin), round(h * self.crop_margin)
        if self.crop_margin > 0 and w > 2 * mx + 10 and h > 2 * my + 10:
            page = page[my : h - my, mx : w - mx]
        return page
