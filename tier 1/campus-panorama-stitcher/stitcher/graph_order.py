"""Automatic image ordering via a pairwise match graph.

Instead of assuming the user passed images left-to-right, every image pair is
matched and verified with RANSAC. Verified pairs become weighted edges
(weight = RANSAC inlier count). A *maximum spanning tree* keeps the strongest
overlap links, the tree's centre becomes the reference frame (minimising the
number of chained homographies and therefore drift), and each image's global
homography is composed along its tree path to the reference.
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from itertools import combinations

import cv2
import numpy as np

from stitcher.features import FeatureSet, PairMatch, match_pair

logger = logging.getLogger(__name__)


@dataclass
class PanoramaLayout:
    """Everything the warper needs plus diagnostics about the ordering graph."""

    reference: int
    order: list[int]  # images left-to-right (or top-to-bottom) in the panorama
    homographies: dict[int, np.ndarray]  # image index -> 3x3 map into reference frame
    adjacent_pairs: list[PairMatch]  # spanning-tree edges, oriented along ``order``
    all_pairs: dict[tuple[int, int], PairMatch] = field(repr=False)
    accepted_edges: list[tuple[int, int]] = field(default_factory=list)
    dropped: list[int] = field(default_factory=list)


def is_plausible_homography(H: np.ndarray, width: int, height: int) -> bool:
    """Reject degenerate or wildly distorting homographies.

    The projected image outline must stay convex, keep its orientation and
    change area by no more than 5x in either direction.
    """
    corners = np.array([[0, 0], [width, 0], [width, height], [0, height]], np.float64)
    proj = cv2.perspectiveTransform(corners.reshape(-1, 1, 2), H).reshape(-1, 2)
    if not np.all(np.isfinite(proj)):
        return False
    if not cv2.isContourConvex(proj.astype(np.float32).reshape(-1, 1, 2)):
        return False
    signed_area = 0.5 * np.sum(proj[:, 0] * np.roll(proj[:, 1], -1) - np.roll(proj[:, 0], -1) * proj[:, 1])
    ratio = signed_area / float(width * height)
    return 0.2 < ratio < 5.0


def is_verified_edge(match: PairMatch, size_src: tuple[int, int], min_inliers: int) -> bool:
    """Brown & Lowe style probabilistic check: inliers > 8 + 0.3 * matches."""
    if match.homography is None:
        return False
    if match.num_inliers < max(min_inliers, 8 + 0.3 * match.num_matches):
        return False
    w, h = size_src
    return is_plausible_homography(match.homography, w, h)


def _maximum_spanning_forest(n: int, weighted: list[tuple[int, int, int]]) -> list[tuple[int, int]]:
    """Kruskal's algorithm on descending weights with union-find."""
    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    tree: list[tuple[int, int]] = []
    for i, j, _w in sorted(weighted, key=lambda e: -e[2]):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj
            tree.append((i, j))
    return tree


def _adjacency(nodes: list[int], edges: list[tuple[int, int]]) -> dict[int, list[int]]:
    adj: dict[int, list[int]] = {v: [] for v in nodes}
    for i, j in edges:
        adj[i].append(j)
        adj[j].append(i)
    return adj


def _bfs_depths(adj: dict[int, list[int]], start: int) -> dict[int, int]:
    depth = {start: 0}
    queue = deque([start])
    while queue:
        v = queue.popleft()
        for u in adj[v]:
            if u not in depth:
                depth[u] = depth[v] + 1
                queue.append(u)
    return depth


def _largest_component(nodes: list[int], edges: list[tuple[int, int]]) -> list[int]:
    adj = _adjacency(nodes, edges)
    seen: set[int] = set()
    best: list[int] = []
    for v in nodes:
        if v in seen:
            continue
        comp = list(_bfs_depths(adj, v).keys())
        seen.update(comp)
        if len(comp) > len(best):
            best = comp
    return sorted(best)


def match_all_pairs(
    features: list[FeatureSet], ratio: float, ransac_threshold: float
) -> dict[tuple[int, int], PairMatch]:
    """Match every unordered pair ``(i, j)`` with ``i < j`` (O(N^2) pairs)."""
    results: dict[tuple[int, int], PairMatch] = {}
    for i, j in combinations(range(len(features)), 2):
        results[(i, j)] = match_pair(i, j, features[i], features[j], ratio, ransac_threshold)
    return results


def build_layout(
    features: list[FeatureSet],
    sizes: list[tuple[int, int]],
    ratio: float = 0.75,
    ransac_threshold: float = 4.0,
    min_inliers: int = 20,
) -> PanoramaLayout:
    """Discover image order and global homographies from unordered inputs.

    Args:
        features: per-image features (index = image id).
        sizes: per-image ``(width, height)``.
        ratio: Lowe ratio-test threshold.
        ransac_threshold: RANSAC reprojection threshold in pixels.
        min_inliers: absolute floor on inliers for an edge to be accepted.

    Raises:
        ValueError: if fewer than two images can be connected.
    """
    n = len(features)
    if n < 2:
        raise ValueError("Need at least two images to build a panorama.")

    pairs = match_all_pairs(features, ratio, ransac_threshold)
    weighted: list[tuple[int, int, int]] = []
    for (i, j), m in pairs.items():
        ok = is_verified_edge(m, sizes[i], min_inliers)
        logger.info(
            "  pair (%d,%d): %4d matches, %4d inliers, ratio %.3f -> %s",
            i, j, m.num_matches, m.num_inliers, m.inlier_ratio, "edge" if ok else "rejected",
        )
        if ok:
            weighted.append((i, j, m.num_inliers))

    accepted = [(i, j) for i, j, _ in weighted]
    component = _largest_component(list(range(n)), accepted)
    if len(component) < 2:
        raise ValueError("No overlapping image pairs survived RANSAC verification.")
    dropped = [v for v in range(n) if v not in component]
    if dropped:
        logger.warning("Images %s do not connect to the main panorama and are skipped.", dropped)

    comp_set = set(component)
    tree = _maximum_spanning_forest(n, [e for e in weighted if e[0] in comp_set and e[1] in comp_set])
    adj = _adjacency(component, tree)

    # Reference = tree centre (minimum eccentricity); ties -> strongest node.
    strength = {v: sum(w for i, j, w in weighted if v in (i, j)) for v in component}
    reference = min(component, key=lambda v: (max(_bfs_depths(adj, v).values()), -strength[v]))

    # Compose homographies outward from the reference with BFS.
    homographies: dict[int, np.ndarray] = {reference: np.eye(3)}
    queue = deque([reference])
    while queue:
        p = queue.popleft()
        for c in adj[p]:
            if c in homographies:
                continue
            key = (min(c, p), max(c, p))
            m = pairs[key] if key[0] == c else pairs[key].inverted()  # now maps c -> p
            H = homographies[p] @ m.homography
            homographies[c] = H / H[2, 2]
            queue.append(c)

    # Order images along the dominant panorama axis using projected centres.
    centres = {}
    for v in component:
        w, h = sizes[v]
        pt = np.array([[[w / 2.0, h / 2.0]]], np.float64)
        centres[v] = cv2.perspectiveTransform(pt, homographies[v]).ravel()
    xs = np.array([centres[v][0] for v in component])
    ys = np.array([centres[v][1] for v in component])
    axis = 0 if np.ptp(xs) >= np.ptp(ys) else 1
    order = sorted(component, key=lambda v: centres[v][axis])
    rank = {v: k for k, v in enumerate(order)}

    adjacent: list[PairMatch] = []
    for i, j in tree:
        a, b = (i, j) if rank[i] < rank[j] else (j, i)
        key = (min(a, b), max(a, b))
        adjacent.append(pairs[key] if key[0] == a else pairs[key].inverted())
    adjacent.sort(key=lambda m: (rank[m.src], rank[m.dst]))

    logger.info("Detected order %s, reference image %d", order, reference)
    return PanoramaLayout(
        reference=reference,
        order=order,
        homographies=homographies,
        adjacent_pairs=adjacent,
        all_pairs=pairs,
        accepted_edges=accepted,
        dropped=dropped,
    )
