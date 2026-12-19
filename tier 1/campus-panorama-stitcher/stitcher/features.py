"""Feature detection, ratio-test matching and RANSAC homography estimation.

Both supported detectors (AKAZE and ORB) produce *binary* descriptors, so a
single Hamming-distance brute-force matcher serves both. That keeps the
matching path identical and makes the two detectors directly comparable.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Literal

import cv2
import numpy as np

logger = logging.getLogger(__name__)

FeatureMethod = Literal["akaze", "orb"]


@dataclass
class FeatureSet:
    """Keypoints and descriptors extracted from one image."""

    points: np.ndarray  # (N, 2) float32 pixel coordinates (x, y)
    descriptors: np.ndarray | None  # (N, D) uint8 binary descriptors
    keypoints: list[cv2.KeyPoint] = field(default_factory=list, repr=False)

    def __len__(self) -> int:
        return int(self.points.shape[0])


@dataclass
class PairMatch:
    """Result of matching image ``src`` against image ``dst``.

    ``homography`` maps homogeneous pixel coordinates of ``src`` into ``dst``.
    """

    src: int
    dst: int
    src_points: np.ndarray  # (M, 2) ratio-test survivors in src
    dst_points: np.ndarray  # (M, 2) corresponding points in dst
    homography: np.ndarray | None  # (3, 3) float64 or None if estimation failed
    inlier_mask: np.ndarray  # (M,) bool

    @property
    def num_matches(self) -> int:
        """Number of tentative correspondences that passed the ratio test."""
        return int(self.src_points.shape[0])

    @property
    def num_inliers(self) -> int:
        """Number of correspondences RANSAC kept as geometrically consistent."""
        return int(self.inlier_mask.sum())

    @property
    def inlier_ratio(self) -> float:
        """Inliers divided by ratio-test matches (0.0 when there are none)."""
        return self.num_inliers / self.num_matches if self.num_matches else 0.0

    def inverted(self) -> "PairMatch":
        """Return the same match seen from ``dst`` to ``src``."""
        H_inv = None if self.homography is None else np.linalg.inv(self.homography)
        return PairMatch(
            src=self.dst,
            dst=self.src,
            src_points=self.dst_points,
            dst_points=self.src_points,
            homography=H_inv,
            inlier_mask=self.inlier_mask,
        )


def _create_detector(method: FeatureMethod, max_features: int) -> cv2.Feature2D:
    """Instantiate a detector, coping with OpenCV 4 vs 5 namespaces.

    OpenCV 5 moved AKAZE into the contrib ``xfeatures2d`` module, while
    OpenCV 4 exposes it as ``cv2.AKAZE_create``.
    """
    if method == "orb":
        return cv2.ORB_create(nfeatures=max_features, scaleFactor=1.2, nlevels=8, fastThreshold=10)
    if method == "akaze":
        factory = getattr(cv2, "AKAZE_create", None)
        if factory is None and hasattr(cv2, "xfeatures2d"):
            factory = getattr(cv2.xfeatures2d, "AKAZE_create", None)
        if factory is None:
            raise RuntimeError(
                "AKAZE is unavailable in this OpenCV build; install "
                "opencv-contrib-python-headless or use --features orb."
            )
        return factory(threshold=0.0008)
    raise ValueError(f"Unknown feature method: {method!r} (expected 'akaze' or 'orb')")


def to_gray(image: np.ndarray) -> np.ndarray:
    """Convert a BGR/BGRA/grayscale uint8 image to single-channel grayscale."""
    if image.ndim == 2:
        return image
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def detect_features(
    image: np.ndarray, method: FeatureMethod = "akaze", max_features: int = 4000
) -> FeatureSet:
    """Detect keypoints and compute binary descriptors.

    Args:
        image: uint8 image (BGR or grayscale).
        method: ``"akaze"`` (default, scale/rotation robust) or ``"orb"`` (fast).
        max_features: cap on keypoints kept; AKAZE keeps the strongest responses.

    Returns:
        A :class:`FeatureSet` (possibly empty for texture-less images).
    """
    detector = _create_detector(method, max_features)
    keypoints, descriptors = detector.detectAndCompute(to_gray(image), None)
    keypoints = list(keypoints)
    if descriptors is not None and len(keypoints) > max_features:
        order = np.argsort([-kp.response for kp in keypoints])[:max_features]
        keypoints = [keypoints[i] for i in order]
        descriptors = descriptors[order]
    points = np.array([kp.pt for kp in keypoints], dtype=np.float32).reshape(-1, 2)
    return FeatureSet(points=points, descriptors=descriptors, keypoints=keypoints)


def ratio_test_match(
    desc_a: np.ndarray | None, desc_b: np.ndarray | None, ratio: float = 0.75
) -> list[tuple[int, int]]:
    """Lowe's ratio test with a Hamming brute-force k-NN matcher.

    Returns ``(index_in_a, index_in_b)`` pairs whose best distance is below
    ``ratio`` times the second-best distance.
    """
    if desc_a is None or desc_b is None or len(desc_a) < 2 or len(desc_b) < 2:
        return []
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    knn = matcher.knnMatch(desc_a, desc_b, k=2)
    good: list[tuple[int, int]] = []
    for pair in knn:
        if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance:
            good.append((pair[0].queryIdx, pair[0].trainIdx))
    return good


def estimate_homography(
    src_points: np.ndarray, dst_points: np.ndarray, ransac_threshold: float = 4.0
) -> tuple[np.ndarray | None, np.ndarray]:
    """Robustly fit a homography with RANSAC.

    Returns:
        ``(H, inlier_mask)``; ``H`` is ``None`` when fewer than 4 matches exist
        or RANSAC fails to find a model.
    """
    n = int(src_points.shape[0])
    if n < 4:
        return None, np.zeros(n, dtype=bool)
    H, mask = cv2.findHomography(
        src_points, dst_points, cv2.RANSAC, ransac_threshold, maxIters=5000, confidence=0.999
    )
    if H is None or mask is None:
        return None, np.zeros(n, dtype=bool)
    return H.astype(np.float64), mask.ravel().astype(bool)


def match_pair(
    i: int,
    j: int,
    feats_i: FeatureSet,
    feats_j: FeatureSet,
    ratio: float = 0.75,
    ransac_threshold: float = 4.0,
) -> PairMatch:
    """Match image ``i`` to image ``j`` and estimate the ``i -> j`` homography."""
    pairs = ratio_test_match(feats_i.descriptors, feats_j.descriptors, ratio)
    if pairs:
        idx_i, idx_j = map(list, zip(*pairs))
        src = feats_i.points[idx_i]
        dst = feats_j.points[idx_j]
    else:
        src = np.empty((0, 2), np.float32)
        dst = np.empty((0, 2), np.float32)
    H, mask = estimate_homography(src, dst, ransac_threshold)
    result = PairMatch(i, j, src, dst, H, mask)
    logger.debug(
        "pair %d->%d: %d ratio matches, %d inliers (%.1f%%)",
        i, j, result.num_matches, result.num_inliers, 100 * result.inlier_ratio,
    )
    return result
