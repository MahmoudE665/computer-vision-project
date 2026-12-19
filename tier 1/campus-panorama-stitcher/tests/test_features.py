"""Unit tests for feature detection, ratio-test matching and RANSAC."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from stitcher.features import detect_features, estimate_homography, match_pair, ratio_test_match


@pytest.mark.parametrize("method", ["akaze", "orb"])
def test_detect_features_finds_binary_descriptors(textured: np.ndarray, method: str) -> None:
    feats = detect_features(textured, method, max_features=1500)
    assert 100 < len(feats) <= 1500
    assert feats.descriptors is not None and feats.descriptors.dtype == np.uint8
    assert feats.points.shape == (len(feats), 2)


def test_detect_features_on_blank_image_is_empty() -> None:
    feats = detect_features(np.full((200, 200, 3), 128, np.uint8), "akaze")
    assert len(feats) == 0
    assert ratio_test_match(feats.descriptors, feats.descriptors) == []


def test_unknown_method_raises(textured: np.ndarray) -> None:
    with pytest.raises(ValueError):
        detect_features(textured, "sift")  # type: ignore[arg-type]


def test_ratio_test_is_stricter_with_lower_ratio(textured: np.ndarray) -> None:
    a = detect_features(textured, "orb")
    b = detect_features(cv2.GaussianBlur(textured, (3, 3), 0), "orb")
    loose = ratio_test_match(a.descriptors, b.descriptors, 0.9)
    strict = ratio_test_match(a.descriptors, b.descriptors, 0.6)
    assert len(strict) < len(loose)


@pytest.mark.parametrize("method", ["akaze", "orb"])
def test_recovers_known_homography(textured: np.ndarray, method: str) -> None:
    h, w = textured.shape[:2]
    H_true = np.array([[0.97, 0.03, -35.0], [-0.02, 0.99, 12.0], [2e-5, -1e-5, 1.0]])
    warped = cv2.warpPerspective(textured, H_true, (w, h), borderMode=cv2.BORDER_REFLECT_101)
    m = match_pair(0, 1, detect_features(textured, method), detect_features(warped, method))
    assert m.homography is not None
    assert m.inlier_ratio > 0.5
    # Compare where the centre region maps: should agree to within ~1.5 px.
    pts = np.array([[[150, 100]], [[450, 100]], [[450, 300]], [[150, 300]]], np.float64)
    err = np.linalg.norm(
        cv2.perspectiveTransform(pts, m.homography) - cv2.perspectiveTransform(pts, H_true), axis=-1
    )
    assert err.max() < 1.5


def test_estimate_homography_needs_four_points() -> None:
    H, mask = estimate_homography(np.zeros((3, 2), np.float32), np.zeros((3, 2), np.float32))
    assert H is None and mask.shape == (3,) and not mask.any()


def test_pair_match_inverse_round_trip(textured: np.ndarray) -> None:
    shifted = np.roll(textured, 40, axis=1)
    m = match_pair(0, 1, detect_features(textured), detect_features(shifted))
    inv = m.inverted()
    assert (inv.src, inv.dst) == (1, 0)
    assert np.allclose(m.homography @ inv.homography / (m.homography @ inv.homography)[2, 2], np.eye(3), atol=1e-6)
    assert inv.num_inliers == m.num_inliers
