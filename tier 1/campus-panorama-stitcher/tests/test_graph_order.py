"""Tests for automatic ordering via the pairwise match graph."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from stitcher.features import detect_features
from stitcher.graph_order import _maximum_spanning_forest, build_layout, is_plausible_homography


def test_maximum_spanning_forest_prefers_heavy_edges() -> None:
    # Square 0-1-2-3 with a weak diagonal; MST should drop the weakest cycle edges.
    edges = [(0, 1, 100), (1, 2, 90), (2, 3, 80), (3, 0, 10), (0, 2, 5)]
    tree = _maximum_spanning_forest(4, edges)
    assert sorted(tree) == [(0, 1), (1, 2), (2, 3)]


def test_plausibility_rejects_mirror_and_collapse() -> None:
    assert is_plausible_homography(np.eye(3), 100, 100)
    assert not is_plausible_homography(np.diag([-1.0, 1.0, 1.0]), 100, 100)  # mirrored
    assert not is_plausible_homography(np.diag([0.1, 0.1, 1.0]), 100, 100)  # collapsed


def test_recovers_true_order_from_shuffled_views(mock_views) -> None:
    images, names, truth = mock_views
    assert names != truth["true_order"], "fixture should be shuffled to make this test meaningful"
    feats = [detect_features(im, "akaze") for im in images]
    layout = build_layout(feats, [(im.shape[1], im.shape[0]) for im in images])
    detected = [names[i] for i in layout.order]
    assert detected in (truth["true_order"], truth["true_order"][::-1])
    assert len(layout.adjacent_pairs) == len(images) - 1
    # Reference should be an inner image (tree centre), not an end of the chain.
    assert layout.reference not in (layout.order[0], layout.order[-1])


def test_adjacent_homographies_match_ground_truth(mock_views) -> None:
    images, names, truth = mock_views
    H_true = {v["name"]: np.array(v["H_canvas_to_view"]) for v in truth["views"]}
    feats = [detect_features(im, "akaze") for im in images]
    layout = build_layout(feats, [(im.shape[1], im.shape[0]) for im in images])
    h, w = images[0].shape[:2]
    corners = np.array([[[w * 0.25, h * 0.25]], [[w * 0.75, h * 0.25]], [[w * 0.75, h * 0.75]], [[w * 0.25, h * 0.75]]])
    for m in layout.adjacent_pairs:
        gt = H_true[names[m.dst]] @ np.linalg.inv(H_true[names[m.src]])  # src view -> dst view
        err = np.linalg.norm(cv2.perspectiveTransform(corners, m.homography) - cv2.perspectiveTransform(corners, gt), axis=-1)
        assert err.mean() < 2.0, f"{names[m.src]}->{names[m.dst]} mean error {err.mean():.2f}px"


def test_unrelated_image_is_dropped(mock_views) -> None:
    images, _, _ = mock_views
    rng = np.random.default_rng(0)
    noise = (rng.random(images[0].shape) * 255).astype(np.uint8)
    imgs = list(images) + [noise]
    feats = [detect_features(im, "orb") for im in imgs]
    layout = build_layout(feats, [(im.shape[1], im.shape[0]) for im in imgs])
    assert layout.dropped == [len(imgs) - 1]
    assert len(layout.order) == len(images)


def test_no_overlap_raises(textured: np.ndarray) -> None:
    rng = np.random.default_rng(1)
    a = (rng.random(textured.shape) * 255).astype(np.uint8)
    b = (rng.random(textured.shape) * 255).astype(np.uint8)
    feats = [detect_features(a, "orb"), detect_features(b, "orb")]
    with pytest.raises(ValueError):
        build_layout(feats, [(a.shape[1], a.shape[0])] * 2)


def test_single_image_raises(textured: np.ndarray) -> None:
    with pytest.raises(ValueError):
        build_layout([detect_features(textured)], [(textured.shape[1], textured.shape[0])])
