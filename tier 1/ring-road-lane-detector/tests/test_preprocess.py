"""Unit tests for pipeline.preprocess."""

import numpy as np

from pipeline.preprocess import (
    apply_roi_mask,
    canny_edges,
    gaussian_blur,
    preprocess_frame,
    roi_vertices,
    to_grayscale,
)


def test_to_grayscale_shapes() -> None:
    bgr = np.zeros((10, 20, 3), np.uint8)
    assert to_grayscale(bgr).shape == (10, 20)
    gray = np.ones((10, 20), np.uint8)
    out = to_grayscale(gray)
    assert out.shape == (10, 20) and out is not gray  # copy, not alias


def test_gaussian_blur_accepts_even_kernel() -> None:
    img = np.zeros((21, 21), np.uint8)
    img[10, 10] = 255
    out = gaussian_blur(img, 4)  # bumped to 5
    assert out[10, 10] < 255 and out[10, 12] > 0


def test_canny_is_binary_and_swaps_thresholds() -> None:
    img = np.zeros((50, 50), np.uint8)
    img[:, 25:] = 200
    edges = canny_edges(img, 150, 50)
    assert set(np.unique(edges)) <= {0, 255}
    assert edges[:, 24:26].any()


def test_roi_vertices_is_symmetric_trapezoid() -> None:
    poly = roi_vertices(540, 960)
    assert poly.shape == (1, 4, 2)
    (blx, bly), (tlx, tly), (trx, try_), (brx, bry) = poly[0]
    assert bly == bry > tly == try_
    assert abs((blx + brx) / 2 - 480) <= 1 and abs((tlx + trx) / 2 - 480) <= 1
    assert brx - blx > trx - tlx


def test_apply_roi_mask_zeroes_outside() -> None:
    edges = np.full((540, 960), 255, np.uint8)
    masked = apply_roi_mask(edges, roi_vertices(540, 960))
    assert masked[0, 0] == 0 and masked[539, 0] == 0  # sky and bonnet corners
    assert masked[480, 480] == 255                     # inside trapezoid
    assert edges[0, 0] == 255                          # input untouched


def test_preprocess_frame_outputs(road_image: np.ndarray) -> None:
    edges, masked, poly = preprocess_frame(road_image)
    assert edges.shape == masked.shape == road_image.shape[:2]
    assert np.count_nonzero(masked) <= np.count_nonzero(edges)
    assert np.count_nonzero(masked) > 100
    assert poly.dtype == np.int32
