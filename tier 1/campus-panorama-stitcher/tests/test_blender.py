"""Tests for canvas computation, inverse warping, gain compensation and blending."""

from __future__ import annotations

import numpy as np
import pytest

from stitcher.blender import (
    WarpedImage,
    apply_gains,
    blend_feather,
    blend_multiband,
    compute_canvas,
    compute_gains,
    crop_to_valid,
    inverse_warp,
)


def _translate(tx: float, ty: float) -> np.ndarray:
    return np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]], np.float64)


def test_compute_canvas_covers_all_images() -> None:
    T, (w, h) = compute_canvas({0: np.eye(3), 1: _translate(60, -10)}, {0: (100, 50), 1: (100, 50)})
    assert (w, h) == (160, 60)
    assert np.allclose(T, _translate(0, 10))


def test_compute_canvas_rejects_runaway() -> None:
    H = np.array([[1, 0, 0], [0, 1, 0], [-0.00999, 0, 1]], np.float64)  # near-singular perspective
    with pytest.raises(ValueError):
        compute_canvas({0: H}, {0: (100, 100)})


def test_inverse_warp_translation_is_exact() -> None:
    img = np.random.default_rng(0).integers(0, 255, (40, 60, 3), dtype=np.uint8)
    warped, mask = inverse_warp(img, _translate(10, 5), (80, 50), margin=0)
    assert np.array_equal(warped[5:45, 10:70], img)
    assert mask[5:45, 10:70].all() and int(mask.sum()) // 255 == 40 * 60
    assert not mask[:5].any() and not mask[:, :10].any()


def _two_overlapping(v1: int, v2: int) -> list[WarpedImage]:
    a = np.zeros((40, 100, 3), np.uint8)
    b = np.zeros((40, 100, 3), np.uint8)
    ma = np.zeros((40, 100), np.uint8)
    mb = np.zeros((40, 100), np.uint8)
    a[:, :60], ma[:, :60] = v1, 255
    b[:, 40:], mb[:, 40:] = v2, 255
    return [WarpedImage(0, a, ma), WarpedImage(1, b, mb)]


@pytest.mark.parametrize("blend", [blend_feather, blend_multiband])
def test_blend_constant_images_is_identity(blend) -> None:
    out = blend(_two_overlapping(120, 120))
    assert out.shape == (40, 100, 3)
    assert np.abs(out.astype(int) - 120).max() <= 1


@pytest.mark.parametrize("blend", [blend_feather, blend_multiband])
def test_blend_transitions_smoothly(blend) -> None:
    out = blend(_two_overlapping(50, 200))[20, :, 0].astype(int)
    assert abs(out[2] - 50) <= 3 and abs(out[-3] - 200) <= 3
    assert np.all(np.diff(out[30:70]) >= -1), "transition should be monotonic"
    assert 60 < out[50] < 190


def test_gain_compensation_equalises_exposure() -> None:
    warped = _two_overlapping(100, 140)
    gains = compute_gains(warped)
    assert gains[0] > 1.0 > gains[1]
    fixed = apply_gains(warped, gains)
    m0 = fixed[0].image[:, 45:55].mean()
    m1 = fixed[1].image[:, 45:55].mean()
    assert abs(m0 - m1) < abs(100 - 140) * 0.3  # prior on gain=1 keeps it from fully closing


def test_crop_to_valid_trims_empty_border() -> None:
    pano = np.zeros((10, 10, 3), np.uint8)
    cov = np.zeros((10, 10), bool)
    cov[2:7, 3:9] = True
    assert crop_to_valid(pano, cov).shape == (5, 6, 3)
