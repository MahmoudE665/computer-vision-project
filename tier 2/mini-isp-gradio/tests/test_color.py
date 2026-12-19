"""Tests for isp.color: white balance and colour-correction matrices."""

from __future__ import annotations

import numpy as np
import pytest

from isp.bayer import demosaic_bilinear, mosaic
from isp.color import (
    DEFAULT_CCM,
    SENSOR_CROSSTALK,
    apply_color_matrix,
    apply_white_balance,
    apply_white_balance_cfa,
    blend_ccm,
    gray_world_gains,
    gray_world_gains_cfa,
    white_patch_gains,
)


def test_white_balance_scales_channels() -> None:
    rgb = np.full((2, 2, 3), 0.5, dtype=np.float32)
    out = apply_white_balance(rgb, (2.0, 1.0, 0.5))
    np.testing.assert_allclose(out[0, 0], [1.0, 0.5, 0.25])


@pytest.mark.parametrize("bad", [(1.0, 1.0), (1.0, 0.0, 1.0), (-1.0, 1.0, 1.0)])
def test_white_balance_rejects_bad_gains(bad: tuple[float, ...]) -> None:
    with pytest.raises(ValueError):
        apply_white_balance(np.zeros((1, 1, 3)), bad)


def test_gray_world_recovers_inverse_tint() -> None:
    rng = np.random.default_rng(3)
    grey = rng.uniform(0.1, 0.6, (64, 64, 1)).repeat(3, axis=2).astype(np.float32)
    tint = np.array([0.5, 1.0, 0.8], dtype=np.float32)
    gains = gray_world_gains(grey * tint)
    np.testing.assert_allclose(gains, 1.0 / tint, rtol=1e-3)
    gains_cfa = gray_world_gains_cfa(mosaic(grey * tint, "RGGB"), "RGGB")
    np.testing.assert_allclose(gains_cfa, 1.0 / tint, rtol=0.05)


def test_white_patch_gains_neutralise_patch() -> None:
    img = np.zeros((10, 10, 3), dtype=np.float32)
    img[2:5, 2:5] = (0.2, 0.4, 0.3)
    gains = white_patch_gains(img, (slice(2, 5), slice(2, 5)))
    balanced = apply_white_balance(img, gains)[3, 3]
    np.testing.assert_allclose(balanced, [0.4, 0.4, 0.4], rtol=1e-5)


def test_wb_on_mosaic_commutes_with_bilinear_demosaic() -> None:
    rgb = np.random.default_rng(4).random((16, 16, 3)).astype(np.float32)
    cfa = mosaic(rgb, "GRBG")
    gains = (1.7, 1.0, 1.3)
    a = apply_white_balance(demosaic_bilinear(cfa, "GRBG"), gains)
    b = demosaic_bilinear(apply_white_balance_cfa(cfa, gains, "GRBG"), "GRBG")
    np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)


def test_default_ccm_preserves_neutrals_and_inverts_crosstalk() -> None:
    np.testing.assert_allclose(DEFAULT_CCM.sum(axis=1), 1.0, atol=1e-5)
    np.testing.assert_allclose(DEFAULT_CCM @ SENSOR_CROSSTALK, np.eye(3), atol=1e-5)
    grey = np.full((2, 2, 3), 0.4, dtype=np.float32)
    np.testing.assert_allclose(apply_color_matrix(grey, DEFAULT_CCM), grey, atol=1e-5)


def test_color_matrix_identity_and_validation() -> None:
    rgb = np.random.default_rng(5).random((3, 4, 3)).astype(np.float32)
    np.testing.assert_allclose(apply_color_matrix(rgb, np.eye(3)), rgb, atol=1e-6)
    with pytest.raises(ValueError):
        apply_color_matrix(rgb, np.eye(4))


def test_color_matrix_clips_negative() -> None:
    rgb = np.array([[[1.0, 0.0, 0.0]]], dtype=np.float32)
    out = apply_color_matrix(rgb, np.array([[1, 0, 0], [-1, 1, 0], [0, 0, 1]], dtype=np.float32))
    assert out.min() >= 0.0


def test_blend_ccm_endpoints() -> None:
    np.testing.assert_allclose(blend_ccm(DEFAULT_CCM, 0.0), np.eye(3))
    np.testing.assert_allclose(blend_ccm(DEFAULT_CCM, 1.0), DEFAULT_CCM)
