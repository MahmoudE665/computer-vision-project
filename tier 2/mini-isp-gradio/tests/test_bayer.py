"""Tests for isp.bayer: black level, CFA masks, mosaic and demosaic."""

from __future__ import annotations

import numpy as np
import pytest

from isp.bayer import (
    BAYER_PATTERNS,
    cfa_masks,
    colorize_cfa,
    convolve2d,
    demosaic,
    mosaic,
    subtract_black_level,
)
from isp.metrics import psnr


@pytest.mark.parametrize("pattern", BAYER_PATTERNS)
def test_cfa_masks_partition_image(pattern: str) -> None:
    masks = cfa_masks((6, 8), pattern)
    total = masks["R"].astype(int) + masks["G"] + masks["B"]
    assert np.all(total == 1)
    assert masks["G"].sum() == 24 and masks["R"].sum() == 12 and masks["B"].sum() == 12
    assert masks[pattern[0]][0, 0] and masks[pattern[3]][1, 1]


def test_invalid_pattern_raises() -> None:
    with pytest.raises(ValueError):
        cfa_masks((4, 4), "RGBG")


def test_subtract_black_level_normalises_and_clips() -> None:
    raw = np.array([[0, 64], [2079, 4095]], dtype=np.uint16)
    out = subtract_black_level(raw, 64, 4095)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, [[0.0, 0.0], [0.5, 1.0]], atol=1e-3)
    unclipped = subtract_black_level(raw, 64, 4095, clip=False)
    assert unclipped[0, 0] < 0


def test_subtract_black_level_rejects_bad_levels() -> None:
    with pytest.raises(ValueError):
        subtract_black_level(np.zeros((2, 2)), 100, 100)


def test_convolve2d_matches_direct_sum() -> None:
    rng = np.random.default_rng(0)
    img = rng.random((7, 9)).astype(np.float32)
    k = rng.random((3, 3)).astype(np.float32)
    out = convolve2d(img, k)
    padded = np.pad(img, 1, mode="reflect")
    expected = np.array([[np.sum(padded[i : i + 3, j : j + 3] * k) for j in range(9)] for i in range(7)])
    np.testing.assert_allclose(out, expected, rtol=1e-5)


def test_convolve2d_requires_odd_kernel() -> None:
    with pytest.raises(ValueError):
        convolve2d(np.zeros((4, 4)), np.ones((2, 2)))


@pytest.mark.parametrize("pattern", BAYER_PATTERNS)
@pytest.mark.parametrize("method", ["bilinear", "malvar"])
def test_demosaic_recovers_constant_colour_exactly(pattern: str, method: str) -> None:
    colour = np.array([0.7, 0.4, 0.2], dtype=np.float32)
    rgb = np.broadcast_to(colour, (10, 12, 3)).copy()
    out = demosaic(mosaic(rgb, pattern), pattern, method)
    np.testing.assert_allclose(out, rgb, atol=1e-6)


def test_mosaic_keeps_one_sample_per_pixel() -> None:
    rgb = np.random.default_rng(1).random((4, 4, 3)).astype(np.float32)
    cfa = mosaic(rgb, "RGGB")
    assert cfa[0, 0] == rgb[0, 0, 0] and cfa[0, 1] == rgb[0, 1, 1] and cfa[1, 1] == rgb[1, 1, 2]


def test_malvar_beats_bilinear_on_correlated_detail() -> None:
    yy, xx = np.mgrid[0:96, 0:128].astype(np.float32)
    luma = 0.5 + 0.35 * np.sin(xx / 2.3) * np.cos(yy / 3.1)
    rgb = np.stack([0.9 * luma, luma, 0.8 * luma], axis=-1)
    cfa = mosaic(rgb, "RGGB")
    crop = (slice(4, -4), slice(4, -4))
    p_bil = psnr(np.clip(demosaic(cfa, "RGGB", "bilinear"), 0, 1)[crop], rgb[crop])
    p_mal = psnr(np.clip(demosaic(cfa, "RGGB", "malvar"), 0, 1)[crop], rgb[crop])
    assert p_mal > p_bil + 3.0


def test_demosaic_validates_inputs() -> None:
    with pytest.raises(ValueError):
        demosaic(np.zeros((4, 4, 3)))
    with pytest.raises(ValueError):
        demosaic(np.zeros((4, 4)), method="nearest")


def test_colorize_cfa_places_values_in_own_channel() -> None:
    cfa = np.full((2, 2), 0.5, dtype=np.float32)
    vis = colorize_cfa(cfa, "RGGB")
    np.testing.assert_allclose(vis[0, 0], [0.5, 0, 0])
    np.testing.assert_allclose(vis[1, 1], [0, 0, 0.5])
