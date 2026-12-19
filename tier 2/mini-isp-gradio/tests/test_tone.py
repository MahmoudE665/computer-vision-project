"""Tests for isp.tone and isp.metrics."""

from __future__ import annotations

import math

import numpy as np
import pytest

from isp.metrics import abs_diff_heatmap, psnr, ssim
from isp.tone import (
    apply_exposure,
    apply_gamma,
    histogram_stats,
    srgb_decode,
    srgb_encode,
    to_uint8,
)


def test_srgb_known_values_and_roundtrip() -> None:
    x = np.array([0.0, 0.0031308, 0.18, 0.5, 1.0], dtype=np.float32)
    enc = srgb_encode(x)
    assert enc[0] == 0.0 and abs(enc[-1] - 1.0) < 1e-6
    assert abs(enc[3] - 0.7354) < 1e-3
    assert abs(enc[2] - 0.4614) < 1e-3
    np.testing.assert_allclose(srgb_decode(enc), x, atol=1e-5)


def test_srgb_is_monotonic() -> None:
    x = np.linspace(0, 1, 1001, dtype=np.float32)
    assert np.all(np.diff(srgb_encode(x)) >= 0)


def test_power_gamma_and_linear_modes() -> None:
    x = np.array([0.25, 1.5, -0.1], dtype=np.float32)
    np.testing.assert_allclose(apply_gamma(x, "power", 2.0), [0.5, 1.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(apply_gamma(x, "linear"), [0.25, 1.0, 0.0])
    with pytest.raises(ValueError):
        apply_gamma(x, "log")
    with pytest.raises(ValueError):
        apply_gamma(x, "power", 0.0)


def test_exposure_doubles_per_stop() -> None:
    np.testing.assert_allclose(apply_exposure(np.array([0.1]), 1.0), [0.2], rtol=1e-6)


def test_to_uint8_rounds_and_clips() -> None:
    np.testing.assert_array_equal(to_uint8(np.array([-1.0, 0.5, 2.0])), [0, 128, 255])


def test_histogram_stats() -> None:
    img = np.zeros((10, 10, 3), dtype=np.float32)
    img[:5] = 1.0
    stats = histogram_stats(img, n_bins=16)
    assert set(stats.counts) == {"R", "G", "B"}
    assert all(c.sum() == 100 for c in stats.counts.values())
    assert stats.mean["R"] == pytest.approx(0.5)
    assert stats.clipped_high["G"] == pytest.approx(0.5)
    assert stats.clipped_low["B"] == pytest.approx(0.5)
    rows = stats.as_rows()
    assert len(rows) == 3 and len(rows[0]) == 8
    assert list(histogram_stats(img[..., 0]).counts) == ["Y"]


def test_psnr_and_ssim() -> None:
    a = np.full((32, 32, 3), 100, dtype=np.uint8)
    assert math.isinf(psnr(a, a))
    assert ssim(a, a) == pytest.approx(1.0)
    b = a.copy()
    b[...] = 110
    expected = 10 * math.log10(1.0 / (10 / 255) ** 2)
    assert psnr(a, b) == pytest.approx(expected, rel=1e-6)
    with pytest.raises(ValueError):
        psnr(a, a[:10])


def test_abs_diff_heatmap_shape() -> None:
    a = np.zeros((8, 8, 3), dtype=np.uint8)
    hm = abs_diff_heatmap(a, a + 50)
    assert hm.shape == (8, 8, 3) and hm.dtype == np.uint8 and hm.max() > 0
