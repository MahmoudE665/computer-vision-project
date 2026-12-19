import numpy as np
import pytest

from conftest import bracket_from_radiance
from hdr.radiance import (
    delinearize,
    gaussian_weight,
    hat_weight,
    linearize,
    luminance,
    merge_radiance,
    to_unit,
)

TIMES = [1 / 1000, 1 / 250, 1 / 60]


def test_to_unit_handles_dtypes() -> None:
    assert to_unit(np.array([0, 255], np.uint8)).tolist() == [0.0, 1.0]
    assert to_unit(np.array([65535], np.uint16))[0] == pytest.approx(1.0)
    assert to_unit(np.array([-1.0, 2.0])).tolist() == [0.0, 1.0]


@pytest.mark.parametrize("gamma", [2.2, 1.8, "srgb"])
def test_linearize_roundtrip(gamma) -> None:
    z = np.linspace(0, 1, 101, dtype=np.float32)
    assert np.allclose(delinearize(linearize(z, gamma), gamma), z, atol=1e-5)


def test_linearize_undoes_gamma() -> None:
    assert linearize(np.array([0.5], np.float32), 2.2)[0] == pytest.approx(0.5**2.2, rel=1e-5)
    with pytest.raises(ValueError):
        linearize(np.zeros(3), -1.0)


def test_weights_peak_at_midgrey() -> None:
    z = np.array([0.0, 0.5, 1.0], np.float32)
    assert hat_weight(z).tolist() == [0.0, 1.0, 0.0]
    g = gaussian_weight(z)
    assert g[1] == pytest.approx(1.0) and g[0] < 0.1 and g[2] < 0.1


def test_luminance_of_white_is_one() -> None:
    assert luminance(np.ones((1, 1, 3)))[0, 0] == pytest.approx(1.0, abs=1e-6)


def test_merge_recovers_known_radiance() -> None:
    # Radiance spanning ~13 stops; no single frame captures it all.
    ramp = np.geomspace(0.12, 900, 64, dtype=np.float32)
    radiance = np.repeat(np.repeat(ramp[None, :, None], 8, axis=0), 3, axis=2)
    frames = bracket_from_radiance(radiance, TIMES)
    hdr = merge_radiance(frames, TIMES)
    err_stops = np.abs(np.log2(hdr / radiance))
    assert np.median(err_stops) < 0.02
    assert err_stops.max() < 0.25
    # Each single frame clips somewhere in the ramp; the merge does not.
    assert any((f == 255).any() for f in frames) and any((f <= 5).any() for f in frames)


def test_saturated_pixel_uses_short_exposure_only() -> None:
    radiance = np.full((4, 4, 3), 300.0, np.float32)  # clips at 1/250 and 1/60
    frames = bracket_from_radiance(radiance, TIMES)
    hdr = merge_radiance(frames, TIMES)
    assert np.allclose(hdr, 300.0, rtol=0.03)


def test_fallback_when_every_frame_clips() -> None:
    radiance = np.full((2, 2, 3), 1e6, np.float32)
    hdr = merge_radiance(bracket_from_radiance(radiance, TIMES), TIMES)
    # Best possible estimate is the clipped shortest exposure (a lower bound).
    assert np.allclose(hdr, 1000.0, rtol=1e-3)


def test_masks_exclude_frames() -> None:
    radiance = np.full((4, 4, 3), 10.0, np.float32)
    frames = bracket_from_radiance(radiance, TIMES)
    frames[2] = np.full_like(frames[2], 128)  # corrupt the long frame (e.g. a moving object)
    masks = [None, None, np.ones((4, 4), bool)]
    assert not np.allclose(merge_radiance(frames, TIMES), 10.0, rtol=0.05)
    assert np.allclose(merge_radiance(frames, TIMES, masks=masks), 10.0, rtol=0.05)


def test_snr_weighting_reduces_shadow_noise() -> None:
    rng = np.random.default_rng(0)
    radiance = np.full((64, 64, 3), 0.6, np.float32)  # deep shadow
    times = [1 / 2000, 1 / 250, 1 / 30]
    frames = []
    for t in times:
        lin = radiance * t + rng.normal(0, 0.002, radiance.shape)
        frames.append(np.round(np.power(np.clip(lin, 0, 1), 1 / 2.2) * 255).astype(np.uint8))
    err = {
        flag: np.abs(np.log2(merge_radiance(frames, times, snr_weighting=flag) / 0.6)).mean()
        for flag in (True, False)
    }
    assert err[True] < err[False]


@pytest.mark.parametrize(
    "images, times",
    [
        ([np.zeros((2, 2, 3), np.uint8)], [1.0]),
        ([np.zeros((2, 2, 3), np.uint8)] * 2, [1.0]),
        ([np.zeros((2, 2, 3), np.uint8), np.zeros((3, 2, 3), np.uint8)], [1.0, 2.0]),
        ([np.zeros((2, 2, 3), np.uint8)] * 2, [1.0, 0.0]),
        ([np.zeros((2, 2), np.uint8)] * 2, [1.0, 2.0]),
    ],
)
def test_merge_validates_inputs(images, times) -> None:
    with pytest.raises(ValueError):
        merge_radiance(images, times)


def test_unknown_weight_rejected() -> None:
    frames = [np.zeros((2, 2, 3), np.uint8)] * 2
    with pytest.raises(ValueError):
        merge_radiance(frames, [1.0, 2.0], weight="box")  # type: ignore[arg-type]
