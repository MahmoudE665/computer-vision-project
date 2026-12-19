import numpy as np
import pytest

from hdr.radiance import luminance
from hdr.tonemap import compress_base, drago, guided_filter, log_average, reinhard, tonemap


def _ramp(stops: float = 16.0) -> np.ndarray:
    values = np.geomspace(1.0, 2.0**stops, 256, dtype=np.float32)
    return np.repeat(np.repeat(values[None, :, None], 4, axis=0), 3, axis=2)


@pytest.mark.parametrize("operator", [reinhard, drago])
def test_operators_return_monotonic_uint8(operator) -> None:
    out = operator(_ramp())
    assert out.dtype == np.uint8 and out.shape == (4, 256, 3)
    row = out[0, :, 1].astype(int)
    assert np.all(np.diff(row) >= 0)
    assert row[-1] >= 250  # brightest value reaches (near) white
    assert row[0] < row[-1]


def test_reinhard_white_point_burns_out() -> None:
    out = reinhard(_ramp(), white=1.0)
    assert (out[0, :, 1] == 255).mean() > 0.3


def test_drago_rejects_bad_bias() -> None:
    with pytest.raises(ValueError):
        drago(_ramp(), bias=1.5)


def test_tonemap_dispatch_and_errors() -> None:
    hdr = _ramp()
    assert np.array_equal(tonemap(hdr, "reinhard"), reinhard(hdr))
    assert np.array_equal(tonemap(hdr, "drago"), drago(hdr))
    with pytest.raises(ValueError):
        tonemap(hdr, "mantiuk")  # type: ignore[arg-type]


def test_colour_ratios_preserved() -> None:
    hdr = np.zeros((2, 2, 3), np.float32)
    hdr[...] = [4.0, 2.0, 1.0]
    out = reinhard(hdr, saturation=1.0).astype(int)
    assert out[0, 0, 0] > out[0, 0, 1] > out[0, 0, 2]


def test_log_average_of_constant() -> None:
    assert log_average(np.full((3, 3), 5.0)) == pytest.approx(5.0, rel=1e-4)


def test_guided_filter_keeps_constant_and_edges() -> None:
    const = np.full((32, 32), 3.0, np.float32)
    assert np.allclose(guided_filter(const, const, 4, 0.1), 3.0, atol=1e-4)
    step = np.zeros((32, 32), np.float32)
    step[:, 16:] = 10.0
    out = guided_filter(step, step, 4, 0.1)
    assert out[:, :12].max() < 0.5 and out[:, 20:].min() > 9.5


def test_compress_base_shrinks_range_but_keeps_detail() -> None:
    rng = np.random.default_rng(1)
    hdr = np.ones((64, 128, 3), np.float32)
    hdr[:, 64:] *= 2.0**12  # 12-stop step between two halves
    texture = 2.0 ** (0.3 * rng.standard_normal((64, 128))).astype(np.float32)
    hdr *= texture[..., None]
    out = compress_base(hdr, base_stops=4.0)
    log_in, log_out = np.log2(luminance(hdr)), np.log2(luminance(out))
    big_in = np.median(log_in[:, 80:]) - np.median(log_in[:, :48])
    big_out = np.median(log_out[:, 80:]) - np.median(log_out[:, :48])
    assert big_out < 0.5 * big_in
    # Fine texture inside each half survives.
    assert np.std(log_out[:, :48]) > 0.5 * np.std(log_in[:, :48])


def test_local_mode_lifts_deep_shadows() -> None:
    hdr = np.ones((32, 64, 3), np.float32) * 1000.0
    hdr[:, :32] = 0.01  # 16-17 stops darker
    global_out = tonemap(hdr, "reinhard", local=False)
    local_out = tonemap(hdr, "reinhard", local=True)
    assert local_out[:, :24].mean() > global_out[:, :24].mean() + 10
