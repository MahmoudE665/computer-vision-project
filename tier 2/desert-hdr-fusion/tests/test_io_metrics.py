import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from hdr import io as hdr_io
from hdr.metrics import clipped_fraction, dynamic_range_stops, local_contrast, log2_rmse, reduction_pct
from hdr.visualize import best_window, centered_window, comparison_grid


@pytest.mark.parametrize("text, expected", [("1/250", 0.004), ("0.5", 0.5), ("1/8000s", 1 / 8000), (2, 2.0)])
def test_parse_time(text, expected) -> None:
    assert hdr_io.parse_time(text) == pytest.approx(expected)


def test_parse_time_rejects_zero() -> None:
    with pytest.raises(ValueError):
        hdr_io.parse_time("0")
    assert hdr_io.parse_times("1/100, 1/25") == pytest.approx([0.01, 0.04])
    assert hdr_io.format_time(1 / 250) == "1/250 s" and hdr_io.format_time(2.0) == "2 s"


def _write_frames(folder: Path, n: int = 3) -> list[Path]:
    paths = []
    for i in range(n):
        p = folder / f"f{i}.png"
        Image.fromarray(np.full((8, 8, 3), 40 * (i + 1), np.uint8)).save(p)
        paths.append(p)
    return paths


def test_load_bracket_sorts_by_exposure_using_sidecar(tmp_path: Path) -> None:
    _write_frames(tmp_path)
    (tmp_path / "exposures.json").write_text(json.dumps({"f0.png": "1/30", "f1.png": 0.001, "f2.png": "1/250"}))
    images, times, paths = hdr_io.load_bracket([tmp_path])
    assert times == pytest.approx([0.001, 0.004, 1 / 30])
    assert [p.name for p in paths] == ["f1.png", "f2.png", "f0.png"]
    assert images[0].shape == (8, 8, 3)


def test_explicit_times_and_mismatch(tmp_path: Path) -> None:
    paths = _write_frames(tmp_path)
    _, times, _ = hdr_io.load_bracket(paths, [0.1, 0.01, 0.001])
    assert times == pytest.approx([0.001, 0.01, 0.1])
    with pytest.raises(ValueError):
        hdr_io.load_bracket(paths, [0.1, 0.2])


def test_missing_times_raise(tmp_path: Path) -> None:
    _write_frames(tmp_path)
    with pytest.raises(ValueError, match="no exposure time"):
        hdr_io.load_bracket([tmp_path])


def test_exif_exposure_time(tmp_path: Path) -> None:
    img = Image.fromarray(np.zeros((4, 4, 3), np.uint8))
    exif = Image.Exif()
    exif.get_ifd(hdr_io.EXIF_IFD)[hdr_io.EXIF_EXPOSURE_TIME] = 0.004
    path = tmp_path / "shot.jpg"
    img.save(path, exif=exif)
    assert hdr_io.read_exif_exposure(path) == pytest.approx(0.004)


def test_save_and_reload(tmp_path: Path) -> None:
    img = np.random.default_rng(0).integers(0, 255, (5, 7, 3), dtype=np.uint8)
    hdr_io.save_rgb(tmp_path / "x.png", img)
    assert np.array_equal(hdr_io.load_rgb(tmp_path / "x.png"), img)
    hdr_io.save_hdr(tmp_path / "x.hdr", img.astype(np.float32) * 10)
    assert (tmp_path / "x.hdr").stat().st_size > 0


def test_clipped_fraction_and_reduction() -> None:
    img = np.full((10, 10, 3), 128, np.uint8)
    img[:2] = 255
    img[2:3] = 0
    stats = clipped_fraction(img)
    assert stats.highlight == pytest.approx(0.2) and stats.shadow == pytest.approx(0.1)
    assert stats.total == pytest.approx(0.3)
    assert reduction_pct(0.3, 0.03) == pytest.approx(90.0)
    assert reduction_pct(0.0, 0.1) == 0.0


def test_dynamic_range_and_rmse() -> None:
    ramp = np.geomspace(1, 1024, 1000, dtype=np.float32)
    rgb = np.repeat(ramp[None, :, None], 3, axis=2)
    assert dynamic_range_stops(rgb, lo_pct=0, hi_pct=100) == pytest.approx(10.0, abs=1e-3)
    assert log2_rmse(rgb, rgb) == 0.0
    assert log2_rmse(rgb * 2, rgb) == pytest.approx(1.0, abs=1e-5)


def test_local_contrast_flat_vs_textured() -> None:
    flat = np.full((16, 16, 3), 100, np.uint8)
    checker = flat.copy()
    checker[::2, ::2] = 200
    assert local_contrast(flat) == 0.0
    assert local_contrast(checker) > 10
    assert local_contrast(checker, np.zeros((16, 16), bool)) == 0.0


def test_windows_and_grid() -> None:
    mask = np.zeros((100, 100), bool)
    mask[70:90, 10:30] = True
    y, x = best_window(mask, 20)
    assert (y, x) == (70, 10)
    assert best_window(np.zeros((10, 10), bool), 4) is None
    (cy, cx), size = centered_window(mask, zoom=2, min_size=10)
    assert size == 40 and cy <= 70 and cx <= 10
    frames = [np.full((60, 90, 3), v, np.uint8) for v in (0, 128, 255)]
    grid = comparison_grid(frames, [0.001, 0.004, 0.016], frames[1], stats_line="test")
    assert grid.dtype == np.uint8 and grid.shape[1] == 1440


def test_fraction_within() -> None:
    from hdr.metrics import fraction_within

    ref = np.ones((2, 2, 3), np.float32)
    test = ref.copy()
    test[0, 0] *= 4.0  # 2 stops off
    assert fraction_within(test, ref, 0.5) == pytest.approx(0.75)


def test_tonal_levels_and_erode() -> None:
    from hdr.metrics import erode_mask, tonal_levels

    flat = np.full((8, 8, 3), 255, np.uint8)
    ramp = np.repeat(np.arange(64, dtype=np.uint8).reshape(8, 8)[..., None], 3, axis=2)
    assert tonal_levels(flat) == 1 and tonal_levels(ramp) == 64
    mask = np.zeros((10, 10), bool)
    mask[2:8, 2:8] = True
    assert erode_mask(mask, 3).sum() == 16
