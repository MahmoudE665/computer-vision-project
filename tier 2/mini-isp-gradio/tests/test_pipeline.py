"""End-to-end tests: sample generation, raw I/O, full pipeline quality, visualisation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from isp.metrics import psnr, ssim
from isp.pipeline import STAGE_LABELS, ISPParams, run_pipeline, stage_preview
from isp.raw_io import load_metadata, load_raw, simulate_bayer_from_rgb
from isp.tone import histogram_stats
from isp.viz import make_stage_strip, render_histogram
from scripts.generate_sample_bayer import main as generate_samples


@pytest.fixture(scope="module")
def sample_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("samples")
    generate_samples(["--out", str(out), "--height", "240", "--width", "320"])
    return out


def _params(meta: dict, **kw: object) -> ISPParams:
    p = ISPParams(
        black_level=meta["black_level"],
        white_level=meta["white_level"],
        pattern=meta["pattern"],
        wb_gains=tuple(meta["wb_gains"]),  # type: ignore[arg-type]
        ccm=np.asarray(meta["ccm"], dtype=np.float32),
    )
    for k, v in kw.items():
        setattr(p, k, v)
    return p


def test_generator_writes_all_files(sample_dir: Path) -> None:
    for name in ("chart_daylight", "chart_tungsten"):
        for suffix in ("_bayer.npy", "_bayer.png", "_meta.json", "_reference.jpg"):
            assert (sample_dir / f"{name}{suffix}").exists()
    raw = np.load(sample_dir / "chart_daylight_bayer.npy")
    assert raw.shape == (240, 320) and raw.dtype == np.uint16
    assert raw.min() >= 0 and raw.max() <= 4095


def test_png_and_npy_load_identically(sample_dir: Path) -> None:
    a, meta_a = load_raw(sample_dir / "chart_daylight_bayer.npy")
    b, meta_b = load_raw(sample_dir / "chart_daylight_bayer.png")
    np.testing.assert_array_equal(a, b.astype(a.dtype))
    assert meta_a == meta_b
    assert meta_a["pattern"] == "RGGB" and len(meta_a["wb_gains"]) == 3


def test_load_metadata_defaults(tmp_path: Path) -> None:
    meta = load_metadata(tmp_path / "nothing.npy")
    assert meta["black_level"] == 64 and meta["white_level"] == 4095


@pytest.mark.parametrize("name", ["chart_daylight", "chart_tungsten"])
def test_full_pipeline_matches_reference(sample_dir: Path, name: str) -> None:
    raw, meta = load_raw(sample_dir / f"{name}_bayer.npy")
    ref = np.asarray(Image.open(sample_dir / f"{name}_reference.jpg"))
    res = run_pipeline(raw, _params(meta))
    assert res.output.shape == ref.shape and res.output.dtype == np.uint8
    assert psnr(res.output, ref) > 22.0
    assert ssim(res.output, ref) > 0.80
    # Without white balance the image must be clearly worse: WB matters.
    no_wb = run_pipeline(raw, _params(meta, wb_mode="off"))
    assert psnr(no_wb.output, ref) < psnr(res.output, ref) - 3.0


def test_wb_on_mosaic_helps_malvar_under_tungsten(sample_dir: Path) -> None:
    raw, meta = load_raw(sample_dir / "chart_tungsten_bayer.npy")
    ref = np.asarray(Image.open(sample_dir / "chart_tungsten_reference.jpg"))
    after = run_pipeline(raw, _params(meta, wb_in_cfa=False)).output
    before = run_pipeline(raw, _params(meta, wb_in_cfa=True)).output
    assert psnr(before, ref) > psnr(after, ref) + 1.0


def test_gray_world_close_to_metadata_gains(sample_dir: Path) -> None:
    raw, meta = load_raw(sample_dir / "chart_daylight_bayer.npy")
    res = run_pipeline(raw, _params(meta, wb_mode="gray_world"))
    np.testing.assert_allclose(res.applied_wb_gains, meta["wb_gains"], rtol=0.1)


def test_stages_timings_and_previews(sample_dir: Path) -> None:
    raw, meta = load_raw(sample_dir / "chart_daylight_bayer.npy")
    res = run_pipeline(raw, _params(meta))
    assert list(res.stages) == list(STAGE_LABELS)
    assert res.stages["raw"].shape == raw.shape
    assert set(res.timings_ms) == {"black_level", "demosaic", "white_balance", "color_matrix", "gamma"}
    assert res.total_ms > 0
    for key in STAGE_LABELS:
        for preview in (False, True):
            img = stage_preview(res, key, "RGGB", preview_gamma=preview, raw_view="colorized")
            assert img.shape == (*raw.shape, 3) and img.dtype == np.uint8
    strip = make_stage_strip(
        [stage_preview(res, k) for k in STAGE_LABELS], list(STAGE_LABELS.values()), panel_width=120
    )
    assert strip.ndim == 3 and strip.shape[1] > 5 * 120
    hist = render_histogram(histogram_stats(res.stages["gamma"]), 200, 80)
    assert hist.shape == (80, 200, 3)


def test_pipeline_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        run_pipeline(np.zeros((4, 4, 3)))
    with pytest.raises(ValueError):
        run_pipeline(np.zeros((4, 4)), ISPParams(wb_mode="auto"))


def test_rgb_photo_roundtrip_through_simulated_bayer(tmp_path: Path) -> None:
    yy, xx = np.mgrid[0:64, 0:96]
    rgb8 = np.stack([xx * 2.5, yy * 3.5, 255 - xx * 2.0], axis=-1).clip(0, 255).astype(np.uint8)
    path = tmp_path / "photo.png"
    Image.fromarray(rgb8).save(path)
    raw, meta = load_raw(path)
    assert meta["simulated_from_rgb"] and raw.dtype == np.uint16 and raw.shape == (64, 96)
    np.testing.assert_array_equal(raw, simulate_bayer_from_rgb(rgb8))
    res = run_pipeline(raw, ISPParams(wb_mode="off", ccm_enabled=False))
    assert psnr(res.output, rgb8) > 38.0


def test_metadata_json_is_valid(sample_dir: Path) -> None:
    meta = json.loads((sample_dir / "chart_daylight_meta.json").read_text())
    assert np.asarray(meta["ccm"]).shape == (3, 3)
