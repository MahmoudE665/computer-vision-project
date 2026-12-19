"""Smoke tests for the Gradio wiring in app.py (no server is started)."""

from __future__ import annotations

import numpy as np
import pytest

import app
from isp.pipeline import STAGE_LABELS


@pytest.fixture(scope="module")
def loaded() -> tuple:
    return app.load_input(app.list_samples()[0], None)


def _controls(**kw: object) -> dict:
    base = dict(
        black_level=64.0,
        white_level=4095.0,
        pattern="RGGB",
        demosaic_method="malvar",
        wb_mode="metadata",
        r_gain=1.0,
        b_gain=1.0,
        wb_in_cfa=False,
        ccm_enabled=True,
        ccm_strength=1.0,
        exposure_ev=0.0,
        gamma_mode="srgb",
        gamma=2.2,
        preview_gamma=False,
        raw_view="grayscale",
        hist_stage=STAGE_LABELS["gamma"],
    )
    base.update(kw)
    return base


def test_demo_builds() -> None:
    assert app.demo is not None
    assert len(app.list_samples()) >= 2


def test_load_input_bundled_sample(loaded: tuple) -> None:
    state, black, white, pattern, wb_mode, r_gain, b_gain, ccm_on, reference, info = loaded
    assert state["raw"].ndim == 2
    assert (black, white, pattern, wb_mode) == (64.0, 4095.0, "RGGB", "metadata")
    assert r_gain > 1.0 and b_gain > 1.0 and ccm_on is True
    assert reference is not None and reference.shape[:2] == state["raw"].shape
    assert "Loaded bundled sample" in info


def test_process_returns_all_outputs(loaded: tuple) -> None:
    state, *_, reference, _info = loaded
    out = app.process(state, **_controls(), reference=reference)
    assert len(out) == 14
    for img in out[:5]:
        assert img.dtype == np.uint8 and img.shape == (*state["raw"].shape, 3)
    assert out[5].ndim == 3  # histogram
    assert len(out[6]) == 3  # stats rows
    assert "total" in out[7]
    assert out[8].shape == (*state["raw"].shape, 3)
    assert "PSNR" in out[13]


@pytest.mark.parametrize(
    "overrides",
    [
        {"wb_mode": "manual", "r_gain": 2.0, "b_gain": 1.5},
        {"wb_mode": "gray_world", "wb_in_cfa": True},
        {"demosaic_method": "bilinear", "gamma_mode": "power", "gamma": 1.8, "exposure_ev": 1.0},
        {"ccm_enabled": False, "preview_gamma": True, "raw_view": "colorized", "hist_stage": STAGE_LABELS["raw"]},
        {"black_level": 5000.0},  # white <= black is repaired instead of crashing
    ],
)
def test_process_control_variants(loaded: tuple, overrides: dict) -> None:
    state, *_, reference, _info = loaded
    out = app.process(state, **_controls(**overrides), reference=reference)
    assert out[8] is not None


def test_process_without_input() -> None:
    out = app.process(None, **_controls(), reference=None)
    assert out[0] is None and "Load a sample" in out[7]


def test_process_resizes_mismatched_reference(loaded: tuple) -> None:
    state, *_ = loaded
    ref = np.zeros((100, 120, 3), dtype=np.uint8)
    out = app.process(state, **_controls(), reference=ref)
    assert "resized" in out[13]
