"""End-to-end tests: pipeline API, CLI, diagnostics output and mock generator."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

import app
from stitcher.pipeline import StitchConfig, stitch_images
from tests.generate_mock_panoramas import generate_mock_set


@pytest.mark.parametrize("features,blend", [("akaze", "multiband"), ("orb", "feather")])
def test_stitch_reconstructs_scene_width(mock_views, features: str, blend: str) -> None:
    images, names, truth = mock_views
    res = stitch_images(images, names, StitchConfig(features=features, blend=blend))
    h, w = res.panorama.shape[:2]
    xs = [v["x0"] for v in truth["views"]]
    expected_w = (max(xs) - min(xs)) + images[0].shape[1]
    assert abs(w - expected_w) < 0.05 * expected_w
    assert images[0].shape[0] * 0.9 < h < images[0].shape[0] * 1.3
    assert all(p.inlier_ratio > 0.4 for p in res.pair_reports)
    assert res.order_names in (truth["true_order"], truth["true_order"][::-1])


def test_panorama_matches_source_canvas(mock_views, mock_dir: Path) -> None:
    """The reference view's region of the panorama should resemble the source canvas."""
    images, names, _ = mock_views
    res = stitch_images(images, names, StitchConfig())
    gray = cv2.cvtColor(res.panorama, cv2.COLOR_BGR2GRAY)
    canvas = cv2.cvtColor(cv2.imread(str(mock_dir / "reference" / "source_canvas.png")), cv2.COLOR_BGR2GRAY)
    patch = gray[150:350, gray.shape[1] // 2 - 150 : gray.shape[1] // 2 + 150]
    score = cv2.matchTemplate(canvas, patch, cv2.TM_CCOEFF_NORMED).max()
    assert score > 0.8


def test_metrics_are_serialisable(mock_views) -> None:
    images, names, _ = mock_views
    cfg = StitchConfig(features="orb")
    metrics = stitch_images(images[:3], names[:3], cfg).metrics(cfg)
    text = json.dumps(metrics)
    assert "panorama_resolution" in text and metrics["mean_inlier_ratio"] > 0


def test_cli_writes_all_outputs(mock_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "pano.png"
    diag = tmp_path / "inliers.png"
    pairs = tmp_path / "pairs"
    metrics = tmp_path / "metrics.json"
    code = app.main([str(mock_dir), "-o", str(out), "--diagnostics", str(diag),
                     "--pair-dir", str(pairs), "--metrics", str(metrics)])
    assert code == 0
    assert cv2.imread(str(out)) is not None
    assert cv2.imread(str(diag)) is not None
    assert len(list(pairs.glob("pair_*.png"))) == 3  # one per adjacent pair of 4 views
    data = json.loads(metrics.read_text())
    assert len(data["adjacent_pairs"]) == 3


def test_cli_rejects_single_image(mock_dir: Path, tmp_path: Path) -> None:
    one = sorted(mock_dir.glob("*.png"))[0]
    assert app.main([str(one), "-o", str(tmp_path / "x.png")]) == 2


def test_generator_is_deterministic_and_overlapping(tmp_path: Path) -> None:
    t1 = generate_mock_set(tmp_path / "a", n_views=3, overlap=0.4, view_size=(320, 240), seed=5)
    t2 = generate_mock_set(tmp_path / "b", n_views=3, overlap=0.4, view_size=(320, 240), seed=5)
    assert t1 == t2
    a = cv2.imread(str(tmp_path / "a" / "campus_view_a.png"))
    b = cv2.imread(str(tmp_path / "b" / "campus_view_a.png"))
    assert np.array_equal(a, b)
    xs = sorted(v["x0"] for v in t1["views"])
    assert all(np.isclose((x2 - x1) / 320, 0.6, atol=0.01) for x1, x2 in zip(xs, xs[1:]))
