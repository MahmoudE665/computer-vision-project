"""Tests for the crowd density project: python -m pytest -q tests   (random backbone weights, no downloads)"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("CROWD_PRETRAINED", "0")

import torch  # noqa: E402

from crowdsafe.camera import HEAD_HEIGHT, Camera  # noqa: E402
from crowdsafe.density import density_map, game, sum_pool  # noqa: E402
from crowdsafe.safety import Monitor, ZoneGrid, level_of  # noqa: E402

CAM = Camera.from_fov(512, 384, 65.0, 10.0, 45.0)


def test_projection_and_homography_agree():
    P = np.array([[1.5, 12.0, 0.0], [-3.0, 20.0, 0.0], [0.0, 8.0, HEAD_HEIGHT]])
    uv, z = CAM.project(P)
    for (u, v), (X, Y, Z) in zip(uv, P):
        H = CAM.image_to_plane(Z)
        g = H @ np.array([u, v, 1.0])
        assert np.allclose(g[:2] / g[2], [X, Y], atol=1e-6)


def test_pixel_areas_add_up_to_the_ground_area():
    import cv2
    sq = np.array([[-1.0, 14.0], [1.0, 14.0], [1.0, 16.0], [-1.0, 16.0]])     # 4 m^2 on the head plane
    q = cv2.perspectiveTransform(sq.reshape(-1, 1, 2), CAM.plane_to_image(HEAD_HEIGHT)).reshape(-1, 2)
    m = np.zeros((CAM.height, CAM.width), np.uint8)
    cv2.fillPoly(m, [np.round(q).astype(np.int32)], 1)
    area = CAM.pixel_area(HEAD_HEIGHT)[m > 0].sum()
    assert abs(area - 4.0) < 0.4, area


@pytest.mark.parametrize("kernel", ["fixed", "adaptive", "perspective"])
def test_density_maps_integrate_to_the_count(kernel):
    rng = np.random.default_rng(0)
    pts = np.column_stack([rng.uniform(0, 512, 300), rng.uniform(0, 384, 300)])
    d = density_map(pts, (384, 512), kernel, head_radius=CAM.head_radius_px())
    assert abs(d.sum() - 300) < 1e-2
    assert abs(sum_pool(d, 8).sum() - 300) < 1e-2


def test_game():
    rng = np.random.default_rng(1)
    gt = rng.random((48, 64))
    assert game(gt, gt, 3) == pytest.approx(0, abs=1e-6)
    pred = gt.copy()
    pred[:24] = 0
    assert game(pred, gt, 0) == pytest.approx(gt[:24].sum(), rel=1e-6)


def test_zone_density_matches_a_known_crowd():
    """People on a 0.7 m grid (about 2.04 people/m^2): every fully visible zone should measure about that."""
    xs, ys = np.meshgrid(np.arange(-15, 15, 0.7), np.arange(3, 40, 0.7))
    P = np.column_stack([xs.ravel(), ys.ravel(), np.full(xs.size, HEAD_HEIGHT)])
    uv, z = CAM.project(P)
    ok = (uv[:, 0] >= 0) & (uv[:, 0] < 512) & (uv[:, 1] >= 0) & (uv[:, 1] < 384) & (z > 0)
    uv = uv[ok]
    m = np.zeros((48, 64), np.float32)
    np.add.at(m, ((uv[:, 1] // 8).astype(int), (uv[:, 0] // 8).astype(int)), 1)
    g = ZoneGrid(CAM)
    _, rho = g.zone_density(m)
    full = g.usable & (g.zone_area > 0.95 * g.zone_m ** 2)
    assert full.sum() > 5
    assert abs(np.median(rho[full]) - 1 / 0.49) < 0.25


def test_levels_and_rate_alarm():
    assert [level_of(x) for x in (0.5, 2.0, 3.9, 4.0, 7)] == [0, 1, 1, 2, 2]
    mon = Monitor()
    usable = np.ones(3, bool)
    alarms = []
    for k in range(100):
        t = k * 0.5
        rho = np.array([0.5, 0.5, 0.5 + 0.06 * t])          # +3.6 people/m^2 per minute in zone 3
        alarms.append(mon.update(t, rho, usable)["alerts"])
    first_alarm = next(k for k, a in enumerate(alarms) if a) * 0.5
    crosses = (4.0 - 0.5) / 0.06
    assert first_alarm < crosses - 20, (first_alarm, crosses)
    calm = Monitor()
    assert not any(calm.update(k * 0.5, np.full(3, 1.0), usable)["alerts"] for k in range(60))


def test_synthetic_scene_has_annotated_heads_inside_the_image():
    from crowdsafe.synth import render_image
    r = render_image(np.random.default_rng(3), mean_density=1.5)
    h, w = r["image"].shape[:2]
    assert len(r["heads"]) > 20
    assert (r["heads"][:, 0] >= 0).all() and (r["heads"][:, 0] < w).all() and (r["heads"][:, 1] < h).all()
    assert len(r["heads"]) <= len(r["people_xy"])


def test_dataset_round_trip(tmp_path):
    from crowdsafe.data import Split, make_split
    make_split(tmp_path, "val", 3, workers=1)
    s = Split(tmp_path, "val")
    assert len(s) == 3 and s.image(0).shape == (384, 512, 3)
    assert s.camera(0).width == 512 and s.heads(1).ndim == 2


def test_models_output_one_value_per_8x8_cell():
    from crowdsafe.models import DensityNet, ScratchNet
    x = torch.zeros(1, 3, 128, 192)
    assert DensityNet("mobilenetv3_large_100", pretrained=False)(x).shape == (1, 1, 16, 24)
    assert ScratchNet()(x).shape == (1, 1, 16, 24)


def test_decoder_training_runs_and_learns():
    from crowdsafe.engine import TrainConfig, predict_counts_cached, train_decoder
    rng = np.random.default_rng(0)
    f8 = rng.normal(0, 1, (24, 8, 48, 64)).astype(np.float16)
    f16 = rng.normal(0, 1, (24, 8, 24, 32)).astype(np.float16)
    t = np.clip(f8[:, 0].astype(np.float32), 0, None) * 0.05          # a learnable target
    dec, h = train_decoder(f8[:16], f16[:16], t[:16], f8[16:], f16[16:], t[16:],
                           TrainConfig(epochs=15, lr=3e-3, batch=4))
    zero_mae = t[16:].sum(axis=(1, 2)).mean()          # predicting nobody at all
    assert h["best_val_mae"] < 0.5 * zero_mae, (h["best_val_mae"], zero_mae)
    assert np.isfinite(predict_counts_cached(dec, f8[16:], f16[16:], 100.0)).all()


def test_classical_baselines_fit_and_predict():
    from crowdsafe.classical import BlobCounter, TextureRegressor
    from crowdsafe.synth import render_image
    rs = [render_image(np.random.default_rng(i), mean_density=1.0 + i * 0.5) for i in range(3)]
    gts = []
    for r in rs:
        m = np.zeros((48, 64), np.float32)
        np.add.at(m, ((r["heads"][:, 1] // 8).astype(int), (r["heads"][:, 0] // 8).astype(int)), 1)
        gts.append(m)
    imgs = [r["image"] for r in rs]
    hr = [r["camera"].head_radius_px() for r in rs]
    tex = TextureRegressor(True).fit(imgs, gts, hr)
    assert tex.predict_map(imgs[0], (48, 64), hr[0]).shape == (48, 64)
    blob = BlobCounter(thresholds=(0.04, 0.08)).fit(imgs, gts)
    assert blob.predict_map(imgs[0], (48, 64)).sum() >= 0


def test_shanghaitech_reader(tmp_path):
    from scipy.io import savemat
    import cv2
    from crowdsafe.data import read_shanghaitech
    d = tmp_path / "part_B" / "train_data"
    (d / "images").mkdir(parents=True)
    (d / "ground-truth").mkdir()
    cv2.imwrite(str(d / "images" / "IMG_1.jpg"), np.zeros((64, 64, 3), np.uint8))
    inner = np.empty((1, 1), dtype=[("location", "O"), ("number", "O")])
    inner[0, 0]["location"] = np.array([[10.0, 20.0], [30.0, 40.0]])
    inner[0, 0]["number"] = np.array([[2]])
    info = np.empty((1, 1), dtype=object)
    info[0, 0] = inner
    savemat(d / "ground-truth" / "GT_IMG_1.mat", {"image_info": info})
    items = read_shanghaitech(tmp_path / "part_B", "train_data")
    assert len(items) == 1 and items[0][1].shape == (2, 2)


@pytest.mark.skipif(not (ROOT / "samples" / "best_model_local.pt").exists(), reason="no bundled model")
def test_command_line_on_a_sample_image(tmp_path):
    imgs = sorted((ROOT / "samples" / "images").glob("*.jpg"))
    r = subprocess.run([sys.executable, str(ROOT / "estimate_density.py"), str(imgs[0]), "--model",
                        str(ROOT / "samples" / "best_model_local.pt"), "-o", str(tmp_path)],
                       cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "people" in r.stdout and (tmp_path / f"{imgs[0].stem}_density.jpg").exists()
