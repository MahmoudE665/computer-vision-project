"""Tests for the deepfake detector: python -m pytest -q tests   (random backbone weights, no downloads)"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("FAKE_PRETRAINED", "0")

import torch  # noqa: E402

from fakeface import engine as E  # noqa: E402
from fakeface.detect import FaceDetector, crop_face  # noqa: E402
from fakeface.manipulate import METHODS, manipulate_video, self_blend  # noqa: E402
from fakeface.render import camera_finish, pose_track, random_identity, render_frame  # noqa: E402


def clip(seed=1, n=3):
    rng = np.random.default_rng(seed)
    ident = random_identity(rng)
    poses = pose_track(rng, n, (256, 256))
    clean = [render_frame(ident, p, finish=False) for p in poses]
    return rng, ident, poses, clean


def test_render_gives_a_face_box_and_landmarks():
    _, _, _, clean = clip()
    fr = clean[0]
    x0, y0, x1, y1 = fr.box
    assert fr.image.shape == (256, 256, 3) and 0 <= x0 < x1 <= 256 and 0 <= y0 < y1 <= 256
    for k in ("left_eye", "right_eye", "nose", "chin"):
        assert k in fr.landmarks


@pytest.mark.parametrize("method", METHODS)
def test_manipulations_change_the_face_not_the_background(method):
    rng, ident, poses, clean = clip(2)
    source = random_identity(np.random.default_rng(99))
    fakes, masks = manipulate_video(clean, ident, poses, source, method, rng, other_poses=pose_track(rng, 3, (256, 256)))
    import cv2
    real = camera_finish(clean[0].image, np.random.default_rng(5))
    blur = lambda im: cv2.GaussianBlur(im.astype(np.float32), (0, 0), 2.0)   # noqa: E731 - hide the camera noise
    diff = np.abs(blur(fakes[0]) - blur(real)).mean(axis=2)
    m = masks[0]
    inside, outside = diff[m > 0.5].mean(), diff[m < 0.01].mean()
    assert inside > 2 * outside, (method, inside, outside)


def test_self_blended_image_changes_only_the_face():
    rng, ident, poses, clean = clip(3)
    img = camera_finish(clean[0].image, rng)
    sbi = self_blend(img, clean[0].box, rng)
    x0, y0, x1, y1 = clean[0].box
    d = np.abs(sbi.astype(float) - img.astype(float)).mean(axis=2)
    assert d[y0:y1, x0:x1].mean() > 2.0 and d[:20, :20].mean() < 0.5


def test_face_detector_finds_rendered_faces():
    det = FaceDetector()
    found = 0
    for s in range(30):
        rng = np.random.default_rng(10 + s)
        ident = random_identity(rng)
        poses = pose_track(rng, 10, (256, 256))
        fr = render_frame(ident, poses[s % 10], finish=False)
        found += bool(det.detect(camera_finish(fr.image, rng)))
    assert found >= 18           # ~75-85 % on these stylised faces (86 % over the whole dataset)
    _, _, _, clean = clip(3, 1)
    assert crop_face(clean[0].image, clean[0].box, 160).shape == (160, 160, 3)


def test_video_aggregation_and_metrics():
    rows = [{"video": f"v{v}", "label": int(v >= 2), "method": "real" if v < 2 else "deepfakes", "frame": k}
            for v in range(4) for k in range(5)]
    p = np.array([0.1] * 10 + [0.9] * 10)
    m = E.frame_and_video_metrics(rows, p)
    assert m["frame_auc"] == 1.0 and m["video_auc_mean"] == 1.0 and m["video_acc_vote"] == 1.0
    _, lab, _, sc = E.video_scores(rows, p, "vote", k=2, rng=np.random.default_rng(0))
    assert list(lab) == [0, 0, 1, 1] and list(sc) == [0.0, 0.0, 1.0, 1.0]


def test_sampler_balances_real_and_fake():
    rows = [{"video": f"{v}_{m}", "label": int(m != "real"), "method": m, "frame": k}
            for v in range(3) for m in ("real",) + METHODS for k in range(4)]
    imgs = np.zeros((len(rows), 64, 64, 3), np.uint8)
    for fakes in ("all", "sbi", "deepfakes,faceswap"):
        s = E.Sampler(rows, imgs, E.TrainConfig(fakes=fakes, frames_per_video=2))
        items = s.epoch(np.random.default_rng(0))
        labs = [i[1] for i in items]
        assert labs.count(0) == labs.count(1) == 6
        if fakes == "sbi":
            assert all(i[2] for i in items if i[1] == 1)
        if fakes == "deepfakes,faceswap":
            assert {rows[i[0]]["method"] for i in items if i[1] == 1} <= {"deepfakes", "faceswap"}


def test_model_modes_and_explanations():
    from fakeface.explain import grad_cam, occlusion, pointing_game
    from fakeface.models import Detector
    net = Detector("mobilenetv3_large_100", pretrained=False)
    assert net(torch.zeros(2, 3, 128, 128)).shape == (2,)
    net.set_trainable("frozen")
    assert not net.backbone_params()
    net.set_trainable("partial")
    n_part = len(net.backbone_params())
    net.set_trainable("full")
    assert 0 < n_part < len(net.backbone_params())
    img = np.random.default_rng(0).integers(0, 255, (128, 128, 3), dtype=np.uint8)
    cam = grad_cam(net, img)
    assert cam.shape == (128, 128) and cam.min() >= 0 and cam.max() <= 1.0001
    assert occlusion(net, img, patch=32, stride=32).shape == (128, 128)
    mask = np.zeros((128, 128), np.uint8)
    mask[40:90, 40:90] = 255
    hot = np.zeros((128, 128))
    hot[60, 60] = 1
    pg = pointing_game([hot], [mask])
    assert pg["hit_rate"] == 1.0 and 0 < pg["chance"] < 0.2


def test_training_runs_on_a_tiny_dataset(tmp_path):
    from fakeface.data import load_crops, make_dataset, read_manifest
    from fakeface.models import Detector
    make_dataset(tmp_path, (2, 1, 1), frames=3, workers=1)
    rows = read_manifest(tmp_path / "manifest.csv")
    assert {r["split"] for r in rows} == {"train", "val", "test", "test_lq"}
    tr = [r for r in rows if r["split"] == "train"]
    va = [r for r in rows if r["split"] == "val"]
    itr = E.resize_all(load_crops(tmp_path, tr), 64)
    iva = E.resize_all(load_crops(tmp_path, va), 64)
    net, h = E.train(Detector(pretrained=False), tr, itr, va, iva, E.TrainConfig(epochs=1, size=64, batch=8))
    assert len(h["train_loss"]) == 1 and np.isfinite(h["train_loss"][0])
    assert any(r["mask"] for r in rows if r["split"] == "test" and r["label"] == 1)


@pytest.mark.skipif(not (ROOT / "samples" / "best_model_local.pt").exists(), reason="no bundled model")
def test_command_line_on_a_sample_clip(tmp_path):
    clip_path = ROOT / "samples" / "videos" / "person901_real.mp4"
    r = subprocess.run([sys.executable, str(ROOT / "detect_video.py"), str(clip_path), "--model",
                        str(ROOT / "samples" / "best_model_local.pt"), "--every", "4", "-o", str(tmp_path)],
                       cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    assert ("REAL" in r.stdout or "FAKE" in r.stdout) and (tmp_path / "person901_real_scored.mp4").exists()
