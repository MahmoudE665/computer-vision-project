"""The face-crop dataset: synthetic videos -> detected faces -> 160 x 160 crops + a manifest (CSV).

Like FaceForensics++, every real clip is manipulated by each of the four methods, so there are four fakes per real
video. Splits are by identity (an identity's real clip, its fakes, and every clip it is the swap source of stay in
one split), so a model never sees a test person during training.

Folders: <root>/crops/<split>/<video>/<frame>.jpg, masks of the fakes in <root>/masks/..., manifest.csv.
'test_lq' holds the test videos after heavy re-compression (JPEG quality 35, like FF++'s c40) for the
robustness test.

For real datasets (FF++, Celeb-DF, DFDC sample) tools/prepare_videos.py writes the same manifest format.
"""
from __future__ import annotations

import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .detect import FaceDetector, crop_face, crop_region
from .manipulate import METHODS, manipulate_video
from .render import camera_finish, pose_track, random_identity, render_frame

FIELDS = ["path", "split", "video", "identity", "label", "method", "frame", "detected", "mask"]
SIZE = (256, 256)


def _save(path: Path, rgb: np.ndarray, q: int = 95):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, q])


def _make_identity(args):
    root, split, idx, ident_seed, source_seed, frames, crop = args
    root = Path(root)
    rng = np.random.default_rng(ident_seed)
    ident = random_identity(rng)
    source = random_identity(np.random.default_rng(source_seed))
    poses = pose_track(rng, frames, SIZE)
    other = pose_track(np.random.default_rng(ident_seed + 7), frames, SIZE)
    clean = [render_frame(ident, p, SIZE, finish=False) for p in poses]
    real = [camera_finish(c.image, rng, noise=2.5, jpeg=90) for c in clean]
    videos = [("real", real, None)]
    for m in METHODS:
        fk, masks = manipulate_video(clean, ident, poses, source, m, rng, SIZE, jpeg=90, other_poses=other)
        videos.append((m, fk, masks))
    det = FaceDetector()
    rows = []
    splits = [split] + (["test_lq"] if split == "test" else [])
    for method, imgs, masks in videos:
        vid = f"{idx:04d}_{method}"
        for k, img in enumerate(imgs):
            for sp in splits:
                im = img
                if sp == "test_lq":
                    ok, buf = cv2.imencode(".jpg", img[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 35])
                    im = cv2.imdecode(buf, cv2.IMREAD_COLOR)[:, :, ::-1].copy()
                faces = det.detect(im)
                detected = 1 if faces else 0
                box = faces[0][:4] if faces else clean[k].box
                rel = Path("crops") / sp / vid / f"{k:02d}.jpg"
                _save(root / rel, crop_face(im, box, crop))
                mrel = ""
                if masks is not None and sp == "test":
                    m = (np.clip(masks[k], 0, 1) * 255).astype(np.uint8)
                    mc = crop_face(np.dstack([m] * 3), box, crop)[:, :, 0]
                    mrel = str(Path("masks") / sp / vid / f"{k:02d}.png")
                    (root / mrel).parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(root / mrel), mc)
                rows.append({"path": str(rel), "split": sp, "video": vid, "identity": idx,
                             "label": 0 if method == "real" else 1, "method": method, "frame": k,
                             "detected": detected, "mask": mrel})
    return rows


def make_dataset(root: str | Path, n_ids=(112, 24, 24), frames: int = 10, crop: int = 160, seed: int = 15,
                 workers: int = 2) -> Path:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    seeds = rng.integers(0, 2 ** 31, sum(n_ids))
    jobs = []
    start = 0
    for split, n in zip(("train", "val", "test"), n_ids):
        ids = list(range(start, start + n))
        for j, idx in enumerate(ids):
            src = ids[(j + 1) % n]                      # the swap source comes from the same split
            jobs.append((str(root), split, idx, int(seeds[idx]), int(seeds[src]), frames, crop))
        start += n
    rows = []
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            for r in ex.map(_make_identity, jobs, chunksize=2):
                rows.extend(r)
    else:
        for j in jobs:
            rows.extend(_make_identity(j))
    path = root / "manifest.csv"
    with path.open("w", newline="") as f:
        wr = csv.DictWriter(f, FIELDS)
        wr.writeheader()
        wr.writerows(rows)
    return path


def read_manifest(path: str | Path) -> list[dict]:
    with Path(path).open() as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["label"] = int(r["label"])
        r["frame"] = int(r["frame"])
        r["detected"] = int(r.get("detected", 1) or 1)
    return rows


def load_crops(root: str | Path, rows: list[dict]) -> np.ndarray:
    root = Path(root)
    return np.stack([cv2.imread(str(root / r["path"]))[:, :, ::-1] for r in rows])


def demo_videos(out: str | Path, ids=(901, 902), frames: int = 48, fps: int = 12, seed: int = 99) -> list[Path]:
    """Longer full-frame clips for the demo: one real clip and its four fakes for each identity."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for idx in ids:
        rng = np.random.default_rng(seed + idx)
        ident = random_identity(rng)
        source = random_identity(np.random.default_rng(seed + idx + 1000))
        poses = pose_track(rng, frames, SIZE)
        other = pose_track(np.random.default_rng(seed + idx + 7), frames, SIZE)
        clean = [render_frame(ident, p, SIZE, finish=False) for p in poses]
        clips = {"real": [camera_finish(c.image, rng, noise=2.5, jpeg=90) for c in clean]}
        for m in METHODS:
            clips[m] = manipulate_video(clean, ident, poses, source, m, rng, SIZE, other_poses=other)[0]
        for name, imgs in clips.items():
            p = out / f"person{idx}_{name}.mp4"
            vw = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), fps, SIZE[::-1])
            for im in imgs:
                vw.write(im[:, :, ::-1])
            vw.release()
            paths.append(p)
    return paths


__all__ = ["make_dataset", "read_manifest", "load_crops", "demo_videos", "FIELDS", "crop_region"]
