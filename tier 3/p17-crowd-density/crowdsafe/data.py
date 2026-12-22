"""The synthetic dataset on disk, and loaders for it (and for ShanghaiTech-style folders on Colab).

data/synth/<split>/images/0000.jpg ...
data/synth/<split>/annotations.npz   heads (all splits' points concatenated) + offsets, cameras, metadata

Splits
  train / val / test   marble, stone and asphalt plazas; cameras 7-18 m high, tilted 35-65 degrees
  shift                an unseen floor (pavers) and higher, steeper cameras (18-26 m, 55-75 degrees):
                       how well does the model generalise to a new site?
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .camera import Camera

SPLITS = {
    "train": dict(seed=1000, backgrounds=("marble", "stone", "asphalt")),
    "val": dict(seed=2000, backgrounds=("marble", "stone", "asphalt")),
    "test": dict(seed=3000, backgrounds=("marble", "stone", "asphalt")),
    "shift": dict(seed=4000, backgrounds=("pavers",), cam_height=(18.0, 26.0), pitch=(55.0, 75.0)),
}


def _render_one(args):
    from .synth import render_image
    split, i, out_dir, width, height = args
    cfg = dict(SPLITS[split])
    seed = cfg.pop("seed")
    rng = np.random.default_rng([seed, i])
    r = render_image(rng, width=width, height=height, **cfg)
    cv2.imwrite(str(Path(out_dir) / "images" / f"{i:04d}.jpg"), r["image"][:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
    c = r["camera"]
    return i, r["heads"], [c.width, c.height, c.f, c.height_m, c.pitch_deg, c.cx, c.cy], r["background"], \
        r["mean_density"], len(r["people_xy"])


def make_split(root: str | Path, split: str, n: int, width: int = 512, height: int = 384, workers: int = 2) -> Path:
    out = Path(root) / split
    (out / "images").mkdir(parents=True, exist_ok=True)
    jobs = [(split, i, str(out), width, height) for i in range(n)]
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            res = list(ex.map(_render_one, jobs, chunksize=4))
    else:
        res = [_render_one(j) for j in jobs]
    res.sort(key=lambda r: r[0])
    heads = [r[1] for r in res]
    offsets = np.cumsum([0] + [len(h) for h in heads])
    np.savez_compressed(out / "annotations.npz", heads=np.concatenate(heads) if heads else np.zeros((0, 2)),
                        offsets=offsets, cameras=np.array([r[2] for r in res], np.float64),
                        backgrounds=np.array([r[3] for r in res]), mean_density=np.array([r[4] for r in res]),
                        people_total=np.array([r[5] for r in res]))
    counts = np.diff(offsets)
    (out / "summary.json").write_text(json.dumps({"images": n, "size": [width, height],
                                                  "count_min": int(counts.min()), "count_max": int(counts.max()),
                                                  "count_mean": float(counts.mean())}, indent=1))
    return out


class Split:
    """One split in memory: images (uint8 RGB), head points, cameras."""

    def __init__(self, root: str | Path, split: str, limit: int | None = None):
        d = Path(root) / split
        a = np.load(d / "annotations.npz")
        self.offsets = a["offsets"]
        self.all_heads = a["heads"]
        self.cameras_raw = a["cameras"]
        self.backgrounds = a["backgrounds"]
        self.n = len(self.offsets) - 1 if limit is None else min(limit, len(self.offsets) - 1)
        self.paths = [d / "images" / f"{i:04d}.jpg" for i in range(self.n)]
        self.name = split
        self._images = None

    def __len__(self):
        return self.n

    def heads(self, i: int) -> np.ndarray:
        return self.all_heads[self.offsets[i]:self.offsets[i + 1]]

    def count(self, i: int) -> int:
        return int(self.offsets[i + 1] - self.offsets[i])

    def camera(self, i: int) -> Camera:
        w, h, f, hm, p, cx, cy = self.cameras_raw[i]
        return Camera(int(w), int(h), float(f), float(hm), float(p), float(cx), float(cy))

    def image(self, i: int) -> np.ndarray:
        if self._images is not None:
            return self._images[i]
        return cv2.imread(str(self.paths[i]))[:, :, ::-1].copy()

    def load_all(self) -> "Split":
        self._images = [cv2.imread(str(p))[:, :, ::-1].copy() for p in self.paths]
        return self


def read_shanghaitech(part_dir: str | Path, split: str = "train_data") -> list[tuple[Path, np.ndarray]]:
    """(image path, head points) pairs from an official ShanghaiTech folder (part_A or part_B):
    <part>/<split>/images/IMG_1.jpg and <part>/<split>/ground-truth/GT_IMG_1.mat. Needs scipy."""
    from scipy.io import loadmat
    d = Path(part_dir) / split
    gt_dir = d / "ground-truth" if (d / "ground-truth").exists() else d / "ground_truth"
    out = []
    for img in sorted((d / "images").glob("*.jpg"), key=lambda p: int(p.stem.split("_")[-1])):
        m = loadmat(str(gt_dir / f"GT_{img.stem}.mat"))
        pts = m["image_info"][0, 0][0, 0][0].astype(np.float32)
        out.append((img, pts))
    return out
