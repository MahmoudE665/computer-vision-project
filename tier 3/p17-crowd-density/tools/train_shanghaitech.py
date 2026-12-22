"""Train and test on a real crowd dataset: ShanghaiTech Part B (street scenes) or Part A (dense crowds).
Meant for a Colab / Kaggle GPU (see notebooks/P17_crowd_colab.ipynb); it also runs on a CPU, slowly.

    kaggle datasets download -d tthien/shanghaitech --unzip -p data/sht
    python tools/train_shanghaitech.py --part data/sht/ShanghaiTech/part_B --backbone mobilenetv3_large_100 \\
        --lrs 3e-4 1e-4 3e-5 --epochs 60 --out runs_sht

The same model, loss and LR sweep as the synthetic experiments, fine-tuned end to end ('partial' by default) on
random 256 x 256 crops of the half-size images with flips. ShanghaiTech has no camera calibration, so it is scored on
counts only (MAE, RMSE, GAME); published numbers for comparison (Part B MAE): MCNN 26.4, CSRNet 10.6.
--init lets you start from a model trained on the synthetic crowds (synthetic pre-training, then real fine-tuning).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from crowdsafe import engine as E  # noqa: E402
from crowdsafe.data import read_shanghaitech  # noqa: E402
from crowdsafe.density import density_map, sum_pool  # noqa: E402
from crowdsafe.models import DensityNet  # noqa: E402


class Folder:
    """Duck-types crowdsafe.data.Split for engine.train_end_to_end."""

    def __init__(self, items, scale: float, kernel: str):
        self.imgs, self.t8 = [], []
        for path, pts in items:
            im = cv2.imread(str(path))
            if im.ndim == 2 or im.shape[2] == 1:
                im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
            h, w = im.shape[:2]
            H, W = int(h * scale) // 16 * 16, int(w * scale) // 16 * 16
            im = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)[:, :, ::-1].copy()
            p = pts * np.array([W / w, H / h], np.float32)
            d = density_map(p, (H, W), kernel, sigma=4.0)
            self.imgs.append(im)
            self.t8.append(sum_pool(d, 8))

    def __len__(self):
        return len(self.imgs)

    def image(self, i):
        return self.imgs[i]


def pad_targets(t8: list[np.ndarray]) -> np.ndarray:
    H = max(t.shape[0] for t in t8)
    W = max(t.shape[1] for t in t8)
    out = np.zeros((len(t8), H, W), np.float32)
    for i, t in enumerate(t8):
        out[i, : t.shape[0], : t.shape[1]] = t
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", required=True, help="folder with train_data/ and test_data/")
    ap.add_argument("--backbone", default="mobilenetv3_large_100")
    ap.add_argument("--mode", default="partial", choices=("partial", "full"))
    ap.add_argument("--lrs", nargs="+", type=float, default=[3e-4, 1e-4, 3e-5])
    ap.add_argument("--optimizer", default="adam")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--scale", type=float, default=0.5, help="image resize factor (0.5 = half size)")
    ap.add_argument("--kernel", default="adaptive", choices=("fixed", "adaptive"))
    ap.add_argument("--val-every", type=int, default=0, help="hold out every N-th training image for validation")
    ap.add_argument("--init", help="start from a best_model.pt trained on synthetic crowds")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="runs_sht")
    a = ap.parse_args(argv)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr_items = read_shanghaitech(a.part, "train_data")
    te_items = read_shanghaitech(a.part, "test_data")
    if a.limit:
        tr_items, te_items = tr_items[: a.limit], te_items[: max(a.limit // 2, 2)]
    every = a.val_every or 8
    va_items = tr_items[::every]
    tr_items = [x for i, x in enumerate(tr_items) if i % every]
    t0 = time.time()
    tr, va, te = (Folder(x, a.scale, a.kernel) for x in (tr_items, va_items, te_items))
    print(f"{len(tr)} train / {len(va)} val / {len(te)} test images loaded in {time.time() - t0:.0f} s ({dev})")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for lr in a.lrs:
        net = DensityNet(a.backbone)
        if a.init:
            ck = torch.load(a.init, map_location="cpu", weights_only=False)
            net.load_state_dict(ck["state_dict"])
        cfg = E.TrainConfig(optimizer=a.optimizer, lr=lr, epochs=a.epochs, batch=8, crop=256)
        net, hist = E.train_end_to_end(net, tr, pad_targets(tr.t8), va, pad_targets(va.t8), cfg, mode=a.mode,
                                       log=print)
        maps = E.predict_maps_images(net, te.imgs, cfg.target_scale)
        gt = [t[: m.shape[0], : m.shape[1]] for t, m in zip(te.t8, maps)]
        m = E.count_metrics(maps, gt)
        rec = {"part": Path(a.part).name, "backbone": a.backbone, "mode": a.mode, "lr": lr,
               "optimizer": a.optimizer, "init": a.init or "imagenet", "best_val_mae": hist["best_val_mae"],
               "best_epoch": hist["best_epoch"], **{k: m[k] for k in ("mae", "rmse", "game1", "game2", "game3")}}
        results.append(rec)
        print(json.dumps(rec))
        torch.save({"backbone": a.backbone, "width": cfg.width, "target_scale": cfg.target_scale,
                    "state_dict": net.state_dict(), "test": rec}, out / f"model_lr{lr:g}.pt")
    (out / "results.json").write_text(json.dumps(results, indent=1))
    best = min(results, key=lambda r: r["best_val_mae"])
    print(f"best LR on validation: {best['lr']:g} -> test MAE {best['mae']:.1f}, RMSE {best['rmse']:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
