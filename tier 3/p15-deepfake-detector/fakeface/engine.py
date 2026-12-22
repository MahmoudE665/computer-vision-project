"""Training, prediction and the frame-level -> video-level metrics."""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .manipulate import self_blend

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
CROP_MARGIN = 1.3


def to_batch(imgs: np.ndarray) -> torch.Tensor:
    x = (imgs.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(x.transpose(0, 3, 1, 2).copy())


def resize_all(imgs: np.ndarray, size: int) -> np.ndarray:
    if imgs.shape[1] == size:
        return imgs
    return np.stack([cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA) for im in imgs])


@dataclass
class TrainConfig:
    optimizer: str = "adam"
    lr: float = 1e-3
    weight_decay: float = 1e-4
    momentum: float = 0.9
    epochs: int = 6
    batch: int = 32
    size: int = 128
    mode: str = "partial"            # frozen | partial | full
    backbone_lr_mult: float = 0.1
    schedule: str = "cosine"
    frames_per_video: int = 4        # frames drawn from each video per epoch
    fakes: str = "all"               # all | sbi | all+sbi | a comma list of methods
    jpeg_aug: bool = True            # random re-compression (quality 30-95) of half the training images
    seed: int = 0


def make_optimizer(groups, cfg: TrainConfig):
    if cfg.optimizer == "sgd":
        return torch.optim.SGD(groups, lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay)
    if cfg.optimizer == "adam":
        return torch.optim.Adam(groups, lr=cfg.lr, weight_decay=cfg.weight_decay)
    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(groups, lr=cfg.lr, weight_decay=max(cfg.weight_decay, 1e-2))
    raise ValueError(cfg.optimizer)


def lr_factor(cfg: TrainConfig, ep: int) -> float:
    if cfg.schedule == "constant":
        return 1.0
    return 0.5 * (1 + math.cos(math.pi * ep / max(cfg.epochs, 1)))


def _augment(im: np.ndarray, rng, jpeg: bool) -> np.ndarray:
    if rng.random() < 0.5:
        im = im[:, ::-1]
    s = im.shape[0]
    c = int(s * rng.uniform(0.9, 1.0))
    y, x = rng.integers(0, s - c + 1, 2)
    im = cv2.resize(np.ascontiguousarray(im[y:y + c, x:x + c]), (s, s), interpolation=cv2.INTER_LINEAR)
    if jpeg and rng.random() < 0.5:
        ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(30, 96))])
        im = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    return im


def crop_box(size: int) -> tuple[int, int, int, int]:
    """Where the face box sits inside a crop made with CROP_MARGIN."""
    half = size / CROP_MARGIN / 2
    c = size / 2
    return int(c - half), int(c - half), int(c + half), int(c + half)


class Sampler:
    """Draws a balanced epoch: frames_per_video frames of every chosen video; real frames repeated so that
    real and fake carry equal weight. With fakes='sbi' the fakes are self-blended from real frames on the fly."""

    def __init__(self, rows: list[dict], imgs: np.ndarray, cfg: TrainConfig):
        self.cfg = cfg
        self.imgs = imgs
        allowed = {"all": None, "sbi": set(), "all+sbi": None}.get(cfg.fakes, set(cfg.fakes.split(",")))
        self.by_video: dict = {}
        for i, r in enumerate(rows):
            if r["label"] == 1 and allowed is not None and r["method"] not in allowed:
                continue
            self.by_video.setdefault((r["video"], r["label"]), []).append(i)
        self.real = [v for v in self.by_video if v[1] == 0]
        self.fake = [v for v in self.by_video if v[1] == 1]
        self.sbi = cfg.fakes in ("sbi", "all+sbi")

    def epoch(self, rng) -> list[tuple[int, int, bool]]:
        k = self.cfg.frames_per_video
        items = []
        for v in self.real:
            fr = rng.choice(self.by_video[v], min(k, len(self.by_video[v])), replace=False)
            items += [(int(i), 0, False) for i in fr]
        n_real = len(items)
        fakes = []
        for v in self.fake:
            fr = rng.choice(self.by_video[v], min(k, len(self.by_video[v])), replace=False)
            fakes += [(int(i), 1, False) for i in fr]
        if self.sbi:
            src = [it[0] for it in items]
            n_sbi = n_real if not fakes else max(n_real // 2, 1)
            fakes += [(int(i), 1, True) for i in rng.choice(src, n_sbi, replace=True)]
        # balance: as many fake as real items
        if len(fakes) > n_real:
            fakes = [fakes[i] for i in rng.choice(len(fakes), n_real, replace=False)]
        elif fakes and len(fakes) < n_real:
            fakes += [fakes[i] for i in rng.choice(len(fakes), n_real - len(fakes), replace=True)]
        out = items + fakes
        rng.shuffle(out)
        return out

    def batch(self, items, rng) -> tuple[torch.Tensor, torch.Tensor]:
        ims = []
        for i, lab, sbi in items:
            im = self.imgs[i]
            if sbi:
                im = self_blend(im, crop_box(im.shape[0]), rng)
            ims.append(_augment(im, rng, self.cfg.jpeg_aug))
        return to_batch(np.stack(ims)), torch.tensor([it[1] for it in items], dtype=torch.float32)


@torch.no_grad()
def predict(net, imgs: np.ndarray, batch: int = 64) -> np.ndarray:
    net.eval()
    out = []
    for s in range(0, len(imgs), batch):
        out.append(torch.sigmoid(net(to_batch(imgs[s:s + batch]))).numpy())
    return np.concatenate(out) if out else np.zeros(0)


def train(net, rows_tr, imgs_tr, rows_va, imgs_va, cfg: TrainConfig, log=None):
    """Fine-tune (or train the head of) a Detector. Keeps the epoch with the best validation video AUC."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    net.set_trainable(cfg.mode)
    groups = [{"params": net.head.parameters(), "mult": 1.0}]
    bb = net.backbone_params()
    if bb:
        groups.append({"params": bb, "mult": cfg.backbone_lr_mult})
    opt = make_optimizer([{"params": g["params"], "lr": cfg.lr * g["mult"]} for g in groups], cfg)
    mults = [g["mult"] for g in groups]
    sampler = Sampler(rows_tr, imgs_tr, cfg)
    hist = {"train_loss": [], "val_auc": [], "val_video_auc": []}
    best = (-1.0, None, -1)
    t0 = time.time()
    for ep in range(cfg.epochs):
        for g, m in zip(opt.param_groups, mults):
            g["lr"] = cfg.lr * m * lr_factor(cfg, ep)
        net.train()
        if cfg.mode != "full":
            net.backbone.eval()          # frozen BatchNorm statistics
        items = sampler.epoch(rng)
        tot, nb = 0.0, 0
        for s in range(0, len(items), cfg.batch):
            x, y = sampler.batch(items[s:s + cfg.batch], rng)
            loss = F.binary_cross_entropy_with_logits(net(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach())
            nb += 1
        p = predict(net, imgs_va)
        m = frame_and_video_metrics(rows_va, p)
        hist["train_loss"].append(tot / max(nb, 1))
        hist["val_auc"].append(m["frame_auc"])
        hist["val_video_auc"].append(m["video_auc_mean"])
        if not np.isfinite(tot):
            break
        if m["video_auc_mean"] > best[0]:
            best = (m["video_auc_mean"], {k: v.clone() for k, v in net.state_dict().items()}, ep)
        if log:
            log(f"    ep {ep + 1}/{cfg.epochs} loss {tot / max(nb, 1):.3f} val frame AUC {m['frame_auc']:.3f} "
                f"video AUC {m['video_auc_mean']:.3f} ({time.time() - t0:.0f} s)")
    if best[1] is not None:
        net.load_state_dict(best[1])
    hist["best_epoch"] = best[2]
    hist["best_val_video_auc"] = best[0]
    hist["seconds"] = time.time() - t0
    return net, hist


# ------------------------------------------------------------------------------------------------ metrics

def auc(labels, scores) -> float:
    from sklearn.metrics import roc_auc_score
    labels = np.asarray(labels)
    if labels.min() == labels.max():
        return float("nan")
    return float(roc_auc_score(labels, scores))


def video_scores(rows: list[dict], p: np.ndarray, how: str = "mean", k: int | None = None, rng=None):
    """Aggregate frame probabilities per video: mean, median, or majority vote (share of frames > 0.5).
    k: use only k frames per video (the first k, or random ones with rng)."""
    by: dict = {}
    for r, s in zip(rows, p):
        by.setdefault(r["video"], (r["label"], r["method"], []))[2].append((r["frame"], s))
    vids, labs, meths, scores = [], [], [], []
    for v, (lab, meth, fs) in by.items():
        fs.sort()
        s = np.array([x[1] for x in fs])
        if k is not None and k < len(s):
            s = s[rng.choice(len(s), k, replace=False)] if rng is not None else s[:k]
        agg = {"mean": s.mean(), "median": np.median(s), "vote": (s > 0.5).mean()}[how]
        vids.append(v)
        labs.append(lab)
        meths.append(meth)
        scores.append(float(agg))
    return vids, np.array(labs), meths, np.array(scores)


def frame_and_video_metrics(rows: list[dict], p: np.ndarray) -> dict:
    y = np.array([r["label"] for r in rows])
    meth = np.array([r["method"] for r in rows])
    out = {"frame_auc": auc(y, p), "frame_acc": float(((p > 0.5) == y).mean()),
           "frame_balanced_acc": float(0.5 * ((p[y == 0] <= 0.5).mean() + (p[y == 1] > 0.5).mean()))
           if (y == 0).any() and (y == 1).any() else float("nan")}
    for m in sorted(set(meth) - {"real"}):
        sel = (meth == "real") | (meth == m)
        out[f"frame_auc_{m}"] = auc(y[sel], p[sel])
    for how in ("mean", "median", "vote"):
        _, vl, vm, vs = video_scores(rows, p, how)
        out[f"video_auc_{how}"] = auc(vl, vs)
        out[f"video_acc_{how}"] = float(((vs > 0.5) == vl).mean())
        if how == "mean":
            vm = np.array(vm)
            for m in sorted(set(vm) - {"real"}):
                sel = (vm == "real") | (vm == m)
                out[f"video_auc_{m}"] = auc(vl[sel], vs[sel])
                out[f"video_acc_{m}"] = float(((vs[sel] > 0.5) == vl[sel]).mean())
    return out


def config_dict(cfg: TrainConfig) -> dict:
    return asdict(cfg)
