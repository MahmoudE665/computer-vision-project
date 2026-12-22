"""Training and evaluation.

Most experiments train only the decoder on top of a frozen backbone. The backbone's features for every image are
computed once and cached on disk (float16), so a training run takes about a minute on a laptop CPU instead of an
hour. Training samples are random 256 x 256 crops, cut in feature space. Fine-tuning and the from-scratch network
train end to end on image crops instead.
"""
from __future__ import annotations

import logging
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import Split
from .density import density_map, game, sum_pool
from .models import STRIDE, Decoder, DensityNet, ScratchNet, backbone, feature_channels

logging.getLogger("timm").setLevel(logging.ERROR)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def to_tensor(img: np.ndarray) -> torch.Tensor:
    x = (img.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


# ---------------------------------------------------------------------------------------------- caching

def targets(split: Split, kernel: str = "adaptive", cache_dir: str | Path | None = None, **kw) -> np.ndarray:
    """Ground-truth density per 8 x 8 cell for every image of a split: N x H/8 x W/8 float32."""
    tag = kernel + "".join(f"_{k}{v}" for k, v in sorted(kw.items()))
    path = Path(cache_dir) / f"{split.name}_{tag}.npy" if cache_dir else None
    if path is not None and path.exists():
        arr = np.load(path)
        if len(arr) == len(split):
            return arr
    out = []
    for i in range(len(split)):
        cam = split.camera(i)
        hr = cam.head_radius_px() if kernel == "perspective" else None
        d = density_map(split.heads(i), (cam.height, cam.width), kernel, head_radius=hr, **kw)
        out.append(sum_pool(d, STRIDE))
    arr = np.stack(out).astype(np.float32)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, arr)
    return arr


@torch.no_grad()
def features(split: Split, name: str, cache_dir: str | Path, batch: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Frozen-backbone features (stride 8 and 16) for every image, cached as float16 .npy memory maps."""
    d = Path(cache_dir) / name
    p8, p16 = d / f"{split.name}_f8.npy", d / f"{split.name}_f16.npy"
    if p8.exists() and p16.exists():
        f8 = np.load(p8, mmap_mode="r")
        if len(f8) == len(split):
            return f8, np.load(p16, mmap_mode="r")
    d.mkdir(parents=True, exist_ok=True)
    bb = backbone(name).eval().to(DEVICE)
    c8, c16 = feature_channels(bb)
    cam = split.camera(0)
    h, w = cam.height, cam.width
    f8 = np.lib.format.open_memmap(p8, "w+", np.float16, (len(split), c8, h // 8, w // 8))
    f16 = np.lib.format.open_memmap(p16, "w+", np.float16, (len(split), c16, h // 16, w // 16))
    for s in range(0, len(split), batch):
        idx = range(s, min(s + batch, len(split)))
        x = torch.stack([to_tensor(split.image(i)) for i in idx]).to(DEVICE)
        a, b = bb(x)
        f8[s:s + len(idx)] = a.cpu().numpy().astype(np.float16)
        f16[s:s + len(idx)] = b.cpu().numpy().astype(np.float16)
    f8.flush()
    f16.flush()
    return np.load(p8, mmap_mode="r"), np.load(p16, mmap_mode="r")


# --------------------------------------------------------------------------------------------- training

@dataclass
class TrainConfig:
    optimizer: str = "adam"        # sgd | adam | adamw
    lr: float = 1e-3
    weight_decay: float = 0.0
    momentum: float = 0.9
    epochs: int = 25
    batch: int = 16
    crop: int = 256                # training crop in image pixels (multiple of 16)
    schedule: str = "cosine"       # constant | step | cosine | warmup_cosine
    loss: str = "mse"              # mse | mse+count | l1
    count_weight: float = 0.01
    target_scale: float = 100.0    # density values are multiplied by this for training (and divided back)
    width: int = 32
    seed: int = 0
    backbone_lr_mult: float = 0.1  # end-to-end runs: backbone LR = lr x this


def make_optimizer(params, cfg: TrainConfig):
    if cfg.optimizer == "sgd":
        return torch.optim.SGD(params, lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay)
    if cfg.optimizer == "adam":
        return torch.optim.Adam(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay or 1e-2)
    raise ValueError(cfg.optimizer)


def lr_factor(cfg: TrainConfig, epoch: int) -> float:
    e, n = epoch, cfg.epochs
    if cfg.schedule == "constant":
        return 1.0
    if cfg.schedule == "step":
        return 0.1 ** (e // max(int(n * 0.4), 1))
    if cfg.schedule == "cosine":
        return 0.5 * (1 + math.cos(math.pi * e / n))
    if cfg.schedule == "warmup_cosine":
        w = max(n // 10, 1)
        return (e + 1) / w if e < w else 0.5 * (1 + math.cos(math.pi * (e - w) / max(n - w, 1)))
    raise ValueError(cfg.schedule)


def loss_fn(pred: torch.Tensor, tgt: torch.Tensor, cfg: TrainConfig) -> torch.Tensor:
    if cfg.loss == "l1":
        return F.l1_loss(pred, tgt)
    loss = F.mse_loss(pred, tgt)
    if cfg.loss == "mse+count":
        loss = loss + cfg.count_weight * (pred.sum((1, 2, 3)) - tgt.sum((1, 2, 3))).abs().mean()
    return loss


def _crops(n: int, H8: int, W8: int, c8: int, rng) -> tuple[np.ndarray, np.ndarray]:
    ys = rng.integers(0, (H8 - c8) // 2 + 1, n) * 2      # even, so the stride-16 crop lines up
    xs = rng.integers(0, (W8 - c8) // 2 + 1, n) * 2
    return ys, xs


def train_decoder(f8_tr, f16_tr, t_tr, f8_va, f16_va, t_va, cfg: TrainConfig, log=None):
    """Train a Decoder on cached features. Returns (decoder with the best validation MAE, history)."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    dec = Decoder(f8_tr.shape[1], f16_tr.shape[1], cfg.width).to(DEVICE)
    opt = make_optimizer(dec.parameters(), cfg)
    n, _, H8, W8 = f8_tr.shape
    c8 = min(cfg.crop // STRIDE, H8, W8) // 2 * 2
    hist = {"train_loss": [], "val_mae": [], "lr": []}
    best = (float("inf"), None, -1)
    for ep in range(cfg.epochs):
        for g in opt.param_groups:
            g["lr"] = cfg.lr * lr_factor(cfg, ep)
        dec.train()
        order = rng.permutation(n)
        tot, nb = 0.0, 0
        for s in range(0, n, cfg.batch):
            idx = np.sort(order[s:s + cfg.batch])
            ys, xs = _crops(len(idx), H8, W8, c8, rng)
            a = np.stack([f8_tr[i, :, y:y + c8, x:x + c8] for i, y, x in zip(idx, ys, xs)])
            b = np.stack([f16_tr[i, :, y // 2:y // 2 + c8 // 2, x // 2:x // 2 + c8 // 2] for i, y, x in zip(idx, ys, xs)])
            t = np.stack([t_tr[i, y:y + c8, x:x + c8] for i, y, x in zip(idx, ys, xs)])[:, None]
            pred = dec(torch.from_numpy(a.astype(np.float32)).to(DEVICE), torch.from_numpy(b.astype(np.float32)).to(DEVICE))
            loss = loss_fn(pred, torch.from_numpy(t).to(DEVICE) * cfg.target_scale, cfg)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(dec.parameters(), 10.0)
            opt.step()
            tot += float(loss.detach())
            nb += 1
        pc = predict_counts_cached(dec, f8_va, f16_va, cfg.target_scale)
        mae = float(np.mean(np.abs(pc - t_va.sum(axis=(1, 2)))))
        if not np.isfinite(tot) or not np.isfinite(mae):
            mae = float("inf")
        hist["train_loss"].append(tot / max(nb, 1))
        hist["val_mae"].append(mae)
        hist["lr"].append(opt.param_groups[0]["lr"])
        if mae < best[0]:
            best = (mae, {k: v.clone() for k, v in dec.state_dict().items()}, ep)
        if log:
            log(f"    ep {ep + 1:2d}/{cfg.epochs} loss {tot / max(nb, 1):.4f} val MAE {mae:.2f}")
        if not np.isfinite(tot):
            break
    if best[1] is not None:
        dec.load_state_dict(best[1])
    hist["best_epoch"] = best[2]
    hist["best_val_mae"] = best[0]
    return dec, hist


@torch.no_grad()
def predict_maps_cached(dec, f8, f16, target_scale: float, batch: int = 16) -> np.ndarray:
    dec.eval()
    out = []
    for s in range(0, len(f8), batch):
        a = torch.from_numpy(np.asarray(f8[s:s + batch], np.float32)).to(DEVICE)
        b = torch.from_numpy(np.asarray(f16[s:s + batch], np.float32)).to(DEVICE)
        out.append(dec(a, b)[:, 0].cpu().numpy())
    return np.clip(np.concatenate(out), 0, None) / target_scale


def predict_counts_cached(dec, f8, f16, target_scale: float) -> np.ndarray:
    return predict_maps_cached(dec, f8, f16, target_scale).sum(axis=(1, 2))


def train_end_to_end(net, split_tr: Split, t_tr, split_va: Split, t_va, cfg: TrainConfig, mode: str = "partial",
                     log=None):
    """Fine-tune a DensityNet (mode 'partial' or 'full') or train ScratchNet, on random crops with
    horizontal flips. The backbone gets lr x backbone_lr_mult."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    net = net.to(DEVICE)
    if isinstance(net, DensityNet):
        net.set_trainable(mode)
        groups = [{"params": [p for p in net.backbone.parameters() if p.requires_grad],
                   "lr": cfg.lr * cfg.backbone_lr_mult, "mult": cfg.backbone_lr_mult},
                  {"params": net.decoder.parameters(), "lr": cfg.lr, "mult": 1.0}]
    else:
        groups = [{"params": net.parameters(), "lr": cfg.lr, "mult": 1.0}]
    opt = make_optimizer(groups, cfg)
    imgs = [split_tr.image(i) for i in range(len(split_tr))]
    va_imgs = [split_va.image(i) for i in range(len(split_va))]
    c = min([cfg.crop] + [min(im.shape[:2]) for im in imgs]) // 16 * 16
    hist = {"train_loss": [], "val_mae": []}
    best = (float("inf"), None, -1)
    for ep in range(cfg.epochs):
        for g in opt.param_groups:
            g["lr"] = cfg.lr * g["mult"] * lr_factor(cfg, ep)
        net.train()
        if isinstance(net, DensityNet) and mode == "partial":
            net.backbone.eval()      # keep BatchNorm statistics of the pretrained backbone
        order = rng.permutation(len(imgs))
        tot, nb = 0.0, 0
        for s in range(0, len(order), cfg.batch):
            xb, tb = [], []
            for i in order[s:s + cfg.batch]:
                H, W = imgs[i].shape[:2]
                y = int(rng.integers(0, (H - c) // 16 + 1)) * 16
                x = int(rng.integers(0, (W - c) // 16 + 1)) * 16
                im = imgs[i][y:y + c, x:x + c]
                t = t_tr[i, y // 8:(y + c) // 8, x // 8:(x + c) // 8]
                if rng.random() < 0.5:
                    im, t = im[:, ::-1], t[:, ::-1]
                xb.append(to_tensor(np.ascontiguousarray(im)))
                tb.append(torch.from_numpy(np.ascontiguousarray(t))[None])
            pred = net(torch.stack(xb).to(DEVICE))
            loss = loss_fn(pred, torch.stack(tb).to(DEVICE) * cfg.target_scale, cfg)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
            opt.step()
            tot += float(loss.detach())
            nb += 1
        pc = predict_counts_images(net, va_imgs, cfg.target_scale)
        mae = float(np.mean(np.abs(pc - t_va.sum(axis=(1, 2)))))
        hist["train_loss"].append(tot / max(nb, 1))
        hist["val_mae"].append(mae)
        if mae < best[0]:
            best = (mae, {k: v.clone() for k, v in net.state_dict().items()}, ep)
        if log:
            log(f"    ep {ep + 1:2d}/{cfg.epochs} loss {tot / max(nb, 1):.4f} val MAE {mae:.2f}")
    net.load_state_dict(best[1])
    hist["best_epoch"] = best[2]
    hist["best_val_mae"] = best[0]
    return net, hist


@torch.no_grad()
def predict_maps_images(net, imgs: list[np.ndarray], target_scale: float) -> list[np.ndarray]:
    net = net.to(DEVICE)
    net.eval()
    out = []
    for im in imgs:
        h, w = im.shape[:2]
        H, W = (h + 15) // 16 * 16, (w + 15) // 16 * 16
        pad = np.pad(im, ((0, H - h), (0, W - w), (0, 0)), mode="edge") if (H, W) != (h, w) else im
        d = net(to_tensor(pad)[None].to(DEVICE))[0, 0].cpu().numpy()
        out.append(np.clip(d[: h // 8, : w // 8], 0, None) / target_scale)
    return out


def predict_counts_images(net, imgs, target_scale: float) -> np.ndarray:
    return np.array([m.sum() for m in predict_maps_images(net, imgs, target_scale)])


# ------------------------------------------------------------------------------------------- metrics

def count_metrics(pred_maps, gt_maps) -> dict:
    pc = np.array([m.sum() for m in pred_maps])
    gc = np.array([m.sum() for m in gt_maps])
    err = pc - gc
    out = {"mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err ** 2))),
           "mean_count": float(gc.mean()), "bias": float(err.mean()),
           "relative_mae": float(np.mean(np.abs(err)) / max(gc.mean(), 1e-6))}
    for L in (1, 2, 3):
        out[f"game{L}"] = float(np.mean([game(p, g, L) for p, g in zip(pred_maps, gt_maps)]))
    return out


def config_dict(cfg: TrainConfig) -> dict:
    return asdict(cfg)


def timed(fn, *a, **k):
    t = time.time()
    r = fn(*a, **k)
    return r, time.time() - t
