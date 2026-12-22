"""Experiment groups (the 'creativity' part). Every run is scored on the same held-out people:
  test      24 identities x (1 real + 4 fake videos) x 10 frames
  test_lq   the same videos after heavy re-compression (JPEG quality 35)
with frame-level AUC, AUC per manipulation method, and video-level AUC / accuracy (mean, median, majority vote).

Groups
  lr_sweep        frozen backbone, linear head on cached features: 7 LRs x SGD / Adam / AdamW x 2 seeds
  finetune_lr     MobileNetV3, last third of the backbone fine-tuned: 4 LRs (Adam)
  depth           frozen vs partial vs full fine-tuning at the best LR
  backbones       MobileNetV3 vs EfficientNet-B0 vs ResNet18-D (partial, best LR)
  training_fakes  real fakes vs self-blended images only vs both
  leave_one_out   train on three methods, test on the fourth (generalisation to an unseen manipulation)
  compression     with vs without JPEG re-compression augmentation, tested on test and test_lq
"""
from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import engine as E
from .data import load_crops, read_manifest
from .manipulate import METHODS
from .models import Detector, n_params

BASE = E.TrainConfig()
LRS_FROZEN = [1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4]
LRS_FT = [3e-3, 1e-3, 3e-4, 1e-4]
GROUPS = ("lr_sweep", "finetune_lr", "depth", "backbones", "training_fakes", "leave_one_out", "compression")


class Context:
    def __init__(self, root: str, scale: str = "full", size: int = 128):
        self.root = Path(root)
        self.rows = read_manifest(self.root / "manifest.csv")
        self.size = size
        self.tiny = scale == "tiny"
        self._imgs, self._feat = {}, {}

    def split_rows(self, split: str) -> list[dict]:
        rows = [r for r in self.rows if r["split"] == split]
        if self.tiny:
            ids = sorted({r["identity"] for r in rows})[:4]
            rows = [r for r in rows if r["identity"] in ids]
        if split == "val":            # validation on 4 frames per video keeps every epoch quick
            rows = [r for r in rows if int(r["frame"]) % 3 == 0]
        return rows

    def images(self, split: str) -> np.ndarray:
        if split not in self._imgs:
            self._imgs[split] = E.resize_all(load_crops(self.root, self.split_rows(split)), self.size)
        return self._imgs[split]

    @torch.no_grad()
    def features(self, split: str, name: str) -> np.ndarray:
        key = (split, name)
        if key not in self._feat:
            net = Detector(name).eval()
            ims = self.images(split)
            out = []
            for s in range(0, len(ims), 64):
                out.append(net.backbone(E.to_batch(ims[s:s + 64])).numpy())
            self._feat[key] = np.concatenate(out)
        return self._feat[key]


def evaluate(ctx: Context, predict_fn) -> dict:
    res = {}
    for split in ("test", "test_lq"):
        rows = ctx.split_rows(split)
        p = predict_fn(split)
        res[split] = E.frame_and_video_metrics(rows, p)
        res[split]["scores"] = [round(float(x), 4) for x in p]
    return res


def run_head(ctx: Context, name: str, cfg: E.TrainConfig, epochs: int = 40) -> dict:
    """Linear head on frozen features (all training frames, class-weighted loss)."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    Xtr = torch.from_numpy(ctx.features("train", name))
    ytr = torch.tensor([r["label"] for r in ctx.split_rows("train")], dtype=torch.float32)
    pos_w = (ytr == 0).sum().float() / max(int((ytr == 1).sum()), 1)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    head = torch.nn.Linear(Xtr.shape[1], 1)
    opt = E.make_optimizer(head.parameters(), cfg)
    hist = {"val_video_auc": []}
    best = (-1.0, None, -1)
    Xva = (torch.from_numpy(ctx.features("val", name)) - mu) / sd
    rows_va = ctx.split_rows("val")
    for ep in range(epochs):
        for g in opt.param_groups:
            g["lr"] = cfg.lr * 0.5 * (1 + np.cos(np.pi * ep / epochs))
        order = rng.permutation(len(Xtr))
        for s in range(0, len(order), 256):
            idx = torch.from_numpy(order[s:s + 256])
            logit = head((Xtr[idx] - mu) / sd)[:, 0]
            loss = F.binary_cross_entropy_with_logits(logit, ytr[idx], pos_weight=pos_w)
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            pv = torch.sigmoid(head(Xva)[:, 0]).numpy()
        va = E.frame_and_video_metrics(rows_va, pv)["video_auc_mean"]
        va = va if np.isfinite(va) else 0.0
        hist["val_video_auc"].append(va)
        if va > best[0]:
            best = (va, {k: v.clone() for k, v in head.state_dict().items()}, ep)
    head.load_state_dict(best[1])
    hist["best_val_video_auc"], hist["best_epoch"] = best[0], best[2]

    @torch.no_grad()
    def pred(split):
        X = (torch.from_numpy(ctx.features(split, name)) - mu) / sd
        return torch.sigmoid(head(X)[:, 0]).numpy()
    return {"history": hist, **evaluate(ctx, pred)}


def run_train(ctx: Context, name: str, cfg: E.TrainConfig, log=None, return_model=False):
    net = Detector(name)
    t0 = time.time()
    net, hist = E.train(net, ctx.split_rows("train"), ctx.images("train"), ctx.split_rows("val"), ctx.images("val"),
                        cfg, log=log)
    res = {"history": hist, "train_seconds": time.time() - t0, "params": n_params(net),
           **evaluate(ctx, lambda s: E.predict(net, ctx.images(s)))}
    return (res, net) if return_model else res


def best_lr(results: Path, group: str = "finetune_lr", default: float = 1e-3) -> float:
    if not results.exists():
        return default
    best = None
    for r in map(json.loads, results.read_text().splitlines()):
        if r.get("group") == group:
            v = r["history"]["best_val_video_auc"]
            if best is None or v > best[0]:
                best = (v, r["config"]["lr"])
    return best[1] if best else default


def group_runs(group: str, results: Path, scale: str = "full") -> list[dict]:
    tiny = scale == "tiny"
    ep = 1 if tiny else BASE.epochs
    mn = "mobilenetv3_large_100"
    lr = best_lr(results)
    runs = []
    if group == "lr_sweep":
        for opt in ("sgd", "adam", "adamw"):
            for l in ([1e-2] if tiny else LRS_FROZEN):
                for sd in ([0] if tiny else [0, 1]):
                    runs.append({"name": f"{opt}_lr{l:g}_s{sd}", "kind": "head", "backbone": mn,
                                 "cfg": replace(BASE, optimizer=opt, lr=l, seed=sd, mode="frozen")})
    elif group == "finetune_lr":
        for l in ([1e-3] if tiny else LRS_FT):
            runs.append({"name": f"partial_lr{l:g}", "kind": "train", "backbone": mn,
                         "cfg": replace(BASE, lr=l, epochs=ep)})
    elif group == "depth":
        runs.append({"name": f"frozen_lr{lr:g}", "kind": "train", "backbone": mn,
                     "cfg": replace(BASE, lr=lr, mode="frozen", epochs=ep)})
        runs.append({"name": f"full_lr{lr:g}", "kind": "train", "backbone": mn,
                     "cfg": replace(BASE, lr=lr, mode="full", epochs=ep)})
    elif group == "backbones":
        for bb in (["efficientnet_b0"] if tiny else ["efficientnet_b0", "resnet18d"]):
            runs.append({"name": f"{bb}_lr{lr:g}", "kind": "train", "backbone": bb, "cfg": replace(BASE, lr=lr, epochs=ep)})
    elif group == "training_fakes":
        for fk in ("sbi", "all+sbi"):
            runs.append({"name": f"fakes_{fk}", "kind": "train", "backbone": mn, "cfg": replace(BASE, lr=lr, fakes=fk,
                                                                                               epochs=ep)})
    elif group == "leave_one_out":
        for held in (METHODS[:1] if tiny else METHODS):
            keep = ",".join(m for m in METHODS if m != held)
            runs.append({"name": f"without_{held}", "kind": "train", "backbone": mn, "held_out": held,
                         "cfg": replace(BASE, lr=lr, fakes=keep, epochs=ep)})
    elif group == "compression":
        runs.append({"name": "no_jpeg_augmentation", "kind": "train", "backbone": mn,
                     "cfg": replace(BASE, lr=lr, jpeg_aug=False, epochs=ep)})
    else:
        raise ValueError(group)
    return runs


def execute(ctx: Context, group: str, run: dict, log=None) -> dict:
    if run["kind"] == "head":
        res = run_head(ctx, run["backbone"], run["cfg"], epochs=3 if ctx.tiny else 40)
    else:
        res = run_train(ctx, run["backbone"], run["cfg"], log=log)
    return {"group": group, "name": run["name"], "backbone": run["backbone"], "held_out": run.get("held_out"),
            "config": E.config_dict(run["cfg"]), **res}


def done(path: Path) -> set:
    if not path.exists():
        return set()
    return {(r["group"], r["name"]) for r in map(json.loads, path.read_text().splitlines()) if r}


def append(path: Path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(rec) + "\n")
