"""The experiment groups (the 'creativity' part): what is varied, on what, and how it is scored.

Every run is scored on the same held-out images:
  test   120 images like the training ones (marble, stone, asphalt; cameras 7-18 m high)
  shift   80 images of an unseen site (pavers, cameras 18-26 m high and steeper)
with MAE / RMSE of the count, GAME(1-3) (is the density in the right place?) and the safety levels of 3 m x 3 m
zones (accuracy, how many truly overcrowded zones were called overcrowded, how many were called SAFE).
"""
from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from . import engine as E
from .classical import BlobCounter, TextureRegressor
from .data import Split
from .models import STRIDE, DensityNet, ScratchNet, n_params
from .safety import ZoneGrid, level_of

BASE = E.TrainConfig(optimizer="adam", lr=1e-3, epochs=25, schedule="cosine")
LRS = [1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4]
BACKBONES = ["mobilenetv3_large_100", "efficientnet_b0", "resnet18d", "resnet50"]


class Context:
    """Splits, targets, cached features and zone grids, loaded once."""

    def __init__(self, data: str, cache: str, scale: str = "full"):
        lim = {"full": None, "tiny": 24}[scale]
        self.splits = {s: Split(data, s, lim if s == "train" else (None if lim is None else 12))
                       for s in ("train", "val", "test", "shift")}
        self.cache = Path(cache)
        self._t, self._f, self._g = {}, {}, {}

    def points8(self, split: str) -> np.ndarray:
        """The annotated heads binned into 8 x 8 cells: the kernel-free truth for counts, GAME and zones."""
        key = (split, "points")
        if key not in self._t:
            sp = self.splits[split]
            cam = sp.camera(0)
            out = np.zeros((len(sp), cam.height // STRIDE, cam.width // STRIDE), np.float32)
            for i in range(len(sp)):
                hd = sp.heads(i)
                if len(hd):
                    yi = np.clip((hd[:, 1] // STRIDE).astype(int), 0, out.shape[1] - 1)
                    xi = np.clip((hd[:, 0] // STRIDE).astype(int), 0, out.shape[2] - 1)
                    np.add.at(out[i], (yi, xi), 1.0)
            self._t[key] = out
        return self._t[key]

    def targets(self, split: str, kernel: str = "adaptive", **kw) -> np.ndarray:
        key = (split, kernel, tuple(sorted(kw.items())))
        if key not in self._t:
            self._t[key] = E.targets(self.splits[split], kernel, self.cache / "targets", **kw)
        return self._t[key]

    def features(self, split: str, backbone: str):
        key = (split, backbone)
        if key not in self._f:
            self._f[key] = E.features(self.splits[split], backbone, self.cache / "features")
        return self._f[key]

    def grids(self, split: str) -> list[ZoneGrid]:
        if split not in self._g:
            sp = self.splits[split]
            self._g[split] = [ZoneGrid(sp.camera(i)) for i in range(len(sp))]
        return self._g[split]


def safety_scores(ctx: Context, split: str, pred_maps) -> dict:
    """Zone-level safety levels against the truth (zones from the annotated heads themselves)."""
    pts = ctx.points8(split)
    conf = np.zeros((3, 3), np.int64)
    abs_err = []
    for i, (g, pm) in enumerate(zip(ctx.grids(split), pred_maps)):
        _, rho_t = g.zone_density(pts[i])
        _, rho_p = g.zone_density(pm)
        for k in np.where(g.usable)[0]:
            conf[level_of(rho_t[k]), level_of(rho_p[k])] += 1
            abs_err.append(abs(rho_t[k] - rho_p[k]))
    n_over = conf[2].sum()
    return {"zones": int(conf.sum()), "level_accuracy": float(np.trace(conf) / max(conf.sum(), 1)),
            "overcrowded_recall": float(conf[2, 2] / max(n_over, 1)) if n_over else None,
            "overcrowded_called_safe": int(conf[2, 0]), "false_overcrowded": int(conf[0, 2] + conf[1, 2]),
            "zone_density_mae": float(np.mean(abs_err)) if abs_err else None, "confusion": conf.tolist()}


def score(ctx: Context, pred: dict[str, list]) -> dict:
    out = {}
    for split, maps in pred.items():
        gt = ctx.points8(split)
        m = E.count_metrics(maps, list(gt))
        m.update({"safety": safety_scores(ctx, split, maps)})
        m["pred_counts"] = [round(float(x.sum()), 2) for x in maps]
        m["true_counts"] = [round(float(x.sum()), 2) for x in gt]
        out[split] = m
    return out


def run_cached(ctx: Context, backbone: str, cfg: E.TrainConfig, kernel: str = "adaptive", kernel_kw=None,
               log=None, return_model=False):
    kernel_kw = kernel_kw or {}
    f_tr, f_va = ctx.features("train", backbone), ctx.features("val", backbone)
    t_tr, t_va = ctx.targets("train", kernel, **kernel_kw), ctx.targets("val", kernel, **kernel_kw)
    t0 = time.time()
    dec, hist = E.train_decoder(*f_tr, t_tr, *f_va, t_va, cfg, log=log)
    secs = time.time() - t0
    pred = {s: list(E.predict_maps_cached(dec, *ctx.features(s, backbone), cfg.target_scale)) for s in ("test", "shift")}
    res = {"history": hist, "train_seconds": secs, "decoder_params": n_params(dec), **score(ctx, pred)}
    return (res, dec) if return_model else res


def run_end_to_end(ctx: Context, name: str, cfg: E.TrainConfig, mode: str = "partial", log=None, return_model=False):
    net = ScratchNet() if name == "scratch" else DensityNet(name)
    t_tr, t_va = ctx.targets("train"), ctx.targets("val")
    t0 = time.time()
    net, hist = E.train_end_to_end(net, ctx.splits["train"], t_tr, ctx.splits["val"], t_va, cfg,
                                   mode=mode, log=log)
    secs = time.time() - t0
    pred = {s: E.predict_maps_images(net, [ctx.splits[s].image(i) for i in range(len(ctx.splits[s]))],
                                     cfg.target_scale) for s in ("test", "shift")}
    res = {"history": hist, "train_seconds": secs, "params": n_params(net), **score(ctx, pred)}
    return (res, net) if return_model else res


def run_classical(ctx: Context, kind: str) -> dict:
    tr, gt_tr = ctx.splits["train"], ctx.targets("train")
    use = range(0, len(tr), 2)          # half of the training images keeps ridge/LBP quick
    imgs = [tr.image(i) for i in use]
    gts = [gt_tr[i] for i in use]
    t0 = time.time()
    if kind == "blobs":
        model = BlobCounter().fit(imgs, gts)
    else:
        persp = kind == "texture_perspective"
        hr = [tr.camera(i).head_radius_px() for i in use] if persp else None
        model = TextureRegressor(perspective=persp).fit(imgs, gts, hr)
    secs = time.time() - t0
    pred = {}
    for s in ("test", "shift"):
        sp = ctx.splits[s]
        shape8 = ctx.points8(s).shape[1:]
        pred[s] = [model.predict_map(sp.image(i), shape8, sp.camera(i).head_radius_px()) for i in range(len(sp))]
    return {"train_seconds": secs, **score(ctx, pred)}


# --------------------------------------------------------------------------------------------- groups

def group_runs(group: str, scale: str = "full") -> list[dict]:
    """The list of runs of a group: dicts with name + what to do."""
    tiny = scale == "tiny"
    ep = 2 if tiny else BASE.epochs
    runs = []
    if group == "classical":
        runs = [{"name": k, "kind": "classical", "classical": k} for k in ("blobs", "texture", "texture_perspective")]
    elif group == "lr_sweep":
        seeds = [0] if tiny else [0, 1]
        lrs = [1e-2, 1e-3] if tiny else LRS
        for opt in ("sgd", "adam", "adamw"):
            for lr in lrs:
                for sd in seeds:
                    runs.append({"name": f"{opt}_lr{lr:g}_s{sd}", "kind": "cached", "backbone": BACKBONES[0],
                                 "cfg": replace(BASE, optimizer=opt, lr=lr, seed=sd, epochs=ep)})
    elif group == "backbones":
        for bb in (BACKBONES[:1] if tiny else BACKBONES):
            for lr in ([1e-3] if tiny else [1e-3, 3e-3]):
                runs.append({"name": f"{bb}_lr{lr:g}", "kind": "cached", "backbone": bb,
                             "cfg": replace(BASE, lr=lr, epochs=ep)})
        runs.append({"name": "scratch_lr0.001", "kind": "e2e", "backbone": "scratch", "mode": "full",
                     "cfg": replace(BASE, lr=1e-3, epochs=2 if tiny else 12, batch=8)})
    elif group == "kernels":
        for name, k, kw in (("fixed_s2", "fixed", {"sigma": 2.0}), ("fixed_s4", "fixed", {"sigma": 4.0}),
                            ("fixed_s8", "fixed", {"sigma": 8.0}), ("adaptive", "adaptive", {}),
                            ("perspective", "perspective", {})):
            runs.append({"name": name, "kind": "cached", "backbone": BACKBONES[0], "kernel": k, "kernel_kw": kw,
                         "cfg": replace(BASE, epochs=ep)})
    elif group == "target_scale":
        for opt, lr in (("sgd", 1e-3), ("adam", 1e-3)):
            for sc in (1.0, 100.0, 1000.0):
                runs.append({"name": f"{opt}_scale{sc:g}", "kind": "cached", "backbone": BACKBONES[0],
                             "cfg": replace(BASE, optimizer=opt, lr=lr, target_scale=sc, epochs=ep)})
    elif group == "loss_schedule":
        for ls in ("mse", "mse+count", "l1"):
            runs.append({"name": f"loss_{ls}", "kind": "cached", "backbone": BACKBONES[0],
                         "cfg": replace(BASE, loss=ls, epochs=ep)})
        for sch in ("constant", "warmup_cosine"):
            runs.append({"name": f"schedule_{sch}", "kind": "cached", "backbone": BACKBONES[0],
                         "cfg": replace(BASE, schedule=sch, epochs=ep)})
        for w in (64,):
            runs.append({"name": f"decoder_width{w}", "kind": "cached", "backbone": BACKBONES[0],
                         "cfg": replace(BASE, width=w, epochs=ep)})
    elif group == "finetune":
        e2 = 2 if tiny else 8
        runs.append({"name": "frozen_ref", "kind": "cached", "backbone": BACKBONES[0], "cfg": replace(BASE, epochs=ep)})
        for mult in (0.1,):
            runs.append({"name": f"partial_bbx{mult:g}", "kind": "e2e", "backbone": BACKBONES[0], "mode": "partial",
                         "cfg": replace(BASE, lr=1e-3, epochs=e2, batch=8, backbone_lr_mult=mult)})
    else:
        raise ValueError(group)
    return runs


GROUPS = ("classical", "lr_sweep", "backbones", "kernels", "target_scale", "loss_schedule", "finetune")


def execute(ctx: Context, group: str, run: dict, log=None) -> dict:
    kind = run["kind"]
    if kind == "classical":
        res = run_classical(ctx, run["classical"])
        cfg = {}
    elif kind == "cached":
        res = run_cached(ctx, run["backbone"], run["cfg"], run.get("kernel", "adaptive"), run.get("kernel_kw"), log=log)
        cfg = E.config_dict(run["cfg"])
    else:
        res = run_end_to_end(ctx, run["backbone"], run["cfg"], run.get("mode", "partial"), log=log)
        cfg = E.config_dict(run["cfg"])
    return {"group": group, "name": run["name"], "backbone": run.get("backbone"), "kernel": run.get("kernel", "adaptive"),
            "config": cfg, **res}


def done_names(path: Path) -> set:
    if not path.exists():
        return set()
    return {(r["group"], r["name"]) for r in map(json.loads, path.read_text().splitlines()) if r}


def append(path: Path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(rec) + "\n")


def set_threads(n: int | None = None) -> None:
    if n:
        torch.set_num_threads(n)
