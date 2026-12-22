"""Where does the model see the manipulation? (the brief's stretch goal)

grad_cam   Grad-CAM (Selvaraju et al. 2017) on the backbone's last feature map
occlusion  the drop in P(fake) when a grey square covers each part of the face (Week 12's occlusion maps)

pointing_game scores both against the true manipulation masks of the synthetic test fakes: the map's hottest
point should fall inside the manipulated region; chance is the region's share of the crop.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch

from .engine import to_batch


def grad_cam(net, img: np.ndarray) -> np.ndarray:
    """Grad-CAM for the 'fake' logit; returns a map in 0..1 the size of img."""
    net.eval()
    x = to_batch(img[None]).requires_grad_(False)
    feats = net.backbone.forward_features(x)
    feats.retain_grad()
    pooled = net.backbone.forward_head(feats, pre_logits=True)
    logit = net.head(pooled)[:, 0]
    net.zero_grad()
    logit.sum().backward()
    w = feats.grad.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((w * feats).sum(1))[0].detach().numpy()
    cam = cv2.resize(cam, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
    return cam / (cam.max() + 1e-8)


@torch.no_grad()
def occlusion(net, img: np.ndarray, patch: int = 16, stride: int = 8, batch: int = 64) -> np.ndarray:
    """How much P(fake) drops when each patch is greyed out (positive = evidence for 'fake')."""
    net.eval()
    h, w = img.shape[:2]
    base = float(torch.sigmoid(net(to_batch(img[None])))[0])
    coords = [(y, x) for y in range(0, h - patch + 1, stride) for x in range(0, w - patch + 1, stride)]
    heat = np.zeros((h, w), np.float32)
    cnt = np.zeros((h, w), np.float32)
    for s in range(0, len(coords), batch):
        chunk = coords[s:s + batch]
        ims = np.repeat(img[None], len(chunk), axis=0)
        for k, (y, x) in enumerate(chunk):
            ims[k, y:y + patch, x:x + patch] = 128
        p = torch.sigmoid(net(to_batch(ims))).numpy()
        for (y, x), pk in zip(chunk, p):
            heat[y:y + patch, x:x + patch] += base - pk
            cnt[y:y + patch, x:x + patch] += 1
    return heat / np.maximum(cnt, 1)


def pointing_game(maps: list[np.ndarray], masks: list[np.ndarray], thr: float = 0.5) -> dict:
    """Share of maps whose maximum lies inside the manipulated region, and the chance level."""
    hits, chance = [], []
    for m, gt in zip(maps, masks):
        g = gt > thr * 255 if gt.max() > 1 else gt > thr
        if not g.any():
            continue
        y, x = np.unravel_index(int(np.argmax(m)), m.shape)
        hits.append(bool(g[y, x]))
        chance.append(float(g.mean()))
    return {"n": len(hits), "hit_rate": float(np.mean(hits)) if hits else float("nan"),
            "chance": float(np.mean(chance)) if chance else float("nan")}


def heat_overlay(img: np.ndarray, m: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    m = np.clip(m / (np.abs(m).max() + 1e-8), 0, 1)
    cm = cv2.applyColorMap((m * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)[:, :, ::-1]
    return (img * (1 - alpha * m[..., None]) + cm * alpha * m[..., None]).astype(np.uint8)
