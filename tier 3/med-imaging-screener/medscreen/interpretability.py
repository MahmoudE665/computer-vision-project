"""Sliding-window occlusion sensitivity.

A patch is hidden at each position and the drop in the abnormal logit is
recorded. A large drop means the model relied on that area. This shows model
behaviour, not where disease is, and it depends on patch size and fill.
"""

from __future__ import annotations

import matplotlib
import numpy as np
import torch
from PIL import Image
from torch import nn

# Logit drops below this are weak evidence; they are drawn faintly, not stretched.
WEAK_DROP = 1.0


def _positions(length: int, patch: int, stride: int) -> list[int]:
    last = length - patch
    return sorted(set(range(0, last + 1, stride)) | {last})


@torch.inference_mode()
def occlusion_map(
    model: nn.Module,
    image: torch.Tensor,
    patch: int = 24,
    stride: int = 8,
    batch_size: int = 32,
) -> np.ndarray:
    """Average logit drop per pixel for one normalised ``(3, H, W)`` image.

    The patch is filled with the image's mean value. Positive values support the
    abnormal prediction.
    """
    _, height, width = image.shape
    if not 0 < patch <= min(height, width) or not 0 < stride <= patch:
        raise ValueError("Need 0 < stride <= patch <= image size")
    model.eval()
    fill = image.mean(dim=(1, 2), keepdim=True)
    base = float(model(image[None])[0])
    corners = [
        (top, left)
        for top in _positions(height, patch, stride)
        for left in _positions(width, patch, stride)
    ]
    heat = np.zeros((height, width), dtype=np.float64)
    counts = np.zeros_like(heat)
    for start in range(0, len(corners), batch_size):
        chunk = corners[start : start + batch_size]
        batch = image[None].repeat(len(chunk), 1, 1, 1)
        for index, (top, left) in enumerate(chunk):
            batch[index, :, top : top + patch, left : left + patch] = fill
        for (top, left), logit in zip(chunk, model(batch).tolist()):
            heat[top : top + patch, left : left + patch] += base - logit
            counts[top : top + patch, left : left + patch] += 1
    return heat / counts


def overlay(image: Image.Image, heat: np.ndarray, alpha: float = 0.55) -> Image.Image:
    """Blend positive evidence over the image.

    The colour scale tops out at this image's maximum drop, but never below
    ``WEAK_DROP``, so that noise is not amplified into bright hotspots.
    """
    positive = np.clip(heat, 0, None)
    scaled = positive / max(float(positive.max()), WEAK_DROP)
    resized = np.asarray(
        Image.fromarray((scaled * 255).astype(np.uint8)).resize(image.size, Image.BILINEAR),
        dtype=np.float32,
    ) / 255.0
    colors = matplotlib.colormaps["inferno"](resized)[..., :3] * 255
    weight = alpha * resized[..., None]
    base = np.asarray(image.convert("RGB"), dtype=np.float32)
    return Image.fromarray((base * (1 - weight) + colors * weight).astype(np.uint8))
