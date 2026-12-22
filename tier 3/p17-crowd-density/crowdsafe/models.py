"""Density-regression networks.

DensityNet = a pretrained ImageNet backbone (timm, features at 1/8 and 1/16 of the image) + a small decoder
that fuses the two scales and outputs one density value per 8 x 8 pixel cell (the count in that cell).
The decoder uses dilated 3 x 3 convolutions, the idea of CSRNet (Li et al. 2018), at a fraction of its size.

ScratchNet = a small fully convolutional network trained from random weights: the "no transfer learning"
comparison.

Weights: on Colab/Kaggle timm downloads them. Offline, put <name>.safetensors in a folder and set
CROWD_WEIGHTS=<folder> (the local runs used the ImageNet weights from timm's GitHub releases).
CROWD_PRETRAINED=0 gives random weights (tests).
"""
from __future__ import annotations

import os
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

BACKBONES = {
    "mobilenetv3_large_100": "mobilenetv3_large_100.ra_in1k",
    "efficientnet_b0": "efficientnet_b0.ra_in1k",
    "resnet18d": "resnet18d.ra2_in1k",
    "resnet50": "resnet50.ram_in1k",
    "vgg16_bn": "vgg16_bn.tv_in1k",          # CSRNet's backbone family (Colab)
    "convnext_tiny": "convnext_tiny.fb_in1k",  # Colab
}
STRIDE = 8


def backbone(name: str, pretrained: bool = True, weights_dir: str | None = None) -> nn.Module:
    """timm backbone returning the stride-8 and stride-16 feature maps."""
    import timm
    if os.environ.get("CROWD_PRETRAINED") == "0":
        pretrained = False
    tag = BACKBONES.get(name, name)
    kw = dict(features_only=True)
    m = timm.create_model(tag, pretrained=False, **kw)
    red = list(m.feature_info.reduction())
    idx = (red.index(8), red.index(16))
    wd = weights_dir or os.environ.get("CROWD_WEIGHTS")
    local = Path(wd) / f"{name}.safetensors" if wd else None
    if pretrained and local is not None and local.exists():
        m = timm.create_model(tag, pretrained=True, out_indices=idx, pretrained_cfg_overlay=dict(file=str(local)), **kw)
    else:
        m = timm.create_model(tag, pretrained=pretrained, out_indices=idx, **kw)
    return m


def feature_channels(bb: nn.Module) -> tuple[int, int]:
    ch = bb.feature_info.channels()
    return int(ch[0]), int(ch[1])


class Decoder(nn.Module):
    """(f8, f16) -> density per 8 x 8 cell. width scales every layer."""

    def __init__(self, c8: int, c16: int, width: int = 32, dilation: int = 2):
        super().__init__()
        w = width
        self.r8 = nn.Sequential(nn.Conv2d(c8, w, 1), nn.ReLU(inplace=True))
        self.r16 = nn.Sequential(nn.Conv2d(c16, w, 1), nn.ReLU(inplace=True))
        self.body = nn.Sequential(
            nn.Conv2d(2 * w, int(1.5 * w), 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(int(1.5 * w), w, 3, padding=dilation, dilation=dilation), nn.ReLU(inplace=True),
            nn.Conv2d(w, w, 3, padding=dilation, dilation=dilation), nn.ReLU(inplace=True),
            nn.Conv2d(w, 1, 1))

    def forward(self, f8: torch.Tensor, f16: torch.Tensor) -> torch.Tensor:
        a = self.r8(f8)
        b = F.interpolate(self.r16(f16), size=a.shape[-2:], mode="bilinear", align_corners=False)
        return self.body(torch.cat([a, b], 1))


class DensityNet(nn.Module):
    def __init__(self, name: str = "mobilenetv3_large_100", pretrained: bool = True, width: int = 32,
                 weights_dir: str | None = None):
        super().__init__()
        self.name = name
        self.backbone = backbone(name, pretrained, weights_dir)
        c8, c16 = feature_channels(self.backbone)
        self.decoder = Decoder(c8, c16, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f8, f16 = self.backbone(x)
        return self.decoder(f8, f16)

    def set_trainable(self, mode: str = "frozen") -> None:
        """frozen: only the decoder learns. partial: also the backbone's last stage before stride 16 output
        (the deepest third of the blocks)."""
        for p in self.backbone.parameters():
            p.requires_grad = mode != "frozen"
        if mode == "partial":
            params = list(self.backbone.named_parameters())
            cut = int(len(params) * 2 / 3)
            for i, (_, p) in enumerate(params):
                p.requires_grad = i >= cut


class ScratchNet(nn.Module):
    """A small fully convolutional counter trained from random weights (~0.3 M parameters)."""

    def __init__(self, width: int = 32):
        super().__init__()
        w = width

        def block(ci, co):
            return nn.Sequential(nn.Conv2d(ci, co, 3, padding=1), nn.BatchNorm2d(co), nn.ReLU(inplace=True),
                                 nn.Conv2d(co, co, 3, padding=1), nn.BatchNorm2d(co), nn.ReLU(inplace=True))
        self.s1 = block(3, w)
        self.s2 = block(w, 2 * w)
        self.s3 = block(2 * w, 3 * w)
        self.s4 = block(3 * w, 4 * w)
        self.pool = nn.MaxPool2d(2)
        self.decoder = Decoder(3 * w, 4 * w, 32)

    def forward(self, x):
        x = self.pool(self.s1(x))
        x = self.pool(self.s2(x))
        f8 = self.s3(self.pool(x))
        f16 = self.s4(self.pool(f8))
        return self.decoder(f8, f16)


def build(name: str, pretrained: bool = True, width: int = 32) -> nn.Module:
    return ScratchNet() if name == "scratch" else DensityNet(name, pretrained, width)


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
