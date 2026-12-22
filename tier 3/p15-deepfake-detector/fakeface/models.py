"""Real-vs-fake classifier: an ImageNet-pretrained backbone (timm) and a new one-logit head.

How much of the backbone trains:
  frozen   only the head (the brief's Week 12 recipe)
  partial  the last third of the backbone's layers too, at backbone_lr_mult x the head's LR
  full     everything (backbone at backbone_lr_mult x LR)

Weights: Colab/Kaggle download them from the Hugging Face hub. Offline, put <name>.safetensors in a folder and set
FAKE_WEIGHTS=<folder>. FAKE_PRETRAINED=0 gives random weights (tests).
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

import torch
from torch import nn

logging.getLogger("timm").setLevel(logging.ERROR)

BACKBONES = {
    "mobilenetv3_large_100": "mobilenetv3_large_100.ra_in1k",
    "efficientnet_b0": "efficientnet_b0.ra_in1k",
    "resnet18d": "resnet18d.ra2_in1k",
    "resnet50": "resnet50.ram_in1k",
    "xception41": "xception41.tf_in1k",          # the FF++ baseline family (Colab)
    "efficientnet_b4": "efficientnet_b4.ra2_in1k",  # DFDC winners' family (Colab)
}


def backbone(name: str, pretrained: bool = True, weights_dir: str | None = None) -> nn.Module:
    import timm
    if os.environ.get("FAKE_PRETRAINED") == "0":
        pretrained = False
    tag = BACKBONES.get(name, name)
    wd = weights_dir or os.environ.get("FAKE_WEIGHTS")
    local = Path(wd) / f"{name}.safetensors" if wd else None
    if pretrained and local is not None and local.exists():
        m = timm.create_model(tag, pretrained=True, num_classes=0, pretrained_cfg_overlay=dict(file=str(local)))
    else:
        m = timm.create_model(tag, pretrained=pretrained, num_classes=0)
    return m


@torch.no_grad()
def feature_dim(bb: nn.Module) -> int:
    """Width of the pooled output (for MobileNetV3 that is 1280, not num_features = 960)."""
    was = bb.training
    bb.eval()
    d = int(bb(torch.zeros(1, 3, 64, 64)).shape[1])
    bb.train(was)
    return d


class Detector(nn.Module):
    def __init__(self, name: str = "mobilenetv3_large_100", pretrained: bool = True, drop: float = 0.2):
        super().__init__()
        self.name = name
        self.backbone = backbone(name, pretrained)
        self.drop = nn.Dropout(drop)
        self.head = nn.Linear(feature_dim(self.backbone), 1)

    def forward(self, x):
        return self.head(self.drop(self.backbone(x)))[:, 0]

    def set_trainable(self, mode: str) -> None:
        params = list(self.backbone.parameters())
        for p in params:
            p.requires_grad = mode == "full"
        if mode == "partial":
            for p in params[int(len(params) * 2 / 3):]:
                p.requires_grad = True

    def backbone_params(self):
        return [p for p in self.backbone.parameters() if p.requires_grad]


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
