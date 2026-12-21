"""DenseNet121 or ConvNeXt-Tiny with a single-logit screening head."""

from __future__ import annotations

import logging
from pathlib import Path

import torch
from torch import nn
from torchvision import models

logger = logging.getLogger(__name__)

BACKBONES = {
    "densenet121": (models.densenet121, models.DenseNet121_Weights.IMAGENET1K_V1),
    "convnext_tiny": (models.convnext_tiny, models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1),
}


class Screener(nn.Module):
    """Backbone, global pooling and a small head producing one logit."""

    def __init__(self, features: nn.Module, channels: int, relu: bool) -> None:
        super().__init__()
        self.features = features
        self.relu = relu  # DenseNet's feature block ends before its activation
        self.head = nn.Sequential(
            nn.LayerNorm(channels),
            nn.Dropout(0.3),
            nn.Linear(channels, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )
        self.frozen = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        maps = self.features(x)
        if self.relu:
            maps = torch.relu(maps)
        return self.head(maps.mean(dim=(2, 3))).squeeze(1)

    def train(self, mode: bool = True) -> "Screener":
        super().train(mode)
        if self.frozen:
            self.features.eval()  # keep BatchNorm statistics and dropout fixed
        return self


def build_model(
    backbone: str = "densenet121", pretrained: bool = True, freeze: str = "auto"
) -> tuple[Screener, bool]:
    """Create a screener.

    Args:
        backbone: ``densenet121`` or ``convnext_tiny``.
        pretrained: Try to load ImageNet weights.
        freeze: ``auto`` freezes only if those weights loaded, because a frozen
            random backbone learns very little. ``always``/``never`` override.

    Returns:
        The model and whether ImageNet weights were loaded.
    """
    if backbone not in BACKBONES:
        raise ValueError(f"Unknown backbone {backbone!r}; choose from {sorted(BACKBONES)}")
    if freeze not in ("auto", "always", "never"):
        raise ValueError("freeze must be 'auto', 'always' or 'never'")
    builder, weights = BACKBONES[backbone]
    network, loaded = None, False
    if pretrained:
        try:
            network = builder(weights=weights)
            loaded = True
        except (OSError, RuntimeError) as error:
            logger.warning(
                "Could not load ImageNet weights (%s). Using RANDOM initialisation: "
                "this is NOT transfer learning.",
                error,
            )
    if network is None:
        network = builder(weights=None)

    channels = 1024 if backbone == "densenet121" else 768
    model = Screener(network.features, channels, relu=backbone == "densenet121")
    model.frozen = freeze == "always" or (freeze == "auto" and loaded)
    if model.frozen:
        for parameter in model.features.parameters():
            parameter.requires_grad = False
    return model, loaded


def load_checkpoint(path: str | Path) -> tuple[Screener, dict]:
    """Rebuild a trained model on the CPU, in eval mode."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model, _ = build_model(checkpoint["backbone"], pretrained=False, freeze="never")
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint
