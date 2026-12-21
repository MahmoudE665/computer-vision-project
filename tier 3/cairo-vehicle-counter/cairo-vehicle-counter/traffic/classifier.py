"""ResNet18 vehicle classifier for car, bus, truck and motorcycle crops."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch
from torch import nn
from torchvision import models

logger = logging.getLogger(__name__)

CLASS_NAMES = ("bus", "car", "motorcycle", "truck")  # alphabetical, matching folder order
INPUT_SIZE = 112
MEAN = np.array((0.485, 0.456, 0.406), dtype=np.float32)
STD = np.array((0.229, 0.224, 0.225), dtype=np.float32)


def preprocess(crop: np.ndarray, size: int = INPUT_SIZE) -> torch.Tensor:
    """Letterbox a BGR crop to a square and normalise it, keeping its aspect ratio."""
    height, width = crop.shape[:2]
    scale = size / max(height, width)
    resized = cv2.resize(
        crop, (max(1, round(width * scale)), max(1, round(height * scale)))
    )
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    top, left = (size - resized.shape[0]) // 2, (size - resized.shape[1]) // 2
    canvas[top : top + resized.shape[0], left : left + resized.shape[1]] = resized
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return torch.from_numpy(((rgb - MEAN) / STD).transpose(2, 0, 1).copy())


def build_model(num_classes: int, pretrained: bool = True) -> tuple[nn.Module, bool]:
    """Create a ResNet18 with a new classification layer.

    With ImageNet weights the backbone is frozen (transfer learning). If they
    cannot be loaded, the whole network stays trainable, because frozen random
    weights would be of little use.

    Returns:
        The model, and whether ImageNet weights were loaded.
    """
    model, loaded = None, False
    if pretrained:
        try:
            model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
            loaded = True
        except (OSError, RuntimeError) as error:
            logger.warning(
                "Could not load ImageNet weights (%s). Training from RANDOM initialisation: "
                "this is NOT transfer learning.",
                error,
            )
    if model is None:
        model = models.resnet18(weights=None)
    if loaded:
        for parameter in model.parameters():
            parameter.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model, loaded


def save_checkpoint(path: str | Path, model: nn.Module, meta: dict) -> None:
    """Save weights plus metadata (class names, input size, initialisation)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), **meta}, out)


class VehicleClassifier:
    """Inference wrapper around a trained checkpoint."""

    def __init__(self, checkpoint_path: str | Path) -> None:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        self.class_names: list[str] = list(checkpoint["class_names"])
        self.input_size: int = checkpoint["input_size"]
        self.pretrained: bool = checkpoint["pretrained"]
        self.model, _ = build_model(len(self.class_names), pretrained=False)
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()

    @torch.inference_mode()
    def classify(self, crops: Sequence[np.ndarray]) -> tuple[str, float]:
        """Average probabilities over several crops of one vehicle."""
        if not crops:
            return "unclassified", 0.0
        batch = torch.stack([preprocess(c, self.input_size) for c in crops])
        probabilities = self.model(batch).softmax(dim=1).mean(dim=0)
        index = int(probabilities.argmax())
        return self.class_names[index], float(probabilities[index])
