"""Transfer learning: frozen EfficientNet-B0 backbone with a small trainable head."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models, transforms

from src.data import SEED, Dataset, Split, load_dataset, load_image, set_seed

logger = logging.getLogger(__name__)

IMAGE_SIZE = 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class LeafDataset(torch.utils.data.Dataset):
    """PyTorch view of one split."""

    def __init__(self, split: Split, transform: transforms.Compose) -> None:
        self.split = split
        self.transform = transform

    def __len__(self) -> int:
        return len(self.split.paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        return self.transform(load_image(self.split.paths[index])), self.split.labels[index]


def build_transform(train: bool = False, image_size: int = IMAGE_SIZE) -> transforms.Compose:
    """Preprocessing, with light augmentation for training."""
    steps: list = [transforms.Resize((image_size, image_size))]
    if train:
        steps += [
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(20),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
        ]
    steps += [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    return transforms.Compose(steps)


class Standardize(nn.Module):
    """Fixed per-feature standardisation, fitted on training images only.

    Without it the head can stall, because pooled backbone features have very
    different scales.
    """

    def __init__(self, size: int) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(size))
        self.register_buffer("std", torch.ones(size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std


@torch.no_grad()
def fit_standardizer(model: nn.Module, loader: DataLoader, device: torch.device) -> None:
    """Set the head's feature mean and standard deviation from a loader."""
    model.eval()
    features = torch.cat(
        [torch.flatten(model.avgpool(model.features(x.to(device))), 1) for x, _ in loader]
    )
    model.classifier[0].mean.copy_(features.mean(0))
    model.classifier[0].std.copy_(features.std(0).clamp_min(1e-3))


def build_model(num_classes: int, pretrained: bool = True) -> tuple[nn.Module, bool]:
    """Create EfficientNet-B0 with a frozen backbone and a new head.

    Args:
        num_classes: Number of output classes.
        pretrained: Try to load ImageNet weights.

    Returns:
        The model, and whether ImageNet weights were actually loaded.
    """
    loaded = False
    model = None
    if pretrained:
        try:
            model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
            loaded = True
        except (OSError, RuntimeError) as error:
            logger.warning(
                "Could not load ImageNet weights (%s). Falling back to RANDOM initialisation: "
                "this run is NOT transfer learning.",
                error,
            )
    if model is None:
        model = models.efficientnet_b0(weights=None)

    for parameter in model.features.parameters():
        parameter.requires_grad = False
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        Standardize(in_features),
        nn.Dropout(0.3),
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(256, num_classes),
    )
    return model, loaded


@torch.no_grad()
def calibrate_batchnorm(model: nn.Module, loader: DataLoader, device: torch.device) -> None:
    """Estimate BatchNorm statistics for a random backbone from training images.

    A random backbone has placeholder running statistics, which makes its
    features close to useless in eval mode. This only updates those statistics;
    no weights are trained. It is skipped when ImageNet weights are loaded.
    """
    norms = [m for m in model.features.modules() if isinstance(m, nn.BatchNorm2d)]
    for norm in norms:
        norm.reset_running_stats()
        norm.momentum = None  # cumulative average over all batches
    model.features.train()
    for images, _ in loader:
        model.features(images.to(device))
    model.features.eval()


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    """Return predicted class indices for every item in a loader."""
    model.eval()
    return np.concatenate([model(x.to(device)).argmax(1).cpu().numpy() for x, _ in loader])


def make_loader(
    split: Split,
    train: bool,
    batch_size: int,
    seed: int,
    workers: int = 0,
    augment: bool = False,
) -> DataLoader:
    """Build a seeded DataLoader; ``train`` shuffles, ``augment`` perturbs images."""
    return DataLoader(
        LeafDataset(split, build_transform(augment)),
        batch_size=batch_size,
        shuffle=train,
        num_workers=workers,
        generator=torch.Generator().manual_seed(seed),
    )


def train_cnn(
    dataset: Dataset,
    epochs: int = 5,
    batch_size: int = 32,
    lr: float = 1e-3,
    pretrained: bool = True,
    workers: int = 0,
) -> dict:
    """Train the head, keeping the epoch with the best validation macro-F1."""
    if epochs < 1:
        raise ValueError("epochs must be at least 1")
    set_seed(dataset.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, loaded = build_model(len(dataset.class_names), pretrained)
    model.to(device)

    # Augment only with ImageNet weights: a random backbone's features swing wildly
    # under rotation and colour jitter, which stalls the head.
    train_loader = make_loader(
        dataset.train, True, batch_size, dataset.seed, workers, augment=loaded
    )
    val_loader = make_loader(dataset.val, False, batch_size, dataset.seed, workers)
    clean_loader = make_loader(dataset.train, False, batch_size, dataset.seed, workers)
    if not loaded:
        calibrate_batchnorm(model, clean_loader, device)
    fit_standardizer(model, clean_loader, device)

    counts = np.bincount(dataset.train.labels, minlength=len(dataset.class_names))
    weights = torch.tensor(counts.sum() / (len(counts) * counts), dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=weights.to(device))
    optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=lr)

    best_f1, best_state, history = -1.0, {}, []
    for epoch in range(1, epochs + 1):
        model.train()
        model.features.eval()  # frozen backbone: keep BatchNorm and dropout fixed
        total = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(labels)
        loss_value = total / len(dataset.train.labels)
        val_f1 = float(
            f1_score(dataset.val.labels, predict(model, val_loader, device), average="macro")
        )
        history.append({"epoch": epoch, "train_loss": loss_value, "val_macro_f1": val_f1})
        print(f"epoch {epoch}/{epochs} loss={loss_value:.4f} val macro-F1={val_f1:.4f}")
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    return {
        "state_dict": best_state,
        "class_names": dataset.class_names,
        "pretrained": loaded,
        "seed": dataset.seed,
        "epochs": epochs,
        "history": history,
        "fingerprint": dataset.fingerprint(),
        "synthetic": dataset.is_synthetic,
    }


def load_checkpoint(path: str | Path) -> tuple[nn.Module, dict]:
    """Rebuild a trained model from a checkpoint, on the CPU and in eval mode."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model, _ = build_model(len(checkpoint["class_names"]), pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint


def main(argv: Sequence[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--crops", nargs="+", help="keep only these PlantVillage crops")
    parser.add_argument("--out", default="models/efficientnet_b0.pt")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    set_seed(args.seed)
    checkpoint = train_cnn(
        load_dataset(args.data_dir, args.crops, args.seed),
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        pretrained=not args.no_pretrained,
        workers=args.workers,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, out)
    init = "ImageNet" if checkpoint["pretrained"] else "RANDOM (no transfer learning)"
    print(f"CNN: backbone init={init} -> {out}")


if __name__ == "__main__":
    main()
