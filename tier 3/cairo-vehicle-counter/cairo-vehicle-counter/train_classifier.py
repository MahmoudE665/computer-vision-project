"""Train the ResNet18 vehicle classifier from a class-per-folder crop dataset."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch
from torch import nn

from traffic.classifier import INPUT_SIZE, build_model, preprocess, save_checkpoint
from traffic.pipeline import SEED, set_seed

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}


def load_crops(data_dir: str | Path) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    """Load ``data_dir/<class>/*`` into memory (intended for modest datasets)."""
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Crop directory not found: {root}")
    classes = sorted(d.name for d in root.iterdir() if d.is_dir())
    if len(classes) < 2:
        raise ValueError(f"Need at least two class folders in {root}")
    images, labels = [], []
    for label, name in enumerate(classes):
        files = sorted(
            p for p in (root / name).iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if len(files) < 5:
            raise ValueError(f"Class '{name}' needs at least five images")
        for path in files:
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(f"Unreadable image: {path}")
            images.append(preprocess(image))
            labels.append(label)
    return torch.stack(images), torch.tensor(labels), classes


def split_indices(labels: torch.Tensor, seed: int, val_share: float = 0.2) -> tuple[list, list]:
    """Stratified train/validation split.

    Real footage should instead be split by vehicle or by recording, because
    near-identical frames of one vehicle would otherwise land on both sides.
    """
    rng = np.random.default_rng(seed)
    train, val = [], []
    for value in labels.unique().tolist():
        indices = rng.permutation(np.flatnonzero(labels.numpy() == value))
        cut = max(1, round(len(indices) * val_share))
        val += indices[:cut].tolist()
        train += indices[cut:].tolist()
    return train, val


def train(
    data_dir: str | Path,
    out: str | Path,
    epochs: int = 6,
    batch_size: int = 32,
    lr: float = 1e-3,
    pretrained: bool = True,
    seed: int = SEED,
) -> dict:
    """Train, keep the best validation epoch and save it."""
    if epochs < 1:
        raise ValueError("epochs must be at least 1")
    set_seed(seed)
    images, labels, classes = load_crops(data_dir)
    train_idx, val_idx = split_indices(labels, seed)
    model, loaded = build_model(len(classes), pretrained)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    counts = torch.bincount(labels[train_idx], minlength=len(classes)).float()
    criterion = nn.CrossEntropyLoss(weight=counts.sum() / (len(classes) * counts))
    generator = torch.Generator().manual_seed(seed)

    best_accuracy, best_loss, best_state = -1.0, float("inf"), {}
    for epoch in range(1, epochs + 1):
        model.train()
        if loaded:
            model.eval()  # frozen backbone: BatchNorm statistics must not move
        order = torch.tensor(train_idx)[torch.randperm(len(train_idx), generator=generator)]
        for batch in order.split(batch_size):
            if len(batch) < 2:
                continue
            inputs = images[batch]
            flip = torch.rand(len(batch), generator=generator) < 0.5
            inputs = torch.where(flip[:, None, None, None], inputs.flip(-1), inputs)
            optimizer.zero_grad()
            criterion(model(inputs), labels[batch]).backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            logits = torch.cat([model(images[b]) for b in torch.tensor(val_idx).split(64)])
        loss = float(criterion(logits, labels[val_idx]))
        accuracy = float((logits.argmax(1) == labels[val_idx]).float().mean())
        print(f"epoch {epoch}/{epochs} val loss={loss:.4f} val accuracy={accuracy:.4f}")
        if (accuracy, -loss) > (best_accuracy, -best_loss):
            best_accuracy, best_loss = accuracy, loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    meta = {
        "class_names": classes,
        "input_size": INPUT_SIZE,
        "pretrained": loaded,
        "seed": seed,
        "val_accuracy": best_accuracy,
        "train_size": len(train_idx),
        "val_size": len(val_idx),
    }
    save_checkpoint(out, model, meta)
    return meta


def main(argv: Sequence[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out", default="models/resnet18_vehicles.pt")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    meta = train(
        args.data_dir,
        args.out,
        args.epochs,
        args.batch_size,
        args.lr,
        not args.no_pretrained,
        args.seed,
    )
    init = "ImageNet" if meta["pretrained"] else "RANDOM (no transfer learning)"
    print(f"Saved {args.out}: init={init} val accuracy={meta['val_accuracy']:.4f}")


if __name__ == "__main__":
    main()
