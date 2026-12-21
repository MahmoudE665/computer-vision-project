"""Train the screener and choose its operating threshold on validation data."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn

from medscreen import DISCLAIMER
from medscreen.dataset import (
    SEED,
    fingerprint,
    make_loader,
    positive_weight,
    read_manifest,
    set_seed,
    split_samples,
)
from medscreen.metrics import binary_metrics, threshold_for_recall
from medscreen.model import BACKBONES, build_model


@torch.inference_mode()
def predict(model: nn.Module, loader) -> tuple[np.ndarray, np.ndarray]:
    """Labels and abnormal probabilities for a loader."""
    model.eval()
    device = next(model.parameters()).device
    labels, scores = [], []
    for images, target in loader:
        scores.append(torch.sigmoid(model(images.to(device))).cpu().numpy())
        labels.append(target.numpy().astype(int))
    return np.concatenate(labels), np.concatenate(scores)


def train(
    manifest: str | Path,
    out: str | Path,
    backbone: str = "densenet121",
    epochs: int = 10,
    batch_size: int = 32,
    lr: float | None = None,
    size: int = 224,
    imbalance: str = "weights",
    target_recall: float = 0.9,
    pretrained: bool = True,
    freeze: str = "auto",
    hflip: bool = False,
    seed: int = SEED,
) -> dict:
    """Train, keep the best validation average precision, and save a checkpoint."""
    if epochs < 1 or imbalance not in ("weights", "sampler", "none"):
        raise ValueError("epochs must be >= 1 and imbalance one of weights/sampler/none")
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = split_samples(read_manifest(manifest), seed)
    model, loaded = build_model(backbone, pretrained, freeze)
    model.to(device)

    train_loader = make_loader(
        splits["train"], size, batch_size, seed, train=True,
        balanced_sampler=imbalance == "sampler", hflip=hflip,
    )  # fmt: skip
    val_loader = make_loader(splits["val"], size, batch_size, seed)
    # Use one correction or the other, never both, to avoid counting it twice.
    pos_weight = positive_weight(splits["train"]) if imbalance == "weights" else 1.0
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))
    if lr is None:
        lr = 1e-3 if model.frozen else 3e-4
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_ap, best_state, best_epoch, history = -1.0, {}, 0, []
    for epoch in range(1, epochs + 1):
        model.train()
        total, seen = 0.0, 0
        for images, target in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(images.to(device)), target.float().to(device))
            loss.backward()
            optimizer.step()
            total += loss.item() * len(target)
            seen += len(target)
        scheduler.step()
        labels, scores = predict(model, val_loader)
        ap = float(average_precision_score(labels, scores))
        history.append({"epoch": epoch, "train_loss": total / seen, "val_ap": ap})
        print(f"epoch {epoch}/{epochs} loss={total / seen:.4f} val AP={ap:.4f}", flush=True)
        if ap > best_ap:
            best_ap, best_epoch = ap, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    labels, scores = predict(model, val_loader)
    threshold = threshold_for_recall(labels, scores, target_recall)
    checkpoint = {
        "state_dict": best_state,
        "backbone": backbone,
        "image_size": size,
        "threshold": threshold,
        "target_recall": target_recall,
        "pretrained": loaded,
        "frozen": model.frozen,
        "imbalance": imbalance,
        "seed": seed,
        "best_epoch": best_epoch,
        "history": history,
        "fingerprint": fingerprint(splits, Path(manifest).parent),
        "split_sizes": {name: len(items) for name, items in splits.items()},
        "validation": binary_metrics(labels.tolist(), scores.tolist(), threshold),
    }
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, out)
    return checkpoint


def main(argv: Sequence[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=f"{__doc__} {DISCLAIMER}")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", default="models/screener.pt")
    parser.add_argument("--backbone", choices=sorted(BACKBONES), default="densenet121")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--imbalance", choices=("weights", "sampler", "none"), default="weights")
    parser.add_argument("--target-recall", type=float, default=0.9)
    parser.add_argument("--freeze", choices=("auto", "always", "never"), default="auto")
    parser.add_argument("--hflip", action="store_true", help="allow horizontal flips")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    print(DISCLAIMER)
    checkpoint = train(
        args.manifest, args.out, args.backbone, args.epochs, args.batch_size, args.lr,
        args.image_size, args.imbalance, args.target_recall, not args.no_pretrained,
        args.freeze, args.hflip, args.seed,
    )  # fmt: skip
    init = "ImageNet" if checkpoint["pretrained"] else "RANDOM (no transfer learning)"
    print(
        f"Saved {args.out}: init={init}, backbone frozen={checkpoint['frozen']}, "
        f"best epoch={checkpoint['best_epoch']}, threshold={checkpoint['threshold']:.4f}"
    )


if __name__ == "__main__":
    main()
