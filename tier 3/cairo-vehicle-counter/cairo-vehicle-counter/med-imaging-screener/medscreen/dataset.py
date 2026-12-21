"""Manifest loading, leakage-aware splitting and class-imbalance handling.

A manifest is a CSV with columns ``image`` (path relative to the CSV) and
``label`` (0 normal, 1 abnormal). Optional columns: ``patient_id`` (images of one
patient stay in one split), ``split`` (train/val/test) and any stratification
column such as ``severity``.
"""

from __future__ import annotations

import csv
import hashlib
import random
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms

SEED = 42
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class Sample:
    """One image and its annotations."""

    path: Path
    label: int
    patient_id: str
    split: str = ""
    extra: dict[str, str] = field(default_factory=dict, hash=False)


def set_seed(seed: int = SEED) -> None:
    """Seed Python, NumPy and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def read_manifest(path: str | Path) -> list[Sample]:
    """Parse and validate a manifest CSV."""
    manifest = Path(path)
    with manifest.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or not {"image", "label"} <= set(rows[0]):
        raise ValueError("Manifest needs a header with 'image' and 'label' and some rows")
    samples = []
    for number, row in enumerate(rows, start=2):
        if row["label"] not in ("0", "1"):
            raise ValueError(f"Line {number}: label must be 0 or 1, got {row['label']!r}")
        split = (row.get("split") or "").strip()
        if split and split not in SPLITS:
            raise ValueError(f"Line {number}: unknown split {split!r}")
        samples.append(
            Sample(
                path=manifest.parent / row["image"],
                label=int(row["label"]),
                patient_id=row.get("patient_id") or row["image"],
                split=split,
                extra={k: v for k, v in row.items() if k not in ("image", "label", "split")},
            )
        )
    return samples


def split_samples(
    samples: Sequence[Sample],
    seed: int = SEED,
    val_size: float = 0.15,
    test_size: float = 0.2,
    stratify_column: str = "severity",
) -> dict[str, list[Sample]]:
    """Split by patient, stratified on label and severity when available.

    Rows that already name a split keep it. The other patients are divided among
    the splits. A patient appearing in two splits is an error.
    """
    patients: dict[str, list[Sample]] = defaultdict(list)
    for sample in samples:
        patients[sample.patient_id].append(sample)

    splits: dict[str, list[Sample]] = {name: [] for name in SPLITS}
    strata: dict[tuple, list[str]] = defaultdict(list)
    for patient_id, items in sorted(patients.items()):
        assigned = {s.split for s in items if s.split}
        if len(assigned) > 1:
            raise ValueError(f"Patient {patient_id!r} appears in several splits")
        if assigned:
            splits[assigned.pop()].extend(items)
            continue
        key = max((s.label, s.extra.get(stratify_column, "")) for s in items)
        strata[key].append(patient_id)

    # If some splits are given (say an official test set), only fill the others.
    given = {name for name, items in splits.items() if items}
    shares = {"train": 1 - val_size - test_size, "val": val_size, "test": test_size}
    open_splits = [n for n in SPLITS if n == "train" or n not in given]
    total = sum(shares[n] for n in open_splits)
    rng = np.random.default_rng(seed)
    for _, ids in sorted(strata.items()):
        order = list(rng.permutation(ids))
        start, cumulative = 0, 0.0
        for name in open_splits:
            cumulative += shares[name] / total
            end = round(cumulative * len(order))
            for patient_id in order[start:end]:
                splits[name].extend(patients[patient_id])
            start = end

    for name, items in splits.items():
        if len({s.label for s in items}) < 2:
            raise ValueError(f"The {name} split needs both normal and abnormal images")
    return splits


def fingerprint(splits: dict[str, list[Sample]], root: Path) -> str:
    """Short hash of split membership and labels."""
    digest = hashlib.sha256()
    for name in SPLITS:
        digest.update(name.encode())
        for sample in sorted(splits[name], key=lambda s: str(s.path)):
            relative = sample.path.relative_to(root).as_posix()
            digest.update(f"{relative}:{sample.label};".encode())
    return digest.hexdigest()[:16]


def load_image(path: str | Path) -> Image.Image:
    """Open as 8-bit grayscale-or-colour RGB and pad to a square."""
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image)
        if image.mode.startswith("I"):  # 16-bit images would otherwise clip to white
            array = np.asarray(image, dtype=np.float32)
            array = (array - array.min()) / max(float(np.ptp(array)), 1.0) * 255
            image = Image.fromarray(array.astype(np.uint8))
        image = image.convert("RGB")
    side = max(image.size)
    return ImageOps.pad(image, (side, side), color=(0, 0, 0))


def build_transform(size: int, augment: bool = False, hflip: bool = False):
    """Resize and normalise; augmentation is mild and anatomy-aware.

    Horizontal flipping is off by default because it mirrors the heart in chest
    films. It is usually acceptable for fundus images.
    """
    steps: list = [transforms.Resize((size, size))]
    if augment:
        steps.append(transforms.RandomAffine(degrees=7, translate=(0.05, 0.05)))
        steps.append(transforms.ColorJitter(brightness=0.1, contrast=0.1))
        if hflip:
            steps.append(transforms.RandomHorizontalFlip())
    steps += [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    return transforms.Compose(steps)


class ScanDataset(torch.utils.data.Dataset):
    """Images and binary labels for one split."""

    def __init__(self, samples: Sequence[Sample], transform) -> None:
        self.samples = list(samples)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, float]:
        sample = self.samples[index]
        return self.transform(load_image(sample.path)), float(sample.label)


def positive_weight(samples: Sequence[Sample]) -> float:
    """Negatives per positive, for ``BCEWithLogitsLoss(pos_weight=...)``."""
    positives = sum(s.label for s in samples)
    if not 0 < positives < len(samples):
        raise ValueError("Both classes are required")
    return (len(samples) - positives) / positives


def make_loader(
    samples: Sequence[Sample],
    size: int,
    batch_size: int = 32,
    seed: int = SEED,
    train: bool = False,
    balanced_sampler: bool = False,
    hflip: bool = False,
) -> DataLoader:
    """Build a seeded loader, optionally drawing both classes equally often."""
    generator = torch.Generator().manual_seed(seed)
    sampler = None
    if train and balanced_sampler:
        counts = np.bincount([s.label for s in samples], minlength=2)
        weights = [1.0 / counts[s.label] for s in samples]
        sampler = WeightedRandomSampler(weights, len(samples), generator=generator)
    return DataLoader(
        ScanDataset(samples, build_transform(size, augment=train, hflip=hflip)),
        batch_size=batch_size,
        shuffle=train and sampler is None,
        sampler=sampler,
        drop_last=train and len(samples) % batch_size == 1,  # BatchNorm needs > 1
        generator=generator,
    )
