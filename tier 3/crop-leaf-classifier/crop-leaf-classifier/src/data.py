"""Dataset discovery, deterministic stratified splitting, and seeding.

Expected layout (the PlantVillage "color" folder already looks like this)::

    data_dir/
        Tomato___Early_blight/*.jpg
        Tomato___healthy/*.jpg
        ...
"""

from __future__ import annotations

import hashlib
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split

SEED = 42
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
SYNTHETIC_MARKER = ".synthetic"

# PlantVillage crops that are also grown in Egypt and have a healthy class.
EGYPT_CROPS = ("Tomato", "Potato", "Corn_(maize)", "Grape", "Pepper,_bell", "Strawberry")


@dataclass(frozen=True)
class Split:
    """Paths and integer labels for one split."""

    paths: list[Path]
    labels: list[int]


@dataclass(frozen=True)
class Dataset:
    """A dataset split into train, validation and test parts."""

    root: Path
    class_names: list[str]
    train: Split
    val: Split
    test: Split
    seed: int

    @property
    def is_synthetic(self) -> bool:
        """Whether the data came from the mock leaf generator."""
        return (self.root / SYNTHETIC_MARKER).exists()

    def fingerprint(self) -> str:
        """Hash of classes and split membership, used to stop unfair comparisons."""
        digest = hashlib.sha256()
        digest.update("|".join(self.class_names).encode())
        for split in (self.train, self.val, self.test):
            digest.update(b"#")
            for path in split.paths:
                digest.update(path.relative_to(self.root).as_posix().encode() + b";")
        return digest.hexdigest()[:16]


def set_seed(seed: int = SEED) -> None:
    """Seed Python, NumPy and (if installed) PyTorch for reproducible runs."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:  # the classical baseline does not need PyTorch
        return
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def load_image(path: Path) -> Image.Image:
    """Open an image as RGB, applying any EXIF rotation."""
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def scan_dataset(
    data_dir: str | Path, crops: Sequence[str] | None = None
) -> tuple[list[Path], list[int], list[str]]:
    """List images and labels from a class-per-folder directory.

    Args:
        data_dir: Root directory containing one folder per class.
        crops: Optional crop names; keeps folders named ``<crop>___<condition>``.

    Returns:
        Sorted image paths, their labels, and the class names.
    """
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Data directory not found: {root}")
    class_dirs = sorted(d for d in root.iterdir() if d.is_dir() and not d.name.startswith("."))
    if crops:
        class_dirs = [d for d in class_dirs if d.name.split("___")[0] in set(crops)]

    paths: list[Path] = []
    labels: list[int] = []
    class_names: list[str] = []
    for class_dir in class_dirs:
        files = sorted(p for p in class_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
        if not files:
            continue
        paths.extend(files)
        labels.extend([len(class_names)] * len(files))
        class_names.append(class_dir.name)
    if len(class_names) < 2:
        raise ValueError(f"Need at least two non-empty class folders under {root}")
    return paths, labels, class_names


def load_dataset(
    data_dir: str | Path,
    crops: Sequence[str] | None = None,
    seed: int = SEED,
    val_size: float = 0.15,
    test_size: float = 0.15,
) -> Dataset:
    """Scan a dataset and split it into stratified train/val/test sets."""
    paths, labels, class_names = scan_dataset(data_dir, crops)
    train_p, rest_p, train_y, rest_y = train_test_split(
        paths, labels, test_size=val_size + test_size, stratify=labels, random_state=seed
    )
    val_p, test_p, val_y, test_y = train_test_split(
        rest_p,
        rest_y,
        test_size=test_size / (val_size + test_size),
        stratify=rest_y,
        random_state=seed,
    )
    return Dataset(
        root=Path(data_dir),
        class_names=class_names,
        train=Split(train_p, train_y),
        val=Split(val_p, val_y),
        test=Split(test_p, test_y),
        seed=seed,
    )
