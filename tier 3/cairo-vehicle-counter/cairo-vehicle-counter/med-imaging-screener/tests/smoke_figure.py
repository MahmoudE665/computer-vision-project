"""Occlusion figure and lesion-localisation check for the synthetic data only.

The figure shows the first test image of each severity grade, whatever the model
predicts, so the examples are not hand-picked.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from infer import analyse, save_figure
from medscreen.dataset import read_manifest, split_samples
from medscreen.interpretability import WEAK_DROP
from medscreen.model import load_checkpoint


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="data/mock_scans/manifest.csv")
    parser.add_argument("--checkpoint", default="models/screener.pt")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--patch", type=int, default=20)
    parser.add_argument("--stride", type=int, default=5)
    args = parser.parse_args()

    root = Path(args.manifest).parent
    if not (root / ".synthetic").exists():
        parser.error("This check needs generated data with lesion masks")
    model, checkpoint = load_checkpoint(args.checkpoint)
    test = split_samples(read_manifest(args.manifest), checkpoint["seed"])["test"]
    size = checkpoint["image_size"]

    def mask_of(sample) -> np.ndarray:
        with Image.open(root / "masks" / sample.path.name) as image:
            return np.asarray(image.resize((size, size), Image.NEAREST)) > 127

    examples = [
        next(s for s in test if s.extra["severity"] == grade)
        for grade in sorted({s.extra["severity"] for s in test})
    ]
    results = [analyse(model, checkpoint, s.path, args.patch, args.stride) for s in examples]
    save_figure(
        results,
        Path(args.results_dir) / "occlusion_map.png",
        [f"grade {s.extra['severity']}" for s in examples],
        [mask_of(s) if s.label else None for s in examples],
    )

    # Pointing check: does the hottest pixel fall on a lesion?
    hits, total, chance = 0, 0, []
    grades: dict[str, dict[str, int]] = {}
    for sample in (s for s in test if s.label):
        result = analyse(model, checkpoint, sample.path, args.patch, args.stride)
        if not result["abnormal"]:
            continue
        mask = mask_of(sample)
        peak = np.unravel_index(int(result["heat"].argmax()), mask.shape)
        hits += bool(mask[peak])
        row = grades.setdefault(
            sample.extra["severity"], {"detected": 0, "peak_on_lesion": 0, "weak_maps": 0}
        )
        row["detected"] += 1
        row["peak_on_lesion"] += int(mask[peak])
        row["weak_maps"] += int(result["max_drop"] < WEAK_DROP)
        chance.append(mask.mean())
        total += 1
    report = {
        "detected_abnormal_images": total,
        "peak_on_lesion": hits,
        "hit_rate": hits / total if total else None,
        "random_pixel_hit_rate": float(np.mean(chance)) if chance else None,
        "by_grade": dict(sorted(grades.items())),
        "weak_drop_threshold": WEAK_DROP,
        "patch": args.patch,
        "stride": args.stride,
    }
    out = Path(args.results_dir) / "localisation.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
