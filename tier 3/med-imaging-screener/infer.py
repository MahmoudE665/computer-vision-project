"""Score images and draw occlusion-map overlays."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from medscreen import DISCLAIMER
from medscreen.dataset import build_transform, load_image
from medscreen.interpretability import WEAK_DROP, occlusion_map, overlay
from medscreen.model import load_checkpoint


def analyse(model, checkpoint: dict, path: str | Path, patch: int, stride: int) -> dict:
    """Probability, decision, occlusion map and display image for one file."""
    size = checkpoint["image_size"]
    image = load_image(path)
    tensor = build_transform(size)(image)
    with torch.inference_mode():
        probability = float(torch.sigmoid(model(tensor[None]))[0])
    heat = occlusion_map(model, tensor, patch, stride)
    display = image.resize((size, size))
    return {
        "path": Path(path),
        "probability": probability,
        "abnormal": probability >= checkpoint["threshold"],
        "max_drop": float(heat.max()),
        "heat": heat,
        "image": display,
        "overlay": overlay(display, heat),
    }


def save_figure(results: list[dict], out: str | Path, titles: list[str] | None = None,
                masks: list | None = None) -> None:  # fmt: skip
    """One column per image: input above, overlay below.

    ``masks`` (known lesion locations, synthetic data only) are outlined in cyan.
    """
    fig, axes = plt.subplots(
        2, len(results), figsize=(3.2 * len(results), 7), squeeze=False, layout="constrained"
    )
    for column, result in enumerate(results):
        axes[0, column].imshow(result["image"])
        axes[1, column].imshow(result["overlay"])
        if masks and masks[column] is not None:
            for row in (0, 1):
                axes[row, column].contour(masks[column], levels=[0.5], colors="cyan",
                                          linewidths=0.8)  # fmt: skip
        decision = "abnormal" if result["abnormal"] else "normal"
        head = titles[column] if titles else result["path"].name
        axes[0, column].set_title(f"{head}\np={result['probability']:.3f} -> {decision}")
        weak = " (weak)" if result["max_drop"] < WEAK_DROP else ""
        axes[1, column].set_title(f"max logit drop {result['max_drop']:.2f}{weak}")
    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle(
        "Occlusion sensitivity (weak effects drawn faintly)"
        + ("; cyan = true lesion" if masks else "")
        + ". Not for clinical use."
    )
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=f"{__doc__} {DISCLAIMER}")
    parser.add_argument("--image", nargs="+", required=True)
    parser.add_argument("--checkpoint", default="models/screener.pt")
    parser.add_argument("--out", default="results/occlusion_map.png")
    parser.add_argument("--patch", type=int, default=24)
    parser.add_argument("--stride", type=int, default=8)
    args = parser.parse_args(argv)

    model, checkpoint = load_checkpoint(args.checkpoint)
    print(DISCLAIMER)
    results = []
    for path in args.image:
        result = analyse(model, checkpoint, path, args.patch, args.stride)
        results.append(result)
        decision = "ABNORMAL" if result["abnormal"] else "normal"
        print(
            f"{path}: score={result['probability']:.4f} "
            f"threshold={checkpoint['threshold']:.4f} -> {decision}"
        )
    save_figure(results, args.out)
    print(f"Overlay saved to {args.out}")


if __name__ == "__main__":
    main()
