"""Compare the kNN baseline and the CNN on the same held-out test split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from src.baseline_knn import featurize
from src.data import load_dataset, set_seed
from src.train_cnn import load_checkpoint, make_loader, predict

import torch

KNN_NAME = "kNN baseline"


def compute_metrics(y_true: Sequence[int], y_pred: Sequence[int], num_classes: int) -> dict:
    """Accuracy, macro-F1 and confusion matrix."""
    labels = list(range(num_classes))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def comparison_table(results: dict[str, dict]) -> str:
    """Markdown table with accuracy, macro-F1 and accuracy delta against the baseline."""
    base = results[KNN_NAME]["accuracy"]
    lines = [
        "| Model | Accuracy | Macro-F1 | Accuracy delta vs. kNN |",
        "|---|---|---|---|",
    ]
    for name, metrics in results.items():
        delta = "baseline" if name == KNN_NAME else f"{(metrics['accuracy'] - base) * 100:+.1f} pts"
        lines.append(
            f"| {name} | {metrics['accuracy']:.4f} | {metrics['macro_f1']:.4f} | {delta} |"
        )
    return "\n".join(lines)


def plot_comparison(results: dict[str, dict], note: str, path: Path) -> None:
    """Side-by-side bar chart of accuracy and macro-F1."""
    names = list(results)
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8, 5))
    for offset, key, label, color in (
        (-0.2, "accuracy", "Accuracy", "#2f6f4e"),
        (0.2, "macro_f1", "Macro-F1", "#d98c2b"),
    ):
        bars = ax.bar(x + offset, [results[n][key] for n in names], 0.4, label=label, color=color)
        ax.bar_label(bars, fmt="%.3f", padding=2)
    delta = (results[names[1]]["accuracy"] - results[names[0]]["accuracy"]) * 100
    ax.set_xticks(x, names)
    ax.set_ylim(0, 1.15)
    ax.set_title(f"{note}\nCNN accuracy delta vs. kNN: {delta:+.1f} points")
    ax.legend(loc="upper center", ncols=2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion(
    results: dict[str, dict], class_names: list[str], note: str, path: Path
) -> None:
    """One confusion matrix per model (rows are true classes)."""
    size = max(5.0, 0.35 * len(class_names))
    fig, axes = plt.subplots(
        1, len(results), figsize=(size * len(results), size + 1), layout="constrained"
    )
    ticks = range(len(class_names))
    for ax, (name, metrics) in zip(axes, results.items()):
        matrix = np.array(metrics["confusion_matrix"])
        shares = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
        ax.imshow(shares, cmap="Greens", vmin=0, vmax=1)
        ax.set_title(name)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_xticks(ticks, class_names, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(ticks, class_names, fontsize=8)
        if len(class_names) <= 12:
            for i, j in np.ndindex(matrix.shape):
                color = "white" if shares[i, j] > 0.5 else "black"
                ax.text(j, i, matrix[i, j], ha="center", va="center", color=color)
    fig.suptitle(note)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def evaluate(
    data_dir: str | Path,
    knn_path: str | Path,
    cnn_path: str | Path,
    results_dir: str | Path,
    crops: Sequence[str] | None = None,
    batch_size: int = 32,
) -> dict:
    """Evaluate both models and write the table, metrics and plots."""
    artifact = joblib.load(knn_path)  # pickle: only load files you trained yourself
    model, checkpoint = load_checkpoint(cnn_path)
    set_seed(artifact["seed"])
    dataset = load_dataset(data_dir, crops, artifact["seed"])
    if not (dataset.fingerprint() == artifact["fingerprint"] == checkpoint["fingerprint"]):
        raise ValueError(
            "Models and data do not share the same split. Retrain both with the same "
            "--data-dir, --crops and --seed."
        )

    truth = dataset.test.labels
    knn_pred = artifact["model"].predict(featurize(dataset.test.paths))
    loader = make_loader(dataset.test, False, batch_size, dataset.seed)
    cnn_pred = predict(model, loader, torch.device("cpu"))

    init = "ImageNet" if checkpoint["pretrained"] else "random init"
    cnn_name = f"EfficientNet-B0 ({init})"
    n = len(dataset.class_names)
    results = {
        KNN_NAME: compute_metrics(truth, knn_pred, n),
        cnn_name: compute_metrics(truth, cnn_pred, n),
    }
    kind = "SYNTHETIC smoke test" if dataset.is_synthetic else "Test split"
    note = f"{kind} (n={len(truth)}, CNN epochs={checkpoint['epochs']})"

    out = Path(results_dir)
    out.mkdir(parents=True, exist_ok=True)
    table = comparison_table(results)
    (out / "comparison_table.md").write_text(f"{note}\n\n{table}\n", encoding="utf-8")
    report = {
        "synthetic": dataset.is_synthetic,
        "class_names": dataset.class_names,
        "split_sizes": {
            "train": len(dataset.train.labels),
            "val": len(dataset.val.labels),
            "test": len(truth),
        },
        "seed": dataset.seed,
        "knn_k": artifact["k"],
        "cnn_epochs": checkpoint["epochs"],
        "cnn_pretrained": checkpoint["pretrained"],
        "cnn_history": checkpoint["history"],
        "results": results,
        "accuracy_delta": results[cnn_name]["accuracy"] - results[KNN_NAME]["accuracy"],
    }
    (out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    plot_comparison(results, note, out / "model_comparison.png")
    plot_confusion(results, dataset.class_names, note, out / "confusion_matrices.png")
    print(f"{note}\n{table}")
    return report


def main(argv: Sequence[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--crops", nargs="+", help="same value as used for training")
    parser.add_argument("--knn", default="models/knn.joblib")
    parser.add_argument("--cnn", default="models/efficientnet_b0.pt")
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args(argv)
    evaluate(args.data_dir, args.knn, args.cnn, args.results_dir, args.crops)


if __name__ == "__main__":
    main()
