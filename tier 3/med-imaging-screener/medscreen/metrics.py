"""Imbalance-aware metrics, threshold selection, strata and plots."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score, roc_curve


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson confidence interval for a proportion."""
    if total == 0:
        return (0.0, 1.0)
    p = successes / total
    denominator = 1 + z**2 / total
    centre = (p + z**2 / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / denominator
    return (max(0.0, centre - half), min(1.0, centre + half))


def threshold_for_recall(labels: Sequence[int], scores: Sequence[float], target: float) -> float:
    """Highest threshold whose recall reaches ``target``. Use validation data only."""
    positives = np.sort(np.asarray(scores)[np.asarray(labels) == 1])[::-1]
    if not len(positives) or not 0 < target <= 1:
        raise ValueError("Need positive cases and a target in (0, 1]")
    return float(positives[math.ceil(target * len(positives) - 1e-9) - 1])


def binary_metrics(labels: Sequence[int], scores: Sequence[float], threshold: float) -> dict:
    """Confusion matrix and summary metrics; a score >= threshold is abnormal."""
    y = np.asarray(labels)
    s = np.asarray(scores, dtype=float)
    matrix = confusion_matrix(y, (s >= threshold).astype(int), labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in matrix.ravel())

    def ratio(a: int, b: int) -> float:
        return a / b if b else 0.0

    precision, recall = ratio(tp, tp + fp), ratio(tp, tp + fn)
    both = len(np.unique(y)) == 2
    return {
        "n": len(y),
        "prevalence": float(y.mean()),
        "threshold": float(threshold),
        "precision": precision,
        "recall": recall,
        "recall_ci95": wilson_interval(tp, tp + fn),
        "specificity": ratio(tn, tn + fp),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "accuracy": ratio(tp + tn, len(y)),
        "roc_auc": float(roc_auc_score(y, s)) if both else None,
        "average_precision": float(average_precision_score(y, s)) if both else None,
        "confusion_matrix": matrix.tolist(),
    }


def stratified_recall(
    labels: Sequence[int],
    scores: Sequence[float],
    strata: Sequence[str],
    threshold: float,
) -> dict[str, dict]:
    """Per-stratum results.

    For abnormal cases ``rate`` is recall (share flagged); for normal cases it is
    specificity (share passed). A stratum mixing both is reported separately.
    """
    report: dict[str, dict] = {}
    for stratum in sorted(set(strata)):
        for label, measure in ((0, "specificity"), (1, "recall")):
            rows = [
                s for y, s, g in zip(labels, scores, strata) if g == stratum and y == label
            ]
            if not rows:
                continue
            correct = sum((s >= threshold) == bool(label) for s in rows)
            key = stratum if stratum not in report else f"{stratum} ({measure})"
            report[key] = {
                "measure": measure,
                "n": len(rows),
                "correct": int(correct),
                "rate": correct / len(rows),
                "ci95": wilson_interval(int(correct), len(rows)),
            }
    return report


def plot_evaluation(
    labels: Sequence[int],
    scores: Sequence[float],
    metrics: dict,
    strata: dict | None,
    path: str | Path,
    title: str,
    stratum_name: str = "severity",
) -> None:
    """Confusion matrix, ROC curve and (optionally) per-stratum recall."""
    panels = 3 if strata else 2
    fig, axes = plt.subplots(1, panels, figsize=(5 * panels, 4.6), layout="constrained")
    matrix = np.array(metrics["confusion_matrix"])
    shares = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    ax = axes[0]
    ax.imshow(shares, cmap="Blues", vmin=0, vmax=1)
    for i, j in np.ndindex(matrix.shape):
        color = "white" if shares[i, j] > 0.5 else "black"
        ax.text(j, i, matrix[i, j], ha="center", va="center", color=color, fontsize=14)
    ax.set_xticks((0, 1), ("normal", "abnormal"))
    ax.set_yticks((0, 1), ("normal", "abnormal"))
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion matrix (threshold {metrics['threshold']:.3f})")

    ax = axes[1]
    fpr, tpr, _ = roc_curve(labels, scores)
    ax.plot(fpr, tpr, label=f"AUC = {metrics['roc_auc']:.3f}")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.scatter(1 - metrics["specificity"], metrics["recall"], color="red", zorder=3,
               label="operating point")  # fmt: skip
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("Recall (sensitivity)")
    ax.set_title("ROC curve")
    ax.legend(loc="lower right")

    if strata:
        ax = axes[2]
        positive = {k: v for k, v in strata.items() if v["measure"] == "recall"}
        rates = [v["rate"] for v in positive.values()]
        errors = [
            [max(0.0, v["rate"] - v["ci95"][0]) for v in positive.values()],
            [max(0.0, v["ci95"][1] - v["rate"]) for v in positive.values()],
        ]
        names = [f"{k}\nn={v['n']}" for k, v in positive.items()]
        ax.bar(names, rates, yerr=errors, capsize=4, color="#4a78a8")
        for x, rate in enumerate(rates):
            ax.text(x, 0.03, f"{rate:.2f}", ha="center", color="white")
        ax.set_ylim(0, 1.05)
        ax.set_xlabel(stratum_name)
        ax.set_title("Recall by stratum (95% CI)")
    fig.suptitle(title)
    fig.savefig(path, dpi=140)
    plt.close(fig)
