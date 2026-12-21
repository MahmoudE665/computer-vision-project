"""Evaluate on the held-out test split, optionally broken down by a CSV column."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from medscreen import DISCLAIMER
from medscreen.dataset import (
    fingerprint,
    make_loader,
    read_manifest,
    set_seed,
    split_samples,
)
from medscreen.metrics import binary_metrics, plot_evaluation, stratified_recall
from medscreen.model import load_checkpoint
from train import predict


def evaluate(
    manifest: str | Path,
    checkpoint_path: str | Path,
    results_dir: str | Path = "results",
    stratify_column: str | None = None,
) -> dict:
    """Write ``metrics.json`` and ``eval_metrics.png`` for the test split."""
    model, checkpoint = load_checkpoint(checkpoint_path)
    set_seed(checkpoint["seed"])
    root = Path(manifest).parent
    splits = split_samples(read_manifest(manifest), checkpoint["seed"])
    if fingerprint(splits, root) != checkpoint["fingerprint"]:
        raise ValueError(
            "This manifest does not reproduce the training split, so the test set "
            "could contain training images."
        )
    test = splits["test"]
    labels, scores = predict(model, make_loader(test, checkpoint["image_size"]))
    labels_list, scores_list = labels.tolist(), scores.tolist()
    metrics = binary_metrics(labels_list, scores_list, checkpoint["threshold"])

    strata = None
    if stratify_column:
        if any(stratify_column not in s.extra for s in test):
            raise ValueError(f"Manifest has no column {stratify_column!r}")
        strata = stratified_recall(
            labels_list,
            scores_list,
            [s.extra[stratify_column] for s in test],
            checkpoint["threshold"],
        )

    synthetic = (root / ".synthetic").exists()
    report = {
        "synthetic": synthetic,
        "backbone": checkpoint["backbone"],
        "pretrained": checkpoint["pretrained"],
        "frozen": checkpoint["frozen"],
        "imbalance": checkpoint["imbalance"],
        "image_size": checkpoint["image_size"],
        "seed": checkpoint["seed"],
        "best_epoch": checkpoint["best_epoch"],
        "split_sizes": checkpoint["split_sizes"],
        "target_recall": checkpoint["target_recall"],
        "test": metrics,
        "stratify_column": stratify_column,
        "strata": strata,
    }
    out = Path(results_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    init = "ImageNet" if checkpoint["pretrained"] else "random init"
    kind = "SYNTHETIC smoke test" if synthetic else "Test split"
    plot_evaluation(
        labels_list,
        scores_list,
        metrics,
        strata,
        out / "eval_metrics.png",
        f"{kind}, n={len(test)}, {checkpoint['backbone']} ({init}). Not for clinical use.",
        stratify_column or "",
    )
    return report


def main(argv: Sequence[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=f"{__doc__} {DISCLAIMER}")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--checkpoint", default="models/screener.pt")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--stratify-column", help="e.g. severity")
    args = parser.parse_args(argv)
    report = evaluate(args.manifest, args.checkpoint, args.results_dir, args.stratify_column)
    print(DISCLAIMER)
    print(json.dumps({"test": report["test"], "strata": report["strata"]}, indent=2))


if __name__ == "__main__":
    main()
