"""Count, classify and time vehicles in a fixed-camera traffic video."""

from __future__ import annotations

import argparse
import csv
import json
import logging
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from traffic.classifier import CLASS_NAMES, VehicleClassifier
from traffic.pipeline import SEED, Event, Result, Settings, process_video, set_seed
from traffic.speed import Calibration

DEFAULT_WEIGHTS = "models/resnet18_vehicles.pt"
MATCH_FRAMES = 15
MATCH_PIXELS = 60


def build_parser() -> argparse.ArgumentParser:
    """Define the command-line interface."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True)
    parser.add_argument("--weights", help=f"classifier checkpoint (default: {DEFAULT_WEIGHTS})")
    parser.add_argument("--calibration", help="JSON calibration; omit to skip speed")
    parser.add_argument(
        "--line", nargs=4, type=float, metavar=("X1", "Y1", "X2", "Y2"), help="counting line"
    )
    parser.add_argument("--min-area", type=int, default=250)
    parser.add_argument("--max-distance", type=float, default=50.0, help="tracker gate, pixels")
    parser.add_argument("--warmup", type=int, default=30, help="frames used to learn background")
    parser.add_argument("--fps", type=float, help="override the video's frame rate")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--save-video", help="write an annotated video here")
    parser.add_argument("--save-crops", help="save vehicle crops here for labelling")
    parser.add_argument("--ground-truth", help="JSON truth file, for scoring a run")
    parser.add_argument("--seed", type=int, default=SEED)
    return parser


def score(events: Sequence[Event], truth: dict) -> dict:
    """Match counted vehicles to true crossings and report errors."""
    remaining = list(truth["crossings"])
    matches: list[tuple[Event, dict]] = []
    for event in events:
        candidates = [
            t
            for t in remaining
            if abs(t["frame"] - event.frame) <= MATCH_FRAMES
            and abs(t["x"] - event.x) <= MATCH_PIXELS
        ]
        if candidates:
            best = min(candidates, key=lambda t: abs(t["frame"] - event.frame))
            remaining.remove(best)
            matches.append((event, best))
    errors = [
        abs(e.speed_kmh - t["speed_kmh"]) for e, t in matches if e.speed_kmh is not None
    ]
    return {
        "true_vehicles": len(truth["crossings"]),
        "true_counts": dict(Counter(t["label"] for t in truth["crossings"])),
        "matched": len(matches),
        "missed": len(remaining),
        "false_counts": len(events) - len(matches),
        "correct_class": sum(e.label == t["label"] for e, t in matches),
        "speeds_scored": len(errors),
        "speed_mae_kmh": float(np.mean(errors)) if errors else None,
        "speed_max_error_kmh": float(np.max(errors)) if errors else None,
    }


def plot_counts(totals: dict, truth_counts: dict | None, path: Path) -> None:
    """Bar chart of per-class tallies, beside the truth when it is known."""
    names = list(CLASS_NAMES)
    names += [n for n in totals if n not in names]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8, 5))
    width = 0.4 if truth_counts else 0.6
    offset = -width / 2 if truth_counts else 0.0
    bars = ax.bar(x + offset, [totals.get(n, 0) for n in names], width, label="Counted")
    ax.bar_label(bars)
    if truth_counts:
        bars = ax.bar(
            x + width / 2,
            [truth_counts.get(n, 0) for n in names],
            width,
            label="Ground truth",
            color="#bbbbbb",
        )
        ax.bar_label(bars)
        ax.legend(loc="upper center", ncols=2, frameon=False)
    ax.set_xticks(x, names)
    ax.set_ylabel("Vehicles crossing the line")
    ax.set_title("Synthetic video: counts by class" if truth_counts else "Counts by class")
    ax.margins(y=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_outputs(result: Result, out_dir: Path, truth: dict | None) -> dict:
    """Save the annotated frame, chart, event log and summary."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if result.snapshot is not None:
        cv2.imwrite(str(out_dir / "traffic_output.png"), result.snapshot)
    with (out_dir / "events.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(Event.__dataclass_fields__))
        writer.writeheader()
        writer.writerows(asdict(e) for e in result.events)
    speeds = [e.speed_kmh for e in result.events if e.speed_kmh is not None]
    summary = {
        "frames": result.frames,
        "resolution": [result.width, result.height],
        "video_fps": result.video_fps,
        "processing_fps": round(result.processing_fps, 1),
        "total_count": len(result.events),
        "counts": result.totals,
        "by_direction": dict(Counter(e.direction for e in result.events)),
        "speed_kmh": (
            {"min": min(speeds), "median": float(np.median(speeds)), "max": max(speeds)}
            if speeds
            else None
        ),
    }
    if truth:
        summary["evaluation"] = score(result.events, truth)
    plot_counts(
        result.totals,
        summary["evaluation"]["true_counts"] if truth else None,
        out_dir / "class_counts.png",
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> dict:
    """Command-line entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    set_seed(args.seed)

    weights = Path(args.weights or DEFAULT_WEIGHTS)
    classifier = None
    if weights.exists():
        classifier = VehicleClassifier(weights)
    elif args.weights:
        parser.error(f"weights not found: {weights}")
    else:
        logging.warning("No classifier at %s: vehicles will be 'unclassified'.", weights)

    line = None
    if args.line:
        line = ((args.line[0], args.line[1]), (args.line[2], args.line[3]))
    result = process_video(
        args.video,
        Calibration.load(args.calibration) if args.calibration else None,
        classifier,
        Settings(
            line=line,
            min_area=args.min_area,
            max_distance=args.max_distance,
            warmup=args.warmup,
            fps=args.fps,
        ),
        args.save_video,
        args.save_crops,
    )
    truth = None
    if args.ground_truth:
        truth = json.loads(Path(args.ground_truth).read_text(encoding="utf-8"))
    summary = write_outputs(result, Path(args.out_dir), truth)
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
