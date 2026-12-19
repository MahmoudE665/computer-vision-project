"""Command-line entry point for the Ring-Road Lane & Vehicle-Edge Detector.

Commands
--------
``process``   Run the pipeline on one video, write an annotated video / frames / CSV.
``evaluate``  Run a day clip and a night clip, print a stability table and save
              ``day_night_comparison.png`` plus sample annotated frames.

Examples::

    python run_video.py process data/day.mp4 -o results/day_annotated.mp4
    python run_video.py evaluate --day data/day.mp4 --night data/night.mp4
"""

from __future__ import annotations

import csv
import json
import os
import time
from typing import Any, Optional

import click
import cv2
import numpy as np

from pipeline.lanes import FrameRecord, initial_state, process_frame
from pipeline.metrics import Summary, format_table, plot_comparison, summarize_run


# --------------------------------------------------------------------------- #
# Helpers (pure where possible; I/O kept at the edges)
# --------------------------------------------------------------------------- #
def build_config(alpha: float, canny_low: int, canny_high: int, departure: float) -> dict[str, Any]:
    """Assemble pipeline overrides from CLI options."""
    return {"ema_alpha": alpha, "canny_low": canny_low, "canny_high": canny_high,
            "departure_threshold": departure}


def load_truth(video_path: str) -> Optional[dict[str, Any]]:
    """Load ``<clip>_truth.json`` next to a video if the generator produced one."""
    p = os.path.splitext(video_path)[0] + "_truth.json"
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def run_clip(
    video_path: str,
    config: dict[str, Any],
    output_video: Optional[str] = None,
    keep_frames: tuple[int, ...] = (),
    max_frames: Optional[int] = None,
) -> tuple[list[FrameRecord], float, dict[int, np.ndarray]]:
    """Process a whole clip.

    Returns:
        ``(records, pipeline_seconds, kept_frames)`` where ``pipeline_seconds``
        times only :func:`process_frame` (decode/encode excluded) and
        ``kept_frames`` maps requested indices to annotated frames.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise click.ClickException(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    writer = None
    state = initial_state()
    records: list[FrameRecord] = []
    kept: dict[int, np.ndarray] = {}
    elapsed = 0.0
    i = 0
    try:
        while max_frames is None or i < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            t0 = time.perf_counter()
            annotated, state, rec = process_frame(frame, state, i, config, annotate=True)
            elapsed += time.perf_counter() - t0
            assert annotated is not None  # annotate=True always returns a frame
            records.append(rec)
            if output_video:
                if writer is None:
                    os.makedirs(os.path.dirname(os.path.abspath(output_video)), exist_ok=True)
                    h, w = annotated.shape[:2]
                    writer = cv2.VideoWriter(output_video, cv2.VideoWriter.fourcc(*"mp4v"), fps, (w, h))
                writer.write(annotated)
            if i in keep_frames:
                kept[i] = annotated
            i += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    return records, elapsed, kept


def write_csv(records: list[FrameRecord], path: str) -> None:
    """Dump per-frame records to CSV for auditing."""
    if not records:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        w.writeheader()
        for r in records:
            w.writerow({k: (f"{v:.5f}" if isinstance(v, float) else v) for k, v in r.items()})


def pick_showcase_frames(records: list[FrameRecord]) -> dict[str, int]:
    """Choose interesting frames: steady driving, a departure warning, and the
    strongest vehicle-ahead detection (highest vertical-edge density)."""
    picks: dict[str, int] = {}
    for r in records:
        if "steady" not in picks and r["frame"] > 20 and r["lane_center_x"] is not None \
                and not r["warning"] and not r["vehicle_ahead"]:
            picks["steady"] = r["frame"]
        if "warning" not in picks and r["warning"]:
            picks["warning"] = r["frame"]
    flagged = [r for r in records if r["vehicle_ahead"]]
    if flagged:
        picks["vehicle"] = max(flagged, key=lambda r: r["vehicle_density"])["frame"]
    return picks


def make_montage(frames: list[np.ndarray], scale: float = 0.5) -> np.ndarray:
    """Tile frames into a 2-column grid at ``scale`` (pads an odd count)."""
    small = [cv2.resize(f, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) for f in frames]
    if len(small) % 2:
        small.append(np.zeros_like(small[0]))
    rows = [np.hstack(small[i:i + 2]) for i in range(0, len(small), 2)]
    return np.vstack(rows)


common_options = [
    click.option("--alpha", default=0.25, show_default=True, type=click.FloatRange(0.0, 1.0),
                 help="EMA weight of each new measurement (1 = no smoothing)."),
    click.option("--canny-low", default=50, show_default=True, type=int, help="Canny low threshold."),
    click.option("--canny-high", default=150, show_default=True, type=int, help="Canny high threshold."),
    click.option("--departure", default=0.15, show_default=True, type=float,
                 help="|offset|/lane-width that triggers the departure warning."),
    click.option("--max-frames", default=None, type=int, help="Stop after N frames."),
]


def with_common(fn: Any) -> Any:
    """Apply the shared tuning options to a click command."""
    for opt in reversed(common_options):
        fn = opt(fn)
    return fn


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
@click.group()
def cli() -> None:
    """Ring-Road Lane & Vehicle-Edge Detector (classical CV, auditable)."""


@cli.command()
@click.argument("video", type=click.Path(exists=True, dir_okay=False))
@click.option("-o", "--output", default=None, help="Annotated output video (.mp4).")
@click.option("--csv", "csv_path", default=None, help="Per-frame CSV log.")
@click.option("--frames-dir", default=None, help="Save every Nth annotated frame as PNG here.")
@click.option("--every", default=50, show_default=True, type=int, help="N for --frames-dir.")
@with_common
def process(video: str, output: Optional[str], csv_path: Optional[str], frames_dir: Optional[str],
            every: int, alpha: float, canny_low: int, canny_high: int, departure: float,
            max_frames: Optional[int]) -> None:
    """Run the pipeline on VIDEO and report detection rate and FPS."""
    cfg = build_config(alpha, canny_low, canny_high, departure)
    keep: tuple[int, ...] = tuple(range(0, max_frames or 100000, max(1, every))) if frames_dir else ()
    records, elapsed, kept = run_clip(video, cfg, output, keep, max_frames)
    truth = load_truth(video)
    s = summarize_run(records, elapsed,
                      truth["lane_center_x"][: len(records)] if truth else None,
                      truth.get("lead_vehicle_frames") if truth else None)
    if csv_path:
        write_csv(records, csv_path)
    if frames_dir:
        os.makedirs(frames_dir, exist_ok=True)
        stem = os.path.splitext(os.path.basename(video))[0]
        for idx, img in kept.items():
            cv2.imwrite(os.path.join(frames_dir, f"{stem}_{idx:04d}.png"), img)
    click.echo(format_table({os.path.basename(video): s}))
    if output:
        click.echo(f"annotated video -> {output}")


@cli.command()
@click.option("--day", "day_path", required=True, type=click.Path(exists=True, dir_okay=False),
              help="Daytime clip.")
@click.option("--night", "night_path", required=True, type=click.Path(exists=True, dir_okay=False),
              help="Night-time clip.")
@click.option("--out-dir", default="results", show_default=True, help="Where to write charts/frames.")
@with_common
def evaluate(day_path: str, night_path: str, out_dir: str, alpha: float, canny_low: int,
             canny_high: int, departure: float, max_frames: Optional[int]) -> None:
    """Compare detection stability on a DAY clip vs a NIGHT clip."""
    cfg = build_config(alpha, canny_low, canny_high, departure)
    os.makedirs(out_dir, exist_ok=True)
    runs: dict[str, tuple[list[FrameRecord], Summary]] = {}
    showcase: list[np.ndarray] = []
    truths: dict[str, Optional[list[float]]] = {}

    for name, path in (("day", day_path), ("night", night_path)):
        # Pass 1: metrics. Pass 2 is cheap: re-run only to grab showcase frames.
        records, elapsed, _ = run_clip(path, cfg, max_frames=max_frames)
        truth = load_truth(path)
        truths[name] = truth["lane_center_x"][: len(records)] if truth else None
        summary = summarize_run(records, elapsed, truths[name],
                                truth.get("lead_vehicle_frames") if truth else None)
        runs[name] = (records, summary)
        write_csv(records, os.path.join(out_dir, f"{name}_frames.csv"))

        picks = pick_showcase_frames(records)
        _, _, kept = run_clip(path, cfg, keep_frames=tuple(picks.values()),
                              max_frames=max(picks.values()) + 1 if picks else 1)
        for label, idx in picks.items():
            cv2.imwrite(os.path.join(out_dir, f"{name}_{label}_frame{idx:04d}.png"), kept[idx])
        for label in ("vehicle", "warning", "steady"):
            if label in picks and len(showcase) < (2 if name == "day" else 4):
                showcase.append(kept[picks[label]])

    if len(showcase) >= 2:
        cv2.imwrite(os.path.join(out_dir, "annotated_examples.png"), make_montage(showcase))

    summaries = {n: s for n, (_, s) in runs.items()}
    table = format_table(summaries)
    click.echo(table)

    chart = plot_comparison(runs["day"], runs["night"], os.path.join(out_dir, "day_night_comparison.png"),
                            truths["day"] if truths["day"] == truths["night"] else None)
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"config": cfg, "summaries": summaries}, f, indent=2)
    with open(os.path.join(out_dir, "summary_table.md"), "w", encoding="utf-8") as f:
        f.write(table + "\n")
    click.echo(f"chart -> {chart}")


if __name__ == "__main__":
    cli()
