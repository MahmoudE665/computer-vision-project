#!/usr/bin/env python3
"""Smart Parking Occupancy Counter - command-line entry point.

Pipeline: load bay ROIs -> per-bay MOG2 / edge-density classification ->
sliding-window majority vote -> CSV/SQLite time-series log -> annotated
snapshot + occupancy chart (+ accuracy/FPS metrics when ground truth exists).

Usage::

    python run_monitor.py                      # uses config.yaml
    python run_monitor.py --config my.yaml --method edge
    python run_monitor.py --calibrate          # draw bay polygons on the first frame
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from parking.calibration import Bay, draw_bays, edit_bays, load_bays, save_bays
from parking.detector import BayReading, DetectorConfig, OccupancyDetector
from parking.logger import OccupancyLogger, decode_states, plot_occupancy_chart

ROOT = Path(__file__).resolve().parent


@dataclass
class RunResult:
    """Summary of one monitoring run."""

    frames: int = 0
    evaluated_frames: int = 0
    wall_time_s: float = 0.0
    pipeline_fps: float = 0.0
    detector_fps: float = 0.0
    metrics: dict[str, Any] = field(default_factory=dict)
    outputs: dict[str, str] = field(default_factory=dict)


def load_config(path: str | Path) -> dict[str, Any]:
    """Read the YAML config into a plain dict."""
    with Path(path).open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    for section in ("input", "detector", "logging", "output"):
        cfg.setdefault(section, {})
    return cfg


def _resolve(p: str | None, base: Path) -> Path | None:
    if p is None:
        return None
    path = Path(p)
    return path if path.is_absolute() else base / path


def _open_capture(source: str | int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(int(source) if str(source).isdigit() else str(source))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video source {source!r}")
    return cap


def load_ground_truth(path: Path) -> dict[int, dict[str, bool]]:
    """Load ``frame_idx -> {bay_id: occupied}`` from a ground-truth CSV."""
    with path.open(newline="", encoding="utf-8") as f:
        return {int(r["frame_idx"]): decode_states(r["bay_states"]) for r in csv.DictReader(f)}


def annotate(frame: np.ndarray, bays: list[Bay], readings: dict[str, BayReading], t: float, ready: bool) -> np.ndarray:
    """Draw bay states, per-bay scores and a status bar onto a copy of ``frame``."""
    states = {k: r.occupied for k, r in readings.items()}
    out = draw_bays(frame, bays, states if ready else None)
    for b in bays:
        r = readings[b.id]
        cx, cy = b.centroid
        txt = f"{r.score:.2f}"
        cv2.putText(out, txt, (cx - 14, cy + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    occ = sum(states.values()) if ready else 0
    total = len(bays)
    bar = out[:24].copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 24), (25, 25, 25), -1)
    cv2.addWeighted(bar, 0.25, out[:24], 0.75, 0, dst=out[:24])
    label = (f"Occupied {occ}/{total}   Free {total - occ}   Rate {100 * occ / total:.0f}%" if ready
             else "Warming up background model...")
    cv2.putText(out, label, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    ts = f"t={t:6.1f}s"
    (tw, _), _ = cv2.getTextSize(ts, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.putText(out, ts, (out.shape[1] - tw - 8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
    return out


def _transition_zone(truth: dict[int, dict[str, bool]], bay_ids: list[str], radius: int) -> set[tuple[int, str]]:
    """``(frame_idx, bay_id)`` pairs within ``radius`` frames of a true state change."""
    zone: set[tuple[int, str]] = set()
    for i in sorted(truth):
        if i - 1 in truth:
            for b in bay_ids:
                if truth[i].get(b, False) != truth[i - 1].get(b, False):
                    zone.update((j, b) for j in range(i - radius, i + radius + 1))
    return zone


def _metrics(pairs: list[tuple[dict[str, bool], dict[str, bool]]], raw_pairs: list[tuple[dict[str, bool], dict[str, bool]]],
             bay_ids: list[str], frame_ids: list[int] | None = None,
             zone: set[tuple[int, str]] | None = None) -> dict[str, Any]:
    """Bay-level accuracy, precision/recall and per-bay accuracy from (pred, truth) pairs.

    If ``frame_ids`` and ``zone`` are given, also reports *steady-state* accuracy:
    decisions that are not within the transition zone around a real arrival or
    departure (where a car is half in the bay and the label is ambiguous).
    """
    steady_ok = steady_n = 0
    if frame_ids is not None and zone is not None:
        for fi, (pred, truth) in zip(frame_ids, pairs):
            for b in bay_ids:
                if (fi, b) not in zone:
                    steady_n += 1
                    steady_ok += pred[b] == truth.get(b, False)
    tp = fp = tn = fn = 0
    per_bay = {b: [0, 0] for b in bay_ids}
    count_err = 0
    for pred, truth in pairs:
        count_err += abs(sum(pred.values()) - sum(truth.get(b, False) for b in bay_ids))
        for b in bay_ids:
            p, g = pred[b], truth.get(b, False)
            per_bay[b][1] += 1
            per_bay[b][0] += int(p == g)
            tp += p and g
            fp += p and not g
            tn += (not p) and (not g)
            fn += (not p) and g
    raw_correct = sum(p[b] == g.get(b, False) for p, g in raw_pairs for b in bay_ids)
    n = tp + fp + tn + fn
    return {
        "bay_accuracy": round((tp + tn) / n, 4) if n else None,
        "raw_bay_accuracy_unsmoothed": round(raw_correct / (len(raw_pairs) * len(bay_ids)), 4) if raw_pairs else None,
        "precision_occupied": round(tp / (tp + fp), 4) if tp + fp else None,
        "recall_occupied": round(tp / (tp + fn), 4) if tp + fn else None,
        "steady_state_bay_accuracy": round(steady_ok / steady_n, 4) if steady_n else None,
        "steady_state_decisions": steady_n,
        "count_mae": round(count_err / len(pairs), 4) if pairs else None,
        "bay_frame_decisions": n,
        "per_bay_accuracy": {b: round(c / t, 4) for b, (c, t) in per_bay.items() if t},
    }


def _count_flips(seq: list[dict[str, bool]], bay_ids: list[str]) -> int:
    return sum(a[b] != c[b] for a, c in zip(seq, seq[1:]) for b in bay_ids)


def run(cfg: dict[str, Any], base: Path = ROOT, overrides: dict[str, Any] | None = None) -> RunResult:
    """Execute the full monitoring pipeline described by ``cfg``.

    Args:
        cfg: Parsed config (see ``config.yaml``).
        base: Directory that relative paths are resolved against.
        overrides: Extra detector settings that win over the config file.

    Returns:
        A :class:`RunResult` with timing, metrics and written output paths.
    """
    icfg, ocfg, lcfg = cfg["input"], cfg["output"], cfg["logging"]
    det_cfg = DetectorConfig.from_dict({**(cfg.get("detector") or {}), **(overrides or {})})
    bays = load_bays(_resolve(icfg["bays"], base))  # type: ignore[arg-type]
    source = icfg.get("video", 0)
    cap = _open_capture(source if isinstance(source, int) else str(_resolve(str(source), base)))
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 15.0
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError("Video source returned no frames")
    detector = OccupancyDetector(bays, frame.shape, det_cfg)

    gt_path = _resolve(icfg.get("ground_truth"), base)
    truth = load_ground_truth(gt_path) if gt_path and gt_path.exists() else None
    results_dir = _resolve(ocfg.get("results_dir", "results"), base)
    assert results_dir is not None
    results_dir.mkdir(parents=True, exist_ok=True)
    snap_t = float(ocfg.get("snapshot_time_s", 0.0))
    snap_path = results_dir / "occupancy_frame.png"
    chart_path = _resolve(ocfg.get("chart"), base) or results_dir / "occupancy_chart.png"
    vid_path = _resolve(ocfg.get("annotated_video"), base)
    writer = None
    if vid_path is not None:
        vid_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), fps_in,
                                 (frame.shape[1], frame.shape[0]))
    log_every = max(1, int(lcfg.get("log_every_n_frames", 1)))
    max_frames = icfg.get("max_frames")
    show = bool(ocfg.get("show_window", False))

    result = RunResult()
    pairs: list[tuple[dict[str, bool], dict[str, bool]]] = []
    raw_pairs: list[tuple[dict[str, bool], dict[str, bool]]] = []
    pred_seq: list[dict[str, bool]] = []
    truth_seq: list[dict[str, bool]] = []
    eval_frames: list[int] = []
    det_time = 0.0
    snapshot_saved = False
    bay_ids = [b.id for b in bays]

    with OccupancyLogger(_resolve(lcfg.get("csv"), base), _resolve(lcfg.get("sqlite"), base)) as log:
        start = time.perf_counter()
        idx = 0
        while ok:
            t = idx / fps_in
            d0 = time.perf_counter()
            readings = detector.update(frame)
            det_time += time.perf_counter() - d0
            states = {k: r.occupied for k, r in readings.items()}
            if detector.ready:
                if idx % log_every == 0:
                    log.log(t, idx, states)
                pred_seq.append(states)
                if truth is not None and idx in truth:
                    pairs.append((states, truth[idx]))
                    raw_pairs.append(({k: r.raw_occupied for k, r in readings.items()}, truth[idx]))
                    truth_seq.append(truth[idx])
                    eval_frames.append(idx)
            need_vis = writer is not None or show or (not snapshot_saved and t >= snap_t)
            if need_vis:
                vis = annotate(frame, bays, readings, t, detector.ready)
                if not snapshot_saved and t >= snap_t and detector.ready:
                    cv2.imwrite(str(snap_path), vis)
                    snapshot_saved = True
                if writer is not None:
                    writer.write(vis)
                if show:  # pragma: no cover - GUI only
                    cv2.imshow("Smart Parking", vis)
                    if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                        break
            idx += 1
            if max_frames is not None and idx >= int(max_frames):
                break
            ok, frame = cap.read()
        result.wall_time_s = time.perf_counter() - start
        records = list(log.records)
    cap.release()
    if writer is not None:
        writer.release()
    if show:  # pragma: no cover
        cv2.destroyAllWindows()

    result.frames = idx
    result.evaluated_frames = len(pairs)
    result.pipeline_fps = round(idx / result.wall_time_s, 1) if result.wall_time_s else 0.0
    result.detector_fps = round(idx / det_time, 1) if det_time else 0.0
    if snapshot_saved:
        result.outputs["snapshot"] = str(snap_path)

    gt_series = None
    if truth is not None:
        zone = _transition_zone(truth, bay_ids, radius=max(1, int(round(fps_in))))
        result.metrics = _metrics(pairs, raw_pairs, bay_ids, eval_frames, zone)
        result.metrics["state_changes_detected"] = _count_flips(pred_seq, bay_ids)
        result.metrics["state_changes_ground_truth"] = _count_flips(truth_seq, bay_ids)
        result.metrics["raw_state_changes_unsmoothed"] = _count_flips([p for p, _ in raw_pairs], bay_ids)
        gt_series = [(r.timestamp_s, sum(truth[r.frame_idx].get(b, False) for b in bay_ids) / len(bay_ids))
                     for r in records if r.frame_idx in truth]
    if records:
        plot_occupancy_chart(records, chart_path, gt_series,
                             title=f"Parking occupancy over time ({len(bay_ids)} bays, {det_cfg.method})")
        result.outputs["chart"] = str(chart_path)
    for key in ("csv", "sqlite"):
        if lcfg.get(key):
            result.outputs[key] = str(_resolve(lcfg[key], base))
    metrics_path = _resolve(ocfg.get("metrics"), base)
    if metrics_path is not None:
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "method": det_cfg.method,
            "frames": result.frames,
            "evaluated_frames": result.evaluated_frames,
            "bays": len(bay_ids),
            "wall_time_s": round(result.wall_time_s, 2),
            "pipeline_fps": result.pipeline_fps,
            "detector_fps": result.detector_fps,
            **result.metrics,
        }
        metrics_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        result.outputs["metrics"] = str(metrics_path)
    return result


def calibrate(cfg: dict[str, Any], base: Path = ROOT) -> None:  # pragma: no cover - needs a display
    """Open the first video frame in the polygon editor and save the bays."""
    icfg = cfg["input"]
    bays_path = _resolve(icfg["bays"], base)
    assert bays_path is not None
    source = icfg.get("video", 0)
    cap = _open_capture(source if isinstance(source, int) else str(_resolve(str(source), base)))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError("Could not read a frame for calibration")
    existing = load_bays(bays_path) if bays_path.exists() else None
    bays = edit_bays(frame, existing)
    save_bays(bays, bays_path, frame_size=(frame.shape[1], frame.shape[0]))
    print(f"Saved {len(bays)} bays to {bays_path}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Smart Parking Occupancy Counter")
    ap.add_argument("--config", default=str(ROOT / "config.yaml"), help="YAML config path")
    ap.add_argument("--calibrate", action="store_true", help="draw bay polygons interactively, then exit")
    ap.add_argument("--video", help="override input.video")
    ap.add_argument("--method", choices=["hybrid", "mog2", "edge"], help="override detector.method")
    args = ap.parse_args(argv)

    cfg_path = Path(args.config).resolve()
    cfg = load_config(cfg_path)
    base = cfg_path.parent
    if args.video:
        cfg["input"]["video"] = args.video
    if args.calibrate:
        calibrate(cfg, base)
        return 0
    overrides = {"method": args.method} if args.method else None
    res = run(cfg, base, overrides)
    print(f"Processed {res.frames} frames in {res.wall_time_s:.2f}s "
          f"-> pipeline {res.pipeline_fps} FPS (detector only {res.detector_fps} FPS)")
    if res.metrics:
        m = res.metrics
        print(f"Bay accuracy (smoothed): {100 * m['bay_accuracy']:.2f}%  "
              f"| unsmoothed: {100 * m['raw_bay_accuracy_unsmoothed']:.2f}%  "
              f"| precision {m['precision_occupied']}  recall {m['recall_occupied']}  "
              f"| count MAE {m['count_mae']}")
        print(f"Steady-state bay accuracy (excl. +/-1 s around real arrivals/departures): "
              f"{100 * m['steady_state_bay_accuracy']:.2f}%")
        print(f"State changes: detected {m['state_changes_detected']} vs ground truth "
              f"{m['state_changes_ground_truth']} (unsmoothed raw: {m['raw_state_changes_unsmoothed']})")
    for k, v in res.outputs.items():
        print(f"  {k:>8}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
