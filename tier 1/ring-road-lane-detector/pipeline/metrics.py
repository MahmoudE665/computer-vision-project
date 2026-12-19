"""Stability metrics, summary tables and the day/night comparison chart.

All functions consume the per-frame ``record`` dicts emitted by
:func:`pipeline.lanes.process_frame`, so metrics can be recomputed later from a
saved CSV without re-running the video.
"""

from __future__ import annotations

from typing import Any, Iterable, Optional, Sequence

import numpy as np

FrameRecord = dict[str, Any]
Summary = dict[str, Any]

# Reference palette (validated categorical slots 1-2 on a white surface)
DAY_COLOUR = "#257de0"
NIGHT_COLOUR = "#f47230"
TRUTH_COLOUR = "#666666"
INK, INK_2, GRID = "#191919", "#666666", "#e7e7e7"


def detection_rate(records: Sequence[FrameRecord], key: str) -> float:
    """Fraction of frames where boolean ``record[key]`` is true."""
    if not records:
        return 0.0
    return sum(bool(r.get(key)) for r in records) / len(records)


def both_lanes_rate(records: Sequence[FrameRecord]) -> float:
    """Fraction of frames where *both* lanes were found in the raw Hough output
    (before smoothing) — the strictest per-frame detection measure."""
    if not records:
        return 0.0
    return sum(r["left_detected"] and r["right_detected"] for r in records) / len(records)


def locked_rate(records: Sequence[FrameRecord]) -> float:
    """Fraction of frames with a usable smoothed lane centre (after EMA coasting)."""
    if not records:
        return 0.0
    return sum(r.get("lane_center_x") is not None for r in records) / len(records)


def jitter(values: Iterable[Optional[float]]) -> float:
    """Mean absolute frame-to-frame change, ignoring gaps (``None``).

    Lower is steadier. Only consecutive valid pairs count, so a dropout does not
    register as a giant jump.
    """
    diffs: list[float] = []
    prev: Optional[float] = None
    for v in values:
        if v is not None and prev is not None:
            diffs.append(abs(v - prev))
        prev = v
    return float(np.mean(diffs)) if diffs else float("nan")


def mean_abs_error(pred: Sequence[Optional[float]], truth: Sequence[float]) -> float:
    """MAE between predictions and ground truth over frames where pred exists."""
    errs = [abs(p - t) for p, t in zip(pred, truth) if p is not None]
    return float(np.mean(errs)) if errs else float("nan")


def summarize_run(
    records: Sequence[FrameRecord],
    elapsed_s: float,
    truth_center: Optional[Sequence[float]] = None,
    truth_vehicle_frames: Optional[Iterable[int]] = None,
) -> Summary:
    """Collapse a clip's per-frame records into one summary row.

    Args:
        records: Per-frame records from :func:`pipeline.lanes.process_frame`.
        elapsed_s: Wall-clock seconds spent inside the pipeline.
        truth_center: Optional ground-truth lane-centre x per frame.
        truth_vehicle_frames: Optional frame indices where a lead vehicle is present.
    """
    n = len(records)
    centers = [r.get("lane_center_x") for r in records]
    summary: Summary = {
        "frames": n,
        "left_rate": detection_rate(records, "left_detected"),
        "right_rate": detection_rate(records, "right_detected"),
        "both_rate": both_lanes_rate(records),
        "locked_rate": locked_rate(records),
        "center_jitter_px": jitter(centers),
        "raw_center_jitter_px": jitter(r.get("raw_center_x") for r in records),
        "left_jitter_px": jitter(r.get("left_x") for r in records),
        "right_jitter_px": jitter(r.get("right_x") for r in records),
        "warning_rate": detection_rate(records, "warning"),
        "vehicle_rate": detection_rate(records, "vehicle_ahead"),
        "fps": n / elapsed_s if elapsed_s > 0 else float("nan"),
        "center_mae_px": float("nan"),
        "vehicle_recall": float("nan"),
        "vehicle_false_rate": float("nan"),
    }
    if truth_center is not None:
        summary["center_mae_px"] = mean_abs_error(centers, truth_center)
    if truth_vehicle_frames is not None:
        recall, false_rate = vehicle_scores(records, truth_vehicle_frames)
        summary["vehicle_recall"], summary["vehicle_false_rate"] = recall, false_rate
    return summary


def vehicle_scores(records: Sequence[FrameRecord], truth_frames: Iterable[int]) -> tuple[float, float]:
    """Recall on frames with a lead vehicle, and false-alarm rate on frames without."""
    truth = set(truth_frames)
    pos = [r for r in records if r["frame"] in truth]
    neg = [r for r in records if r["frame"] not in truth]
    recall = detection_rate(pos, "vehicle_ahead") if pos else float("nan")
    false_rate = detection_rate(neg, "vehicle_ahead") if neg else float("nan")
    return recall, false_rate


TABLE_COLUMNS: list[tuple[str, str, str]] = [
    ("frames", "Frames", "{:d}"),
    ("both_rate", "Both lanes %", "{:.1%}"),
    ("left_rate", "Left %", "{:.1%}"),
    ("right_rate", "Right %", "{:.1%}"),
    ("locked_rate", "Locked %", "{:.1%}"),
    ("raw_center_jitter_px", "Raw jitter px/f", "{:.2f}"),
    ("center_jitter_px", "EMA jitter px/f", "{:.2f}"),
    ("center_mae_px", "Ctr MAE px", "{:.1f}"),
    ("warning_rate", "LDW %", "{:.1%}"),
    ("vehicle_recall", "Veh recall %", "{:.1%}"),
    ("vehicle_false_rate", "Veh false %", "{:.1%}"),
    ("fps", "FPS", "{:.1f}"),
]


def format_table(summaries: dict[str, Summary]) -> str:
    """Render summaries as a fixed-width plain-text table (also valid Markdown)."""
    header = ["Clip"] + [c[1] for c in TABLE_COLUMNS]
    rows = [header]
    for name, s in summaries.items():
        row = [name]
        for key, _, fmt in TABLE_COLUMNS:
            v = s.get(key)
            row.append("n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else fmt.format(v))
        rows.append(row)
    widths = [max(len(r[i]) for r in rows) for i in range(len(header))]
    line = lambda r: "| " + " | ".join(c.rjust(widths[i]) if i else c.ljust(widths[i]) for i, c in enumerate(r)) + " |"
    sep = "|" + "|".join("-" * (w + 2) for w in widths) + "|"
    return "\n".join([line(rows[0]), sep] + [line(r) for r in rows[1:]])


def plot_comparison(
    day: tuple[Sequence[FrameRecord], Summary],
    night: tuple[Sequence[FrameRecord], Summary],
    out_path: str,
    truth_center: Optional[Sequence[float]] = None,
) -> str:
    """Save a two-row figure: KPI bars (top) and lane-centre traces (bottom)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK_2,
                         "xtick.color": INK_2, "ytick.color": INK_2, "text.color": INK})
    (day_rec, day_s), (night_rec, night_s) = day, night
    fig = plt.figure(figsize=(12, 7.2), dpi=120)
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.25], hspace=0.6, wspace=0.4)

    kpis = [
        ("Raw both-lane\ndetection rate, %", "both_rate", 100, "{:.1f}%"),
        ("Centre jitter, px/frame\n(lower = steadier)", "center_jitter_px", 1, "{:.2f}"),
        ("Centre error vs truth, px\n(lower = better)", "center_mae_px", 1, "{:.1f}"),
        ("Processing speed, FPS", "fps", 1, "{:.0f}"),
    ]
    for i, (title, key, scale, fmt) in enumerate(kpis):
        ax = fig.add_subplot(gs[0, i])
        vals = [float(np.nan_to_num(day_s[key])) * scale, float(np.nan_to_num(night_s[key])) * scale]
        bars = ax.bar(["Day", "Night"], vals, color=[DAY_COLOUR, NIGHT_COLOUR], width=0.55)
        for b, v in zip(bars, vals):
            ax.annotate(fmt.format(v), (b.get_x() + b.get_width() / 2, v), xytext=(0, 3),
                        textcoords="offset points", ha="center", va="bottom", color=INK, fontsize=10)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_ylim(0, max(vals) * 1.22 if max(vals) > 0 else 1)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)

    ax = fig.add_subplot(gs[1, :])
    x_d = np.arange(len(day_rec))
    x_n = np.arange(len(night_rec))
    yd = [np.nan if r["lane_center_x"] is None else r["lane_center_x"] for r in day_rec]
    yn = [np.nan if r["lane_center_x"] is None else r["lane_center_x"] for r in night_rec]
    if truth_center is not None:
        ax.plot(np.arange(len(truth_center)), truth_center, color=TRUTH_COLOUR, lw=1.5, ls="--",
                label="Ground truth")
    ax.plot(x_d, yd, color=DAY_COLOUR, lw=2, label="Day (EMA-smoothed)")
    ax.plot(x_n, yn, color=NIGHT_COLOUR, lw=2, label="Night (EMA-smoothed)")
    ax.set_title("Estimated lane-centre x at the bottom of the ROI, per frame", fontsize=10,
                 color=INK, loc="left")
    ax.set_xlabel("Frame")
    ax.set_ylabel("Lane centre x (px)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    fig.suptitle("Ring-road lane detector — day vs night stability (synthetic clips)",
                 x=0.06, ha="left", fontsize=13, color=INK, fontweight="bold")
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path
