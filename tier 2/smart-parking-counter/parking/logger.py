"""Time-series logging of occupancy and end-of-run chart generation.

:class:`OccupancyLogger` appends one row per processed frame to a CSV file
and/or a SQLite database::

    timestamp_s, frame_idx, occupied, total, occupancy_rate, bay_states

``bay_states`` is a compact string such as ``"A1=1;A2=0;..."`` so the schema
stays fixed no matter how many bays a lot has.

:func:`plot_occupancy_chart` turns those rows into a clean occupancy-rate line
chart PNG (optionally with a ground-truth reference line).
"""

from __future__ import annotations

import csv
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Iterable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CSV_FIELDS = ("timestamp_s", "frame_idx", "occupied", "total", "occupancy_rate", "bay_states")


@dataclass(frozen=True)
class OccupancyRecord:
    """One logged time step."""

    timestamp_s: float
    frame_idx: int
    occupied: int
    total: int
    bay_states: str

    @property
    def occupancy_rate(self) -> float:
        """Occupied bays as a fraction of all bays (0..1)."""
        return self.occupied / self.total if self.total else 0.0


def encode_states(states: dict[str, bool]) -> str:
    """Encode ``{bay_id: occupied}`` as ``"A1=1;A2=0"`` (insertion order kept)."""
    return ";".join(f"{k}={int(v)}" for k, v in states.items())


def decode_states(text: str) -> dict[str, bool]:
    """Inverse of :func:`encode_states`."""
    out: dict[str, bool] = {}
    for part in filter(None, text.split(";")):
        key, _, val = part.partition("=")
        out[key] = val == "1"
    return out


class OccupancyLogger:
    """Writes occupancy records to CSV and/or SQLite.

    Use as a context manager so files are flushed and closed::

        with OccupancyLogger(csv_path="logs/occ.csv", sqlite_path="logs/occ.db") as log:
            log.log(t, i, states)
    """

    def __init__(self, csv_path: str | Path | None = None, sqlite_path: str | Path | None = None) -> None:
        if csv_path is None and sqlite_path is None:
            raise ValueError("Provide at least one of csv_path or sqlite_path")
        self.records: list[OccupancyRecord] = []
        self._csv_file = None
        self._csv_writer: csv.writer | None = None  # type: ignore[valid-type]
        self._db: sqlite3.Connection | None = None
        if csv_path is not None:
            p = Path(csv_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            self._csv_file = p.open("w", newline="", encoding="utf-8")
            self._csv_writer = csv.writer(self._csv_file)
            self._csv_writer.writerow(CSV_FIELDS)
        if sqlite_path is not None:
            p = Path(sqlite_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            self._db = sqlite3.connect(p)
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS occupancy ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp_s REAL NOT NULL, "
                "frame_idx INTEGER NOT NULL, occupied INTEGER NOT NULL, total INTEGER NOT NULL, "
                "occupancy_rate REAL NOT NULL, bay_states TEXT NOT NULL)"
            )

    def log(self, timestamp_s: float, frame_idx: int, states: dict[str, bool]) -> OccupancyRecord:
        """Record one time step and return the stored :class:`OccupancyRecord`."""
        rec = OccupancyRecord(
            timestamp_s=float(timestamp_s),
            frame_idx=int(frame_idx),
            occupied=sum(bool(v) for v in states.values()),
            total=len(states),
            bay_states=encode_states(states),
        )
        self.records.append(rec)
        row = (rec.timestamp_s, rec.frame_idx, rec.occupied, rec.total, round(rec.occupancy_rate, 4), rec.bay_states)
        if self._csv_writer is not None:
            self._csv_writer.writerow(row)
        if self._db is not None:
            self._db.execute(
                "INSERT INTO occupancy (timestamp_s, frame_idx, occupied, total, occupancy_rate, bay_states) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                row,
            )
        return rec

    def close(self) -> None:
        """Flush and close all outputs (safe to call twice)."""
        if self._csv_file is not None:
            self._csv_file.close()
            self._csv_file = None
            self._csv_writer = None
        if self._db is not None:
            self._db.commit()
            self._db.close()
            self._db = None

    def __enter__(self) -> "OccupancyLogger":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


def read_csv_log(path: str | Path) -> list[OccupancyRecord]:
    """Load records written by :class:`OccupancyLogger` from CSV."""
    with Path(path).open(newline="", encoding="utf-8") as f:
        return [
            OccupancyRecord(
                timestamp_s=float(r["timestamp_s"]),
                frame_idx=int(r["frame_idx"]),
                occupied=int(r["occupied"]),
                total=int(r["total"]),
                bay_states=r["bay_states"],
            )
            for r in csv.DictReader(f)
        ]


def read_sqlite_log(path: str | Path) -> list[OccupancyRecord]:
    """Load records written by :class:`OccupancyLogger` from SQLite."""
    with sqlite3.connect(Path(path)) as db:
        rows = db.execute(
            "SELECT timestamp_s, frame_idx, occupied, total, bay_states FROM occupancy ORDER BY id"
        ).fetchall()
    return [OccupancyRecord(float(t), int(i), int(o), int(n), str(s)) for t, i, o, n, s in rows]


# Validated categorical slots 1-2 (blue, orange) plus neutral chart inks.
_BLUE, _ORANGE = "#257de0", "#f47230"
_INK, _INK2, _GRID, _AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def plot_occupancy_chart(
    records: Sequence[OccupancyRecord],
    out_path: str | Path,
    ground_truth: Iterable[tuple[float, float]] | None = None,
    title: str = "Parking occupancy over time",
) -> Path:
    """Render an occupancy-rate line chart PNG.

    Args:
        records: Logged records (x = ``timestamp_s``, y = occupancy %).
        out_path: Destination PNG path.
        ground_truth: Optional ``(timestamp_s, rate 0..1)`` pairs drawn as a
            dashed reference line.
        title: Chart title.

    Returns:
        The path of the written PNG.
    """
    if not records:
        raise ValueError("No records to plot")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    t = [r.timestamp_s for r in records]
    y = [100.0 * r.occupancy_rate for r in records]

    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=150)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    series: list[tuple[list[float], list[float], str, str]] = []
    if ground_truth is not None:
        gt = list(ground_truth)
        if gt:
            gt_t = [p[0] for p in gt]
            gt_y = [100.0 * p[1] for p in gt]
            ax.plot(gt_t, gt_y, color=_ORANGE, lw=2, ls=(0, (4, 3)), label="Ground truth", zorder=2)
            series.append((gt_t, gt_y, _ORANGE, "Ground truth"))
    ax.plot(t, y, color=_BLUE, lw=2, label="Detected (smoothed)", zorder=3)
    series.append((t, y, _BLUE, "Detected"))

    ax.set_ylim(0, 105)
    ax.set_xlim(min(t), max(t))
    ax.set_ylabel("Occupied bays (%)", color=_INK2)
    ax.set_xlabel("Time (s)", color=_INK2)
    ax.set_title(title, loc="left", color=_INK, fontsize=13, pad=12)
    ax.grid(axis="y", color=_GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(_AXIS)
    ax.tick_params(colors=_INK2, length=0)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    if len(series) > 1:
        ax.legend(loc="upper left", frameon=False, labelcolor=_INK2, ncol=2, bbox_to_anchor=(0, 1.02))
    mean_rate = sum(y) / len(y)
    ax.annotate(
        f"mean {mean_rate:.0f}%  ·  peak {max(y):.0f}%",
        xy=(1, 1.02), xycoords="axes fraction", ha="right", va="bottom", color=_INK2, fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out
