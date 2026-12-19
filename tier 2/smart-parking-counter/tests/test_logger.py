"""Tests for parking.logger."""

from __future__ import annotations

import csv
import sqlite3
from pathlib import Path

import cv2
import pytest

from parking.logger import (
    CSV_FIELDS,
    OccupancyLogger,
    decode_states,
    encode_states,
    plot_occupancy_chart,
    read_csv_log,
    read_sqlite_log,
)


def test_encode_decode_round_trip() -> None:
    states = {"A1": True, "A2": False, "B7": True}
    text = encode_states(states)
    assert text == "A1=1;A2=0;B7=1"
    assert decode_states(text) == states
    assert decode_states("") == {}


def test_logger_requires_a_sink() -> None:
    with pytest.raises(ValueError):
        OccupancyLogger()


def test_csv_and_sqlite_logging(tmp_path: Path) -> None:
    csv_p, db_p = tmp_path / "logs" / "occ.csv", tmp_path / "logs" / "occ.db"
    with OccupancyLogger(csv_p, db_p) as log:
        r0 = log.log(0.0, 0, {"A": False, "B": False})
        r1 = log.log(0.5, 1, {"A": True, "B": False})
        log.log(1.0, 2, {"A": True, "B": True})
    assert r0.occupancy_rate == 0.0 and r1.occupancy_rate == 0.5
    with csv_p.open() as f:
        rows = list(csv.reader(f))
    assert tuple(rows[0]) == CSV_FIELDS and len(rows) == 4
    from_csv = read_csv_log(csv_p)
    from_db = read_sqlite_log(db_p)
    assert [r.occupied for r in from_csv] == [0, 1, 2]
    assert from_csv == from_db
    with sqlite3.connect(db_p) as db:
        assert db.execute("SELECT COUNT(*) FROM occupancy").fetchone()[0] == 3


def test_close_is_idempotent(tmp_path: Path) -> None:
    log = OccupancyLogger(csv_path=tmp_path / "o.csv")
    log.close()
    log.close()


def test_chart_png(tmp_path: Path) -> None:
    with OccupancyLogger(csv_path=tmp_path / "o.csv") as log:
        for i in range(50):
            log.log(i * 0.1, i, {"A": i > 10, "B": i > 30, "C": False})
    out = plot_occupancy_chart(log.records, tmp_path / "chart" / "c.png",
                               ground_truth=[(r.timestamp_s, r.occupancy_rate) for r in log.records])
    img = cv2.imread(str(out))
    assert img is not None and img.shape[0] > 300 and img.shape[1] > 600


def test_chart_requires_records(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        plot_occupancy_chart([], tmp_path / "c.png")
