"""The forecasts table (SQLite). The API and the daily batch job both write to it."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from pm25.forecast.engine import Forecast

SCHEMA = """
CREATE TABLE IF NOT EXISTS forecasts (
    forecast_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    created_utc     TEXT NOT NULL,
    source          TEXT NOT NULL CHECK (source IN ('api', 'batch')),
    location_id     INTEGER NOT NULL,
    issue_time_utc  TEXT NOT NULL,
    target          TEXT NOT NULL,
    target_time_utc TEXT NOT NULL,
    status          TEXT NOT NULL CHECK (status IN ('ok', 'degraded', 'withheld')),
    reason          TEXT NOT NULL,
    yhat            REAL,
    q10             REAL,
    q50             REAL,
    q90             REAL,
    model_name      TEXT NOT NULL,
    model_version   TEXT NOT NULL,
    feature_set     TEXT NOT NULL,
    UNIQUE (source, location_id, issue_time_utc, target, model_version)
)
"""


def _iso(when: pd.Timestamp) -> str:
    return when.strftime("%Y-%m-%dT%H:%M:%SZ")


def init(path: Path) -> None:
    """Create the table if it does not exist."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(SCHEMA)


def write(
    path: Path,
    forecasts: list[Forecast],
    source: str,
    model_name: str,
    model_version: str,
    feature_set: str,
) -> int:
    """Insert forecasts; an identical key replaces the old row (idempotent reruns)."""
    init(path)
    now = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    rows = [
        (
            now,
            source,
            f.location_id,
            _iso(f.issue_time),
            f.target,
            _iso(f.target_time),
            f.status,
            f.reason,
            f.yhat,
            f.q10,
            f.q50,
            f.q90,
            model_name,
            model_version,
            feature_set,
        )
        for f in forecasts
    ]
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executemany(
            "INSERT OR REPLACE INTO forecasts (created_utc, source, location_id, "
            "issue_time_utc, target, target_time_utc, status, reason, yhat, q10, q50, q90, "
            "model_name, model_version, feature_set) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            rows,
        )
    return len(rows)


def read(path: Path, location_id: int | None = None) -> pd.DataFrame:
    """All stored forecasts (optionally of one location), oldest issue time first."""
    init(path)
    query = "SELECT * FROM forecasts"
    params: tuple[int, ...] = ()
    if location_id is not None:
        query += " WHERE location_id = ?"
        params = (location_id,)
    with closing(sqlite3.connect(path)) as conn:
        frame = pd.read_sql_query(query + " ORDER BY issue_time_utc, target", conn, params=params)
    for col in ("issue_time_utc", "target_time_utc"):
        frame[col] = pd.to_datetime(frame[col], utc=True)
    return frame
