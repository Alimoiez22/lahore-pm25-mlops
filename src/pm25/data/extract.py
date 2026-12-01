"""Export the verified tables of Sentinel-AQ (PostgreSQL) to CSV files and a manifest.

Reads four things: the hourly fact table, the publication status of every location-day,
the published daily mart and the location dimension. Connection settings come from the
environment (PGHOST, PGPORT, SENTINEL_DB_USER, SENTINEL_DB_PASSWORD, SENTINEL_DB_NAME),
the same names Sentinel-AQ uses. Nothing is written to the Sentinel-AQ database.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import psycopg
from psycopg import sql
from psycopg.conninfo import make_conninfo

from pm25.meta import run_metadata, sha256_file, write_json

QUERIES: dict[str, str] = {
    "sentinel_fact_hourly.csv": """
        SELECT sensor_id,
               to_char(ts_utc AT TIME ZONE 'UTC', 'YYYY-MM-DD"T"HH24:MI:SS"Z"') AS ts_utc,
               location_id, source_date, parameter, value, value_orig, unit_orig,
               array_to_string(flags, ';') AS flags, batch_id, revision_no
        FROM wh.fact_measurement_hourly
        ORDER BY location_id, ts_utc, sensor_id""",
    "sentinel_publication_status.csv": """
        SELECT location_id, local_date, parameter, status, reason, batch_id, revision_no
        FROM ops.publication_status
        ORDER BY location_id, local_date, parameter""",
    "sentinel_mart_daily.csv": """
        SELECT location_id, local_date, parameter, daily_mean, hours_observed,
               completeness_pct, exceeds_guideline, guideline_value, publication_status
        FROM wh.mart_daily_location
        ORDER BY location_id, local_date, parameter""",
    "sentinel_dim_location.csv": """
        SELECT location_id, name, city, country, timezone, provider,
               ST_Y(geom) AS latitude, ST_X(geom) AS longitude
        FROM wh.dim_location
        ORDER BY location_id""",
}


def _conninfo() -> str:
    return make_conninfo(
        host=os.environ.get("PGHOST", "127.0.0.1"),
        port=os.environ.get("PGPORT", "5434"),
        user=os.environ["SENTINEL_DB_USER"],
        password=os.environ["SENTINEL_DB_PASSWORD"],
        dbname=os.environ.get("SENTINEL_DB_NAME", "warehouse"),
    )


def _sentinel_commit(sentinel_repo: Path | None) -> str:
    if sentinel_repo is None:
        return "unknown"
    try:
        return subprocess.run(  # noqa: S603
            ["git", "rev-parse", "HEAD"],  # noqa: S607
            cwd=sentinel_repo,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _count_rows(path: Path) -> int:
    with path.open("rb") as fh:
        return sum(1 for _ in fh) - 1


def write_manifest(raw_dir: Path, manifest_path: Path, **extra: object) -> dict[str, object]:
    """Row counts and SHA-256 of every data file in the raw directory."""
    files: dict[str, object] = {}
    for path in sorted(raw_dir.iterdir()):
        if path.is_file() and not path.name.startswith("_"):
            entry: dict[str, object] = {
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            if path.suffix == ".csv":
                entry["rows"] = _count_rows(path)
            files[path.name] = entry
    manifest: dict[str, object] = {"files": files, **run_metadata(), **extra}
    write_json(manifest_path, manifest)
    return manifest


def extract(raw_dir: Path, sentinel_repo: Path | None = None) -> dict[str, int]:
    """Run every export query with COPY and write one CSV per query."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    rows: dict[str, int] = {}
    with psycopg.connect(_conninfo()) as conn, conn.cursor() as cur:
        cur.execute("SET default_transaction_read_only = on")
        for name, query in QUERIES.items():
            target = raw_dir / name
            statement = sql.SQL("COPY ({}) TO STDOUT WITH (FORMAT csv, HEADER)").format(
                sql.SQL(query)  # type: ignore[arg-type]
            )
            with target.open("wb") as fh, cur.copy(statement) as copy:
                for chunk in copy:
                    fh.write(bytes(chunk))
            rows[name] = _count_rows(target)
    write_json(
        raw_dir / "_sentinel_source.json",
        {"sentinel_aq_git_commit": _sentinel_commit(sentinel_repo), "rows": rows},
    )
    return rows
