"""Weather from Open-Meteo (CC BY 4.0). Two different products are fetched on purpose.

1. ERA5 reanalysis, through the Historical Weather API with ``models=era5``. This is
   observed-like weather. ERA5 is published about 5 days late, so it is NOT available at
   forecast issue time. It is used (a) as the oracle upper bound and (b) as a stand-in
   for forecasts in training rows older than the forecast archive.
2. Archived forecasts, through the Previous Runs API. ``<var>_previous_dayN`` is the
   value that was predicted N*24 hours before the valid time. This is what a forecaster
   really had at issue time.

Requests carry only coordinates, dates and variable names. No API key is needed.
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
PREVIOUS_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
PREVIOUS_DAYS = (1, 2, 3, 4)
USER_AGENT = "lahore-pm25-mlops (research project)"


def _get(url: str, params: dict[str, str], retries: int = 4) -> dict[str, Any]:
    full = url + "?" + urllib.parse.urlencode(params)
    if not full.startswith("https://"):
        raise ValueError("only https URLs are allowed")
    last: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(full, headers={"User-Agent": USER_AGENT})  # noqa: S310
            with urllib.request.urlopen(req, timeout=300) as resp:  # noqa: S310
                data = json.load(resp)
            if not isinstance(data, dict) or "hourly" not in data:
                raise ValueError(f"unexpected response: {str(data)[:200]}")
            return data
        except Exception as exc:
            last = exc
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"Open-Meteo request failed after {retries} tries: {last}")


def _to_frame(payload: dict[str, Any]) -> pd.DataFrame:
    hourly = payload["hourly"]
    frame = pd.DataFrame({k: v for k, v in hourly.items() if k != "time"})
    frame.insert(0, "ts_utc", pd.to_datetime(hourly["time"], utc=True))
    return frame


def _year_chunks(start: date, end: date) -> list[tuple[date, date]]:
    chunks = []
    cur = start
    while cur <= end:
        stop = min(date(cur.year, 12, 31), end)
        chunks.append((cur, stop))
        cur = stop + timedelta(days=1)
    return chunks


def fetch_era5(
    lat: float, lon: float, start: date, end: date, variables: list[str]
) -> pd.DataFrame:
    """Hourly ERA5 values (UTC) for one point. Column names are the variable names."""
    frames = []
    for a, b in _year_chunks(start, end):
        payload = _get(
            ARCHIVE_URL,
            {
                "latitude": f"{lat}",
                "longitude": f"{lon}",
                "hourly": ",".join(variables),
                "start_date": a.isoformat(),
                "end_date": b.isoformat(),
                "timezone": "GMT",
                "models": "era5",
            },
        )
        frames.append(_to_frame(payload))
    return pd.concat(frames, ignore_index=True)


def fetch_previous_runs(
    lat: float, lon: float, start: date, end: date, variables: list[str], model: str
) -> pd.DataFrame:
    """Hourly archived forecasts. Columns: ``<var>_previous_day<N>`` for N in 1..4."""
    cols = [f"{v}_previous_day{n}" for v in variables for n in PREVIOUS_DAYS]
    frames = []
    for a, b in _year_chunks(start, end):
        payload = _get(
            PREVIOUS_RUNS_URL,
            {
                "latitude": f"{lat}",
                "longitude": f"{lon}",
                "hourly": ",".join(cols),
                "start_date": a.isoformat(),
                "end_date": b.isoformat(),
                "timezone": "GMT",
                "models": model,
            },
        )
        frames.append(_to_frame(payload))
    return pd.concat(frames, ignore_index=True)


def weather_paths(raw_dir: Path, location_id: int) -> tuple[Path, Path]:
    """File names of the two weather files of one location."""
    return (
        raw_dir / f"weather_era5_{location_id}.csv",
        raw_dir / f"weather_forecast_{location_id}.csv",
    )


def save_weather(frame: pd.DataFrame, path: Path) -> None:
    """Write a weather frame as CSV with ISO timestamps (stable bytes for hashing)."""
    out = frame.copy()
    out["ts_utc"] = out["ts_utc"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False, lineterminator="\n")


def load_weather(path: Path) -> pd.DataFrame:
    """Read a weather CSV written by :func:`save_weather`, indexed by UTC hour."""
    frame = pd.read_csv(path)
    frame["ts_utc"] = pd.to_datetime(frame["ts_utc"], utc=True)
    return frame.set_index("ts_utc").sort_index().astype("float64")
