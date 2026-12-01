"""Load the Sentinel-AQ export into an hourly panel with the publication status applied.

Time convention (same as Sentinel-AQ): an hourly stamp marks the END of the measured
hour, in UTC. The local calendar day of a reading is the date of (stamp - 1 hour) in the
station's time zone. Hours that belong to a day whose publication status is not usable
(partial, blocked) are masked: they are never used as a target, a lag or a baseline.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from pm25.config import Config
from pm25.data.weather import load_weather, weather_paths
from pm25.meta import sha256_file

FACT = "sentinel_fact_hourly.csv"
STATUS = "sentinel_publication_status.csv"
MART = "sentinel_mart_daily.csv"
HOUR = pd.Timedelta(hours=1)


@dataclass(frozen=True)
class StationData:
    """Everything known about one station, on a gap-free hourly UTC grid."""

    location_id: int
    hourly: pd.DataFrame  # index ts_utc; columns pm25 (masked), pm25_raw, status
    daily: pd.DataFrame  # index local_date (midnight, naive); daily_mean, status
    era5: pd.DataFrame | None  # index ts_utc; one column per variable
    forecast: pd.DataFrame | None  # index ts_utc; <var>_previous_dayN columns
    data_hash: str  # hash of the input files this station was built from


def local_day(ts_utc: pd.DatetimeIndex, utc_offset_hours: int) -> pd.DatetimeIndex:
    """Local calendar day (naive midnight) of end-of-hour UTC stamps."""
    shifted = ts_utc + pd.Timedelta(hours=utc_offset_hours) - HOUR
    return pd.DatetimeIndex(shifted.tz_localize(None).normalize())


def _hash_files(paths: list[Path]) -> str:
    h = hashlib.sha256()
    for p in paths:
        h.update(p.name.encode())
        h.update(sha256_file(p).encode())
    return h.hexdigest()[:16]


def load_station(data_dir: Path, location_id: int, cfg: Config) -> StationData:
    """Build the masked hourly panel, the daily table and the weather of one station."""
    offset = cfg.locations.utc_offset_hours
    fact = pd.read_csv(data_dir / FACT, usecols=["ts_utc", "location_id", "parameter", "value"])
    fact = fact[(fact["location_id"] == location_id) & (fact["parameter"] == "pm25")]
    if fact.empty:
        raise ValueError(f"no pm25 rows for location {location_id} in {data_dir}")
    ts = pd.to_datetime(fact["ts_utc"], utc=True)
    # Several sensors of one location are averaged per hour first, as in the daily mart.
    series = fact["value"].astype("float64").groupby(ts.to_numpy()).mean()
    series.index = pd.DatetimeIndex(series.index, tz="UTC")
    grid = pd.date_range(series.index.min(), series.index.max(), freq="h", name="ts_utc")
    raw = series.reindex(grid)

    status = pd.read_csv(data_dir / STATUS)
    status = status[(status["location_id"] == location_id) & (status["parameter"] == "pm25")]
    status_by_day = pd.Series(
        status["status"].astype(object).to_numpy(),
        index=pd.to_datetime(status["local_date"]),
    )
    days = local_day(grid, offset)
    hour_status = status_by_day.reindex(days).to_numpy()
    usable = np.isin(hour_status, cfg.locations.usable_statuses)
    hourly = pd.DataFrame(
        {
            "pm25": raw.where(usable),
            "pm25_raw": raw,
            "status": pd.Series(hour_status, index=grid).fillna("none"),
        },
        index=grid,
    )

    mart = pd.read_csv(data_dir / MART)
    mart = mart[(mart["location_id"] == location_id) & (mart["parameter"] == "pm25")]
    daily = pd.DataFrame(
        {
            "daily_mean": mart["daily_mean"].astype("float64").to_numpy(),
            "status": mart["publication_status"].astype(object).to_numpy(),
        },
        index=pd.DatetimeIndex(pd.to_datetime(mart["local_date"]), name="local_date"),
    ).sort_index()
    daily.loc[~daily["status"].isin(cfg.locations.usable_statuses), "daily_mean"] = np.nan

    era5_path, fc_path = weather_paths(data_dir, location_id)
    used = [data_dir / FACT, data_dir / STATUS, data_dir / MART]
    era5 = forecast = None
    if era5_path.exists():
        era5 = load_weather(era5_path)
        used.append(era5_path)
    if fc_path.exists():
        forecast = load_weather(fc_path)
        used.append(fc_path)
    return StationData(location_id, hourly, daily, era5, forecast, _hash_files(used))


def truncate(station: StationData, last_ts: pd.Timestamp, utc_offset_hours: int) -> StationData:
    """Copy of the station with PM observations after ``last_ts`` removed.

    Used by the replay and by tests to make sure nothing later can be read. A daily mean
    is kept only if its local day has ended by ``last_ts``. Weather is kept: which
    weather values may be read is decided by the feature builder.
    """
    hourly = station.hourly.loc[:last_ts]
    day_end_utc = (
        pd.DatetimeIndex(station.daily.index).tz_localize("UTC")
        + pd.Timedelta(days=1)
        - pd.Timedelta(hours=utc_offset_hours)
    )
    daily = station.daily[day_end_utc <= last_ts]
    return StationData(
        station.location_id, hourly, daily, station.era5, station.forecast, station.data_hash
    )
