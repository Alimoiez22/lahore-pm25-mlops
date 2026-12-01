"""Daily batch job: forecast every target at the fixed issue times of one local day."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from pm25.config import Config
from pm25.data.load import StationData
from pm25.forecast import store
from pm25.forecast.engine import Forecast, make_forecast
from pm25.train.bundle import ForecastBundle


def issue_times_of(day: date, cfg: Config) -> list[tuple[pd.Timestamp, list[str]]]:
    """UTC issue times of a local day with the targets issued at each."""
    f = cfg.features
    offset = pd.Timedelta(hours=cfg.locations.utc_offset_hours)
    out = []
    for hour in sorted(set(f.issue_hours_local) | {f.daily_issue_hour_local}):
        local = pd.Timestamp(day) + pd.Timedelta(hours=hour)
        targets = [f"h{h}" for h in f.horizons_h] if hour in f.issue_hours_local else []
        if hour == f.daily_issue_hour_local:
            targets.append(f.daily_target)
        out.append(((local - offset).tz_localize("UTC"), targets))
    return out


def run_batch(
    bundle: ForecastBundle,
    model_name: str,
    model_version: str,
    station: StationData,
    cfg: Config,
    forecast_db: Path,
    day: date,
) -> list[Forecast]:
    """Make and store the forecasts of one local day. Safe to rerun."""
    made: list[Forecast] = []
    for issue_time, targets in issue_times_of(day, cfg):
        if issue_time not in station.hourly.index:
            continue
        for target in targets:
            made.append(make_forecast(bundle, station, cfg, target, issue_time))
    if made:
        store.write(forecast_db, made, "batch", model_name, model_version, bundle.feature_set)
    return made
