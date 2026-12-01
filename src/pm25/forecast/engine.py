"""Make one forecast for one issue time, with the Sentinel-AQ publication rule.

Rule (DECISIONS D10):
* ``ok``        the observation at the issue time is usable (its day is published as
                complete or revised).
* ``degraded``  no usable observation at the issue time (for example its day is
                partial or blocked), but at least one usable observation in the last
                24 hours. A forecast is returned from the older values and marked.
* ``withheld``  no usable observation in the last 24 hours. No number is returned.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from pm25.config import Config
from pm25.data.load import StationData, truncate
from pm25.features.build import build
from pm25.train.bundle import ForecastBundle

HISTORY_DAYS = 10  # enough for the longest lag and rolling window (168 h)


@dataclass(frozen=True)
class Forecast:
    """One forecast, ready to be stored or returned by the API."""

    location_id: int
    target: str
    issue_time: pd.Timestamp
    target_time: pd.Timestamp
    status: str
    reason: str
    yhat: float | None
    q10: float | None
    q50: float | None
    q90: float | None
    input_day_status: str
    exceedance: list[dict[str, Any]]


def latest_issue_time(station: StationData, cfg: Config) -> pd.Timestamp:
    """Newest fixed issue time that is not after the last observation hour."""
    index = pd.DatetimeIndex(station.hourly.index)
    local_hour = (index + pd.Timedelta(hours=cfg.locations.utc_offset_hours)).hour
    candidates = index[np.isin(local_hour, cfg.features.issue_hours_local)]
    if len(candidates) == 0:
        raise ValueError("the data contains no issue time")
    return pd.Timestamp(candidates[-1])


def _exceedance(
    cfg: Config, yhat: float, q10: float | None, q90: float | None
) -> list[dict[str, Any]]:
    out = []
    for threshold in cfg.guidelines.analysis_thresholds_ugm3:
        if q10 is not None and q10 > threshold:
            label = "very likely above"
        elif q90 is not None and q90 < threshold:
            label = "very likely below"
        elif yhat > threshold:
            label = "likely above"
        else:
            label = "likely below"
        out.append(
            {
                "threshold_ugm3": threshold,
                "is_who_24h_guideline": threshold == cfg.guidelines.pm25_24h_guideline_ugm3,
                "assessment": label,
            }
        )
    return out


def make_forecast(
    bundle: ForecastBundle,
    station: StationData,
    cfg: Config,
    target: str,
    issue_time: pd.Timestamp,
) -> Forecast:
    """Forecast ``target`` from ``issue_time`` using only data up to the issue time."""
    if target not in bundle.models:
        raise KeyError(f"the model has no target {target!r}")
    hourly = station.hourly
    if issue_time not in hourly.index:
        raise ValueError("issue_time is outside the data or not on a full hour")
    past = truncate(station, issue_time, cfg.locations.utc_offset_hours)
    window_start = issue_time - pd.Timedelta(days=HISTORY_DAYS)
    past = type(past)(
        past.location_id,
        past.hourly.loc[window_start:],
        past.daily,
        past.era5,
        past.forecast,
        past.data_hash,
    )
    ff = build(past, cfg, target, bundle.feature_set)
    row = ff.frame.loc[[issue_time]]
    day_status = str(hourly.loc[issue_time, "status"])
    target_time = pd.Timestamp(row["target_time"].iloc[0])
    n_recent = float(row["pm_n_valid_24"].iloc[0])

    def result(status: str, reason: str, values: pd.DataFrame | None) -> Forecast:
        yhat = q10 = q50 = q90 = None
        exceedance: list[dict[str, Any]] = []
        if values is not None:
            yhat = float(values["yhat"].iloc[0])
            q10 = float(values["q10"].iloc[0]) if "q10" in values else None
            q50 = float(values["q50"].iloc[0]) if "q50" in values else None
            q90 = float(values["q90"].iloc[0]) if "q90" in values else None
            if target == cfg.features.daily_target:
                exceedance = _exceedance(cfg, yhat, q10, q90)
        return Forecast(
            bundle.location_id,
            target,
            issue_time,
            target_time,
            status,
            reason,
            yhat,
            q10,
            q50,
            q90,
            day_status,
            exceedance,
        )

    if n_recent < 1:
        return result(
            "withheld",
            f"no usable observation in the 24 h before the issue time "
            f"(publication status of the input day: {day_status})",
            None,
        )
    values = bundle.predict_rows(target, row)
    if not bool(row["eligible"].iloc[0]):
        return result(
            "degraded",
            f"no usable observation at the issue time (publication status of the input "
            f"day: {day_status}); forecast made from {int(n_recent)} older hourly values",
            values,
        )
    return result("ok", "inputs published as complete", values)
