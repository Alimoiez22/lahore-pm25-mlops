"""Coverage report: how much usable data each station has, by status and by month."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pm25.config import Config
from pm25.data.load import StationData, local_day


def status_counts(station: StationData) -> pd.DataFrame:
    """Number of location-days per publication status, with first and last date."""
    daily = station.daily
    rows = []
    for status, part in daily.groupby("status"):
        rows.append(
            {
                "location_id": station.location_id,
                "status": status,
                "days": len(part),
                "first_date": part.index.min().date().isoformat(),
                "last_date": part.index.max().date().isoformat(),
            }
        )
    return pd.DataFrame(rows)


def hourly_summary(station: StationData) -> dict[str, object]:
    """Hours on the grid, hours observed, hours usable after the status mask."""
    h = station.hourly
    flagged_out = int(h["pm25_raw"].notna().sum() - h["pm25"].notna().sum())
    return {
        "location_id": station.location_id,
        "first_hour_utc": h.index.min().strftime("%Y-%m-%dT%H:%MZ"),
        "last_hour_utc": h.index.max().strftime("%Y-%m-%dT%H:%MZ"),
        "hours_on_grid": len(h),
        "hours_observed": int(h["pm25_raw"].notna().sum()),
        "hours_usable": int(h["pm25"].notna().sum()),
        "hours_masked_by_status": flagged_out,
        "usable_share_of_grid": round(float(h["pm25"].notna().mean()), 4),
        "pm25_usable_mean": round(float(h["pm25"].mean()), 2),
        "pm25_usable_median": round(float(h["pm25"].median()), 2),
        "pm25_usable_p95": round(float(h["pm25"].quantile(0.95)), 2),
        "pm25_usable_max": round(float(h["pm25"].max()), 2),
    }


def monthly_coverage(station: StationData, cfg: Config) -> pd.DataFrame:
    """Per local month: usable hours, share of the month, complete days, mean PM2.5."""
    h = station.hourly
    days = local_day(pd.DatetimeIndex(h.index), cfg.locations.utc_offset_hours)
    month = days.to_period("M")
    frame = pd.DataFrame({"month": month.astype(str), "pm25": h["pm25"].to_numpy()})
    grouped = frame.groupby("month")["pm25"]
    out = pd.DataFrame(
        {
            "hours_in_grid": grouped.size(),
            "hours_usable": grouped.count(),
            "pm25_mean": grouped.mean().round(2),
        }
    )
    out["usable_share"] = (out["hours_usable"] / out["hours_in_grid"]).round(3)
    daily = station.daily
    complete = (
        daily["daily_mean"]
        .notna()
        .groupby(pd.DatetimeIndex(daily.index).to_period("M").astype(str))
        .sum()
    )
    out["complete_days"] = complete.reindex(out.index).fillna(0).astype(int)
    out.insert(0, "location_id", station.location_id)
    out.loc[out["hours_usable"] == 0, "pm25_mean"] = np.nan
    return out.reset_index()
