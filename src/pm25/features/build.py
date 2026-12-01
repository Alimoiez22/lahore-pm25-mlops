"""Feature pipeline. One row per issue time t0 (every hour on the grid is a candidate).

The no-leakage rule, in one place:

* PM2.5: only observations stamped at or before ``t0 - latency`` are read.
* Calendar: describes the issue time and the target time. Known in advance.
* Forecast weather (feature set ``wx_fc``): for a horizon of h hours the value for the
  target time comes from the forecast made N*24 h before the target time, with
  ``N = floor(h/24) + 1``, so the forecast was made between 12 and 24 h before t0 for the
  configured horizons. Before the forecast archive starts, ERA5 stands in. Such rows
  are marked ``wx_is_standin`` and are refused by the evaluation code.
* Oracle weather (``oracle_*`` columns): ERA5 at the target time. This is future
  information. It exists only to measure an upper bound and is never served.

``tests/leakage`` checks these rules by changing "future" inputs and asserting that no
feature moves.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from pm25.config import Config, WeatherMode
from pm25.data.load import StationData, local_day

META_COLUMNS = [
    "y",
    "target_time",
    "is_issue_time",
    "eligible",
    "b1_persistence",
    "b2_same_hour_yesterday",
    "b2_same_hour_last_week",
    "wx_is_standin",
    "local_month",
    "local_hour",
]


@dataclass(frozen=True)
class FeatureFrame:
    """Features and bookkeeping columns for one station, target and feature set."""

    target: str
    feature_set: str
    frame: pd.DataFrame  # index: issue time (UTC)
    feature_names: list[str]


def previous_day_for(horizon_h: int) -> int:
    """Which archived forecast (N days before the valid time) a horizon may use."""
    return horizon_h // 24 + 1


def feature_hash(cfg: Config, station: StationData, target: str, feature_set: str) -> str:
    """Hash of everything that defines a feature table: config, data, target, set."""
    blob = json.dumps(
        {
            "features": cfg.features.model_dump(),
            "statuses": cfg.locations.usable_statuses,
            "data": station.data_hash,
            "target": target,
            "feature_set": feature_set,
        },
        sort_keys=True,
    ).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def _cyc(values: np.ndarray, period: float, name: str) -> dict[str, np.ndarray]:
    angle = 2 * np.pi * values / period
    return {f"{name}_sin": np.sin(angle), f"{name}_cos": np.cos(angle)}


def _pm_features(pm: pd.Series, cfg: Config, latency_h: int) -> pd.DataFrame:
    """Lags and rolling statistics of the series as known at each issue time."""
    f = cfg.features
    known = pm.shift(latency_h) if latency_h else pm  # known[t0] = pm[t0 - latency]
    cols: dict[str, pd.Series] = {}
    for k in f.pm_lags_h:
        cols[f"pm_lag_{k}"] = known.shift(k)
    for w in f.pm_windows_h:
        roll = known.rolling(w, min_periods=max(1, int(np.ceil(w * f.min_window_fraction))))
        cols[f"pm_roll{w}_mean"] = roll.mean()
        cols[f"pm_roll{w}_std"] = roll.std()
        cols[f"pm_roll{w}_min"] = roll.min()
        cols[f"pm_roll{w}_max"] = roll.max()
    cols["pm_diff_1"] = known - known.shift(1)
    cols["pm_diff_24"] = known - known.shift(24)
    cols["pm_n_valid_24"] = known.notna().astype("float64").rolling(24, min_periods=1).sum()
    # Hours since the newest usable observation (0 = observed at the issue time).
    idx = np.arange(len(known), dtype="float64")
    last_seen = pd.Series(np.where(known.notna().to_numpy(), idx, np.nan), index=known.index)
    stale = pd.Series(idx, index=known.index) - last_seen.ffill()
    cols["pm_hours_since_obs"] = (stale + latency_h).clip(upper=168.0)
    return pd.DataFrame(cols, index=pm.index)


def _calendar(index: pd.DatetimeIndex, target_local: pd.DatetimeIndex, offset: int) -> pd.DataFrame:
    issue_local = index + pd.Timedelta(hours=offset)
    cols: dict[str, np.ndarray] = {}
    cols.update(_cyc(issue_local.hour.to_numpy(dtype="float64"), 24, "cal_issue_hour"))
    cols.update(_cyc(target_local.hour.to_numpy(dtype="float64"), 24, "cal_target_hour"))
    cols.update(_cyc(target_local.dayofyear.to_numpy(dtype="float64"), 365.25, "cal_target_doy"))
    dow = target_local.dayofweek.to_numpy()
    cols["cal_target_dow"] = dow.astype("float64")
    cols["cal_target_weekend"] = (dow >= 5).astype("float64")
    return pd.DataFrame(cols, index=index)


def _wind_parts(prefix: str, speed: pd.Series, direction: pd.Series) -> dict[str, pd.Series]:
    rad = np.deg2rad(direction)
    return {f"{prefix}wind_u": -speed * np.sin(rad), f"{prefix}wind_v": -speed * np.cos(rad)}


def _weather_block(source: pd.DataFrame, variables: list[str], prefix: str) -> pd.DataFrame:
    """Per valid time: the variables, wind components and trailing 24 h aggregates."""
    cols: dict[str, pd.Series] = {}
    for var in variables:
        if var == "wind_direction_10m":
            continue
        cols[f"{prefix}{var}"] = source[var]
    if "wind_direction_10m" in variables and "wind_speed_10m" in variables:
        cols.update(_wind_parts(prefix, source["wind_speed_10m"], source["wind_direction_10m"]))
    for var in ("wind_speed_10m", "temperature_2m", "boundary_layer_height"):
        if var in variables:
            cols[f"{prefix}{var}_mean24"] = source[var].rolling(24, min_periods=12).mean()
    if "precipitation" in variables:
        cols[f"{prefix}precipitation_sum24"] = source["precipitation"].rolling(
            24, min_periods=12
        ).sum()
    return pd.DataFrame(cols)


def _forecast_source(
    station: StationData, cfg: Config, n_days: int, grid: pd.DatetimeIndex
) -> tuple[pd.DataFrame, pd.Series]:
    """Forecast made ``n_days`` before each valid time; ERA5 before the archive start."""
    wx = cfg.features.weather
    if station.era5 is None or station.forecast is None:
        raise ValueError("weather files are missing for this station")
    start = pd.Timestamp(wx.forecast_archive_start)
    fc = station.forecast.reindex(grid)
    era5 = station.era5.reindex(grid)
    standin = pd.Series(grid < start, index=grid)
    data = {}
    for var in wx.variables:
        real = fc[f"{var}_previous_day{n_days}"]
        data[var] = real.where(~standin, era5[var])
    return pd.DataFrame(data, index=grid), standin


def _weather_features(
    station: StationData,
    cfg: Config,
    mode: WeatherMode,
    n_days: int,
    grid: pd.DatetimeIndex,
) -> tuple[pd.DataFrame, pd.Series]:
    """Weather block per VALID time on ``grid`` plus the stand-in marker."""
    wx = cfg.features.weather
    never = pd.Series(False, index=grid)
    if mode == "none":
        return pd.DataFrame(index=grid), never
    if mode == "forecast":
        source, standin = _forecast_source(station, cfg, n_days, grid)
        return _weather_block(source, wx.variables, "wx_"), standin
    if station.era5 is None:
        raise ValueError("ERA5 file is missing for this station")
    variables = list(wx.variables)
    if mode == "oracle_blh":
        variables += wx.oracle_extra_variables
    return _weather_block(station.era5.reindex(grid), variables, "oracle_"), never


def _extended_grid(index: pd.DatetimeIndex, hours_ahead: int) -> pd.DatetimeIndex:
    return pd.date_range(index[0], index[-1] + pd.Timedelta(hours=hours_ahead), freq="h")


def _seasonal_naive(pm: pd.Series, horizon_h: int, season_h: int, latency_h: int) -> pd.Series:
    """Newest observation at the target's hour (of day or week) that is known at t0."""
    back = season_h * int(np.ceil((horizon_h + latency_h) / season_h)) - horizon_h
    return pm.shift(back)


def build_hourly(
    station: StationData,
    cfg: Config,
    horizon_h: int,
    feature_set: str,
    latency_h: int | None = None,
) -> FeatureFrame:
    """Feature table for the hourly target ``pm25[t0 + horizon_h]``."""
    f = cfg.features
    lat = f.obs_latency_h if latency_h is None else latency_h
    offset = cfg.locations.utc_offset_hours
    pm = station.hourly["pm25"]
    index = pd.DatetimeIndex(pm.index)
    target_time = index + pd.Timedelta(hours=horizon_h)
    target_local = target_time + pd.Timedelta(hours=offset)

    feats = [_pm_features(pm, cfg, lat), _calendar(index, target_local, offset)]
    mode = f.feature_sets[feature_set].weather
    grid = _extended_grid(index, horizon_h)
    block, standin = _weather_features(station, cfg, mode, previous_day_for(horizon_h), grid)
    # Value for valid time t0 + h, placed on row t0.
    shifted = block.shift(-horizon_h).reindex(index)
    feats.append(shifted)
    features = pd.concat(feats, axis=1)

    meta = pd.DataFrame(index=index)
    meta["y"] = pm.shift(-horizon_h)
    meta["target_time"] = target_time
    local_hour = (index + pd.Timedelta(hours=offset)).hour
    meta["is_issue_time"] = np.isin(local_hour, f.issue_hours_local)
    known = pm.shift(lat) if lat else pm
    meta["eligible"] = known.notna()
    meta["b1_persistence"] = known
    meta["b2_same_hour_yesterday"] = _seasonal_naive(pm, horizon_h, 24, lat)
    meta["b2_same_hour_last_week"] = _seasonal_naive(pm, horizon_h, 168, lat)
    # A row is a stand-in row if any hour of its trailing 24 h weather window is.
    standin_any = standin.astype("float64").rolling(24, min_periods=1).max()
    meta["wx_is_standin"] = standin_any.shift(-horizon_h).reindex(index).fillna(0.0) > 0
    meta["local_month"] = target_local.month
    meta["local_hour"] = target_local.hour
    names = list(features.columns)
    return FeatureFrame(f"h{horizon_h}", feature_set, pd.concat([features, meta], axis=1), names)


def _daily_weather(block: pd.DataFrame, offset: int) -> pd.DataFrame:
    """Mean of each weather feature over the hours of a local day (end-of-hour stamps)."""
    keep = [c for c in block.columns if not c.endswith(("_mean24", "_sum24"))]
    days = local_day(pd.DatetimeIndex(block.index), offset)
    agg = block[keep].groupby(days).mean()
    counts = block[keep].groupby(days).count()
    agg = agg.where(counts >= 18)
    precip = [c for c in keep if c.endswith("precipitation")]
    for c in precip:
        agg[c] = block[c].groupby(days).sum().where(counts[c] >= 18)
    agg.columns = pd.Index(
        [f"{c}_daysum" if c in precip else f"{c}_daymean" for c in agg.columns]
    )
    return agg


def build_daily(
    station: StationData,
    cfg: Config,
    feature_set: str,
    latency_h: int | None = None,
) -> FeatureFrame:
    """Feature table for the daily target: mean of the next local calendar day."""
    f = cfg.features
    lat = f.obs_latency_h if latency_h is None else latency_h
    offset = cfg.locations.utc_offset_hours
    pm = station.hourly["pm25"]
    index = pd.DatetimeIndex(pm.index)
    today = local_day(index, offset)
    target_day = today + pd.Timedelta(days=1)
    # The target day ends with the stamp of local midnight of the day after.
    target_end_utc = (target_day + pd.Timedelta(days=1)).tz_localize("UTC") - pd.Timedelta(
        hours=offset
    )
    noon_local = target_day + pd.Timedelta(hours=12)

    cal = _calendar(index, pd.DatetimeIndex(noon_local), offset).drop(
        columns=["cal_target_hour_sin", "cal_target_hour_cos"]
    )
    feats = [_pm_features(pm, cfg, lat), cal]
    mode = f.feature_sets[feature_set].weather
    grid = _extended_grid(index, 72)
    n_days = f.weather.daily_target_previous_day
    block, standin = _weather_features(station, cfg, mode, n_days, grid)
    if mode != "none":
        per_day = _daily_weather(block, offset)
        mapped = per_day.reindex(target_day)
        mapped.index = index
        feats.append(mapped)
    features = pd.concat(feats, axis=1)

    daily_mean = station.daily["daily_mean"]
    meta = pd.DataFrame(index=index)
    meta["y"] = daily_mean.reindex(target_day).to_numpy()
    meta["target_time"] = target_end_utc
    local_hour = (index + pd.Timedelta(hours=offset)).hour
    meta["is_issue_time"] = local_hour == f.daily_issue_hour_local
    known = pm.shift(lat) if lat else pm
    meta["eligible"] = known.notna()
    # B1: the newest 24-hour mean known at the issue time.
    meta["b1_persistence"] = known.rolling(24, min_periods=18).mean()
    # B2: the newest finished local day known at t0 (yesterday), and the same weekday
    # one week before the target day. With an observation latency the newest finished
    # day is older.
    back_days = 1 + int(np.ceil(lat / 24))
    newest_done = today - pd.Timedelta(days=back_days)
    meta["b2_same_hour_yesterday"] = daily_mean.reindex(newest_done).to_numpy()
    week_back = 7 * int(np.ceil((back_days + 1) / 7))
    meta["b2_same_hour_last_week"] = daily_mean.reindex(
        target_day - pd.Timedelta(days=week_back)
    ).to_numpy()
    standin_day = (
        standin.astype("float64")
        .groupby(local_day(pd.DatetimeIndex(standin.index), offset))
        .max()
    )
    meta["wx_is_standin"] = standin_day.reindex(target_day).fillna(0.0).to_numpy() > 0
    meta["local_month"] = target_day.month
    meta["local_hour"] = 0
    names = list(features.columns)
    return FeatureFrame(f.daily_target, feature_set, pd.concat([features, meta], axis=1), names)


def build(
    station: StationData,
    cfg: Config,
    target: str,
    feature_set: str,
    latency_h: int | None = None,
) -> FeatureFrame:
    """Feature table for any configured target name ('h24', 'nextday', ...)."""
    if target == cfg.features.daily_target:
        return build_daily(station, cfg, feature_set, latency_h)
    if not target.startswith("h") or int(target[1:]) not in cfg.features.horizons_h:
        raise ValueError(f"unknown target {target!r}")
    return build_hourly(station, cfg, int(target[1:]), feature_set, latency_h)


def training_rows(ff: FeatureFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Rows usable for fitting: eligible, labelled, target time inside [start, end)."""
    fr = ff.frame
    tt = fr["target_time"]
    mask = fr["eligible"] & fr["y"].notna() & (fr.index >= start) & (tt < end)
    return fr[mask.to_numpy()]


def evaluation_rows(
    ff: FeatureFrame, start: pd.Timestamp, end: pd.Timestamp, weather_mode: WeatherMode
) -> pd.DataFrame:
    """Rows scored in an evaluation: fixed issue times in [start, end), common support.

    Common support means the label and all three observation-based baselines exist, so
    every method is scored on exactly the same rows. Rows whose forecast weather is an
    ERA5 stand-in are refused for the forecast-weather feature set.
    """
    fr = ff.frame
    mask = (
        fr["is_issue_time"]
        & fr["eligible"]
        & fr["y"].notna()
        & fr["b1_persistence"].notna()
        & fr["b2_same_hour_yesterday"].notna()
        & fr["b2_same_hour_last_week"].notna()
        & (fr.index >= start)
        & (fr["target_time"] < end)
    )
    rows = fr[mask.to_numpy()]
    if weather_mode == "forecast" and bool(rows["wx_is_standin"].any()):
        raise ValueError(
            "evaluation rows would use ERA5 as a stand-in for forecasts; move the "
            "evaluation start after features.weather.forecast_archive_start"
        )
    return rows
