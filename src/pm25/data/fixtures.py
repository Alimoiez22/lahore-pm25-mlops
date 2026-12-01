"""Synthetic fixture with the same files and columns as the real export.

Everything here is made up with a fixed seed. It exists so that tests, CI and
``make demo`` run without the real data. No number computed from the fixture is ever
reported as a result.

The synthetic station has a yearly cycle (high in winter), a daily cycle, an effect of
wind speed, autocorrelated noise, missing hours, a few partial days and one blocked day.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from pm25.data.load import FACT, MART, STATUS, local_day
from pm25.data.weather import PREVIOUS_DAYS, save_weather, weather_paths

LOCATION_ID = 9001
SENSOR_ID = 90010
UTC_OFFSET = 5
START = "2023-03-01T00:00:00Z"
END = "2024-04-30T23:00:00Z"
FORECAST_START = "2023-11-01T00:00:00Z"
VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "precipitation",
    "surface_pressure",
    "wind_speed_10m",
    "wind_direction_10m",
]


def _ar1(rng: np.random.Generator, n: int, rho: float, sigma: float) -> np.ndarray:
    noise = rng.normal(0, sigma, n)
    out = np.empty(n)
    out[0] = noise[0]
    for i in range(1, n):
        out[i] = rho * out[i - 1] + noise[i]
    return out


def _weather(rng: np.random.Generator, grid: pd.DatetimeIndex) -> pd.DataFrame:
    n = len(grid)
    doy = grid.day_of_year.to_numpy()
    hour = (grid.hour.to_numpy() + UTC_OFFSET) % 24
    temp = (
        24
        - 11 * np.cos(2 * np.pi * (doy - 15) / 365)
        + 5 * np.sin(2 * np.pi * (hour - 9) / 24)
        + _ar1(rng, n, 0.95, 0.6)
    )
    wind = np.clip(7 + 3 * np.sin(2 * np.pi * (hour - 8) / 24) + _ar1(rng, n, 0.9, 1.2), 0.3, None)
    rh = np.clip(60 - 1.5 * (temp - 24) + _ar1(rng, n, 0.9, 4), 8, 100)
    frame = pd.DataFrame(
        {
            "ts_utc": grid,
            "temperature_2m": temp,
            "relative_humidity_2m": rh,
            "dew_point_2m": temp - (100 - rh) / 5,
            "precipitation": np.where(rng.random(n) < 0.02, rng.gamma(1.5, 1.5, n), 0.0),
            "surface_pressure": 985
            + 6 * np.cos(2 * np.pi * (doy - 15) / 365)
            + _ar1(rng, n, 0.98, 0.3),
            "wind_speed_10m": wind,
            "wind_direction_10m": (200 + 60 * _ar1(rng, n, 0.97, 0.3)) % 360,
            "boundary_layer_height": np.clip(
                300 + 900 * np.clip(np.sin(2 * np.pi * (hour - 7) / 24), 0, None) + 40 * wind,
                30,
                None,
            ),
        }
    )
    numeric = [c for c in frame.columns if c != "ts_utc"]
    frame[numeric] = frame[numeric].round(1)
    return frame


def _pm25(rng: np.random.Generator, grid: pd.DatetimeIndex, wx: pd.DataFrame) -> np.ndarray:
    n = len(grid)
    doy = grid.day_of_year.to_numpy()
    hour = (grid.hour.to_numpy() + UTC_OFFSET) % 24
    season = 55 + 95 * np.cos(np.pi * (doy - 355) / 365) ** 2
    daily = 1 + 0.25 * np.cos(2 * np.pi * (hour - 23) / 24)
    wind = wx["wind_speed_10m"].to_numpy()
    level = season * daily * np.exp(-0.07 * (wind - 7)) * np.exp(_ar1(rng, n, 0.93, 0.09))
    return np.round(np.clip(level, 2, None), 1)


def make_fixture(out_dir: Path, seed: int = 4) -> None:
    """Write the synthetic fact, status, mart and weather files into ``out_dir``."""
    rng = np.random.default_rng(seed)
    grid = pd.date_range(START, END, freq="h")
    wx = _weather(rng, grid)
    pm = _pm25(rng, grid, wx)

    present = rng.random(len(grid)) > 0.02
    days = local_day(grid, UTC_OFFSET)
    unique_days = days.unique()
    for day in rng.choice(len(unique_days), size=12, replace=False):  # partial days
        in_day = np.flatnonzero(days == unique_days[day])
        present[rng.choice(in_day, size=min(len(in_day), 10), replace=False)] = False
    blocked_day = unique_days[200]

    fact = pd.DataFrame(
        {
            "sensor_id": SENSOR_ID,
            "ts_utc": grid.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "location_id": LOCATION_ID,
            "source_date": days.strftime("%Y-%m-%d"),
            "parameter": "pm25",
            "value": pm,
            "value_orig": pm,
            "unit_orig": "µg/m³",
            "flags": "",
            "batch_id": 1,
            "revision_no": 0,
        }
    )[present]

    hours = pd.Series(present.astype(int)).groupby(days.to_numpy()).sum()
    means = pd.Series(np.where(present, pm, np.nan)).groupby(days.to_numpy()).mean()
    labels = np.where(hours.to_numpy() >= 18, "complete", "partial").astype(object)
    labels[np.asarray(hours.index == blocked_day)] = "blocked"
    status = pd.Series(labels, index=hours.index)
    ok = status == "complete"
    out_dir.mkdir(parents=True, exist_ok=True)
    fact.to_csv(out_dir / FACT, index=False, lineterminator="\n")
    pd.DataFrame(
        {
            "location_id": LOCATION_ID,
            "local_date": pd.DatetimeIndex(hours.index).strftime("%Y-%m-%d"),
            "parameter": "pm25",
            "status": status.to_numpy(),
            "reason": [f"{h} of 24 hours" for h in hours.to_numpy()],
            "batch_id": 1,
            "revision_no": 0,
        }
    ).to_csv(out_dir / STATUS, index=False, lineterminator="\n")
    pd.DataFrame(
        {
            "location_id": LOCATION_ID,
            "local_date": pd.DatetimeIndex(hours.index).strftime("%Y-%m-%d"),
            "parameter": "pm25",
            "daily_mean": means.where(ok).round(4).to_numpy(),
            "hours_observed": hours.to_numpy(),
            "completeness_pct": (100 * hours / 24).round(2).to_numpy(),
            "exceeds_guideline": (means > 15).where(ok).map({True: "t", False: "f"}).to_numpy(),
            "guideline_value": 15,
            "publication_status": status.to_numpy(),
        }
    ).to_csv(out_dir / MART, index=False, lineterminator="\n")

    era5_path, fc_path = weather_paths(out_dir, LOCATION_ID)
    save_weather(wx, era5_path)
    fc_grid = grid[grid >= pd.Timestamp(FORECAST_START)]
    base = wx.set_index("ts_utc").loc[fc_grid]
    scale = {
        "temperature_2m": 0.8,
        "relative_humidity_2m": 5.0,
        "dew_point_2m": 0.8,
        "precipitation": 0.3,
        "surface_pressure": 0.5,
        "wind_speed_10m": 1.2,
        "wind_direction_10m": 20.0,
    }
    cols: dict[str, np.ndarray] = {}
    for var in VARIABLES:
        for n_days in PREVIOUS_DAYS:
            noisy = base[var].to_numpy() + rng.normal(0, scale[var] * np.sqrt(n_days), len(base))
            if var in ("precipitation", "wind_speed_10m"):
                noisy = np.clip(noisy, 0, None)
            if var == "wind_direction_10m":
                noisy = noisy % 360
            if var == "relative_humidity_2m":
                noisy = np.clip(noisy, 0, 100)
            cols[f"{var}_previous_day{n_days}"] = np.round(noisy, 1)
    forecast = pd.DataFrame(cols)
    forecast.insert(0, "ts_utc", fc_grid)
    save_weather(forecast, fc_path)
