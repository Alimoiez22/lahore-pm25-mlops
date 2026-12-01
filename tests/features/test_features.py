"""Feature values checked by hand on small series, plus hashing and time conventions."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from pm25.config import Config
from pm25.data.load import StationData, local_day
from pm25.features.build import build, build_hourly, feature_hash, previous_day_for
from tests.conftest import tiny_station


def test_local_day_uses_end_of_hour_stamps() -> None:
    # 19:00 UTC = 00:00 local next day; that stamp closes the hour 23:00-24:00 of the
    # previous local day, so it belongs to the previous day.
    stamps = pd.DatetimeIndex(["2024-03-01T19:00:00Z", "2024-03-01T20:00:00Z"])
    days = local_day(stamps, 5)
    assert list(days.strftime("%Y-%m-%d")) == ["2024-03-01", "2024-03-02"]


def test_lags_and_rolling_statistics_by_hand(cfg: Config) -> None:
    values = [float(v) for v in range(400)]
    st = tiny_station(values)
    fr = build_hourly(st, cfg, 6, "pm_only").frame
    row = fr.iloc[300]
    assert row["pm_lag_0"] == 300
    assert row["pm_lag_1"] == 299
    assert row["pm_lag_24"] == 276
    assert row["pm_lag_168"] == 132
    assert row["pm_roll3_mean"] == pytest.approx(299.0)
    assert row["pm_roll24_min"] == 277
    assert row["pm_roll24_max"] == 300
    assert row["pm_roll24_mean"] == pytest.approx(np.mean(range(277, 301)))
    assert row["pm_diff_1"] == 1
    assert row["pm_diff_24"] == 24
    assert row["pm_n_valid_24"] == 24
    assert row["pm_hours_since_obs"] == 0
    assert row["y"] == 306
    assert row["target_time"] == fr.index[300] + pd.Timedelta(hours=6)


def test_missing_values_propagate_and_staleness_counts_hours(cfg: Config) -> None:
    values = [10.0] * 300
    for i in range(200, 205):
        values[i] = float("nan")
    st = tiny_station(values)
    fr = build_hourly(st, cfg, 1, "pm_only").frame
    assert np.isnan(fr.iloc[204]["pm_lag_0"])
    assert fr.iloc[204]["pm_hours_since_obs"] == 5
    assert fr.iloc[204]["pm_n_valid_24"] == 19
    assert not fr.iloc[204]["eligible"]
    assert fr.iloc[205]["pm_hours_since_obs"] == 0
    # A 3-hour window with only 1 of 3 values present is below the 50% rule.
    assert np.isnan(fr.iloc[205]["pm_roll3_mean"])
    assert fr.iloc[206]["pm_roll3_mean"] == 10.0


def test_latency_shifts_every_pm_feature(cfg: Config) -> None:
    st = tiny_station([float(v) for v in range(400)])
    fr = build_hourly(st, cfg, 6, "pm_only", latency_h=72).frame
    row = fr.iloc[300]
    assert row["pm_lag_0"] == 228
    assert row["b1_persistence"] == 228
    assert row["pm_hours_since_obs"] == 72
    # newest value at the target's hour of day that is at least 72 h old at t0
    assert row["b2_same_hour_yesterday"] == 306 - 96
    assert row["y"] == 306


def test_calendar_describes_the_target_time_in_local_time(cfg: Config) -> None:
    st = tiny_station([1.0] * 100, start="2024-01-01T00:00:00Z")
    fr = build_hourly(st, cfg, 24, "pm_only").frame
    # Row 1 is 01:00 UTC = 06:00 local on Monday 1 January; the target is Tuesday 06:00.
    row = fr.iloc[1]
    assert row["is_issue_time"]
    assert row["local_hour"] == 6
    assert row["cal_target_dow"] == 1
    assert row["cal_target_weekend"] == 0
    assert row["cal_target_hour_sin"] == pytest.approx(np.sin(2 * np.pi * 6 / 24))


def test_previous_day_rule() -> None:
    assert [previous_day_for(h) for h in (1, 6, 12, 23, 24, 47, 48, 72)] == [1, 1, 1, 1, 2, 2, 3, 4]


def test_weather_value_is_aligned_to_the_target_time(cfg: Config, station: StationData) -> None:
    assert station.forecast is not None
    t0 = pd.Timestamp("2024-02-10T13:00:00Z")
    for h in (6, 24, 72):
        fr = build(station, cfg, f"h{h}", "wx_fc").frame
        n = previous_day_for(h)
        expected = station.forecast.loc[
            t0 + pd.Timedelta(hours=h), f"temperature_2m_previous_day{n}"
        ]
        assert fr.loc[t0, "wx_temperature_2m"] == pytest.approx(expected)
    assert station.era5 is not None
    oracle = build(station, cfg, "h24", "wx_oracle_blh").frame
    assert oracle.loc[t0, "oracle_boundary_layer_height"] == pytest.approx(
        station.era5.loc[t0 + pd.Timedelta(hours=24), "boundary_layer_height"]
    )


def test_wind_components(cfg: Config, station: StationData) -> None:
    fr = build(station, cfg, "h24", "wx_fc").frame.dropna(subset=["wx_wind_u", "wx_wind_v"])
    speed = np.hypot(fr["wx_wind_u"], fr["wx_wind_v"])
    assert np.allclose(speed, fr["wx_wind_speed_10m"], atol=1e-6)


def test_daily_target_is_the_published_mean_of_the_next_local_day(
    cfg: Config, station: StationData
) -> None:
    fr = build(station, cfg, "nextday", "wx_fc").frame
    t0 = pd.Timestamp("2024-02-10T13:00:00Z")  # 18:00 local on 10 February
    assert fr.loc[t0, "is_issue_time"]
    assert fr.loc[t0, "y"] == pytest.approx(station.daily.loc["2024-02-11", "daily_mean"])
    assert fr.loc[t0, "target_time"] == pd.Timestamp("2024-02-11T19:00:00Z")
    assert fr.loc[t0, "b2_same_hour_yesterday"] == pytest.approx(
        station.daily.loc["2024-02-09", "daily_mean"]
    )
    pm = station.hourly["pm25"]
    last24 = pm.loc[t0 - pd.Timedelta(hours=23) : t0]
    assert fr.loc[t0, "b1_persistence"] == pytest.approx(last24.mean())


def test_feature_hash_changes_with_config_data_and_target(
    cfg: Config, station: StationData
) -> None:
    base = feature_hash(cfg, station, "h24", "wx_fc")
    assert base == feature_hash(cfg, station, "h24", "wx_fc")
    assert base != feature_hash(cfg, station, "h48", "wx_fc")
    assert base != feature_hash(cfg, station, "h24", "pm_only")
    assert base != feature_hash(cfg, replace(station, data_hash="other"), "h24", "wx_fc")
    late = cfg.model_copy(
        update={"features": cfg.features.model_copy(update={"obs_latency_h": 72})}
    )
    assert base != feature_hash(late, station, "h24", "wx_fc")


def test_unknown_target_is_rejected(cfg: Config, station: StationData) -> None:
    with pytest.raises(ValueError, match="unknown target"):
        build(station, cfg, "h5", "pm_only")
