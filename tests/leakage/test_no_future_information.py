"""Leakage tests: no feature and no baseline may depend on anything after the issue time.

Method: change the "future" inputs (observations after the issue time, observed weather,
forecasts that were made too late) and assert that nothing the model sees has moved.
Each test also has a counter-check where possible, to show that it can fail.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from pm25.baselines.models import Climatology
from pm25.config import Config
from pm25.data.load import StationData, truncate
from pm25.evaluate.splits import final_fold, rolling_folds, ts
from pm25.features.build import (
    build,
    evaluation_rows,
    previous_day_for,
    training_rows,
)
from tests.conftest import LOCATION, frames_equal

T0 = pd.Timestamp("2024-02-10T13:00:00Z")  # an 18:00 local issue time in the test period
BASELINES = ["b1_persistence", "b2_same_hour_yesterday", "b2_same_hour_last_week"]


def _scramble_future_pm(station: StationData, after: pd.Timestamp, offset: int) -> StationData:
    """Replace every observation after ``after`` and every daily mean not finished by then."""
    rng = np.random.default_rng(0)
    hourly = station.hourly.copy()
    future = hourly.index > after
    hourly.loc[future, "pm25"] = rng.uniform(500, 900, int(future.sum()))
    daily = station.daily.copy()
    day_end = pd.DatetimeIndex(daily.index).tz_localize("UTC") + pd.Timedelta(hours=24 - offset)
    unfinished = np.asarray(day_end > after)
    daily.loc[unfinished, "daily_mean"] = rng.uniform(500, 900, int(unfinished.sum()))
    return replace(station, hourly=hourly, daily=daily)


@pytest.mark.parametrize("feature_set", ["pm_only", "wx_fc"])
def test_features_do_not_change_when_future_observations_change(
    cfg: Config, station: StationData, feature_set: str
) -> None:
    changed = _scramble_future_pm(station, T0, cfg.locations.utc_offset_hours)
    for target in cfg.features.targets:
        a = build(station, cfg, target, feature_set)
        b = build(changed, cfg, target, feature_set)
        cols = a.feature_names + BASELINES
        assert frames_equal(a.frame.loc[:T0, cols], b.frame.loc[:T0, cols]), target
        # Counter-check: the label of the issue time itself DID change (it is the future).
        assert a.frame.loc[T0, "y"] != b.frame.loc[T0, "y"], target


def test_table_from_truncated_data_equals_table_from_full_data(
    cfg: Config, station: StationData
) -> None:
    """The replay builds features once from the full history; this is why that is safe."""
    past = truncate(station, T0, cfg.locations.utc_offset_hours)
    assert past.hourly.index.max() == T0
    for target in cfg.features.targets:
        full = build(station, cfg, target, "wx_fc")
        cut = build(past, cfg, target, "wx_fc")
        cols = full.feature_names + BASELINES
        assert frames_equal(full.frame.loc[:T0, cols], cut.frame.loc[:T0, cols]), target


def test_latency_hides_the_newest_observations(cfg: Config, station: StationData) -> None:
    latency = 72
    hidden_from = T0 - pd.Timedelta(hours=latency)
    changed = _scramble_future_pm(station, hidden_from, cfg.locations.utc_offset_hours)
    for target in cfg.features.targets:
        a = build(station, cfg, target, "pm_only", latency_h=latency)
        b = build(changed, cfg, target, "pm_only", latency_h=latency)
        cols = a.feature_names + BASELINES
        assert frames_equal(a.frame.loc[[T0], cols], b.frame.loc[[T0], cols]), target
    # Counter-check: without latency the same change is visible.
    a0 = build(station, cfg, "h24", "pm_only")
    b0 = build(changed, cfg, "h24", "pm_only")
    assert not frames_equal(
        a0.frame.loc[[T0], a0.feature_names], b0.frame.loc[[T0], a0.feature_names]
    )


def test_forecast_weather_never_reads_observed_weather(cfg: Config, station: StationData) -> None:
    """After the archive start, ERA5 (observed weather) must have no effect on wx_fc."""
    assert station.era5 is not None
    start = pd.Timestamp(cfg.features.weather.forecast_archive_start)
    era5 = station.era5.copy()
    era5.loc[era5.index >= start] = era5.loc[era5.index >= start] + 1000.0
    changed = replace(station, era5=era5)
    safe_from = start + pd.Timedelta(days=2)
    for target in cfg.features.targets:
        a = build(station, cfg, target, "wx_fc")
        b = build(changed, cfg, target, "wx_fc")
        rows = a.frame.index >= safe_from
        assert frames_equal(a.frame.loc[rows, a.feature_names], b.frame.loc[rows, a.feature_names])
        # Counter-check: the oracle set does read ERA5.
        ao = build(station, cfg, target, "wx_oracle")
        bo = build(changed, cfg, target, "wx_oracle")
        assert not frames_equal(
            ao.frame.loc[rows, ao.feature_names], bo.frame.loc[rows, ao.feature_names]
        )


@pytest.mark.parametrize("horizon", [1, 6, 12, 24, 48, 72])
def test_only_forecasts_made_before_the_issue_time_are_read(
    cfg: Config, station: StationData, horizon: int
) -> None:
    assert station.forecast is not None
    needed = previous_day_for(horizon)
    # The forecast was made 24*N hours before the valid time, i.e. this long before t0:
    assert 24 * needed - horizon > 0
    base = build(station, cfg, f"h{horizon}", "wx_fc")
    for n in (1, 2, 3, 4):
        fc = station.forecast.copy()
        cols = [c for c in fc.columns if c.endswith(f"_previous_day{n}")]
        fc[cols] = fc[cols] + 1000.0
        other = build(replace(station, forecast=fc), cfg, f"h{horizon}", "wx_fc")
        same = frames_equal(base.frame[base.feature_names], other.frame[base.feature_names])
        assert same == (n != needed), f"horizon {horizon}, previous_day{n}"


def test_daily_target_uses_a_forecast_older_than_any_issue_time(cfg: Config) -> None:
    # The latest valid time of the target day is 47 h after the earliest issue time of
    # that target day; the forecast used was made 24*N h before its valid time.
    assert 24 * cfg.features.weather.daily_target_previous_day - 47 > 0


def test_oracle_columns_exist_only_in_oracle_feature_sets(
    cfg: Config, station: StationData
) -> None:
    assert cfg.features.feature_sets[cfg.features.main_feature_set].weather == "forecast"
    for name, fs in cfg.features.feature_sets.items():
        names = build(station, cfg, "h24", name).feature_names
        has_oracle = any(c.startswith("oracle_") for c in names)
        assert has_oracle == fs.weather.startswith("oracle"), name
        if fs.weather == "forecast":
            assert any(c.startswith("wx_") for c in names)


def test_evaluation_refuses_rows_where_era5_stands_in_for_forecasts(
    cfg: Config, station: StationData
) -> None:
    ff = build(station, cfg, "h24", "wx_fc")
    before_archive = ts("2023-09-01")
    with pytest.raises(ValueError, match="stand-in"):
        evaluation_rows(ff, before_archive, ts("2023-10-01"), "forecast")
    fold = final_fold(cfg.train.splits[str(LOCATION)])
    rows = evaluation_rows(ff, fold.train_end, fold.valid_end, "forecast")
    assert len(rows) > 50
    assert not rows["wx_is_standin"].any()


def test_baselines_read_only_known_values(cfg: Config, station: StationData) -> None:
    pm = station.hourly["pm25"]
    for h in cfg.features.horizons_h:
        fr = build(station, cfg, f"h{h}", "pm_only").frame
        back_day = 24 * int(np.ceil(h / 24)) - h
        back_week = 168 - h
        assert back_day >= 0 and back_week >= 0
        expected = {
            "b1_persistence": pm.to_numpy(),
            "b2_same_hour_yesterday": pm.shift(back_day).to_numpy(),
            "b2_same_hour_last_week": pm.shift(back_week).to_numpy(),
        }
        for column, values in expected.items():
            assert np.array_equal(fr[column].to_numpy(), values, equal_nan=True), column
        assert fr["b1_persistence"].notna().sum() > 1000


def test_training_rows_never_overlap_the_validation_period(
    cfg: Config, station: StationData
) -> None:
    split = cfg.train.splits[str(LOCATION)]
    for fold in [*rolling_folds(split), final_fold(split)]:
        for target in cfg.features.targets:
            ff = build(station, cfg, target, "pm_only")
            train = training_rows(ff, fold.train_start, fold.train_end)
            valid = evaluation_rows(ff, fold.train_end, fold.valid_end, "none")
            assert (train["target_time"] < fold.train_end).all()
            assert (valid.index >= fold.train_end).all()
            assert train.index.max() < valid.index.min()


def test_climatology_is_fitted_on_training_rows_only(cfg: Config, station: StationData) -> None:
    fold = final_fold(cfg.train.splits[str(LOCATION)])
    ff = build(station, cfg, "h24", "pm_only")
    train = training_rows(ff, fold.train_start, fold.train_end)
    valid = evaluation_rows(ff, fold.train_end, fold.valid_end, "none")
    before = Climatology.fit(train).predict(valid)
    changed = _scramble_future_pm(station, fold.train_end, cfg.locations.utc_offset_hours)
    ff2 = build(changed, cfg, "h24", "pm_only")
    after = Climatology.fit(training_rows(ff2, fold.train_start, fold.train_end)).predict(valid)
    assert np.allclose(before, after)


def test_hours_of_unpublished_days_are_masked(cfg: Config, station: StationData) -> None:
    hourly = station.hourly
    bad = ~hourly["status"].isin(cfg.locations.usable_statuses)
    assert bad.sum() > 0, "the fixture must contain partial or blocked days"
    assert hourly.loc[bad, "pm25"].isna().all()
    assert hourly.loc[bad, "pm25_raw"].notna().any()
    assert (
        station.daily.loc[
            ~station.daily["status"].isin(cfg.locations.usable_statuses), "daily_mean"
        ]
        .isna()
        .all()
    )
