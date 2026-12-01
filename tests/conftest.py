"""Shared test fixtures. Everything runs on the synthetic fixture in data/fixtures."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pm25.config import Config, load_config
from pm25.data.load import StationData, load_station
from pm25.evaluate.splits import end_exclusive, ts
from pm25.settings import FIXTURE_DIR, Settings
from pm25.train.bundle import ForecastBundle, fit_bundle
from pm25.train.lgbm import ModelParams

LOCATION = 9001
SMALL = ModelParams(
    "none",
    25,
    {
        "num_leaves": 7,
        "learning_rate": 0.1,
        "min_child_samples": 20,
        "verbose": -1,
        "num_threads": 1,
    },
)


@pytest.fixture(scope="session")
def cfg() -> Config:
    return load_config(FIXTURE_DIR / "config")


@pytest.fixture(scope="session")
def station(cfg: Config) -> StationData:
    return load_station(FIXTURE_DIR, LOCATION, cfg)


@pytest.fixture(scope="session")
def small_params(cfg: Config) -> dict[str, ModelParams]:
    return {t: SMALL for t in cfg.features.targets}


@pytest.fixture(scope="session")
def bundle(
    cfg: Config, station: StationData, small_params: dict[str, ModelParams]
) -> ForecastBundle:
    """A small but complete bundle trained on the fixture's development period."""
    split = cfg.train.splits[str(LOCATION)]
    return fit_bundle(
        station,
        cfg,
        cfg.features.main_feature_set,
        ts(split.dev_start),
        end_exclusive(split.dev_end),
        small_params,
    )


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Settings whose runtime directory (MLflow store, tables, logs) is temporary."""
    runtime = tmp_path / "runtime"
    return Settings(
        config_dir=FIXTURE_DIR / "config",
        data_dir=FIXTURE_DIR,
        results_dir=tmp_path / "results",
        runtime_dir=runtime,
        tracking_uri="sqlite:///" + (runtime / "mlflow.db").as_posix(),
    )


def tiny_station(values: list[float], start: str = "2024-01-01T00:00:00Z") -> StationData:
    """A station with a hand-written hourly series, every day 'complete', no weather."""
    index = pd.date_range(start, periods=len(values), freq="h", name="ts_utc")
    arr = np.asarray(values, dtype="float64")
    hourly = pd.DataFrame({"pm25": arr, "pm25_raw": arr, "status": "complete"}, index=index)
    days = pd.date_range(
        index[0].tz_localize(None).normalize() - pd.Timedelta(days=1),
        periods=len(values) // 24 + 3,
        freq="D",
        name="local_date",
    )
    daily = pd.DataFrame({"daily_mean": np.nan, "status": "complete"}, index=days)
    return StationData(1, hourly, daily, None, None, "tiny")


def frames_equal(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    """Equality that treats NaN == NaN and tolerates float noise."""
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return False
    return bool(
        np.allclose(
            a.to_numpy(dtype="float64"),
            b.to_numpy(dtype="float64"),
            rtol=1e-9,
            atol=1e-9,
            equal_nan=True,
        )
    )
