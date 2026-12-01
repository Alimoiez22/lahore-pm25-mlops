"""API contract tests: status codes, response fields, validation, publication rule."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from pm25.config import Config
from pm25.data.load import StationData
from pm25.features.build import build
from pm25.forecast import store
from pm25.forecast.batch import issue_times_of, run_batch
from pm25.forecast.engine import latest_issue_time, make_forecast
from pm25.serve.app import AppState, Served, create_app
from pm25.settings import Settings
from pm25.train.bundle import ForecastBundle
from tests.conftest import LOCATION

ISSUE = "2024-02-10T13:00:00Z"
FORECAST_FIELDS = {
    "location_id",
    "horizon",
    "issue_time",
    "target_time",
    "status",
    "reason",
    "unit",
    "forecast",
    "q10",
    "q50",
    "q90",
    "input_day_publication_status",
    "exceedance",
    "model_name",
    "model_version",
}


@pytest.fixture
def client(
    cfg: Config, station: StationData, bundle: ForecastBundle, settings: Settings
) -> Iterator[TestClient]:
    state = AppState(cfg, settings, {LOCATION: Served(bundle, "7", "champion", station)})
    with TestClient(create_app(state)) as test_client:
        yield test_client


def test_health(client: TestClient) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "models_loaded": 1, "locations": [LOCATION]}


def test_health_without_model(cfg: Config, settings: Settings) -> None:
    with TestClient(create_app(AppState(cfg, settings, {}))) as c:
        assert c.get("/health").json()["status"] == "no model"
        assert (
            c.get("/forecast", params={"location_id": LOCATION, "horizon": "h24"}).status_code
            == 503
        )


def test_model_info(client: TestClient, cfg: Config) -> None:
    r = client.get("/model-info", params={"location_id": LOCATION})
    assert r.status_code == 200
    body = r.json()
    assert body["model_name"] == f"pm25-lahore-{LOCATION}"
    assert body["model_version"] == "7"
    assert body["alias"] == "champion"
    assert body["targets"] == cfg.features.targets
    assert body["weather_inputs"] == "forecast"
    assert set(body["feature_hashes"]) == set(cfg.features.targets)


@pytest.mark.parametrize("horizon", ["h1", "h6", "h12", "h24", "h48", "h72", "nextday"])
def test_forecast_contract(client: TestClient, horizon: str) -> None:
    r = client.get(
        "/forecast", params={"location_id": LOCATION, "horizon": horizon, "issue_time": ISSUE}
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert set(body) == FORECAST_FIELDS
    assert body["status"] == "ok"
    assert body["unit"] == "µg/m³"
    assert body["forecast"] >= 0
    assert body["q10"] <= body["q50"] <= body["q90"]
    assert pd.Timestamp(body["target_time"]) > pd.Timestamp(body["issue_time"])
    if horizon == "nextday":
        assert [e["threshold_ugm3"] for e in body["exceedance"]] == [15.0, 75.0, 150.0]
        assert body["exceedance"][0]["is_who_24h_guideline"] is True
    else:
        hours = (
            pd.Timestamp(body["target_time"]) - pd.Timestamp(body["issue_time"])
        ).total_seconds() / 3600
        assert hours == int(horizon[1:])
        assert body["exceedance"] == []


def test_default_issue_time_is_the_newest_fixed_issue_time(
    client: TestClient, cfg: Config, station: StationData
) -> None:
    r = client.get("/forecast", params={"location_id": LOCATION, "horizon": "h24"})
    assert r.status_code == 200
    assert pd.Timestamp(r.json()["issue_time"]) == latest_issue_time(station, cfg)


@pytest.mark.parametrize(
    ("params", "code"),
    [
        ({"location_id": LOCATION, "horizon": "h5", "issue_time": ISSUE}, 422),
        ({"location_id": LOCATION, "horizon": "tomorrow"}, 422),
        ({"location_id": LOCATION}, 422),
        ({"horizon": "h24"}, 422),
        ({"location_id": -1, "horizon": "h24"}, 422),
        ({"location_id": 123456, "horizon": "h24"}, 404),
        ({"location_id": LOCATION, "horizon": "h24", "issue_time": "2024-02-10T13:30:00Z"}, 422),
        ({"location_id": LOCATION, "horizon": "h24", "issue_time": "2031-01-01T00:00:00Z"}, 422),
        ({"location_id": LOCATION, "horizon": "h24", "issue_time": "not a time"}, 422),
    ],
)
def test_invalid_requests_are_rejected(
    client: TestClient, params: dict[str, object], code: int
) -> None:
    r = client.get("/forecast", params=params)  # type: ignore[arg-type]
    assert r.status_code == code
    assert "detail" in r.json()


def test_forecasts_are_stored(client: TestClient, settings: Settings) -> None:
    for horizon in ("h24", "nextday"):
        client.get(
            "/forecast", params={"location_id": LOCATION, "horizon": horizon, "issue_time": ISSUE}
        )
    table = store.read(settings.forecast_db, LOCATION)
    assert len(table) == 2
    assert set(table["source"]) == {"api"}
    assert set(table["model_version"]) == {"7"}
    # Asking again replaces the row instead of adding a duplicate.
    client.get("/forecast", params={"location_id": LOCATION, "horizon": "h24", "issue_time": ISSUE})
    assert len(store.read(settings.forecast_db, LOCATION)) == 2


def test_openapi_lists_the_three_endpoints(client: TestClient) -> None:
    paths = client.get("/openapi.json").json()["paths"]
    assert {"/health", "/model-info", "/forecast"} <= set(paths)


def _find_issue(station: StationData, cfg: Config, want: str) -> pd.Timestamp:
    fr = build(station, cfg, "h24", "pm_only").frame
    recent = fr["pm_n_valid_24"]
    mask = ~fr["eligible"] & (recent >= 1) if want == "degraded" else recent < 1
    mask &= fr.index > pd.Timestamp("2023-04-01", tz="UTC")
    assert mask.any(), f"the fixture has no {want} case"
    return pd.Timestamp(fr.index[np.flatnonzero(mask.to_numpy())[0]])


def test_degraded_forecast_when_the_input_hour_is_not_published(
    client: TestClient, cfg: Config, station: StationData
) -> None:
    when = _find_issue(station, cfg, "degraded")
    r = client.get(
        "/forecast",
        params={"location_id": LOCATION, "horizon": "h24", "issue_time": when.isoformat()},
    )
    body = r.json()
    assert r.status_code == 200
    assert body["status"] == "degraded"
    assert body["forecast"] is not None
    assert "no usable observation at the issue time" in body["reason"]


def test_withheld_forecast_when_nothing_was_published_for_a_day(
    client: TestClient, cfg: Config, station: StationData
) -> None:
    when = _find_issue(station, cfg, "withheld")
    r = client.get(
        "/forecast",
        params={"location_id": LOCATION, "horizon": "h24", "issue_time": when.isoformat()},
    )
    body = r.json()
    assert r.status_code == 200
    assert body["status"] == "withheld"
    assert body["forecast"] is None and body["q10"] is None and body["q90"] is None
    assert body["input_day_publication_status"] in {"blocked", "partial", "none"}


def test_engine_matches_the_feature_table(
    cfg: Config, station: StationData, bundle: ForecastBundle
) -> None:
    """Serving builds features from 10 days of history; they must equal the full table."""
    when = pd.Timestamp(ISSUE)
    for target in ("h1", "h72", "nextday"):
        row = build(station, cfg, target, bundle.feature_set).frame.loc[[when]]
        expected = float(bundle.models[target].predict_point(row)[0])
        got = make_forecast(bundle, station, cfg, target, when)
        assert got.yhat == pytest.approx(expected)


def test_batch_job_writes_every_target_once(
    cfg: Config, station: StationData, bundle: ForecastBundle, settings: Settings
) -> None:
    day = pd.Timestamp("2024-02-10").date()
    plan = issue_times_of(day, cfg)
    assert [t.hour for t, _ in plan] == [1, 13]  # 06:00 and 18:00 local, in UTC
    assert "nextday" in plan[1][1] and "nextday" not in plan[0][1]
    made = run_batch(bundle, "pm25-lahore-9001", "7", station, cfg, settings.forecast_db, day)
    assert len(made) == 6 + 7
    run_batch(bundle, "pm25-lahore-9001", "7", station, cfg, settings.forecast_db, day)
    table = store.read(settings.forecast_db)
    assert len(table) == 13
    assert set(table["source"]) == {"batch"}
