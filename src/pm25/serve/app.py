"""FastAPI service: /health, /model-info, /forecast.

The service answers from the champion bundle of each station and from the verified
hourly data. A forecast can be asked for any past issue time in the data ("what would
the model have said then"), which is how the demo and the tests use it; by default the
newest fixed issue time is used. Every answer is logged and stored in the forecasts
table.
"""

from __future__ import annotations

import json
import logging
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Annotated, Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request

from pm25.config import Config, load_config
from pm25.data.load import StationData, load_station
from pm25.forecast import store
from pm25.forecast.engine import latest_issue_time, make_forecast
from pm25.registry import mlflow_registry as reg
from pm25.serve.schemas import ForecastResponse, Health, ModelInfo, Problem
from pm25.settings import Settings
from pm25.train.bundle import ForecastBundle

LOG = logging.getLogger("pm25.serve")


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "time": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "level": record.levelname,
            "event": record.getMessage(),
        }
        payload.update(getattr(record, "fields", {}))
        return json.dumps(payload, default=str)


def configure_logging() -> None:
    """Structured JSON logs on stdout (idempotent)."""
    if LOG.handlers:
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(_JsonFormatter())
    LOG.addHandler(handler)
    LOG.setLevel(logging.INFO)
    LOG.propagate = False


@dataclass
class Served:
    """One station's model and data as held by the service."""

    bundle: ForecastBundle
    version: str
    alias: str
    station: StationData


@dataclass
class AppState:
    cfg: Config
    settings: Settings
    served: dict[int, Served]


def load_state(settings: Settings) -> AppState:
    """Load the champion of every configured station from the registry."""
    cfg = load_config(settings.config_dir)
    served: dict[int, Served] = {}
    for loc in cfg.locations.locations:
        try:
            bundle, version = reg.load_bundle(settings, loc.id, reg.CHAMPION)
        except Exception as exc:
            LOG.warning("no champion", extra={"fields": {"location_id": loc.id, "why": str(exc)}})
            continue
        station = load_station(settings.data_dir, loc.id, cfg)
        served[loc.id] = Served(bundle, version, reg.CHAMPION, station)
    return AppState(cfg, settings, served)


def create_app(state: AppState | None = None) -> FastAPI:
    """Build the app. Tests pass a ready state; production loads it at start-up."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging()
        app.state.pm25 = state if state is not None else load_state(Settings.from_env())
        LOG.info("startup", extra={"fields": {"locations": sorted(app.state.pm25.served)}})
        yield

    app = FastAPI(
        title="Lahore PM2.5 forecast service",
        version="0.1.0",
        description="Forecasts from the champion model on verified Sentinel-AQ data.",
        lifespan=lifespan,
    )

    def _state(request: Request) -> AppState:
        current: AppState = request.app.state.pm25
        return current

    def _served(request: Request, location_id: int) -> Served:
        current = _state(request)
        known = {loc.id for loc in current.cfg.locations.locations}
        if location_id not in known:
            raise HTTPException(404, f"unknown location_id {location_id}")
        if location_id not in current.served:
            raise HTTPException(503, f"no champion model is loaded for location {location_id}")
        return current.served[location_id]

    @app.get("/health", response_model=Health)
    def health(request: Request) -> Health:
        served = _state(request).served
        return Health(
            status="ok" if served else "no model",
            models_loaded=len(served),
            locations=sorted(served),
        )

    @app.get("/model-info", response_model=ModelInfo, responses={404: {"model": Problem}})
    def model_info(request: Request, location_id: Annotated[int, Query(gt=0)]) -> ModelInfo:
        s = _served(request, location_id)
        cfg = _state(request).cfg
        mode = cfg.features.feature_sets[s.bundle.feature_set].weather
        return ModelInfo(
            location_id=location_id,
            model_name=reg.model_name(location_id),
            model_version=s.version,
            alias=s.alias,
            feature_set=s.bundle.feature_set,
            weather_inputs=mode,
            train_start=pd.Timestamp(s.bundle.train_start).to_pydatetime(),
            train_end=pd.Timestamp(s.bundle.train_end).to_pydatetime(),
            targets=list(s.bundle.models),
            quantiles=list(cfg.train.quantiles),
            config_hash=s.bundle.config_hash,
            feature_hashes=s.bundle.feature_hashes,
            data_through=pd.Timestamp(s.station.hourly.index.max()).to_pydatetime(),
        )

    @app.get(
        "/forecast",
        response_model=ForecastResponse,
        responses={404: {"model": Problem}, 422: {"model": Problem}, 503: {"model": Problem}},
    )
    def forecast(
        request: Request,
        location_id: Annotated[int, Query(gt=0, description="OpenAQ location id")],
        horizon: Annotated[
            str, Query(pattern=r"^(h\d{1,3}|nextday)$", description="h1, h6, ..., or nextday")
        ],
        issue_time: Annotated[
            datetime | None,
            Query(description="UTC, on a full hour; default: newest fixed issue time"),
        ] = None,
    ) -> ForecastResponse:
        s = _served(request, location_id)
        current = _state(request)
        if horizon not in s.bundle.models:
            raise HTTPException(422, f"horizon must be one of {list(s.bundle.models)}")
        if issue_time is None:
            when = latest_issue_time(s.station, current.cfg)
        else:
            when = pd.Timestamp(issue_time)
            when = when.tz_localize("UTC") if when.tzinfo is None else when.tz_convert("UTC")
            if when != when.floor("h") or when not in s.station.hourly.index:
                raise HTTPException(
                    422, "issue_time must be a full hour inside the available data"
                )
        result = make_forecast(s.bundle, s.station, current.cfg, horizon, when)
        name = reg.model_name(location_id)
        store.write(
            current.settings.forecast_db, [result], "api", name, s.version, s.bundle.feature_set
        )
        fields: dict[str, Any] = {
            "location_id": location_id,
            "horizon": horizon,
            "issue_time": when.isoformat(),
            "status": result.status,
            "forecast": result.yhat,
            "model_version": s.version,
        }
        LOG.info("forecast", extra={"fields": fields})
        return ForecastResponse(
            location_id=location_id,
            horizon=horizon,
            issue_time=result.issue_time.to_pydatetime(),
            target_time=result.target_time.to_pydatetime(),
            status=result.status,  # type: ignore[arg-type]
            reason=result.reason,
            forecast=result.yhat,
            q10=result.q10,
            q50=result.q50,
            q90=result.q90,
            input_day_publication_status=result.input_day_status,
            exceedance=result.exceedance,  # type: ignore[arg-type]
            model_name=name,
            model_version=s.version,
        )

    return app


app = create_app()
