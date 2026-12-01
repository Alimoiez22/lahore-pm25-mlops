"""Request and response schemas of the API (pydantic)."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict


class _Out(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())


class Health(_Out):
    status: Literal["ok", "no model"]
    models_loaded: int
    locations: list[int]


class ModelInfo(_Out):
    location_id: int
    model_name: str
    model_version: str
    alias: str
    feature_set: str
    weather_inputs: str
    train_start: datetime
    train_end: datetime
    targets: list[str]
    quantiles: list[float]
    config_hash: str
    feature_hashes: dict[str, str]
    data_through: datetime


class ExceedanceView(_Out):
    threshold_ugm3: float
    is_who_24h_guideline: bool
    assessment: str


class ForecastResponse(_Out):
    location_id: int
    horizon: str
    issue_time: datetime
    target_time: datetime
    status: Literal["ok", "degraded", "withheld"]
    reason: str
    unit: Literal["µg/m³"] = "µg/m³"
    forecast: float | None
    q10: float | None
    q50: float | None
    q90: float | None
    input_day_publication_status: str
    exceedance: list[ExceedanceView]
    model_name: str
    model_version: str


class Problem(_Out):
    detail: str
