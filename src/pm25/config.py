"""Typed configuration loaded from config/*.yaml. Unknown keys fail."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "config"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Location(_Strict):
    id: int
    name: str
    role: Literal["primary", "secondary"]
    instrument: str
    provider: str
    licence: str
    latitude: float
    longitude: float


class LocationsConfig(_Strict):
    version: int
    timezone: str
    utc_offset_hours: int
    locations: list[Location]
    usable_statuses: list[str]

    def by_id(self, location_id: int) -> Location:
        for loc in self.locations:
            if loc.id == location_id:
                return loc
        raise KeyError(f"unknown location {location_id}")


class WeatherConfig(_Strict):
    variables: list[str]
    oracle_extra_variables: list[str]
    forecast_model: str
    forecast_archive_start: str
    daily_target_previous_day: int


WeatherMode = Literal["none", "forecast", "oracle", "oracle_blh"]


class FeatureSet(_Strict):
    weather: WeatherMode


class FeaturesConfig(_Strict):
    version: int
    issue_hours_local: list[int]
    daily_issue_hour_local: int
    horizons_h: list[int]
    daily_target: str
    obs_latency_h: int = Field(ge=0)
    pm_lags_h: list[int]
    pm_windows_h: list[int]
    min_window_fraction: float
    weather: WeatherConfig
    feature_sets: dict[str, FeatureSet]
    main_feature_set: str

    @property
    def targets(self) -> list[str]:
        """Target names: 'h1', 'h6', ... and the daily target."""
        return [f"h{h}" for h in self.horizons_h] + [self.daily_target]


class Split(_Strict):
    dev_start: str
    dev_end: str
    test_start: str
    test_end: str
    fold_starts: list[str]
    fold_end: str


class Tuning(_Strict):
    n_candidates: int
    space: dict[str, list[Any]]


class Bootstrap(_Strict):
    n_resamples: int
    block_days: int
    ci_level: float


class TrainConfig(_Strict):
    version: int
    seed: int
    quantiles: list[float]
    splits: dict[str, Split]
    tuning: Tuning
    fixed_params: dict[str, Any]
    bootstrap: Bootstrap
    smog_season_months: list[int]


class GuidelinesConfig(_Strict):
    source: str
    pm25_24h_guideline_ugm3: float
    pm25_annual_guideline_ugm3: float
    analysis_thresholds_ugm3: list[float]


class PerformanceRule(_Strict):
    mae_ratio_alarm: float
    min_skill_vs_persistence: float


class RetrainingRule(_Strict):
    holdout_days: int
    min_relative_improvement: float
    min_new_label_days: int


class Replay(_Strict):
    name: str
    location_id: int
    initial_train_end: str
    replay_start: str
    replay_end: str


class MonitoringConfig(_Strict):
    version: int
    window_days: int
    label_delay_days: int
    reference_days: int
    psi_bins: int
    psi_warn: float
    psi_alarm: float
    ks_alpha: float
    drift_share_alarm: float
    monitored_horizon_h: int
    policy_reference_scheme: Literal["same_season", "recent_year"]
    performance: PerformanceRule
    retraining: RetrainingRule
    replays: list[Replay]


class Config(_Strict):
    locations: LocationsConfig
    features: FeaturesConfig
    train: TrainConfig
    guidelines: GuidelinesConfig
    monitoring: MonitoringConfig

    def hash(self) -> str:
        """Short hash of the whole configuration (stored with results)."""
        blob = json.dumps(self.model_dump(), sort_keys=True, default=str).encode()
        return hashlib.sha256(blob).hexdigest()[:16]


def _read(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a mapping")
    return data


def load_config(config_dir: Path | None = None) -> Config:
    """Load and validate every YAML file in the config directory."""
    d = config_dir or CONFIG_DIR
    return Config(
        locations=LocationsConfig(**_read(d / "locations.yaml")),
        features=FeaturesConfig(**_read(d / "features.yaml")),
        train=TrainConfig(**_read(d / "train.yaml")),
        guidelines=GuidelinesConfig(**_read(d / "guidelines.yaml")),
        monitoring=MonitoringConfig(**_read(d / "monitoring.yaml")),
    )
