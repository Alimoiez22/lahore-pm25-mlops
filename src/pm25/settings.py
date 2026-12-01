"""Where things live. Defaults point at the real data; ``--fixture`` or the environment
variables point everything at the synthetic fixture or at a container volume.

Environment variables (all optional):
PM25_CONFIG_DIR, PM25_DATA_DIR, PM25_RESULTS_DIR, PM25_RUNTIME_DIR, MLFLOW_TRACKING_URI.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from pm25.config import CONFIG_DIR, REPO_ROOT

FIXTURE_DIR = REPO_ROOT / "data" / "fixtures"


@dataclass(frozen=True)
class Settings:
    """Resolved directories and the MLflow tracking URI of one run."""

    config_dir: Path
    data_dir: Path
    results_dir: Path
    runtime_dir: Path  # forecasts table, audit log, drift reports, local MLflow store
    tracking_uri: str

    @property
    def processed_dir(self) -> Path:
        return self.runtime_dir / "processed"

    @property
    def forecast_db(self) -> Path:
        return self.runtime_dir / "forecasts.sqlite"

    @property
    def audit_log(self) -> Path:
        return self.runtime_dir / "audit_log.jsonl"

    @classmethod
    def from_env(cls, fixture: bool = False) -> Settings:
        """Settings from the environment; ``fixture`` switches the defaults."""
        env = os.environ
        if fixture:
            config_dir = FIXTURE_DIR / "config"
            data_dir = FIXTURE_DIR
            runtime = REPO_ROOT / "runtime" / "fixture"
            results = runtime / "results"
        else:
            config_dir = CONFIG_DIR
            data_dir = REPO_ROOT / "data" / "raw"
            runtime = REPO_ROOT / "runtime" / "real"
            results = REPO_ROOT / "experiments" / "results"
        runtime = Path(env.get("PM25_RUNTIME_DIR", runtime))
        default_uri = "sqlite:///" + (runtime / "mlflow.db").as_posix()
        return cls(
            config_dir=Path(env.get("PM25_CONFIG_DIR", config_dir)),
            data_dir=Path(env.get("PM25_DATA_DIR", data_dir)),
            results_dir=Path(env.get("PM25_RESULTS_DIR", results)),
            runtime_dir=runtime,
            tracking_uri=env.get("MLFLOW_TRACKING_URI", default_uri),
        )
