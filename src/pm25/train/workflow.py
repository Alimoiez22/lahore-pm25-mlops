"""``pm25 train``: fit a challenger, score its holdout, log and register it in MLflow.

The challenger is trained on labels before ``cutoff - holdout_days``. The last
``holdout_days`` before the cut-off are the holdout on which it is later compared with
the champion (see :mod:`pm25.registry.compare`).
"""

from __future__ import annotations

from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from pm25.config import Config
from pm25.data.load import StationData
from pm25.evaluate.splits import ts
from pm25.features.build import build, evaluation_rows
from pm25.meta import git_commit
from pm25.registry import mlflow_registry as reg
from pm25.registry.compare import holdout_mae
from pm25.settings import Settings
from pm25.train.bundle import ForecastBundle, fit_bundle
from pm25.train.lgbm import ModelParams


def holdout_window(cfg: Config, cutoff: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Start and end (exclusive) of the holdout that ends at the cut-off."""
    return cutoff - pd.Timedelta(days=cfg.monitoring.retraining.holdout_days), cutoff


def _holdout_figure(
    bundle: ForecastBundle,
    station: StationData,
    cfg: Config,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> Any:
    target = f"h{cfg.monitoring.monitored_horizon_h}"
    mode = cfg.features.feature_sets[bundle.feature_set].weather
    ff = build(station, cfg, target, bundle.feature_set)
    try:
        rows = evaluation_rows(ff, start, end, mode)
    except ValueError:
        rows = evaluation_rows(ff, start, end, "none")
    fig, ax = plt.subplots(figsize=(8, 3.2))
    if len(rows):
        times = pd.DatetimeIndex(rows["target_time"])
        ax.plot(times, rows["y"], label="observed", color="black", linewidth=1)
        ax.plot(times, bundle.models[target].predict_point(rows), label="model", linewidth=1)
        ax.plot(times, rows["b1_persistence"], label="B1 persistence", linewidth=0.8, alpha=0.7)
    ax.set_ylabel("PM2.5 (µg/m³)")
    ax.set_title(f"Holdout, {target}, location {bundle.location_id}")
    ax.legend(fontsize=8)
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def train_challenger(
    station: StationData,
    cfg: Config,
    settings: Settings,
    cutoff: pd.Timestamp,
    params_by_target: dict[str, ModelParams] | None = None,
    feature_set: str | None = None,
    actor: str = "pm25 train",
) -> tuple[ForecastBundle, str, dict[str, float]]:
    """Fit, score on the holdout, log to MLflow, register as 'challenger'."""
    fs = feature_set or cfg.features.main_feature_set
    start, end = holdout_window(cfg, cutoff)
    split = cfg.train.splits[str(station.location_id)]
    bundle = fit_bundle(station, cfg, fs, ts(split.dev_start), start, params_by_target)
    try:
        mae, mae_b1, n_rows = holdout_mae(bundle, station, cfg, start, end)
    except ValueError:
        # The holdout reaches back before the forecast archive: ERA5 stands in there.
        frames = {
            t: evaluation_rows(build(station, cfg, t, fs), start, end, "none")
            for t in bundle.models
        }
        mae, mae_b1, n_rows = holdout_mae(bundle, station, cfg, start, end, frames)
        bundle.notes["holdout_weather"] = "partly ERA5 stand-in (before the forecast archive)"
    monitored = f"h{cfg.monitoring.monitored_horizon_h}"
    bundle.notes.update(
        {
            "holdout_start": start.isoformat(),
            "holdout_end": end.isoformat(),
            "holdout_mae": mae.get(monitored, float("nan")),
            "holdout_mae_by_target": mae,
            "holdout_mae_persistence_by_target": mae_b1,
        }
    )
    metrics = {f"holdout_mae_{t}": v for t, v in mae.items()}
    metrics.update({f"holdout_mae_persistence_{t}": v for t, v in mae_b1.items()})
    metrics.update({f"holdout_n_{t}": float(v) for t, v in n_rows.items()})
    params: dict[str, Any] = {
        "location_id": station.location_id,
        "feature_set": fs,
        "train_start": bundle.train_start,
        "train_end": bundle.train_end,
        "holdout_start": start.isoformat(),
        "holdout_end": end.isoformat(),
        "seed": cfg.train.seed,
        "quantiles": cfg.train.quantiles,
    }
    for target, p in bundle.params.items():
        params[f"params_{target}"] = p
    tags = {
        "git_commit": git_commit(),
        "config_hash": cfg.hash(),
        "data_hash": station.data_hash,
        "feature_hash_monitored": bundle.feature_hashes[monitored],
        "feature_set": fs,
    }
    fig = _holdout_figure(bundle, station, cfg, start, end)
    version = reg.log_and_register(
        bundle, settings, params, metrics, tags, {"holdout_forecast.png": fig}, actor
    )
    plt.close(fig)
    return bundle, version, metrics
