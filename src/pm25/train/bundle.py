"""A forecast bundle: every per-target model of one station plus what serving needs.

The bundle is the unit that is tracked, registered, promoted and served.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from pm25.baselines.models import Climatology
from pm25.config import Config
from pm25.data.load import StationData
from pm25.features.build import build, feature_hash, training_rows
from pm25.train.lgbm import ModelParams, TargetModel, fit_target

DEFAULT_PARAMS = ModelParams(
    transform="none",
    n_estimators=300,
    lgb_params={
        "num_leaves": 15,
        "learning_rate": 0.05,
        "min_child_samples": 50,
        "feature_fraction": 0.9,
        "lambda_l2": 0.0,
    },
)


@dataclass
class ForecastBundle:
    """Fitted models of one station and one feature set."""

    location_id: int
    feature_set: str
    train_start: str
    train_end: str  # exclusive: no training label at or after this time
    models: dict[str, TargetModel]
    climatology: dict[str, Climatology]
    feature_hashes: dict[str, str]
    config_hash: str
    n_train_rows: dict[str, int]
    params: dict[str, dict[str, Any]]
    # Reference for drift monitoring: the issue-time training rows of the monitored
    # target (features, in-sample forecast and label), indexed by issue time.
    reference: dict[str, pd.DataFrame] = field(default_factory=dict)
    notes: dict[str, Any] = field(default_factory=dict)

    def save(self, path: Path) -> None:
        """Write the bundle to one file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path: Path) -> ForecastBundle:
        """Read a bundle written by :meth:`save`. Only load files you created."""
        bundle = joblib.load(path)
        if not isinstance(bundle, ForecastBundle):
            raise TypeError(f"{path} does not contain a ForecastBundle")
        return bundle

    def predict_rows(self, target: str, rows: pd.DataFrame) -> pd.DataFrame:
        """Point and quantile forecasts for feature rows of one target."""
        model = self.models[target]
        out = pd.DataFrame(index=rows.index)
        out["yhat"] = model.predict_point(rows)
        for q, values in model.predict_quantiles(rows).items():
            out[f"q{round(q * 100):02d}"] = values
        return out


def fit_bundle(
    station: StationData,
    cfg: Config,
    feature_set: str,
    train_start: pd.Timestamp,
    train_end: pd.Timestamp,
    params_by_target: dict[str, ModelParams] | None = None,
    targets: list[str] | None = None,
    with_quantiles: bool = True,
) -> ForecastBundle:
    """Fit every target model on rows whose target time lies in [train_start, train_end)."""
    params_by_target = params_by_target or {}
    levels = list(cfg.train.quantiles) if with_quantiles else []
    fixed = dict(cfg.train.fixed_params)
    objective_point = str(fixed.pop("objective_point", "l1"))
    models: dict[str, TargetModel] = {}
    clims: dict[str, Climatology] = {}
    hashes: dict[str, str] = {}
    n_rows: dict[str, int] = {}
    used_params: dict[str, dict[str, Any]] = {}
    reference: dict[str, pd.DataFrame] = {}
    monitored = f"h{cfg.monitoring.monitored_horizon_h}"
    for target in targets or cfg.features.targets:
        ff = build(station, cfg, target, feature_set)
        rows = training_rows(ff, train_start, train_end)
        base = params_by_target.get(target, DEFAULT_PARAMS)
        params = ModelParams(base.transform, base.n_estimators, {**fixed, **base.lgb_params})
        models[target] = fit_target(
            target, rows, ff.feature_names, params, levels, cfg.train.seed, objective_point
        )
        clims[target] = Climatology.fit(rows)
        hashes[target] = feature_hash(cfg, station, target, feature_set)
        n_rows[target] = len(rows)
        used_params[target] = params.as_dict()
        if target == monitored:
            ref = rows[rows["is_issue_time"].to_numpy()]
            ref_frame = ref[ff.feature_names].copy()
            ref_frame["yhat"] = models[target].predict_point(ref)
            ref_frame["y"] = ref["y"].to_numpy()
            reference[target] = ref_frame.astype(np.float32)
    return ForecastBundle(
        location_id=station.location_id,
        feature_set=feature_set,
        train_start=train_start.isoformat(),
        train_end=train_end.isoformat(),
        models=models,
        climatology=clims,
        feature_hashes=hashes,
        config_hash=cfg.hash(),
        n_train_rows=n_rows,
        params=used_params,
        reference=reference,
    )
