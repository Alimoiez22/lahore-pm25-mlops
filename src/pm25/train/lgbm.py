"""LightGBM point and quantile models for one target.

One model per target (direct strategy): the relation between today's values and the
value h hours ahead is different for every h, and separate models keep each feature
table simple to check for leakage. The point model minimises absolute error (L1), so it
estimates the conditional median. Quantile models use LightGBM's quantile objective.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from numpy.typing import NDArray

Arr = NDArray[np.float64]


@dataclass(frozen=True)
class ModelParams:
    """Hyperparameters of one target: target transform plus LightGBM settings."""

    transform: str  # "none" or "log1p"
    n_estimators: int
    lgb_params: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {"transform": self.transform, "n_estimators": self.n_estimators, **self.lgb_params}


def _forward(y: Arr, transform: str) -> Arr:
    if transform == "log1p":
        return np.log1p(np.clip(y, 0, None))
    return y


def _inverse(z: Arr, transform: str) -> Arr:
    if transform == "log1p":
        return np.expm1(z)
    return z


def _fit(x: pd.DataFrame, y: Arr, params: ModelParams, objective: dict[str, Any], seed: int) -> Any:
    settings = {
        **params.lgb_params,
        **objective,
        "seed": seed,
        "deterministic": True,
        "force_row_wise": True,
    }
    data = lgb.Dataset(x.to_numpy(dtype="float64"), label=_forward(y, params.transform))
    return lgb.train(settings, data, num_boost_round=params.n_estimators)


@dataclass
class TargetModel:
    """Fitted point and quantile boosters of one target."""

    target: str
    feature_names: list[str]
    params: ModelParams
    point: Any
    quantiles: dict[float, Any] = field(default_factory=dict)

    def _matrix(self, x: pd.DataFrame) -> Arr:
        missing = [c for c in self.feature_names if c not in x.columns]
        if missing:
            raise ValueError(f"missing feature columns: {missing[:5]}")
        return x[self.feature_names].to_numpy(dtype="float64")

    def predict_point(self, x: pd.DataFrame) -> Arr:
        """Point forecast (conditional median), never below zero."""
        raw = np.asarray(self.point.predict(self._matrix(x)), dtype="float64")
        return np.clip(_inverse(raw, self.params.transform), 0, None)

    def predict_quantiles(self, x: pd.DataFrame) -> dict[float, Arr]:
        """Quantile forecasts. Each row is sorted so that quantiles never cross."""
        if not self.quantiles:
            return {}
        levels = sorted(self.quantiles)
        matrix = self._matrix(x)
        stacked = np.column_stack(
            [
                _inverse(
                    np.asarray(self.quantiles[q].predict(matrix), dtype="float64"),
                    self.params.transform,
                )
                for q in levels
            ]
        )
        stacked = np.sort(np.clip(stacked, 0, None), axis=1)
        return {q: stacked[:, i] for i, q in enumerate(levels)}


def fit_target(
    target: str,
    rows: pd.DataFrame,
    feature_names: list[str],
    params: ModelParams,
    quantile_levels: list[float],
    seed: int,
    objective_point: str = "l1",
) -> TargetModel:
    """Fit the point model and one model per quantile level on the given rows."""
    if rows.empty:
        raise ValueError(f"no training rows for target {target}")
    x = rows[feature_names]
    y = rows["y"].to_numpy(dtype="float64")
    point = _fit(x, y, params, {"objective": objective_point}, seed)
    quantiles = {
        q: _fit(x, y, params, {"objective": "quantile", "alpha": q}, seed)
        for q in quantile_levels
    }
    return TargetModel(target, list(feature_names), params, point, quantiles)
