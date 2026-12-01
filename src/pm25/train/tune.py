"""Hyperparameter search on the validation folds only. The test period is never read."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from pm25.config import Config
from pm25.data.load import StationData
from pm25.evaluate.metrics import mae
from pm25.evaluate.splits import Fold
from pm25.features.build import build, training_rows
from pm25.train.lgbm import ModelParams, fit_target


def sample_candidates(cfg: Config) -> list[ModelParams]:
    """Random candidates from the configured space (fixed seed, no duplicates)."""
    rng = np.random.default_rng(cfg.train.seed)
    space = cfg.train.tuning.space
    fixed = {k: v for k, v in cfg.train.fixed_params.items() if k != "objective_point"}
    seen: set[str] = set()
    out: list[ModelParams] = []
    n_possible = int(np.prod([len(v) for v in space.values()]))
    while len(out) < min(cfg.train.tuning.n_candidates, n_possible):
        pick: dict[str, Any] = {k: v[int(rng.integers(len(v)))] for k, v in sorted(space.items())}
        key = repr(sorted(pick.items()))
        if key in seen:
            continue
        seen.add(key)
        transform = str(pick.pop("transform", "none"))
        n_estimators = int(pick.pop("n_estimators", 300))
        out.append(ModelParams(transform, n_estimators, {**fixed, **pick}))
    return out


def tune_target(
    station: StationData,
    cfg: Config,
    target: str,
    folds: list[Fold],
    feature_set: str = "pm_only",
) -> tuple[ModelParams, pd.DataFrame]:
    """Score every candidate on every fold; return the best and the full table.

    Validation rows are all eligible hourly issue times of the fold (not only the fixed
    daily issue times), which gives a less noisy choice. The reported fold metrics in
    the results use the fixed issue times.
    """
    ff = build(station, cfg, target, feature_set)
    objective = str(cfg.train.fixed_params.get("objective_point", "l1"))
    records = []
    candidates = sample_candidates(cfg)
    for ci, params in enumerate(candidates):
        for fold in folds:
            train = training_rows(ff, fold.train_start, fold.train_end)
            valid = training_rows(ff, fold.train_end, fold.valid_end)
            if train.empty or valid.empty:
                continue
            model = fit_target(
                target, train, ff.feature_names, params, [], cfg.train.seed, objective
            )
            score = mae(valid["y"].to_numpy(dtype="float64"), model.predict_point(valid))
            records.append(
                {
                    "location_id": station.location_id,
                    "target": target,
                    "candidate": ci,
                    "fold": fold.name,
                    "n_train": len(train),
                    "n_valid": len(valid),
                    "valid_mae": score,
                    **params.as_dict(),
                }
            )
    table = pd.DataFrame(records)
    if table.empty:
        raise ValueError(f"no fold had data for target {target}")
    mean_mae = table.groupby("candidate")["valid_mae"].mean()
    best = int(mean_mae.to_numpy().argmin())
    best = int(mean_mae.index.to_numpy()[best])
    table["mean_valid_mae"] = table["candidate"].map(mean_mae)
    table["chosen"] = table["candidate"] == best
    return candidates[best], table
