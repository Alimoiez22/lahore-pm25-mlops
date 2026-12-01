"""Turn predictions into metric tables with bootstrap confidence intervals.

A "wide" prediction table has one row per scored issue time of one station and target:
``y``, ``target_time``, ``local_month``, the four baseline columns, and for every
feature set ``fs`` the columns ``yhat__fs`` and (optionally) ``q10__fs``, ``q50__fs``,
``q90__fs``. Every method is scored on the same rows.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from pm25.baselines.models import BASELINE_COLUMNS, Climatology
from pm25.config import Config
from pm25.data.load import StationData
from pm25.evaluate import metrics
from pm25.evaluate.bootstrap import Arr, bootstrap_ci, daily_sums
from pm25.evaluate.splits import Fold
from pm25.features.build import FeatureFrame, build, evaluation_rows, training_rows
from pm25.train.lgbm import ModelParams, TargetModel, fit_target

ORACLE_NOTE = "UPPER BOUND (uses observed future weather)"


def method_label(feature_set: str, cfg: Config) -> str:
    """Display name of a LightGBM variant; oracle variants are always marked."""
    mode = cfg.features.feature_sets[feature_set].weather
    names = {
        "none": "LightGBM, PM2.5 and calendar only",
        "forecast": "LightGBM + forecast weather (available at issue time)",
        "oracle": f"LightGBM + oracle weather, {ORACLE_NOTE}",
        "oracle_blh": f"LightGBM + oracle weather and boundary layer, {ORACLE_NOTE}",
    }
    return names[mode]


def fit_and_predict(
    ff: FeatureFrame,
    cfg: Config,
    fold: Fold,
    params: ModelParams,
    with_quantiles: bool,
) -> tuple[pd.DataFrame, TargetModel, pd.DataFrame]:
    """Fit on the fold's training rows and predict its evaluation rows.

    Returns (predictions, fitted model, evaluation rows).
    """
    mode = cfg.features.feature_sets[ff.feature_set].weather
    train = training_rows(ff, fold.train_start, fold.train_end)
    rows = evaluation_rows(ff, fold.train_end, fold.valid_end, mode)
    levels = list(cfg.train.quantiles) if with_quantiles else []
    objective = str(cfg.train.fixed_params.get("objective_point", "l1"))
    model = fit_target(
        ff.target, train, ff.feature_names, params, levels, cfg.train.seed, objective
    )
    out = pd.DataFrame(index=rows.index)
    fs = ff.feature_set
    out[f"yhat__{fs}"] = model.predict_point(rows)
    for q, values in model.predict_quantiles(rows).items():
        out[f"q{round(q * 100):02d}__{fs}"] = values
    return out, model, rows


def wide_predictions(
    station: StationData,
    cfg: Config,
    target: str,
    feature_sets: list[str],
    fold: Fold,
    params: ModelParams,
    with_quantiles: bool,
) -> pd.DataFrame:
    """Baselines and every requested LightGBM variant on the fold's evaluation rows."""
    wide: pd.DataFrame | None = None
    for fs in feature_sets:
        ff = build(station, cfg, target, fs)
        pred, _, rows = fit_and_predict(ff, cfg, fold, params, with_quantiles)
        if wide is None:
            train = training_rows(ff, fold.train_start, fold.train_end)
            wide = rows[
                [
                    "y",
                    "target_time",
                    "local_month",
                    "b1_persistence",
                    "b2_same_hour_yesterday",
                    "b2_same_hour_last_week",
                ]
            ].copy()
            wide["b3_climatology"] = Climatology.fit(train).predict(rows)
            wide.insert(0, "n_train", len(train))
        if not pred.index.equals(wide.index):
            raise AssertionError("feature sets must be scored on identical rows")
        wide = pd.concat([wide, pred], axis=1)
    if wide is None:
        raise ValueError("no feature set given")
    wide.insert(0, "fold", fold.name)
    wide.insert(0, "target", target)
    wide.insert(0, "location_id", station.location_id)
    wide.index.name = "issue_time"
    return wide


def _issue_days(index: pd.DatetimeIndex, cfg: Config) -> pd.DatetimeIndex:
    local = index + pd.Timedelta(hours=cfg.locations.utc_offset_hours)
    return pd.DatetimeIndex(local.tz_localize(None).normalize())


def _ci(sums: Arr, stat: Any, cfg: Config) -> tuple[float, float, float]:
    b = cfg.train.bootstrap
    return bootstrap_ci(sums, stat, b.n_resamples, b.block_days, b.ci_level, cfg.train.seed)


def score_wide(wide: pd.DataFrame, cfg: Config, with_ci: bool = True) -> pd.DataFrame:
    """One row per method with every metric of docs/PROBLEM.md."""
    y = wide["y"].to_numpy(dtype="float64")
    days = _issue_days(pd.DatetimeIndex(wide.index), cfg)
    ref = wide["b1_persistence"].to_numpy(dtype="float64")
    methods: dict[str, tuple[str, str | None]] = {
        label: (col, None) for label, col in BASELINE_COLUMNS.items()
    }
    for name in wide.columns:
        if str(name).startswith("yhat__"):
            fs_name = str(name).split("__", 1)[1]
            methods[method_label(fs_name, cfg)] = (str(name), fs_name)
    records = []
    for label, (col, fs) in methods.items():
        f = wide[col].to_numpy(dtype="float64")
        rec: dict[str, Any] = {
            "method": label,
            "feature_set": fs or "",
            "n": len(y),
            "n_days": int(days.nunique()),
            "mae": metrics.mae(y, f),
            "rmse": metrics.rmse(y, f),
            "median_ae": metrics.median_ae(y, f),
            "bias": metrics.bias(y, f),
            "skill_mae_vs_persistence": metrics.skill(metrics.mae(y, f), metrics.mae(y, ref)),
            "skill_mse_vs_persistence": metrics.skill(
                metrics.rmse(y, f) ** 2, metrics.rmse(y, ref) ** 2
            ),
        }
        if with_ci:
            sums, _ = daily_sums(
                days,
                {
                    "n": np.ones_like(y),
                    "abs": np.abs(f - y),
                    "abs_ref": np.abs(ref - y),
                },
            )
            _, rec["mae_lo"], rec["mae_hi"] = _ci(sums, lambda s: s[1] / s[0], cfg)
            _, rec["skill_mae_lo"], rec["skill_mae_hi"] = _ci(
                sums, lambda s: 1 - s[1] / s[2] if s[2] else float("nan"), cfg
            )
        if fs and f"q10__{fs}" in wide.columns:
            q = {lvl: wide[f"q{lvl}__{fs}"].to_numpy(dtype="float64") for lvl in (10, 50, 90)}
            rec["pinball_q10"] = metrics.pinball(y, q[10], 0.1)
            rec["pinball_q50"] = metrics.pinball(y, q[50], 0.5)
            rec["pinball_q90"] = metrics.pinball(y, q[90], 0.9)
            rec["pinball_mean"] = float(
                np.mean([rec["pinball_q10"], rec["pinball_q50"], rec["pinball_q90"]])
            )
            rec["coverage_q10_q90"] = metrics.coverage(y, q[10], q[90])
            rec["mean_width_q10_q90"] = metrics.mean_width(q[10], q[90])
            if with_ci:
                hit = ((y >= q[10]) & (y <= q[90])).astype("float64")
                sums, _ = daily_sums(days, {"n": np.ones_like(y), "hit": hit})
                _, rec["coverage_lo"], rec["coverage_hi"] = _ci(sums, lambda s: s[1] / s[0], cfg)
        records.append(rec)
    return pd.DataFrame(records)


def paired_mae_difference(
    wide: pd.DataFrame, col_a: str, col_b: str, cfg: Config
) -> dict[str, float]:
    """MAE(a) - MAE(b) on the same rows with a block-bootstrap interval."""
    y = wide["y"].to_numpy(dtype="float64")
    a = np.abs(wide[col_a].to_numpy(dtype="float64") - y)
    b = np.abs(wide[col_b].to_numpy(dtype="float64") - y)
    days = _issue_days(pd.DatetimeIndex(wide.index), cfg)
    sums, _ = daily_sums(days, {"n": np.ones_like(y), "a": a, "b": b})
    point, lo, hi = _ci(sums, lambda s: (s[1] - s[2]) / s[0], cfg)
    return {
        "n": len(y),
        "mae_a": float(a.mean()),
        "mae_b": float(b.mean()),
        "mae_difference_a_minus_b": point,
        "difference_lo": lo,
        "difference_hi": hi,
    }


def exceedance_table(wide: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Precision and recall of 'daily mean above threshold' for every method."""
    y = wide["y"].to_numpy(dtype="float64")
    methods = dict(BASELINE_COLUMNS)
    for col in wide.columns:
        if col.startswith("yhat__"):
            methods[method_label(col.split("__", 1)[1], cfg)] = col
    records = []
    for threshold in cfg.guidelines.analysis_thresholds_ugm3:
        for label, col in methods.items():
            counts = metrics.exceedance_counts(y, wide[col].to_numpy(dtype="float64"), threshold)
            precision, recall = metrics.precision_recall(counts)
            records.append(
                {
                    "threshold_ugm3": threshold,
                    "is_who_24h_guideline": threshold == cfg.guidelines.pm25_24h_guideline_ugm3,
                    "method": label,
                    "n": len(y),
                    "observed_exceedances": counts["tp"] + counts["fn"],
                    **counts,
                    "precision": precision,
                    "recall": recall,
                }
            )
    return pd.DataFrame(records)


def season_of(months: pd.Series, cfg: Config) -> pd.Series:
    """'smog season' or 'rest of year' from the target's local month."""
    smog = months.isin(cfg.train.smog_season_months)
    return pd.Series(np.where(smog, "smog season", "rest of year"), index=months.index)
