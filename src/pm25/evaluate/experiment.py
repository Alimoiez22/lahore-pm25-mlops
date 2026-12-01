"""The experiment: every reported number is written by one of these stages.

Stages (``pm25 experiment --stage <name>``; ``all`` runs them in order):

coverage  data coverage per station, status and month
features  versioned feature tables (Parquet) with their hashes
tune      hyperparameter search on the validation folds
cv        rolling-origin evaluation on the development period
test      final test period, baselines next to every model variant
latency   sensitivity: the same test with observations that arrive 72 h late
replay    simulated deployment: drift, delayed labels, retraining policies

Each stage writes CSV files into the results directory and its own metadata JSON.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pm25.config import Config
from pm25.data import coverage as cov
from pm25.data.load import StationData, load_station
from pm25.evaluate.report import (
    exceedance_table,
    paired_mae_difference,
    score_wide,
    season_of,
    wide_predictions,
)
from pm25.evaluate.splits import Fold, final_fold, rolling_folds, ts
from pm25.features.build import build, feature_hash
from pm25.meta import run_metadata, sha256_file, write_json
from pm25.train.lgbm import ModelParams
from pm25.train.tune import tune_target

ID_COLS = ["location_id", "target", "fold"]


@dataclass(frozen=True)
class Paths:
    """Where a run reads data and writes results."""

    data_dir: Path
    results_dir: Path
    processed_dir: Path

    def result(self, name: str) -> Path:
        self.results_dir.mkdir(parents=True, exist_ok=True)
        return self.results_dir / name


def _stations(cfg: Config, paths: Paths) -> dict[int, StationData]:
    return {
        loc.id: load_station(paths.data_dir, loc.id, cfg)
        for loc in cfg.locations.locations
        if str(loc.id) in cfg.train.splits
    }


def _save(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, index=False, lineterminator="\n", float_format="%.6g")


def _meta(cfg: Config, paths: Paths, stage: str, **extra: Any) -> None:
    write_json(
        paths.result(f"metadata_{stage}.json"),
        run_metadata(seed=cfg.train.seed, stage=stage, config_hash=cfg.hash(), **extra),
    )


# --------------------------------------------------------------------------- coverage
def stage_coverage(cfg: Config, paths: Paths) -> None:
    """Coverage tables: status counts, hourly summary, monthly coverage."""
    stations = _stations(cfg, paths)
    _save(
        pd.concat([cov.status_counts(s) for s in stations.values()]),
        paths.result("coverage_status.csv"),
    )
    _save(
        pd.DataFrame([cov.hourly_summary(s) for s in stations.values()]),
        paths.result("coverage_hourly.csv"),
    )
    _save(
        pd.concat([cov.monthly_coverage(s, cfg) for s in stations.values()]),
        paths.result("coverage_monthly.csv"),
    )
    _meta(cfg, paths, "coverage", data_hashes={k: s.data_hash for k, s in stations.items()})


# --------------------------------------------------------------------------- features
def stage_features(cfg: Config, paths: Paths) -> None:
    """Write every feature table as Parquet, named by version and hash."""
    records = []
    for loc_id, station in _stations(cfg, paths).items():
        for target in cfg.features.targets:
            for fs in cfg.features.feature_sets:
                ff = build(station, cfg, target, fs)
                digest = feature_hash(cfg, station, target, fs)
                out = (
                    paths.processed_dir
                    / "features"
                    / str(loc_id)
                    / f"{target}__{fs}__v{cfg.features.version}__{digest}.parquet"
                )
                out.parent.mkdir(parents=True, exist_ok=True)
                ff.frame.to_parquet(out)
                records.append(
                    {
                        "location_id": loc_id,
                        "target": target,
                        "feature_set": fs,
                        "features_version": cfg.features.version,
                        "feature_hash": digest,
                        "rows": len(ff.frame),
                        "n_features": len(ff.feature_names),
                        "rows_with_label": int(ff.frame["y"].notna().sum()),
                        "file": out.name,
                        "file_sha256": sha256_file(out),
                    }
                )
    _save(pd.DataFrame(records), paths.result("feature_sets.csv"))
    _meta(cfg, paths, "features")


# ------------------------------------------------------------------------------- tune
def stage_tune(cfg: Config, paths: Paths) -> None:
    """Search hyperparameters per station and target; write the table and the choice."""
    tables = []
    chosen: dict[str, dict[str, Any]] = {}
    for loc_id, station in _stations(cfg, paths).items():
        folds = rolling_folds(cfg.train.splits[str(loc_id)])
        chosen[str(loc_id)] = {}
        for target in cfg.features.targets:
            best, table = tune_target(station, cfg, target, folds)
            tables.append(table)
            chosen[str(loc_id)][target] = best.as_dict()
    _save(pd.concat(tables), paths.result("tuning.csv"))
    write_json(paths.result("chosen_params.json"), chosen)
    _meta(cfg, paths, "tune")


def load_params(cfg: Config, paths: Paths, location_id: int) -> dict[str, ModelParams]:
    """Chosen hyperparameters of a station (written by the tune stage)."""
    path = paths.result("chosen_params.json")
    if not path.exists():
        raise FileNotFoundError("run the tune stage first (chosen_params.json is missing)")
    raw = json.loads(path.read_text(encoding="utf-8"))[str(location_id)]
    out = {}
    for target, d in raw.items():
        d = dict(d)
        out[target] = ModelParams(str(d.pop("transform")), int(d.pop("n_estimators")), d)
    return out


# --------------------------------------------------------------------------------- cv
def _feature_sets_for(cfg: Config, fold: Fold) -> list[str]:
    """Feature sets that can be scored honestly on a fold.

    The forecast-weather set needs real archived forecasts for the whole scored period.
    """
    start = ts(cfg.features.weather.forecast_archive_start[:10]) + pd.Timedelta(days=2)
    out = []
    for name, fs in cfg.features.feature_sets.items():
        if fs.weather == "forecast" and fold.train_end < start:
            continue
        out.append(name)
    return out


def _score(wide: pd.DataFrame, cfg: Config, with_ci: bool = True) -> pd.DataFrame:
    scored = score_wide(wide, cfg, with_ci)
    for col in reversed(ID_COLS):
        scored.insert(0, col, wide[col].iloc[0])
    return scored


def stage_cv(cfg: Config, paths: Paths) -> None:
    """Rolling-origin evaluation: per-fold metrics and metrics pooled over folds."""
    per_fold = []
    pooled = []
    for loc_id, station in _stations(cfg, paths).items():
        params = load_params(cfg, paths, loc_id)
        folds = rolling_folds(cfg.train.splits[str(loc_id)])
        for target in cfg.features.targets:
            wides = []
            for fold in folds:
                sets = _feature_sets_for(cfg, fold)
                wide = wide_predictions(station, cfg, target, sets, fold, params[target], False)
                if wide.empty:
                    continue
                per_fold.append(_score(wide, cfg, with_ci=False))
                wides.append(wide)
            common = [c for c in wides[0].columns if all(c in w.columns for w in wides)]
            both = pd.concat([w[common] for w in wides]).sort_index()
            both["fold"] = "all folds pooled"
            pooled.append(_score(both, cfg))
    _save(pd.concat(per_fold), paths.result("cv_metrics_by_fold.csv"))
    _save(pd.concat(pooled), paths.result("cv_metrics_pooled.csv"))
    _meta(cfg, paths, "cv")


# ------------------------------------------------------------------------------- test
def _log_test_touch(cfg: Config, paths: Paths, note: str) -> None:
    """Append one line every time the final test period is scored."""
    meta = run_metadata(seed=cfg.train.seed)
    line = {
        "utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": meta["git_commit"],
        "config_hash": cfg.hash(),
        "note": note,
    }
    with paths.result("test_touch_log.jsonl").open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(line, sort_keys=True) + "\n")


def _paired(wide: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    main = cfg.features.main_feature_set
    pairs = [
        (f"yhat__{main}", "b1_persistence", "main model vs B1 persistence"),
        (f"yhat__{main}", "b2_same_hour_yesterday", "main model vs B2 (yesterday)"),
        (f"yhat__{main}", "b3_climatology", "main model vs B3 climatology"),
        ("yhat__pm_only", "b1_persistence", "PM-only model vs B1 persistence"),
        (f"yhat__{main}", "yhat__pm_only", "forecast weather vs no weather"),
        ("yhat__wx_oracle", f"yhat__{main}", "oracle weather (upper bound) vs forecast weather"),
        ("yhat__wx_oracle", "yhat__pm_only", "oracle weather (upper bound) vs no weather"),
        ("yhat__wx_oracle_blh", "yhat__wx_oracle", "oracle + boundary layer vs oracle"),
    ]
    records = []
    for a, b, label in pairs:
        if a in wide.columns and b in wide.columns:
            records.append(
                {
                    "location_id": wide["location_id"].iloc[0],
                    "target": wide["target"].iloc[0],
                    "comparison": label,
                    "a": a,
                    "b": b,
                    **paired_mae_difference(wide, a, b, cfg),
                }
            )
    return pd.DataFrame(records)


def _worst(wide: pd.DataFrame, cfg: Config, k: int = 10) -> pd.DataFrame:
    main = f"yhat__{cfg.features.main_feature_set}"
    w = wide.copy()
    w["abs_error_main_model"] = (w[main] - w["y"]).abs()
    w["abs_error_persistence"] = (w["b1_persistence"] - w["y"]).abs()
    top = w.nlargest(k, "abs_error_main_model").reset_index()
    keep = ["location_id", "target", "issue_time", "target_time", "y", main, "b1_persistence"]
    keep += [c for c in (f"q10__{main[6:]}", f"q90__{main[6:]}") if c in top.columns]
    keep += ["abs_error_main_model", "abs_error_persistence"]
    return top[keep]


def _importance(station: StationData, cfg: Config, target: str, fold: Fold, p: ModelParams) -> Any:
    from pm25.evaluate.report import fit_and_predict

    ff = build(station, cfg, target, cfg.features.main_feature_set)
    _, model, _ = fit_and_predict(ff, cfg, fold, p, with_quantiles=False)
    gain = np.asarray(model.point.feature_importance(importance_type="gain"), dtype="float64")
    share = gain / gain.sum() if gain.sum() else gain
    return (
        pd.DataFrame(
            {
                "location_id": station.location_id,
                "target": target,
                "feature": ff.feature_names,
                "gain_share": share,
            }
        )
        .sort_values("gain_share", ascending=False)
        .head(15)
    )


def stage_test(cfg: Config, paths: Paths, note: str = "") -> None:
    """Score the final test period once: all methods, pairs, seasons, exceedance."""
    _log_test_touch(cfg, paths, note)
    all_metrics, pairs, seasons, exceed, worst, importance = [], [], [], [], [], []
    pred_dir = paths.result("predictions")
    pred_dir.mkdir(exist_ok=True)
    for loc_id, station in _stations(cfg, paths).items():
        params = load_params(cfg, paths, loc_id)
        fold = final_fold(cfg.train.splits[str(loc_id)])
        sets = _feature_sets_for(cfg, fold)
        for target in cfg.features.targets:
            wide = wide_predictions(station, cfg, target, sets, fold, params[target], True)
            wide.to_csv(pred_dir / f"test_{loc_id}_{target}.csv", lineterminator="\n")
            all_metrics.append(_score(wide, cfg))
            pairs.append(_paired(wide, cfg))
            season = season_of(wide["local_month"], cfg)
            for name in sorted(season.unique()):
                part = wide[(season == name).to_numpy()]
                if len(part) >= 20:
                    scored = _score(part, cfg)
                    scored.insert(3, "season", name)
                    seasons.append(scored)
            if target == cfg.features.daily_target:
                table = exceedance_table(wide, cfg)
                table.insert(0, "location_id", loc_id)
                exceed.append(table)
            if target == f"h{cfg.monitoring.monitored_horizon_h}":
                worst.append(_worst(wide, cfg))
            importance.append(_importance(station, cfg, target, fold, params[target]))
    _save(pd.concat(all_metrics), paths.result("test_metrics.csv"))
    _save(pd.concat(pairs), paths.result("test_paired_differences.csv"))
    _save(pd.concat(seasons), paths.result("test_metrics_by_season.csv"))
    _save(pd.concat(exceed), paths.result("test_exceedance.csv"))
    _save(pd.concat(worst), paths.result("test_worst_episodes.csv"))
    _save(pd.concat(importance), paths.result("test_feature_importance.csv"))
    _meta(cfg, paths, "test")


# ---------------------------------------------------------------------------- latency
def stage_latency(cfg: Config, paths: Paths, latency_h: int = 72) -> None:
    """Same test split, but observations only become known ``latency_h`` hours late."""
    late_cfg = cfg.model_copy(
        update={"features": cfg.features.model_copy(update={"obs_latency_h": latency_h})}
    )
    _log_test_touch(cfg, paths, f"latency sensitivity, {latency_h} h")
    records = []
    for loc_id, station in _stations(cfg, paths).items():
        params = load_params(cfg, paths, loc_id)
        fold = final_fold(cfg.train.splits[str(loc_id)])
        sets = [
            s
            for s in ("pm_only", cfg.features.main_feature_set)
            if s in _feature_sets_for(cfg, fold)
        ]
        for target in cfg.features.targets:
            wide = wide_predictions(station, late_cfg, target, sets, fold, params[target], False)
            if len(wide) < 20:
                continue
            scored = _score(wide, late_cfg)
            scored.insert(3, "obs_latency_h", latency_h)
            records.append(scored)
    _save(pd.concat(records), paths.result("latency_metrics.csv"))
    _meta(cfg, paths, "latency", obs_latency_h=latency_h)


# ----------------------------------------------------------------------------- replay
def stage_replay(cfg: Config, paths: Paths) -> None:
    """Simulated deployment with delayed labels and the three retraining policies."""
    from pm25.monitor.replay import run_replay

    audit_path = paths.result("replay_audit_log.jsonl")
    if audit_path.exists():
        audit_path.unlink()  # the replay is a simulation; its log is rebuilt on every run
    windows, summaries = [], []
    for spec in cfg.monitoring.replays:
        station = load_station(paths.data_dir, spec.location_id, cfg)
        params = load_params(cfg, paths, spec.location_id)
        w, s = run_replay(spec, station, cfg, params, audit_path)
        windows.append(w)
        summaries.append(s)
    _save(pd.concat(windows), paths.result("replay_windows.csv"))
    _save(pd.concat(summaries), paths.result("replay_summary.csv"))
    _meta(cfg, paths, "replay")


STAGES = {
    "coverage": stage_coverage,
    "features": stage_features,
    "tune": stage_tune,
    "cv": stage_cv,
    "test": stage_test,
    "latency": stage_latency,
    "replay": stage_replay,
}
