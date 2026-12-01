"""Simulated deployment: replay later months window by window, with delayed labels.

Timeline of one window [start, end):
* During the window the champion in effect issues forecasts at the fixed issue times.
* At ``end`` the drift statistics of the window are known (they need no labels).
* At ``end + label_delay_days`` the labels of the window have arrived, so its errors
  are known. This is the decision time of the window.

Three policies are replayed on the same windows:
* ``static``: the first champion is never replaced.
* ``guarded``: an alarm raises a retraining proposal; after (simulated) approval a
  challenger is trained WITHOUT the last ``holdout_days``, compared with the champion
  on those days, and promoted only if it wins. This is the policy of this project.
* ``scheduled``: retrain at every decision time on everything labelled, no guard. It is
  a reference point, not a recommendation.

Feature tables are built once from the full history. That is safe because the feature
builder never reads past the issue time (tests/leakage prove that a table built from
truncated data is identical row by row).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pm25.config import Config, Replay
from pm25.data.load import StationData
from pm25.evaluate import metrics
from pm25.evaluate.report import paired_mae_difference
from pm25.evaluate.splits import end_exclusive, ts
from pm25.features.build import FeatureFrame, build
from pm25.monitor import drift
from pm25.monitor.policy import WindowHealth, decide
from pm25.registry import audit
from pm25.registry.compare import compare
from pm25.train.bundle import ForecastBundle, fit_bundle
from pm25.train.lgbm import ModelParams

SIM_APPROVER = "simulated approver (replay, not a person)"
POLICIES = ("static", "guarded", "scheduled")
SCHEMES = ("recent_year", "same_season")


@dataclass
class _Timeline:
    """Which bundle is in effect from when, for one policy."""

    entries: list[tuple[pd.Timestamp, ForecastBundle, str]] = field(default_factory=list)

    def add(self, effective_from: pd.Timestamp, bundle: ForecastBundle, label: str) -> None:
        self.entries.append((effective_from, bundle, label))

    def at(self, when: pd.Timestamp) -> tuple[ForecastBundle, str]:
        current = self.entries[0]
        for entry in self.entries:
            if entry[0] <= when:
                current = entry
        return current[1], current[2]

    def predict(self, target: str, rows: pd.DataFrame) -> np.ndarray:
        """Forecast each row with the bundle in effect at its issue time."""
        out = np.full(len(rows), np.nan)
        index = pd.DatetimeIndex(rows.index)
        bounds = [e[0] for e in self.entries[1:]] + [pd.Timestamp.max.tz_localize("UTC")]
        lower = pd.Timestamp.min.tz_localize("UTC")
        for (_, bundle, _), upper in zip(self.entries, bounds, strict=True):
            mask = np.asarray((index >= lower) & (index < upper))
            if mask.any():
                out[mask] = bundle.models[target].predict_point(rows[mask])
            lower = upper
        return out


def _scored_rows(ff: FeatureFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Fixed issue times with label and baselines (same support as the evaluation)."""
    fr = ff.frame
    mask = (
        fr["is_issue_time"]
        & fr["eligible"]
        & fr["y"].notna()
        & fr["b1_persistence"].notna()
        & fr["b2_same_hour_yesterday"].notna()
        & fr["b2_same_hour_last_week"].notna()
        & (fr.index >= start)
        & (fr["target_time"] < end)
    )
    return fr[mask.to_numpy()]


def _fit(
    station: StationData,
    cfg: Config,
    params: dict[str, ModelParams],
    train_start: pd.Timestamp,
    cutoff: pd.Timestamp,
    frames: dict[str, pd.DataFrame],
    holdout_days: int,
) -> ForecastBundle:
    """Fit on labels before ``cutoff - holdout_days`` and store the holdout MAE."""
    train_end = cutoff - pd.Timedelta(days=holdout_days)
    bundle = fit_bundle(
        station,
        cfg,
        cfg.features.main_feature_set,
        train_start,
        train_end,
        params,
        with_quantiles=False,
    )
    if holdout_days:
        monitored = f"h{cfg.monitoring.monitored_horizon_h}"
        fr = frames[monitored]
        rows = fr[(fr.index >= train_end) & (fr["target_time"] < cutoff)]
        if len(rows):
            y = rows["y"].to_numpy(dtype="float64")
            bundle.notes["holdout_mae"] = metrics.mae(
                y, bundle.models[monitored].predict_point(rows)
            )
            bundle.notes["holdout_n"] = len(rows)
    return bundle


def _drift_for(
    bundle: ForecastBundle,
    current: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
    cfg: Config,
    monitored: str,
) -> dict[str, dict[str, object]]:
    """Drift summary of one window under each reference scheme."""
    reference = bundle.reference[monitored]
    names = bundle.models[monitored].feature_names
    cur = current[names].copy()
    cur["yhat"] = bundle.models[monitored].predict_point(current)
    out: dict[str, dict[str, object]] = {}
    for scheme in SCHEMES:
        ref = drift.reference_subset(reference, scheme, start, end, cfg.monitoring)
        if len(ref) < drift.MIN_SAMPLE or len(cur) < drift.MIN_SAMPLE:
            out[scheme] = {"n_reference": len(ref), "drift_alarm": False, "scored": False}
            continue
        table = drift.feature_drift(ref, cur, cfg.monitoring)
        pred_psi = drift.psi(
            ref["yhat"].to_numpy(dtype="float64"),
            cur["yhat"].to_numpy(dtype="float64"),
            cfg.monitoring.psi_bins,
        )
        out[scheme] = {
            "n_reference": len(ref),
            "scored": True,
            **drift.summarise(table, pred_psi, cfg.monitoring),
        }
    return out


def run_replay(
    spec: Replay,
    station: StationData,
    cfg: Config,
    params: dict[str, ModelParams],
    audit_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Replay one specification. Returns (per-window table, summary table)."""
    mon = cfg.monitoring
    policy_scheme = mon.policy_reference_scheme
    monitored = f"h{mon.monitored_horizon_h}"
    targets = cfg.features.targets
    fs = cfg.features.main_feature_set
    dev_start = ts(cfg.train.splits[str(spec.location_id)].dev_start)
    start = ts(spec.replay_start)
    stop = end_exclusive(spec.replay_end)
    if end_exclusive(spec.initial_train_end) > start:
        raise ValueError("the replay starts before the initial training period ends")
    name = f"{spec.name}:{spec.location_id}"

    built = {t: build(station, cfg, t, fs) for t in targets}
    frames = {t: _scored_rows(built[t], dev_start, stop) for t in targets}
    issue_rows = built[monitored].frame
    issue_rows = issue_rows[(issue_rows["is_issue_time"] & issue_rows["eligible"]).to_numpy()]

    first = _fit(station, cfg, params, dev_start, start, frames, mon.retraining.holdout_days)
    timelines = {p: _Timeline() for p in POLICIES}
    for p in POLICIES:
        timelines[p].add(pd.Timestamp.min.tz_localize("UTC"), first, "v1")
    version = {p: 1 for p in POLICIES}

    window = pd.Timedelta(days=mon.window_days)
    delay = pd.Timedelta(days=mon.label_delay_days)
    holdout = pd.Timedelta(days=mon.retraining.holdout_days)
    records: list[dict[str, Any]] = []
    preds: dict[str, list[pd.DataFrame]] = {p: [] for p in POLICIES}
    w_start, k = start, 0
    while w_start < stop:
        w_end = min(w_start + window, stop)
        k += 1
        decision_time = w_end + delay
        current = issue_rows[(issue_rows.index >= w_start) & (issue_rows.index < w_end)]
        for p in POLICIES:
            champion, label = timelines[p].at(w_start)
            rows = frames[monitored]
            rows = rows[(rows.index >= w_start) & (rows.index < w_end)]
            rec: dict[str, Any] = {
                "replay": spec.name,
                "location_id": spec.location_id,
                "policy": p,
                "window": k,
                "window_start": w_start.date().isoformat(),
                "window_end": (w_end - pd.Timedelta(days=1)).date().isoformat(),
                "drift_known_at": w_end.date().isoformat(),
                "labels_known_at": decision_time.date().isoformat(),
                "champion_at_window_start": label,
                "champion_train_end": champion.train_end[:10],
                "n_issue_rows": len(current),
                "n_labelled": len(rows),
            }
            drift_out = _drift_for(champion, current, w_start, w_end, cfg, monitored)
            for scheme in SCHEMES:
                for key, value in drift_out[scheme].items():
                    rec[f"{scheme}__{key}"] = value
            chosen = drift_out[policy_scheme]
            if not chosen.get("scored", False):
                chosen = drift_out["recent_year"]
                rec["policy_reference_scheme"] = "recent_year (fallback)"
            else:
                rec["policy_reference_scheme"] = policy_scheme
            drift_alarm = bool(chosen.get("drift_alarm", False))
            mae = mae_b1 = float("nan")
            if len(rows):
                y = rows["y"].to_numpy(dtype="float64")
                yhat = timelines[p].predict(monitored, rows)
                mae = metrics.mae(y, yhat)
                mae_b1 = metrics.mae(y, rows["b1_persistence"].to_numpy(dtype="float64"))
                keep = rows[["y", "b1_persistence"]].copy()
                keep["yhat"] = yhat
                preds[p].append(keep)
            ratios = []
            for t in targets:
                tr = frames[t]
                tr = tr[(tr.index >= w_start) & (tr.index < w_end)]
                if len(tr) >= 10:
                    ty = tr["y"].to_numpy(dtype="float64")
                    b1 = metrics.mae(ty, tr["b1_persistence"].to_numpy(dtype="float64"))
                    if b1 > 0:
                        ratios.append(metrics.mae(ty, timelines[p].predict(t, tr)) / b1)
            reference_mae = float(champion.notes.get("holdout_mae", float("nan")))
            health = WindowHealth(drift_alarm, len(rows), mae, mae_b1, reference_mae)
            proposal = decide(health, mon)
            rec.update(
                {
                    f"mae_{monitored}": mae,
                    f"mae_persistence_{monitored}": mae_b1,
                    f"skill_vs_persistence_{monitored}": metrics.skill(mae, mae_b1)
                    if len(rows)
                    else float("nan"),
                    "mean_mae_ratio_to_persistence_all_targets": float(np.mean(ratios))
                    if ratios
                    else float("nan"),
                    "champion_reference_mae": reference_mae,
                    "drift_alarm": drift_alarm,
                    "performance_alarm": proposal.performance_alarm,
                    "alarm_reasons": "; ".join(proposal.reasons),
                    "action": "none",
                }
            )
            if p == "guarded" and proposal.propose_retraining and decision_time < stop:
                rec["action"] = _guarded_step(
                    spec,
                    station,
                    cfg,
                    params,
                    frames,
                    timelines[p],
                    version,
                    champion,
                    w_end,
                    decision_time,
                    dev_start,
                    holdout,
                    proposal.reasons,
                    audit_path,
                    name,
                )
            if p == "scheduled" and decision_time < stop:
                bundle = _fit(station, cfg, params, dev_start, w_end, frames, 0)
                version[p] += 1
                timelines[p].add(decision_time, bundle, f"v{version[p]}")
                rec["action"] = f"retrained without guard -> v{version[p]}"
            records.append(rec)
        w_start = w_end
    windows = pd.DataFrame(records)
    return windows, _summary(spec, preds, windows, cfg, monitored)


def _guarded_step(
    spec: Replay,
    station: StationData,
    cfg: Config,
    params: dict[str, ModelParams],
    frames: dict[str, pd.DataFrame],
    timeline: _Timeline,
    version: dict[str, int],
    champion: ForecastBundle,
    w_end: pd.Timestamp,
    decision_time: pd.Timestamp,
    dev_start: pd.Timestamp,
    holdout: pd.Timedelta,
    reasons: tuple[str, ...],
    audit_path: Path,
    name: str,
) -> str:
    """Proposal -> simulated approval -> challenger -> comparison -> maybe promotion."""
    mon = cfg.monitoring
    when = decision_time.isoformat()
    champion, _ = timeline.at(decision_time)
    audit.record(
        audit_path,
        "retraining_proposal",
        "monitor",
        name,
        {"window_end": w_end.isoformat(), "reasons": list(reasons)},
        when,
    )
    new_days = (w_end - holdout - pd.Timestamp(champion.train_end)).days
    if new_days < mon.retraining.min_new_label_days:
        audit.record(
            audit_path,
            "proposal_rejected",
            "policy",
            name,
            {"why": f"only {new_days} days of new labels"},
            when,
        )
        return f"proposal rejected: only {new_days} days of new labels"
    audit.record(audit_path, "proposal_approved", SIM_APPROVER, name, {}, when)
    challenger = _fit(station, cfg, params, dev_start, w_end, frames, mon.retraining.holdout_days)
    result = compare(challenger, champion, station, cfg, w_end - holdout, w_end, frames)
    audit.record(audit_path, "compare", "pm25 compare", name, result.as_dict(), when)
    if not result.challenger_wins:
        audit.record(
            audit_path, "refuse_promotion", SIM_APPROVER, name, {"why": result.reason}, when
        )
        return f"challenger rejected (ratio {result.mean_mae_ratio:.3f})"
    version["guarded"] += 1
    label = f"v{version['guarded']}"
    timeline.add(decision_time, challenger, label)
    audit.record(
        audit_path,
        "promote",
        SIM_APPROVER,
        name,
        {"new_champion": label, "comparison": result.as_dict()},
        when,
    )
    return f"challenger promoted -> {label} (ratio {result.mean_mae_ratio:.3f})"


def _summary(
    spec: Replay,
    preds: dict[str, list[pd.DataFrame]],
    windows: pd.DataFrame,
    cfg: Config,
    monitored: str,
) -> pd.DataFrame:
    """Whole-replay MAE per policy, paired differences to static, alarm counts."""
    pooled = {p: pd.concat(v) for p, v in preds.items() if v}
    records = []
    for p, frame in pooled.items():
        y = frame["y"].to_numpy(dtype="float64")
        rec: dict[str, Any] = {
            "replay": spec.name,
            "location_id": spec.location_id,
            "policy": p,
            "target": monitored,
            "n": len(frame),
            "mae": metrics.mae(y, frame["yhat"].to_numpy(dtype="float64")),
            "mae_persistence": metrics.mae(y, frame["b1_persistence"].to_numpy(dtype="float64")),
        }
        rec["skill_vs_persistence"] = metrics.skill(rec["mae"], rec["mae_persistence"])
        if p != "static" and "static" in pooled:
            both = frame[["y", "yhat"]].join(
                pooled["static"]["yhat"].rename("yhat_static"), how="inner"
            )
            diff = paired_mae_difference(both, "yhat", "yhat_static", cfg)
            rec["mae_minus_static"] = diff["mae_difference_a_minus_b"]
            rec["mae_minus_static_lo"] = diff["difference_lo"]
            rec["mae_minus_static_hi"] = diff["difference_hi"]
        w = windows[windows["policy"] == p]
        rec["windows"] = len(w)
        rec["windows_with_drift_alarm"] = int(w["drift_alarm"].sum())
        rec["windows_with_performance_alarm"] = int(w["performance_alarm"].sum())
        rec["windows_with_both"] = int((w["drift_alarm"] & w["performance_alarm"]).sum())
        rec["retrainings_or_promotions"] = int(w["action"].str.contains("promoted|retrained").sum())
        records.append(rec)
    return pd.DataFrame(records)
