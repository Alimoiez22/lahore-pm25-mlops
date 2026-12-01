"""Operational monitoring report for one window (``pm25 monitor``).

Reads the champion's training reference, the feature rows of the window and the stored
batch forecasts. Writes a Markdown report and a CSV of per-feature drift, and records a
retraining proposal in the audit log when the policy asks for one. It never retrains.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from pm25.config import Config
from pm25.data.load import StationData
from pm25.evaluate import metrics
from pm25.features.build import build
from pm25.forecast import store
from pm25.monitor import drift
from pm25.monitor.policy import WindowHealth, decide
from pm25.registry import audit
from pm25.settings import Settings
from pm25.train.bundle import ForecastBundle


def _labelled_forecasts(
    settings: Settings,
    station: StationData,
    target: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    labels_until: pd.Timestamp,
) -> pd.DataFrame:
    """Stored batch forecasts of the window joined with labels that have arrived."""
    table = store.read(settings.forecast_db, station.location_id)
    table = table[
        (table["source"] == "batch")
        & (table["target"] == target)
        & (table["status"] == "ok")
        & (table["issue_time_utc"] >= start)
        & (table["issue_time_utc"] < end)
        & (table["target_time_utc"] <= labels_until)
    ]
    table = table.sort_values("created_utc").drop_duplicates("issue_time_utc", keep="last")
    pm = station.hourly["pm25"]
    out = table[["issue_time_utc", "target_time_utc", "yhat"]].copy()
    out["y"] = pm.reindex(pd.DatetimeIndex(out["target_time_utc"])).to_numpy()
    out["b1"] = pm.reindex(pd.DatetimeIndex(out["issue_time_utc"])).to_numpy()
    return out.dropna(subset=["y", "yhat", "b1"])


def monitoring_report(
    bundle: ForecastBundle,
    model_name: str,
    model_version: str,
    station: StationData,
    cfg: Config,
    settings: Settings,
    as_of: pd.Timestamp,
) -> dict[str, Any]:
    """Drift of the window ending at ``as_of`` and performance on arrived labels."""
    mon = cfg.monitoring
    scheme: str = mon.policy_reference_scheme
    target = f"h{mon.monitored_horizon_h}"
    start = as_of - pd.Timedelta(days=mon.window_days)
    frame = build(station, cfg, target, bundle.feature_set).frame
    current = frame[
        (frame["is_issue_time"] & frame["eligible"]).to_numpy()
        & (frame.index >= start)
        & (frame.index < as_of)
    ]
    names = bundle.models[target].feature_names
    cur = current[names].copy()
    cur["yhat"] = bundle.models[target].predict_point(current) if len(current) else np.nan
    reference = bundle.reference[target]
    ref = drift.reference_subset(reference, scheme, start, as_of, mon)
    used_scheme = scheme
    if len(ref) < drift.MIN_SAMPLE:
        ref = drift.reference_subset(reference, "recent_year", start, as_of, mon)
        used_scheme = "recent_year (fallback)"
    table = drift.feature_drift(ref, cur, mon)
    pred_psi = drift.psi(
        ref["yhat"].to_numpy(dtype="float64"), cur["yhat"].to_numpy(dtype="float64"), mon.psi_bins
    )
    summary = drift.summarise(table, pred_psi, mon)

    labels_until = as_of - pd.Timedelta(days=mon.label_delay_days)
    scored = _labelled_forecasts(settings, station, target, start, as_of, labels_until)
    mae = mae_b1 = float("nan")
    if len(scored):
        y = scored["y"].to_numpy(dtype="float64")
        mae = metrics.mae(y, scored["yhat"].to_numpy(dtype="float64"))
        mae_b1 = metrics.mae(y, scored["b1"].to_numpy(dtype="float64"))
    reference_mae = float(bundle.notes.get("holdout_mae", float("nan")))
    health = WindowHealth(bool(summary["drift_alarm"]), len(scored), mae, mae_b1, reference_mae)
    proposal = decide(health, mon)

    out_dir = settings.runtime_dir / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"monitoring_{station.location_id}_{as_of.date().isoformat()}"
    table.sort_values("psi", ascending=False).to_csv(
        out_dir / f"{stem}_features.csv", index=False, lineterminator="\n", float_format="%.6g"
    )
    report = _markdown(
        model_name,
        model_version,
        station.location_id,
        start,
        as_of,
        used_scheme,
        len(ref),
        len(cur),
        summary,
        table,
        len(scored),
        mae,
        mae_b1,
        reference_mae,
        proposal.reasons,
        proposal.propose_retraining,
        labels_until,
    )
    path = out_dir / f"{stem}.md"
    path.write_text(report, encoding="utf-8", newline="\n")
    if proposal.propose_retraining:
        audit.record(
            settings.audit_log,
            "retraining_proposal",
            "pm25 monitor",
            model_name,
            {
                "window_end": as_of.isoformat(),
                "reasons": list(proposal.reasons),
                "report": path.name,
            },
        )
    return {
        "report": str(path),
        "propose_retraining": proposal.propose_retraining,
        "reasons": list(proposal.reasons),
        "n_labelled": len(scored),
        "mae": mae,
        **summary,
    }


def _markdown(
    model_name: str,
    version: str,
    location_id: int,
    start: pd.Timestamp,
    end: pd.Timestamp,
    scheme: str,
    n_ref: int,
    n_cur: int,
    summary: dict[str, object],
    table: pd.DataFrame,
    n_scored: int,
    mae: float,
    mae_b1: float,
    reference_mae: float,
    reasons: tuple[str, ...],
    propose: bool,
    labels_until: pd.Timestamp,
) -> str:
    def num(value: float) -> str:
        return "not available" if np.isnan(value) else f"{value:.2f}"

    lines = [
        f"# Monitoring report, location {location_id}",
        "",
        f"Model `{model_name}` version {version}. Window {start.date()} to "
        f"{(end - pd.Timedelta(days=1)).date()}. Generated by `pm25 monitor`.",
        "",
        "## Drift (no labels needed)",
        "",
        f"- Reference: {scheme}, {n_ref} rows. Window: {n_cur} rows.",
        f"- Features scored: {summary['n_features_scored']}",
        f"- Share of features with PSI alarm: {float(summary['share_features_psi_alarm']):.3f}",  # type: ignore[arg-type]
        f"- Share of features with KS alarm: {float(summary['share_features_ks_alarm']):.3f}",  # type: ignore[arg-type]
        f"- Prediction PSI: {float(summary['prediction_psi']):.3f}",  # type: ignore[arg-type]
        f"- Drift alarm: {summary['drift_alarm']}",
        "",
        "| feature | PSI | KS p-value |",
        "|---|---|---|",
    ]
    for _, row in table.sort_values("psi", ascending=False).head(10).iterrows():
        lines.append(f"| {row['feature']} | {row['psi']:.3f} | {row['ks_pvalue']:.4f} |")
    lines += [
        "",
        f"## Performance (labels arrived up to {labels_until.date()})",
        "",
        f"- Forecasts with labels: {n_scored}",
        f"- MAE: {num(mae)}; B1 persistence MAE: {num(mae_b1)}; "
        f"champion's holdout MAE at training time: {num(reference_mae)}",
        "",
        "## Policy",
        "",
        f"- Retraining proposal: {'YES' if propose else 'no'}"
        + (f" ({'; '.join(reasons)})" if reasons else ""),
        "- A proposal is only a request. A person must approve it, and a challenger must "
        "beat the champion on the holdout before it is promoted.",
        "",
    ]
    return "\n".join(lines)
