"""Drift statistics, implemented here so that they can be tested line by line.

* PSI (population stability index): the reference sample is cut into quantile bins;
  PSI = sum over bins of (p_cur - p_ref) * ln(p_cur / p_ref). Empty bins are smoothed
  with a small constant. Common reading: below 0.1 stable, 0.1 to 0.2 moderate, above
  0.2 large (a rule of thumb, see Yurdakul and Naranjo 2020 for its statistical limits).
* Two-sample Kolmogorov-Smirnov test (scipy), as used for shift detection by
  Rabanser et al. 2019.

Calendar features are excluded from monitoring: they are known in advance and differ
between any two windows by construction.

Evidently offers the same statistics; this project does not depend on it (DECISIONS D15).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy import stats

from pm25.config import MonitoringConfig

Arr = NDArray[np.float64]
EPS = 1e-4
MIN_SAMPLE = 20


def psi(reference: Arr, current: Arr, bins: int = 10) -> float:
    """Population stability index of ``current`` against ``reference`` (NaNs dropped)."""
    ref = reference[~np.isnan(reference)]
    cur = current[~np.isnan(current)]
    if ref.size < MIN_SAMPLE or cur.size < MIN_SAMPLE:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if edges.size < 3:  # (almost) constant reference: compare "same value" vs "other"
        same_ref = float(np.mean(ref == ref[0]))
        same_cur = float(np.mean(cur == ref[0]))
        p_ref = np.array([same_ref, 1 - same_ref])
        p_cur = np.array([same_cur, 1 - same_cur])
    else:
        inner = edges[1:-1]
        p_ref = np.bincount(np.searchsorted(inner, ref, side="right"), minlength=inner.size + 1)
        p_cur = np.bincount(np.searchsorted(inner, cur, side="right"), minlength=inner.size + 1)
        p_ref = p_ref / ref.size
        p_cur = p_cur / cur.size
    p_ref = np.clip(p_ref, EPS, None)
    p_cur = np.clip(p_cur, EPS, None)
    return float(np.sum((p_cur - p_ref) * np.log(p_cur / p_ref)))


def ks_pvalue(reference: Arr, current: Arr) -> tuple[float, float]:
    """KS statistic and p-value (NaNs dropped); NaN when a sample is too small."""
    ref = reference[~np.isnan(reference)]
    cur = current[~np.isnan(current)]
    if ref.size < MIN_SAMPLE or cur.size < MIN_SAMPLE:
        return float("nan"), float("nan")
    result = stats.ks_2samp(ref, cur)
    return float(result.statistic), float(result.pvalue)


def monitored_features(columns: list[str]) -> list[str]:
    """Model features that are monitored (everything except calendar features)."""
    return [c for c in columns if not c.startswith("cal_") and c not in ("y", "yhat")]


def feature_drift(
    reference: pd.DataFrame, current: pd.DataFrame, cfg: MonitoringConfig
) -> pd.DataFrame:
    """Per feature: PSI, KS statistic, KS p-value and the two drift flags."""
    records = []
    for name in monitored_features(list(reference.columns)):
        ref = reference[name].to_numpy(dtype="float64")
        cur = current[name].to_numpy(dtype="float64")
        value = psi(ref, cur, cfg.psi_bins)
        stat, p = ks_pvalue(ref, cur)
        records.append(
            {
                "feature": name,
                "psi": value,
                "ks_statistic": stat,
                "ks_pvalue": p,
                "missing_share_reference": float(np.mean(np.isnan(ref))) if ref.size else np.nan,
                "missing_share_current": float(np.mean(np.isnan(cur))) if cur.size else np.nan,
                "psi_alarm": bool(value >= cfg.psi_alarm) if not np.isnan(value) else False,
                "ks_alarm": bool(p < cfg.ks_alpha) if not np.isnan(p) else False,
            }
        )
    return pd.DataFrame(records)


def summarise(
    table: pd.DataFrame, prediction_psi: float, cfg: MonitoringConfig
) -> dict[str, object]:
    """Window-level drift summary and the drift alarm."""
    scored = table[table["psi"].notna()]
    share = float(scored["psi_alarm"].mean()) if len(scored) else float("nan")
    ks_share = float(scored["ks_alarm"].mean()) if len(scored) else float("nan")
    pred_alarm = bool(prediction_psi >= cfg.psi_alarm) if not np.isnan(prediction_psi) else False
    feat_alarm = bool(share >= cfg.drift_share_alarm) if not np.isnan(share) else False
    top = scored.nlargest(3, "psi")["feature"].tolist() if len(scored) else []
    return {
        "n_features_scored": len(scored),
        "share_features_psi_alarm": share,
        "share_features_ks_alarm": ks_share,
        "max_feature_psi": float(scored["psi"].max()) if len(scored) else float("nan"),
        "top_drifting_features": ";".join(top),
        "prediction_psi": prediction_psi,
        "feature_drift_alarm": feat_alarm,
        "prediction_drift_alarm": pred_alarm,
        "drift_alarm": feat_alarm or pred_alarm,
    }


def reference_subset(
    reference: pd.DataFrame,
    scheme: str,
    window_start: pd.Timestamp,
    window_end: pd.Timestamp,
    cfg: MonitoringConfig,
) -> pd.DataFrame:
    """Rows of the training reference used for one window.

    ``recent_year``: the last ``reference_days`` days of training data.
    ``same_season``: the same calendar window in earlier years (window shifted back by
    whole years, widened by 15 days on both sides). Empty if training has no such days.
    """
    index = pd.DatetimeIndex(reference.index)
    if scheme == "recent_year":
        start = index.max() - pd.Timedelta(days=cfg.reference_days)
        return reference[index >= start]
    if scheme == "same_season":
        pad = pd.Timedelta(days=15)
        mask = np.zeros(len(reference), dtype=bool)
        for years in range(1, 12):
            shift = pd.DateOffset(years=years)
            lo, hi = window_start - shift - pad, window_end - shift + pad
            mask |= np.asarray((index >= lo) & (index < hi))
        return reference[mask]
    raise ValueError(f"unknown reference scheme {scheme!r}")
