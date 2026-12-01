"""Forecast metrics. All take plain numpy arrays of equal length.

Definitions (docs/PROBLEM.md repeats them):
* MAE, RMSE, median absolute error, bias (mean of forecast minus observed).
* Skill versus a reference forecast: 1 - MAE / MAE_ref. Above 0 = better than the
  reference. The MSE version (1 - MSE / MSE_ref) is reported too.
* Pinball (quantile) loss for level q: mean of max(q*(y - f), (q - 1)*(y - f)).
* Interval coverage: share of observations inside [lower, upper]; width: mean of
  upper - lower.
* Exceedance: observed and forecast values are compared with a threshold; precision and
  recall are for the event "above the threshold".
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

Arr = NDArray[np.float64]


def _check(y: Arr, f: Arr) -> None:
    if y.shape != f.shape:
        raise ValueError(f"shape mismatch: {y.shape} vs {f.shape}")
    if y.size == 0:
        raise ValueError("no rows to score")
    if np.isnan(y).any() or np.isnan(f).any():
        raise ValueError("metrics do not accept missing values; filter the rows first")


def mae(y: Arr, f: Arr) -> float:
    """Mean absolute error."""
    _check(y, f)
    return float(np.mean(np.abs(f - y)))


def rmse(y: Arr, f: Arr) -> float:
    """Root mean squared error."""
    _check(y, f)
    return float(np.sqrt(np.mean((f - y) ** 2)))


def median_ae(y: Arr, f: Arr) -> float:
    """Median absolute error."""
    _check(y, f)
    return float(np.median(np.abs(f - y)))


def bias(y: Arr, f: Arr) -> float:
    """Mean error, forecast minus observed."""
    _check(y, f)
    return float(np.mean(f - y))


def skill(error: float, error_ref: float) -> float:
    """1 - error / reference error. NaN when the reference error is zero."""
    if error_ref == 0:
        return float("nan")
    return 1.0 - error / error_ref


def pinball(y: Arr, f: Arr, q: float) -> float:
    """Mean pinball loss of quantile forecasts ``f`` for level ``q``."""
    _check(y, f)
    if not 0 < q < 1:
        raise ValueError("q must be between 0 and 1")
    diff = y - f
    return float(np.mean(np.maximum(q * diff, (q - 1) * diff)))


def coverage(y: Arr, lower: Arr, upper: Arr) -> float:
    """Share of observations inside the closed interval."""
    _check(y, lower)
    _check(y, upper)
    return float(np.mean((y >= lower) & (y <= upper)))


def mean_width(lower: Arr, upper: Arr) -> float:
    """Mean interval width."""
    _check(lower, upper)
    return float(np.mean(upper - lower))


def exceedance_counts(y: Arr, f: Arr, threshold: float) -> dict[str, int]:
    """Confusion counts for the event 'value above threshold'."""
    _check(y, f)
    obs = y > threshold
    pred = f > threshold
    return {
        "tp": int(np.sum(obs & pred)),
        "fp": int(np.sum(~obs & pred)),
        "fn": int(np.sum(obs & ~pred)),
        "tn": int(np.sum(~obs & ~pred)),
    }


def precision_recall(counts: dict[str, int]) -> tuple[float, float]:
    """Precision and recall; NaN when undefined (no predicted or no observed events)."""
    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    return precision, recall
