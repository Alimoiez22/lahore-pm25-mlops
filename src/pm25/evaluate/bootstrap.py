"""Moving block bootstrap over issue days.

Forecast errors on neighbouring days are correlated, so resampling single rows would
give intervals that are too narrow. Whole blocks of consecutive issue days are resampled
instead (Kunsch 1989). Days are ordered by date; gaps in the calendar are ignored, so a
block is ``block_days`` consecutive AVAILABLE issue days. Blocks wrap around the end.

Every statistic here is a function of per-day sums (for example MAE = sum of absolute
errors / number of rows), so a resample only needs to add up day totals.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from numpy.typing import NDArray

Arr = NDArray[np.float64]
Stat = Callable[[Arr], float]


def daily_sums(days: pd.DatetimeIndex, columns: dict[str, Arr]) -> tuple[Arr, list[str]]:
    """Sum each column per day. Returns (matrix [n_days, n_cols], column names)."""
    frame = pd.DataFrame(columns)
    frame["_day"] = days.to_numpy()
    sums = frame.groupby("_day", sort=True).sum()
    return sums.to_numpy(dtype="float64"), list(sums.columns)


def block_indices(n_days: int, block_days: int, rng: np.random.Generator) -> NDArray[np.int64]:
    """Day positions of one resample: random block starts, wrapped, cut to n_days."""
    if n_days <= 0:
        raise ValueError("no days to resample")
    block = max(1, min(block_days, n_days))
    n_blocks = int(np.ceil(n_days / block))
    starts = rng.integers(0, n_days, size=n_blocks)
    idx = (starts[:, None] + np.arange(block)[None, :]) % n_days
    return idx.reshape(-1)[:n_days].astype(np.int64)


def bootstrap_ci(
    sums: Arr,
    stat: Stat,
    n_resamples: int,
    block_days: int,
    ci_level: float,
    seed: int,
) -> tuple[float, float, float]:
    """Point value and percentile interval of ``stat(total of the day sums)``."""
    rng = np.random.default_rng(seed)
    point = stat(sums.sum(axis=0))
    n_days = sums.shape[0]
    values = np.empty(n_resamples, dtype="float64")
    for b in range(n_resamples):
        values[b] = stat(sums[block_indices(n_days, block_days, rng)].sum(axis=0))
    alpha = (1 - ci_level) / 2
    lo, hi = np.nanquantile(values, [alpha, 1 - alpha])
    return float(point), float(lo), float(hi)
