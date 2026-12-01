"""Rolling-origin (expanding window) splits and the final test split.

A fold trains on every row whose TARGET time is before the fold start and validates on
issue times from the fold start whose target time is before the fold end. Because the
training side is cut on the target time, no training label overlaps the validation
period (this is the "purge" needed for multi-hour horizons).
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from pm25.config import Split


def ts(day: str) -> pd.Timestamp:
    """UTC timestamp of a local calendar date string (used as a period boundary)."""
    return pd.Timestamp(day, tz="UTC")


def end_exclusive(day: str) -> pd.Timestamp:
    """Exclusive end for an inclusive end date."""
    return ts(day) + pd.Timedelta(days=1)


@dataclass(frozen=True)
class Fold:
    """One rolling-origin fold."""

    name: str
    train_start: pd.Timestamp
    train_end: pd.Timestamp  # exclusive; also the validation start
    valid_end: pd.Timestamp  # exclusive


def rolling_folds(split: Split) -> list[Fold]:
    """Expanding-window folds defined by the fold start dates of a split."""
    starts = [ts(s) for s in split.fold_starts]
    ends = [*starts[1:], ts(split.fold_end)]
    dev_start = ts(split.dev_start)
    folds = []
    for i, (start, end) in enumerate(zip(starts, ends, strict=True), start=1):
        if not dev_start < start < end:
            raise ValueError(f"fold {i} has an empty training or validation period")
        folds.append(Fold(f"fold{i}", dev_start, start, end))
    if ends[-1] > end_exclusive(split.dev_end):
        raise ValueError("the last fold ends after the development period")
    return folds


def final_fold(split: Split) -> Fold:
    """The final split: train on the whole development period, score the test period."""
    train_end = end_exclusive(split.dev_end)
    test_start = ts(split.test_start)
    if test_start < train_end:
        raise ValueError("the test period overlaps the development period")
    return Fold("test", ts(split.dev_start), test_start, end_exclusive(split.test_end))
