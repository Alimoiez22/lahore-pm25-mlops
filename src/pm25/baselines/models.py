"""Baselines B1 to B3. They are reported next to every model result.

B1 persistence: the last value known at the issue time (for the daily target: the newest
   24-hour mean).
B2 seasonal naive: the newest known value at the same hour of day ("yesterday") and at
   the same hour of week ("last week"). For the daily target: the newest finished day
   and the same weekday one week back.
B3 climatology: mean per (hour of day, month) of the TRAINING rows only. For the daily
   target: mean per month. A month never seen in training falls back to the mean over
   all training rows of that hour, then to the overall training mean.

B1 and B2 are computed in the feature pipeline (they need the raw series); this module
holds the fitted climatology and the list of baseline columns.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

BASELINE_COLUMNS = {
    "B1 persistence": "b1_persistence",
    "B2 seasonal naive (yesterday)": "b2_same_hour_yesterday",
    "B2 seasonal naive (last week)": "b2_same_hour_last_week",
    "B3 climatology": "b3_climatology",
}


@dataclass(frozen=True)
class Climatology:
    """Hour-of-day x month means of the target, learned from training rows."""

    by_hour_month: dict[tuple[int, int], float]
    by_hour: dict[int, float]
    overall: float

    @classmethod
    def fit(cls, rows: pd.DataFrame) -> Climatology:
        """Fit on training rows (columns ``y``, ``local_hour``, ``local_month``)."""
        if rows.empty:
            raise ValueError("climatology needs at least one training row")
        y = rows["y"].astype("float64")
        hm = y.groupby([rows["local_hour"].to_numpy(), rows["local_month"].to_numpy()]).mean()
        h = y.groupby(rows["local_hour"].to_numpy()).mean()
        return cls(
            {(int(k[0]), int(k[1])): float(v) for k, v in hm.items()},  # type: ignore[index]
            {int(k): float(v) for k, v in h.items()},  # type: ignore[call-overload]
            float(y.mean()),
        )

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        """Climatological value for each row's target hour and month."""
        hours = rows["local_hour"].to_numpy()
        months = rows["local_month"].to_numpy()
        out = np.empty(len(rows), dtype="float64")
        for i, (hour, month) in enumerate(zip(hours, months, strict=True)):
            key = (int(hour), int(month))
            if key in self.by_hour_month:
                out[i] = self.by_hour_month[key]
            else:
                out[i] = self.by_hour.get(int(hour), self.overall)
        return out
