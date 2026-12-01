"""Champion versus challenger on the same holdout, and the promotion rule.

Rule (config/monitoring.yaml, ``retraining``):
* The holdout is the last ``holdout_days`` before the challenger's cut-off. The
  challenger is trained without it, and a champion that was trained on any part of it
  cannot be compared (the comparison is refused).
* Both bundles are scored on the same rows (fixed issue times, common support).
* The decision number is the mean over targets of MAE(challenger) / MAE(champion).
  The challenger wins if it is at most ``1 - min_relative_improvement``.
* With no champion, the challenger must beat B1 persistence by the same margin.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from pm25.config import Config
from pm25.data.load import StationData
from pm25.evaluate import metrics
from pm25.features.build import build, evaluation_rows
from pm25.train.bundle import ForecastBundle


@dataclass(frozen=True)
class Comparison:
    """Outcome of one champion/challenger comparison."""

    holdout_start: str
    holdout_end: str
    n_rows: dict[str, int]
    mae_challenger: dict[str, float]
    mae_reference: dict[str, float]
    reference: str  # "champion" or "B1 persistence"
    mean_mae_ratio: float
    required_ratio: float
    challenger_wins: bool
    reason: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def holdout_mae(
    bundle: ForecastBundle,
    station: StationData,
    cfg: Config,
    start: pd.Timestamp,
    end: pd.Timestamp,
    frames: dict[str, pd.DataFrame] | None = None,
) -> tuple[dict[str, float], dict[str, float], dict[str, int]]:
    """MAE per target of a bundle and of persistence on issue times in [start, end)."""
    mode = cfg.features.feature_sets[bundle.feature_set].weather
    model_mae: dict[str, float] = {}
    base_mae: dict[str, float] = {}
    n_rows: dict[str, int] = {}
    for target in bundle.models:
        if frames is not None and target in frames:
            fr = frames[target]
            rows = fr[(fr.index >= start) & (fr["target_time"] < end)]
        else:
            rows = evaluation_rows(
                build(station, cfg, target, bundle.feature_set), start, end, mode
            )
        if rows.empty:
            continue
        y = rows["y"].to_numpy(dtype="float64")
        model_mae[target] = metrics.mae(y, bundle.models[target].predict_point(rows))
        base_mae[target] = metrics.mae(y, rows["b1_persistence"].to_numpy(dtype="float64"))
        n_rows[target] = len(rows)
    return model_mae, base_mae, n_rows


def compare(
    challenger: ForecastBundle,
    champion: ForecastBundle | None,
    station: StationData,
    cfg: Config,
    holdout_start: pd.Timestamp,
    holdout_end: pd.Timestamp,
    frames: dict[str, pd.DataFrame] | None = None,
) -> Comparison:
    """Apply the promotion rule. Never promotes; it only reports the outcome."""
    required = 1.0 - cfg.monitoring.retraining.min_relative_improvement

    def refused(reason: str) -> Comparison:
        return Comparison(
            holdout_start.isoformat(),
            holdout_end.isoformat(),
            {},
            {},
            {},
            "none",
            float("nan"),
            required,
            False,
            reason,
        )

    if pd.Timestamp(challenger.train_end) > holdout_start:
        return refused("refused: the challenger was trained on the holdout")
    if champion is not None and pd.Timestamp(champion.train_end) > holdout_start:
        return refused("refused: the champion was trained on part of the holdout")
    mae_c, mae_b1, n_rows = holdout_mae(
        challenger, station, cfg, holdout_start, holdout_end, frames
    )
    if not mae_c:
        return refused("refused: the holdout has no scored rows")
    if champion is None:
        ref, ref_name = mae_b1, "B1 persistence"
    else:
        ref, _, _ = holdout_mae(champion, station, cfg, holdout_start, holdout_end, frames)
        ref_name = "champion"
    shared = [t for t in mae_c if t in ref and ref[t] > 0]
    if not shared:
        return refused("refused: no target was scored for both models")
    ratio = float(np.mean([mae_c[t] / ref[t] for t in shared]))
    wins = ratio <= required
    reason = (
        f"mean MAE ratio challenger/{ref_name} = {ratio:.4f}; "
        f"needs <= {required:.4f}: {'passes' if wins else 'fails'}"
    )
    return Comparison(
        holdout_start.isoformat(),
        holdout_end.isoformat(),
        n_rows,
        {t: mae_c[t] for t in shared},
        {t: ref[t] for t in shared},
        ref_name,
        ratio,
        required,
        wins,
        reason,
    )
