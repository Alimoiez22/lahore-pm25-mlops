"""Metrics, bootstrap, splits and scoring, checked against values worked out by hand."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pm25.baselines.models import Climatology
from pm25.config import Config, Split
from pm25.evaluate import metrics
from pm25.evaluate.bootstrap import block_indices, bootstrap_ci, daily_sums
from pm25.evaluate.report import (
    exceedance_table,
    method_label,
    paired_mae_difference,
    score_wide,
    season_of,
)
from pm25.evaluate.splits import final_fold, rolling_folds

Y = np.array([10.0, 20.0, 30.0, 40.0])
F = np.array([12.0, 18.0, 30.0, 50.0])


def test_point_metrics_by_hand() -> None:
    assert metrics.mae(Y, F) == pytest.approx(3.5)
    assert metrics.rmse(Y, F) == pytest.approx(np.sqrt((4 + 4 + 0 + 100) / 4))
    assert metrics.median_ae(Y, F) == pytest.approx(2.0)
    assert metrics.bias(Y, F) == pytest.approx(2.5)
    assert metrics.skill(3.5, 7.0) == pytest.approx(0.5)
    assert metrics.skill(7.0, 3.5) == pytest.approx(-1.0)
    assert np.isnan(metrics.skill(1.0, 0.0))


def test_pinball_loss_by_hand() -> None:
    y = np.array([10.0, 10.0])
    f = np.array([8.0, 14.0])
    # under-forecast by 2 costs q*2; over-forecast by 4 costs (1-q)*4
    assert metrics.pinball(y, f, 0.9) == pytest.approx((0.9 * 2 + 0.1 * 4) / 2)
    assert metrics.pinball(y, f, 0.5) == pytest.approx(metrics.mae(y, f) / 2)
    with pytest.raises(ValueError):
        metrics.pinball(y, f, 1.0)


def test_coverage_and_width() -> None:
    lower = np.array([5.0, 25.0, 29.0, 0.0])
    upper = np.array([15.0, 30.0, 30.0, 39.0])
    assert metrics.coverage(Y, lower, upper) == pytest.approx(0.5)
    assert metrics.mean_width(lower, upper) == pytest.approx((10 + 5 + 1 + 39) / 4)


def test_exceedance_counts_precision_recall() -> None:
    counts = metrics.exceedance_counts(Y, F, 25.0)
    assert counts == {"tp": 2, "fp": 0, "fn": 0, "tn": 2}
    counts = metrics.exceedance_counts(Y, np.array([30.0, 30.0, 10.0, 30.0]), 25.0)
    assert counts == {"tp": 1, "fp": 2, "fn": 1, "tn": 0}
    precision, recall = metrics.precision_recall(counts)
    assert precision == pytest.approx(1 / 3)
    assert recall == pytest.approx(0.5)
    p, r = metrics.precision_recall({"tp": 0, "fp": 0, "fn": 0, "tn": 4})
    assert np.isnan(p) and np.isnan(r)


def test_metrics_reject_missing_values_and_empty_input() -> None:
    with pytest.raises(ValueError):
        metrics.mae(np.array([1.0, np.nan]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError):
        metrics.mae(np.array([]), np.array([]))
    with pytest.raises(ValueError):
        metrics.mae(Y, F[:3])


def test_block_indices_are_consecutive_and_wrap() -> None:
    rng = np.random.default_rng(1)
    idx = block_indices(10, 4, rng)
    assert len(idx) == 10
    assert idx.min() >= 0 and idx.max() < 10
    first_block = idx[:4]
    assert all((first_block[i + 1] - first_block[i]) % 10 == 1 for i in range(3))


def test_bootstrap_is_reproducible_and_brackets_the_point_value() -> None:
    rng = np.random.default_rng(0)
    days = pd.DatetimeIndex(np.repeat(pd.date_range("2024-01-01", periods=120), 2))
    err = np.abs(rng.normal(10, 3, 240))
    sums, names = daily_sums(days, {"n": np.ones(240), "abs": err})
    assert names == ["n", "abs"]
    assert sums.shape == (120, 2)

    def stat(s: np.ndarray) -> float:
        return float(s[1] / s[0])

    a = bootstrap_ci(sums, stat, 300, 7, 0.95, seed=5)
    b = bootstrap_ci(sums, stat, 300, 7, 0.95, seed=5)
    assert a == b
    point, lo, hi = a
    assert point == pytest.approx(err.mean())
    assert lo < point < hi
    assert hi - lo < 3


def test_block_bootstrap_is_wider_than_iid_for_correlated_errors() -> None:
    # Errors that stay high or low for 10 days in a row: resampling single days would
    # understate the uncertainty; blocks keep the runs together.
    rng = np.random.default_rng(3)
    level = np.repeat(rng.normal(10, 4, 20), 10)
    days = pd.DatetimeIndex(pd.date_range("2024-01-01", periods=200))
    sums, _ = daily_sums(days, {"n": np.ones(200), "abs": level})

    def stat(s: np.ndarray) -> float:
        return float(s[1] / s[0])

    _, lo1, hi1 = bootstrap_ci(sums, stat, 500, 1, 0.95, seed=1)
    _, lo10, hi10 = bootstrap_ci(sums, stat, 500, 10, 0.95, seed=1)
    assert (hi10 - lo10) > 1.5 * (hi1 - lo1)


def _split() -> Split:
    return Split(
        dev_start="2023-01-01",
        dev_end="2023-12-31",
        test_start="2024-01-01",
        test_end="2024-03-31",
        fold_starts=["2023-07-01", "2023-10-01"],
        fold_end="2024-01-01",
    )


def test_rolling_folds_expand_and_do_not_overlap() -> None:
    folds = rolling_folds(_split())
    assert [f.name for f in folds] == ["fold1", "fold2"]
    assert all(f.train_start == folds[0].train_start for f in folds)
    assert folds[0].valid_end == folds[1].train_end
    assert folds[0].train_end < folds[1].train_end
    final = final_fold(_split())
    assert final.train_end == pd.Timestamp("2024-01-01", tz="UTC")
    assert final.valid_end == pd.Timestamp("2024-04-01", tz="UTC")


def test_bad_splits_are_rejected() -> None:
    bad = _split().model_copy(update={"test_start": "2023-12-15"})
    with pytest.raises(ValueError, match="overlaps"):
        final_fold(bad)
    bad = _split().model_copy(update={"fold_end": "2024-02-01"})
    with pytest.raises(ValueError, match="after the development"):
        rolling_folds(bad)


def _wide(n_days: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(2)
    index = pd.date_range("2024-01-01T13:00:00Z", periods=n_days, freq="D", name="issue_time")
    y = rng.uniform(50, 150, n_days)
    wide = pd.DataFrame(
        {
            "location_id": 1,
            "target": "nextday",
            "fold": "test",
            "y": y,
            "target_time": index + pd.Timedelta(hours=30),
            "local_month": index.month,
            "b1_persistence": y + rng.normal(0, 30, n_days),
            "b2_same_hour_yesterday": y + rng.normal(0, 35, n_days),
            "b2_same_hour_last_week": y + rng.normal(0, 40, n_days),
            "b3_climatology": np.full(n_days, 100.0),
            "yhat__pm_only": y + rng.normal(0, 10, n_days),
            "yhat__wx_oracle": y + rng.normal(0, 5, n_days),
        },
        index=index,
    )
    wide["q10__pm_only"] = wide["yhat__pm_only"] - 15
    wide["q50__pm_only"] = wide["yhat__pm_only"]
    wide["q90__pm_only"] = wide["yhat__pm_only"] + 15
    return wide


def test_score_wide_reports_baselines_next_to_models(cfg: Config) -> None:
    scored = score_wide(_wide(), cfg).set_index("method")
    assert {
        "B1 persistence",
        "B2 seasonal naive (yesterday)",
        "B2 seasonal naive (last week)",
        "B3 climatology",
    } <= set(scored.index)
    model = method_label("pm_only", cfg)
    assert scored.loc["B1 persistence", "skill_mae_vs_persistence"] == pytest.approx(0.0)
    assert scored.loc[model, "skill_mae_vs_persistence"] > 0.3
    assert scored.loc[model, "mae_lo"] <= scored.loc[model, "mae"] <= scored.loc[model, "mae_hi"]
    assert 0 <= scored.loc[model, "coverage_q10_q90"] <= 1
    assert scored.loc[model, "mean_width_q10_q90"] == pytest.approx(30.0)
    assert (scored["n"] == 60).all()


def test_oracle_methods_are_always_labelled_as_upper_bound(cfg: Config) -> None:
    for name, fs in cfg.features.feature_sets.items():
        label = method_label(name, cfg)
        assert ("UPPER BOUND" in label) == fs.weather.startswith("oracle")
    assert "available at issue time" in method_label(cfg.features.main_feature_set, cfg)


def test_paired_difference_sign_and_interval(cfg: Config) -> None:
    out = paired_mae_difference(_wide(), "yhat__wx_oracle", "b1_persistence", cfg)
    assert out["mae_difference_a_minus_b"] < 0
    assert out["difference_lo"] <= out["mae_difference_a_minus_b"] <= out["difference_hi"]
    assert out["mae_a"] - out["mae_b"] == pytest.approx(out["mae_difference_a_minus_b"])


def test_exceedance_table_marks_the_who_guideline(cfg: Config) -> None:
    table = exceedance_table(_wide(), cfg)
    who = table[table["is_who_24h_guideline"]]
    assert (who["threshold_ugm3"] == 15.0).all()
    assert (who["observed_exceedances"] == 60).all()
    assert set(table["threshold_ugm3"]) == set(cfg.guidelines.analysis_thresholds_ugm3)


def test_season_labels(cfg: Config) -> None:
    months = pd.Series([1, 5, 10, 12, 7])
    assert list(season_of(months, cfg)) == [
        "smog season",
        "rest of year",
        "smog season",
        "smog season",
        "rest of year",
    ]


def test_climatology_fallbacks() -> None:
    rows = pd.DataFrame(
        {"y": [10.0, 20.0, 30.0], "local_hour": [6, 6, 18], "local_month": [1, 1, 2]}
    )
    clim = Climatology.fit(rows)
    ask = pd.DataFrame({"local_hour": [6, 6, 3], "local_month": [1, 7, 7]})
    assert list(clim.predict(ask)) == [15.0, 15.0, 20.0]
    with pytest.raises(ValueError):
        Climatology.fit(rows.iloc[:0])
