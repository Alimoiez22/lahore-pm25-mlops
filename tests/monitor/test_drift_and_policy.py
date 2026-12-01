"""Drift statistics, the retraining policy and a replay on the fixture."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pm25.config import Config
from pm25.data.load import StationData
from pm25.monitor import drift
from pm25.monitor.policy import WindowHealth, decide, performance_alarm
from pm25.monitor.replay import POLICIES, run_replay
from pm25.registry import audit
from pm25.train.lgbm import ModelParams


def test_psi_is_zero_for_the_same_sample_and_grows_with_the_shift() -> None:
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 5000)
    assert drift.psi(ref, ref) == pytest.approx(0.0, abs=1e-12)
    same = drift.psi(ref, rng.normal(0, 1, 5000))
    small = drift.psi(ref, rng.normal(0.3, 1, 5000))
    large = drift.psi(ref, rng.normal(1.5, 1, 5000))
    assert same < 0.02 < small < large
    assert large > 0.2


def test_psi_by_hand_with_two_bins() -> None:
    ref = np.array([0.0] * 50 + [1.0] * 50)
    cur = np.array([0.0] * 20 + [1.0] * 80)
    # Two bins split at the median edge: reference 50/50, current 20/80.
    expected = (0.2 - 0.5) * np.log(0.2 / 0.5) + (0.8 - 0.5) * np.log(0.8 / 0.5)
    assert drift.psi(ref, cur, bins=2) == pytest.approx(expected)


def test_psi_ignores_missing_values_and_needs_enough_rows() -> None:
    rng = np.random.default_rng(1)
    ref = rng.normal(0, 1, 500)
    cur = np.concatenate([rng.normal(0, 1, 500), np.full(100, np.nan)])
    assert drift.psi(ref, cur) < 0.1
    assert np.isnan(drift.psi(ref, cur[:5]))
    assert np.isnan(drift.psi(np.full(100, np.nan), cur))


def test_psi_with_a_constant_reference() -> None:
    ref = np.zeros(100)
    assert drift.psi(ref, np.zeros(50)) == pytest.approx(0.0, abs=1e-9)
    assert drift.psi(ref, np.ones(50)) > 1


def test_ks_detects_a_shift() -> None:
    rng = np.random.default_rng(2)
    ref = rng.normal(0, 1, 800)
    _, p_same = drift.ks_pvalue(ref, rng.normal(0, 1, 800))
    stat, p_shift = drift.ks_pvalue(ref, rng.normal(1, 1, 800))
    assert p_same > 0.01
    assert p_shift < 1e-6 and stat > 0.3


def test_feature_drift_table_and_summary(cfg: Config) -> None:
    rng = np.random.default_rng(3)
    ref = pd.DataFrame(
        {
            "pm_lag_0": rng.normal(100, 20, 600),
            "wx_temperature_2m": rng.normal(20, 5, 600),
            "pm_roll24_mean": rng.normal(100, 15, 600),
            "cal_target_dow": rng.integers(0, 7, 600),
            "yhat": rng.normal(100, 15, 600),
            "y": rng.normal(100, 20, 600),
        }
    )
    cur = ref.sample(200, random_state=1).copy()
    cur["pm_lag_0"] = cur["pm_lag_0"] + 60
    table = drift.feature_drift(ref, cur, cfg.monitoring).set_index("feature")
    assert list(table.index) == ["pm_lag_0", "wx_temperature_2m", "pm_roll24_mean"]
    assert table.loc["pm_lag_0", "psi_alarm"] and table.loc["pm_lag_0", "ks_alarm"]
    assert not table.loc["wx_temperature_2m", "psi_alarm"]
    summary = drift.summarise(table.reset_index(), 0.01, cfg.monitoring)
    assert summary["share_features_psi_alarm"] == pytest.approx(1 / 3)
    assert summary["feature_drift_alarm"] is True  # 1/3 >= 0.3
    assert summary["prediction_drift_alarm"] is False
    assert summary["top_drifting_features"].startswith("pm_lag_0")  # type: ignore[union-attr]
    quiet = drift.summarise(drift.feature_drift(ref, ref, cfg.monitoring), 0.0, cfg.monitoring)
    assert quiet["drift_alarm"] is False


def test_reference_schemes(cfg: Config) -> None:
    index = pd.date_range("2021-01-01T13:00:00Z", "2023-12-31T13:00:00Z", freq="D")
    ref = pd.DataFrame({"x": np.arange(len(index), dtype=float)}, index=index)
    start, end = pd.Timestamp("2024-11-01", tz="UTC"), pd.Timestamp("2024-12-01", tz="UTC")
    recent = drift.reference_subset(ref, "recent_year", start, end, cfg.monitoring)
    assert recent.index.min() >= index.max() - pd.Timedelta(days=cfg.monitoring.reference_days)
    season = drift.reference_subset(ref, "same_season", start, end, cfg.monitoring)
    assert set(season.index.month) <= {10, 11, 12}
    assert set(season.index.year) == {2021, 2022, 2023}
    with pytest.raises(ValueError):
        drift.reference_subset(ref, "other", start, end, cfg.monitoring)


def test_policy_proposes_but_never_decides(cfg: Config) -> None:
    mon = cfg.monitoring
    healthy = WindowHealth(False, 50, 10.0, 15.0, 10.0)
    assert decide(healthy, mon).propose_retraining is False
    drifted = decide(WindowHealth(True, 50, 10.0, 15.0, 10.0), mon)
    assert drifted.propose_retraining and not drifted.performance_alarm
    assert drifted.reasons == ("drift alarm",)
    worse = decide(WindowHealth(False, 50, 13.0, 15.0, 10.0), mon)
    assert worse.propose_retraining and worse.performance_alarm
    no_skill, reasons = performance_alarm(WindowHealth(False, 50, 16.0, 15.0, 20.0), mon)
    assert no_skill and "skill" in reasons[0]
    # Too few labels: the performance alarm stays silent, drift can still fire.
    few = decide(WindowHealth(False, 5, 99.0, 15.0, 10.0), mon)
    assert few.propose_retraining is False


@pytest.mark.slow
def test_replay_on_the_fixture(
    cfg: Config, station: StationData, small_params: dict[str, ModelParams], tmp_path: Path
) -> None:
    spec = cfg.monitoring.replays[0]
    audit_path = tmp_path / "audit.jsonl"
    windows, summary = run_replay(spec, station, cfg, small_params, audit_path)
    assert set(windows["policy"]) == set(POLICIES)
    per_policy = windows.groupby("policy")["window"].nunique()
    assert per_policy.nunique() == 1 and per_policy.iloc[0] >= 4
    static = windows[windows["policy"] == "static"]
    assert (static["champion_at_window_start"] == "v1").all()
    assert (static["action"] == "none").all()
    # Drift is known at the window end, labels only label_delay_days later.
    gap = pd.to_datetime(windows["labels_known_at"]) - pd.to_datetime(windows["drift_known_at"])
    assert (gap == pd.Timedelta(days=cfg.monitoring.label_delay_days)).all()
    # The first champion never saw the replay period.
    assert (pd.to_datetime(static["champion_train_end"]) < pd.Timestamp(spec.replay_start)).all()
    guarded = windows[windows["policy"] == "guarded"]
    acted = guarded[guarded["action"] != "none"]
    assert (acted["alarm_reasons"] != "").all(), "guarded acts only after an alarm"
    events = audit.read(audit_path)
    actions = [e["action"] for e in events]
    assert actions.count("promote") == int(guarded["action"].str.contains("promoted").sum())
    assert actions.count("retraining_proposal") == len(acted)
    for i, action in enumerate(actions):
        if action == "promote":
            assert actions[i - 1] == "compare" and actions[i - 2] == "proposal_approved"
    assert set(summary["policy"]) == set(POLICIES)
    assert (summary["mae"] > 0).all()
