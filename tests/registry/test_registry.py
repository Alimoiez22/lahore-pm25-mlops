"""Audit log, promotion rule and the MLflow registry (local SQLite store)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from pm25.config import Config
from pm25.data.load import StationData
from pm25.evaluate.splits import end_exclusive, ts
from pm25.registry import audit
from pm25.registry import mlflow_registry as reg
from pm25.registry.compare import compare
from pm25.settings import Settings
from pm25.train.bundle import ForecastBundle, fit_bundle
from pm25.train.lgbm import ModelParams
from pm25.train.workflow import train_challenger
from tests.conftest import LOCATION

HOLD_START = pd.Timestamp("2024-01-01", tz="UTC")
HOLD_END = pd.Timestamp("2024-01-29", tz="UTC")


def test_audit_log_is_append_only_and_validated(tmp_path: Path) -> None:
    path = tmp_path / "audit.jsonl"
    audit.record(path, "compare", "tester", "m", {"a": 1})
    first = path.read_text(encoding="utf-8")
    audit.record(path, "promote", "tester", "m", {"b": 2}, when="2024-01-01T00:00:00+00:00")
    assert path.read_text(encoding="utf-8").startswith(first)
    events = audit.read(path)
    assert [e["action"] for e in events] == ["compare", "promote"]
    assert events[1]["event_time"] == "2024-01-01T00:00:00+00:00"
    assert all({"recorded_utc", "actor", "git_commit", "details"} <= set(e) for e in events)
    with pytest.raises(ValueError):
        audit.record(path, "delete_everything", "tester", "m", {})
    with pytest.raises(ValueError):
        audit.record(path, "promote", "  ", "m", {})
    assert len(audit.read(path)) == 2


def test_first_champion_must_beat_persistence(
    cfg: Config, station: StationData, bundle: ForecastBundle
) -> None:
    result = compare(bundle, None, station, cfg, HOLD_START, HOLD_END)
    assert result.reference == "B1 persistence"
    assert result.mean_mae_ratio > 0
    assert result.challenger_wins == (result.mean_mae_ratio <= result.required_ratio)
    assert set(result.mae_challenger) == set(cfg.features.targets)


def test_a_model_is_not_better_than_itself(
    cfg: Config, station: StationData, bundle: ForecastBundle
) -> None:
    result = compare(bundle, bundle, station, cfg, HOLD_START, HOLD_END)
    assert result.mean_mae_ratio == pytest.approx(1.0)
    assert result.challenger_wins is False


def test_comparison_is_refused_when_a_model_saw_the_holdout(
    cfg: Config, station: StationData, bundle: ForecastBundle
) -> None:
    seen = replace(bundle, train_end="2024-01-15T00:00:00+00:00")
    assert (
        "challenger was trained on the holdout"
        in compare(seen, None, station, cfg, HOLD_START, HOLD_END).reason
    )
    result = compare(bundle, seen, station, cfg, HOLD_START, HOLD_END)
    assert result.challenger_wins is False
    assert "champion was trained on part of the holdout" in result.reason


@pytest.mark.slow
def test_register_promote_and_load_with_mlflow(
    cfg: Config, station: StationData, settings: Settings, small_params: dict[str, ModelParams]
) -> None:
    cutoff = end_exclusive(cfg.train.splits[str(LOCATION)].dev_end)
    challenger, version, metrics = train_challenger(station, cfg, settings, cutoff, small_params)
    assert version == "1"
    assert reg.alias_version(settings, LOCATION, reg.CHALLENGER) == "1"
    assert reg.alias_version(settings, LOCATION, reg.CHAMPION) is None
    assert metrics["holdout_mae_h24"] > 0
    assert pd.Timestamp(challenger.train_end) == cutoff - pd.Timedelta(
        days=cfg.monitoring.retraining.holdout_days
    )
    start = pd.Timestamp(challenger.notes["holdout_start"])
    end = pd.Timestamp(challenger.notes["holdout_end"])
    result = compare(challenger, None, station, cfg, start, end)

    # No approver: refused, and the refusal is in the audit log.
    assert reg.promote(settings, LOCATION, result, "", "no name given") is False
    assert reg.alias_version(settings, LOCATION, reg.CHAMPION) is None

    # A failed comparison is refused even with an approver.
    failed = replace(result, challenger_wins=False, reason="forced failure for the test")
    assert reg.promote(settings, LOCATION, failed, "tester", "should not pass") is False
    assert reg.alias_version(settings, LOCATION, reg.CHAMPION) is None

    passed = replace(result, challenger_wins=True)
    assert reg.promote(settings, LOCATION, passed, "tester", "first champion") is True
    assert reg.alias_version(settings, LOCATION, reg.CHAMPION) == "1"
    assert reg.alias_version(settings, LOCATION, reg.CHALLENGER) is None

    loaded, loaded_version = reg.load_bundle(settings, LOCATION, reg.CHAMPION)
    assert loaded_version == "1"
    assert loaded.feature_hashes == challenger.feature_hashes
    assert loaded.train_end == challenger.train_end

    actions = [e["action"] for e in audit.read(settings.audit_log)]
    assert actions == ["register_challenger", "refuse_promotion", "refuse_promotion", "promote"]
    promote_event = audit.read(settings.audit_log)[-1]
    assert promote_event["actor"] == "tester"
    assert promote_event["details"]["challenger_version"] == "1"


def test_bundle_round_trip(bundle: ForecastBundle, tmp_path: Path) -> None:
    path = tmp_path / "b.joblib"
    bundle.save(path)
    again = ForecastBundle.load(path)
    assert again.feature_hashes == bundle.feature_hashes
    assert list(again.models) == list(bundle.models)
    ref = bundle.reference["h24"]
    assert "yhat" in ref.columns and len(ref) > 100


def test_training_is_deterministic(
    cfg: Config, station: StationData, small_params: dict[str, ModelParams], bundle: ForecastBundle
) -> None:
    split = cfg.train.splits[str(LOCATION)]
    again = fit_bundle(
        station,
        cfg,
        cfg.features.main_feature_set,
        ts(split.dev_start),
        end_exclusive(split.dev_end),
        small_params,
        targets=["h24"],
    )
    a = again.reference["h24"]["yhat"].to_numpy()
    b = bundle.reference["h24"]["yhat"].to_numpy()
    assert (a == b).all()
