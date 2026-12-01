"""The experiment stages run end to end on the fixture and write what the docs rely on."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from pm25.config import Config
from pm25.evaluate import experiment as ex
from pm25.settings import FIXTURE_DIR


@pytest.fixture(scope="module")
def results(cfg: Config, tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("experiment")
    small = cfg.model_copy(
        update={
            "features": cfg.features.model_copy(update={"horizons_h": [1, 24]}),
            "train": cfg.train.model_copy(
                update={
                    "tuning": cfg.train.tuning.model_copy(update={"n_candidates": 1}),
                    "bootstrap": cfg.train.bootstrap.model_copy(update={"n_resamples": 30}),
                }
            ),
        }
    )
    paths = ex.Paths(FIXTURE_DIR, root / "results", root / "processed")
    for stage in ("coverage", "features", "tune", "cv"):
        ex.STAGES[stage](small, paths)
    ex.stage_test(small, paths, "pytest")
    ex.stage_latency(small, paths)
    return paths.results_dir


@pytest.mark.slow
def test_every_stage_writes_its_files_and_metadata(results: Path) -> None:
    expected = [
        "coverage_status.csv",
        "coverage_hourly.csv",
        "coverage_monthly.csv",
        "feature_sets.csv",
        "tuning.csv",
        "chosen_params.json",
        "cv_metrics_by_fold.csv",
        "cv_metrics_pooled.csv",
        "test_metrics.csv",
        "test_paired_differences.csv",
        "test_metrics_by_season.csv",
        "test_exceedance.csv",
        "test_worst_episodes.csv",
        "test_feature_importance.csv",
        "latency_metrics.csv",
        "test_touch_log.jsonl",
    ]
    for name in expected:
        assert (results / name).exists(), name
    for stage in ("coverage", "features", "tune", "cv", "test", "latency"):
        meta = json.loads((results / f"metadata_{stage}.json").read_text(encoding="utf-8"))
        assert {"git_commit", "packages", "seed", "config_hash", "python", "cpu_count"} <= set(meta)
        assert meta["packages"]["lightgbm"]


@pytest.mark.slow
def test_baselines_are_reported_next_to_every_model(results: Path) -> None:
    table = pd.read_csv(results / "test_metrics.csv")
    for (_, target), part in table.groupby(["location_id", "target"]):
        methods = set(part["method"])
        assert {
            "B1 persistence",
            "B2 seasonal naive (yesterday)",
            "B2 seasonal naive (last week)",
            "B3 climatology",
        } <= methods, target
        assert part["n"].nunique() == 1, "all methods are scored on the same rows"
        oracle = part[part["feature_set"].str.startswith("wx_oracle", na=False)]
        assert len(oracle) == 2
        assert oracle["method"].str.contains("UPPER BOUND").all()
        main = part[part["feature_set"] == "wx_fc"]
        assert len(main) == 1 and main["coverage_q10_q90"].notna().all()


@pytest.mark.slow
def test_forecast_weather_is_not_scored_before_the_archive_starts(results: Path) -> None:
    by_fold = pd.read_csv(results / "cv_metrics_by_fold.csv")
    early = by_fold[by_fold["fold"] == "fold1"]  # validation starts 2023-09, archive 2023-11
    assert "wx_fc" not in set(early["feature_set"].dropna())
    assert "wx_oracle" in set(early["feature_set"].dropna())


@pytest.mark.slow
def test_test_touches_are_logged(results: Path) -> None:
    lines = (results / "test_touch_log.jsonl").read_text(encoding="utf-8").splitlines()
    notes = [json.loads(line)["note"] for line in lines]
    assert notes == ["pytest", "latency sensitivity, 72 h"]


@pytest.mark.slow
def test_feature_tables_are_versioned_by_hash(results: Path) -> None:
    table = pd.read_csv(results / "feature_sets.csv")
    assert table["feature_hash"].nunique() == len(table)
    assert all(h in f for h, f in zip(table["feature_hash"], table["file"], strict=True))
