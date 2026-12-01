"""``make demo``: the whole loop on the SYNTHETIC fixture, in about a minute.

1. Train a challenger and register it in MLflow.
2. Promote it with a named approver (first champion: it must beat B1 persistence).
3. Run 30 days of daily batch forecasts into the forecasts table.
4. Ask the API for a forecast (in-process test client, no port needed).
5. Write a monitoring report (drift, delayed labels, retraining proposal or not).
6. Train a second challenger on more data, compare it with the champion, try to promote.

Numbers printed here come from made-up data and mean nothing about Lahore.
"""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
from fastapi.testclient import TestClient

from pm25.config import load_config
from pm25.data.load import load_station
from pm25.evaluate.splits import end_exclusive
from pm25.forecast.batch import run_batch
from pm25.monitor.report import monitoring_report
from pm25.registry import audit
from pm25.registry import mlflow_registry as reg
from pm25.registry.compare import compare
from pm25.serve.app import AppState, Served, create_app
from pm25.settings import Settings
from pm25.train.workflow import train_challenger

APPROVER = "demo user (synthetic data)"


def _step(title: str, payload: Any) -> None:
    print(f"\n== {title}")
    print(json.dumps(payload, indent=2, default=str))


def run_demo() -> int:
    """Run every step; return 0 when the loop completed."""
    settings = Settings.from_env(fixture=True)
    cfg = load_config(settings.config_dir)
    loc = cfg.locations.locations[0].id
    station = load_station(settings.data_dir, loc, cfg)
    split = cfg.train.splits[str(loc)]
    name = reg.model_name(loc)

    # 1. first challenger: data up to the end of the development period
    cutoff = end_exclusive(split.dev_end)
    bundle, version, metrics = train_challenger(station, cfg, settings, cutoff)
    monitored = f"h{cfg.monitoring.monitored_horizon_h}"
    _step(
        "1. challenger registered",
        {
            "model": name,
            "version": version,
            f"holdout_mae_{monitored}": metrics[f"holdout_mae_{monitored}"],
            f"holdout_mae_persistence_{monitored}": metrics[f"holdout_mae_persistence_{monitored}"],
        },
    )

    # 2. guarded promotion
    start = pd.Timestamp(bundle.notes["holdout_start"])
    end = pd.Timestamp(bundle.notes["holdout_end"])
    champion = None
    if reg.alias_version(settings, loc, reg.CHAMPION) is not None:
        champion, _ = reg.load_bundle(settings, loc, reg.CHAMPION)
    result = compare(bundle, champion, station, cfg, start, end)
    moved = reg.promote(settings, loc, result, APPROVER, "demo: first champion")
    if reg.alias_version(settings, loc, reg.CHAMPION) is None:
        print("no champion could be promoted; stopping")
        return 1
    _step("2. promotion", {"promoted": moved, "rule": result.reason})

    # 3. thirty days of batch forecasts after the cut-off
    champion, champ_version = reg.load_bundle(settings, loc, reg.CHAMPION)
    first_day = cutoff.date()
    counts: dict[str, int] = {}
    for i in range(30):
        for f in run_batch(
            champion,
            name,
            champ_version,
            station,
            cfg,
            settings.forecast_db,
            first_day + pd.Timedelta(days=i),
        ):
            counts[f.status] = counts.get(f.status, 0) + 1
    _step("3. batch forecasts stored", {"by_status": counts, "table": str(settings.forecast_db)})

    # 4. the API
    state = AppState(cfg, settings, {loc: Served(champion, champ_version, reg.CHAMPION, station)})
    issue = (cutoff + pd.Timedelta(days=29, hours=13)).strftime("%Y-%m-%dT%H:%M:%SZ")
    with TestClient(create_app(state)) as client:
        health = client.get("/health").json()
        answer = client.get(
            "/forecast", params={"location_id": loc, "horizon": "nextday", "issue_time": issue}
        ).json()
    _step("4. API", {"health": health, "forecast": answer})

    # 5. monitoring report for the 30 days
    as_of = cutoff + pd.Timedelta(days=30 + cfg.monitoring.label_delay_days)
    report = monitoring_report(champion, name, champ_version, station, cfg, settings, as_of)
    _step("5. monitoring report", report)

    # 6. a second challenger with 30 more days, compared on its own holdout
    cutoff2 = cutoff + pd.Timedelta(days=30 + cfg.monitoring.retraining.holdout_days)
    challenger, version2, _ = train_challenger(station, cfg, settings, cutoff2)
    result2 = compare(
        challenger,
        champion,
        station,
        cfg,
        pd.Timestamp(challenger.notes["holdout_start"]),
        pd.Timestamp(challenger.notes["holdout_end"]),
    )
    moved2 = reg.promote(settings, loc, result2, APPROVER, "demo: retraining after proposal")
    _step(
        "6. second challenger",
        {
            "version": version2,
            "promoted": moved2,
            "rule": result2.reason,
        },
    )
    _step(
        "audit log (last 6 events)",
        [
            {k: e[k] for k in ("recorded_utc", "action", "actor", "model")}
            for e in audit.read(settings.audit_log)[-6:]
        ],
    )
    print("\ndemo finished")
    return 0
