"""Command line entry point: ``pm25 <command>``. Every Makefile target calls this."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from pm25.config import REPO_ROOT, Config, load_config
from pm25.settings import Settings

RAW_DIR = REPO_ROOT / "data" / "raw"
MANIFEST = REPO_ROOT / "data" / "manifest.json"


def _load(args: argparse.Namespace) -> tuple[Config, Settings]:
    settings = Settings.from_env(fixture=bool(getattr(args, "fixture", False)))
    return load_config(settings.config_dir), settings


def _location(args: argparse.Namespace, cfg: Config) -> int:
    if args.location is not None:
        return int(args.location)
    primary = [loc.id for loc in cfg.locations.locations if loc.role == "primary"]
    return primary[0]


def _print(obj: Any) -> None:
    print(json.dumps(obj, indent=2, default=str))


# ------------------------------------------------------------------------------ data
def _cmd_extract(args: argparse.Namespace) -> int:
    from pm25.data.extract import extract

    repo = Path(args.sentinel_repo) if args.sentinel_repo else None
    _print(extract(RAW_DIR, repo))
    return 0


def _cmd_weather(args: argparse.Namespace) -> int:
    from pm25.data.weather import fetch_era5, fetch_previous_runs, save_weather, weather_paths

    cfg = load_config()
    wx = cfg.features.weather
    start = date.fromisoformat(args.start)
    end = date.fromisoformat(args.end)
    fc_start = date.fromisoformat(wx.forecast_archive_start[:10])
    for loc in cfg.locations.locations:
        era5_path, fc_path = weather_paths(RAW_DIR, loc.id)
        era5 = fetch_era5(
            loc.latitude, loc.longitude, start, end, wx.variables + wx.oracle_extra_variables
        )
        save_weather(era5, era5_path)
        fc = fetch_previous_runs(
            loc.latitude, loc.longitude, fc_start, end, wx.variables, wx.forecast_model
        )
        save_weather(fc, fc_path)
        print(f"location {loc.id}: era5 {len(era5)} rows, forecast {len(fc)} rows")
    return 0


def _cmd_manifest(args: argparse.Namespace) -> int:
    from pm25.data.extract import write_manifest

    source = RAW_DIR / "_sentinel_source.json"
    extra = json.loads(source.read_text(encoding="utf-8")) if source.exists() else {}
    manifest = write_manifest(RAW_DIR, MANIFEST, **extra)
    _print(manifest["files"])
    return 0


# ------------------------------------------------------------------------ experiment
def _cmd_experiment(args: argparse.Namespace) -> int:
    from pm25.evaluate.experiment import STAGES, Paths, stage_test

    cfg, settings = _load(args)
    paths = Paths(settings.data_dir, settings.results_dir, settings.processed_dir)
    names = list(STAGES) if args.stage == "all" else [args.stage]
    for name in names:
        print(f"== stage {name}", flush=True)
        if name == "test":
            stage_test(cfg, paths, args.note)
        else:
            STAGES[name](cfg, paths)
    return 0


# -------------------------------------------------------------------------- registry
def _params(cfg: Config, settings: Settings, location_id: int) -> dict[str, Any] | None:
    from pm25.evaluate.experiment import Paths, load_params

    paths = Paths(settings.data_dir, settings.results_dir, settings.processed_dir)
    try:
        return dict(load_params(cfg, paths, location_id))
    except (FileNotFoundError, KeyError):
        return None  # defaults are used (for example in the demo)


def _cutoff(args: argparse.Namespace, cfg: Config, location_id: int) -> pd.Timestamp:
    from pm25.evaluate.splits import end_exclusive

    if args.cutoff:
        return end_exclusive(args.cutoff)
    return end_exclusive(cfg.train.splits[str(location_id)].dev_end)


def _cmd_train(args: argparse.Namespace) -> int:
    from pm25.data.load import load_station
    from pm25.train.workflow import train_challenger

    cfg, settings = _load(args)
    loc = _location(args, cfg)
    station = load_station(settings.data_dir, loc, cfg)
    bundle, version, metrics = train_challenger(
        station, cfg, settings, _cutoff(args, cfg, loc), _params(cfg, settings, loc)
    )
    _print(
        {
            "registered_model": f"pm25-lahore-{loc}",
            "version": version,
            "alias": "challenger",
            "train_end": bundle.train_end,
            "holdout": [bundle.notes["holdout_start"], bundle.notes["holdout_end"]],
            "metrics": metrics,
        }
    )
    return 0


def _compare(cfg: Config, settings: Settings, loc: int) -> Any:
    from pm25.data.load import load_station
    from pm25.features.build import build, evaluation_rows
    from pm25.registry import mlflow_registry as reg
    from pm25.registry.compare import compare

    station = load_station(settings.data_dir, loc, cfg)
    challenger, _ = reg.load_bundle(settings, loc, reg.CHALLENGER)
    champion = None
    if reg.alias_version(settings, loc, reg.CHAMPION) is not None:
        champion, _ = reg.load_bundle(settings, loc, reg.CHAMPION)
    start = pd.Timestamp(challenger.notes["holdout_start"])
    end = pd.Timestamp(challenger.notes["holdout_end"])
    frames = None
    if "holdout_weather" in challenger.notes:
        frames = {
            t: evaluation_rows(build(station, cfg, t, challenger.feature_set), start, end, "none")
            for t in challenger.models
        }
    return compare(challenger, champion, station, cfg, start, end, frames)


def _cmd_compare(args: argparse.Namespace) -> int:
    from pm25.registry import audit
    from pm25.registry import mlflow_registry as reg

    cfg, settings = _load(args)
    loc = _location(args, cfg)
    result = _compare(cfg, settings, loc)
    audit.record(
        settings.audit_log, "compare", "pm25 compare", reg.model_name(loc), result.as_dict()
    )
    _print(result.as_dict())
    return 0


def _cmd_promote(args: argparse.Namespace) -> int:
    from pm25.registry import mlflow_registry as reg

    cfg, settings = _load(args)
    loc = _location(args, cfg)
    result = _compare(cfg, settings, loc)
    moved = reg.promote(settings, loc, result, args.approved_by or "", args.reason or "")
    _print({"promoted": moved, "comparison": result.as_dict()})
    return 0 if moved else 1


def _cmd_audit(args: argparse.Namespace) -> int:
    from pm25.registry import audit

    _, settings = _load(args)
    for event in audit.read(settings.audit_log):
        print(json.dumps(event, sort_keys=True))
    return 0


# -------------------------------------------------------------------- serve / batch
def _cmd_forecast(args: argparse.Namespace) -> int:
    from pm25.data.load import load_station
    from pm25.forecast.batch import run_batch
    from pm25.forecast.engine import latest_issue_time
    from pm25.registry import mlflow_registry as reg

    cfg, settings = _load(args)
    loc = _location(args, cfg)
    station = load_station(settings.data_dir, loc, cfg)
    bundle, version = reg.load_bundle(settings, loc, reg.CHAMPION)
    offset = pd.Timedelta(hours=cfg.locations.utc_offset_hours)
    if args.date:
        last = date.fromisoformat(args.date)
    else:
        last = (latest_issue_time(station, cfg) + offset).date()
    days = [last - timedelta(days=i) for i in reversed(range(args.days))]
    counts: dict[str, int] = {}
    for day in days:
        made = run_batch(
            bundle, reg.model_name(loc), version, station, cfg, settings.forecast_db, day
        )
        for f in made:
            counts[f.status] = counts.get(f.status, 0) + 1
    _print(
        {
            "location_id": loc,
            "days": [d.isoformat() for d in (days[0], days[-1])],
            "forecasts_by_status": counts,
            "table": str(settings.forecast_db),
        }
    )
    return 0


def _cmd_monitor(args: argparse.Namespace) -> int:
    from pm25.data.load import load_station
    from pm25.forecast.engine import latest_issue_time
    from pm25.monitor.report import monitoring_report
    from pm25.registry import mlflow_registry as reg

    cfg, settings = _load(args)
    loc = _location(args, cfg)
    station = load_station(settings.data_dir, loc, cfg)
    bundle, version = reg.load_bundle(settings, loc, reg.CHAMPION)
    if args.as_of:
        as_of = pd.Timestamp(args.as_of, tz="UTC")
    else:
        as_of = latest_issue_time(station, cfg).normalize() + pd.Timedelta(days=1)
    _print(monitoring_report(bundle, reg.model_name(loc), version, station, cfg, settings, as_of))
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import os

    import uvicorn

    if args.fixture:
        fixture = Settings.from_env(fixture=True)
        os.environ.setdefault("PM25_CONFIG_DIR", str(fixture.config_dir))
        os.environ.setdefault("PM25_DATA_DIR", str(fixture.data_dir))
        os.environ.setdefault("PM25_RUNTIME_DIR", str(fixture.runtime_dir))
    uvicorn.run("pm25.serve.app:app", host=args.host, port=args.port, log_level="warning")
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    from pm25.demo import run_demo

    return run_demo()


# ------------------------------------------------------------------------------ main
def build_parser() -> argparse.ArgumentParser:
    """All sub-commands."""
    parser = argparse.ArgumentParser(prog="pm25", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name: str, func: Any, help_text: str, fixture: bool = True) -> Any:
        p = sub.add_parser(name, help=help_text)
        if fixture:
            p.add_argument("--fixture", action="store_true", help="use the synthetic fixture")
        p.set_defaults(func=func)
        return p

    p = add("extract", _cmd_extract, "export Sentinel-AQ tables to data/raw", fixture=False)
    p.add_argument("--sentinel-repo", default=None)
    p = add("weather", _cmd_weather, "download ERA5 and archived forecasts", fixture=False)
    p.add_argument("--start", default="2019-05-01")
    p.add_argument("--end", default="2026-11-20")
    add("manifest", _cmd_manifest, "write data/manifest.json (rows, sha256)", fixture=False)

    p = add("experiment", _cmd_experiment, "run experiment stages")
    p.add_argument("--stage", default="all")
    p.add_argument("--note", default="", help="reason, stored in the test touch log")

    for name, func, text in (
        ("train", _cmd_train, "train and register a challenger"),
        ("compare", _cmd_compare, "champion versus challenger on the holdout"),
        ("promote", _cmd_promote, "guarded promotion of the challenger"),
        ("forecast", _cmd_forecast, "daily batch forecasts into the forecasts table"),
        ("monitor", _cmd_monitor, "drift and performance report for one window"),
    ):
        p = add(name, func, text)
        p.add_argument("--location", type=int, default=None)
        if name == "train":
            p.add_argument("--cutoff", default=None, help="last day of data to use")
        if name == "promote":
            p.add_argument("--approved-by", default=None, help="who approves (required)")
            p.add_argument("--reason", default=None)
        if name == "forecast":
            p.add_argument("--date", default=None, help="last local day (default: newest)")
            p.add_argument("--days", type=int, default=1, help="how many days back")
        if name == "monitor":
            p.add_argument("--as-of", default=None, help="window end date (exclusive)")

    add("audit", _cmd_audit, "print the audit log")
    p = add("serve", _cmd_serve, "start the API")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    add("demo", _cmd_demo, "end-to-end run on the synthetic fixture", fixture=False)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run one sub-command and return its exit code."""
    args = build_parser().parse_args(argv)
    code: int = args.func(args)
    return code


if __name__ == "__main__":
    sys.exit(main())
