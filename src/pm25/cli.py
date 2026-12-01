"""Command line entry point: ``pm25 <command>``. Every Makefile target calls this."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

from pm25.config import REPO_ROOT, Config, load_config
from pm25.settings import Settings

RAW_DIR = REPO_ROOT / "data" / "raw"
MANIFEST = REPO_ROOT / "data" / "manifest.json"


def _load(args: argparse.Namespace) -> tuple[Config, Settings]:
    settings = Settings.from_env(fixture=bool(getattr(args, "fixture", False)))
    return load_config(settings.config_dir), settings


def _cmd_extract(args: argparse.Namespace) -> int:
    from pm25.data.extract import extract

    repo = Path(args.sentinel_repo) if args.sentinel_repo else None
    rows = extract(RAW_DIR, repo)
    print(json.dumps(rows, indent=2))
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
    print(json.dumps(manifest["files"], indent=2))
    return 0


def _cmd_experiment(args: argparse.Namespace) -> int:
    from pm25.evaluate.experiment import STAGES, Paths

    cfg, settings = _load(args)
    paths = Paths(settings.data_dir, settings.results_dir, settings.processed_dir)
    names = list(STAGES) if args.stage == "all" else [args.stage]
    for name in names:
        print(f"== stage {name}", flush=True)
        if name == "test":
            STAGES[name](cfg, paths, args.note)  # type: ignore[operator]
        else:
            STAGES[name](cfg, paths)  # type: ignore[operator]
    return 0


def build_parser() -> argparse.ArgumentParser:
    """All sub-commands."""
    parser = argparse.ArgumentParser(prog="pm25", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("extract", help="export Sentinel-AQ tables to data/raw")
    p.add_argument("--sentinel-repo", default=None)
    p.set_defaults(func=_cmd_extract)

    p = sub.add_parser("weather", help="download ERA5 and archived forecasts (Open-Meteo)")
    p.add_argument("--start", default="2019-05-01")
    p.add_argument("--end", default="2026-11-20")
    p.set_defaults(func=_cmd_weather)

    p = sub.add_parser("manifest", help="write data/manifest.json (rows, sha256)")
    p.set_defaults(func=_cmd_manifest)

    p = sub.add_parser("experiment", help="run experiment stages")
    p.add_argument("--stage", default="all")
    p.add_argument("--note", default="", help="reason, stored in the test touch log")
    p.add_argument("--fixture", action="store_true", help="use the synthetic fixture")
    p.set_defaults(func=_cmd_experiment)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run one sub-command and return its exit code."""
    args = build_parser().parse_args(argv)
    code: int = args.func(args)
    return code


if __name__ == "__main__":
    sys.exit(main())
