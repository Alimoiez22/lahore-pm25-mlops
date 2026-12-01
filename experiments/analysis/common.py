"""Helpers shared by the analysis scripts: paths, number formatting, Markdown tables."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from pm25.config import REPO_ROOT, Config, load_config

RESULTS = REPO_ROOT / "experiments" / "results"
FIGURES = REPO_ROOT / "docs" / "figures"
DOCS = REPO_ROOT / "docs"

SHORT = {
    "B1 persistence": "B1 persistence",
    "B2 seasonal naive (yesterday)": "B2 same hour yesterday",
    "B2 seasonal naive (last week)": "B2 same hour last week",
    "B3 climatology": "B3 climatology",
    "pm_only": "LightGBM, no weather",
    "wx_fc": "LightGBM + forecast weather (main)",
    "wx_oracle": "LightGBM + oracle weather (upper bound)",
    "wx_oracle_blh": "LightGBM + oracle weather + BLH (upper bound)",
}
TARGET_LABEL = {
    "h1": "1 h",
    "h6": "6 h",
    "h12": "12 h",
    "h24": "24 h",
    "h48": "48 h",
    "h72": "72 h",
    "nextday": "next-day mean",
}


def config() -> Config:
    return load_config()


def read(name: str) -> pd.DataFrame:
    """Read a results CSV; fail with a clear message if the stage has not been run."""
    path = RESULTS / name
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run `make experiment` first")
    return pd.read_csv(path)


def read_json(name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((RESULTS / name).read_text(encoding="utf-8"))
    return data


def short_method(row: pd.Series) -> str:
    """Short display name of a method row of a metrics table."""
    fs = row.get("feature_set")
    if isinstance(fs, str) and fs:
        return SHORT[fs]
    return SHORT[str(row["method"])]


def num(value: Any, digits: int = 1) -> str:
    """Format a number; missing values become 'not measured'."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "not measured"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return f"{value:,}"
    return f"{float(value):,.{digits}f}"


def ci(value: float, lo: float, hi: float, digits: int = 1) -> str:
    """'value [lo, hi]'."""
    return f"{num(value, digits)} [{num(lo, digits)}, {num(hi, digits)}]"


def md_table(header: list[str], rows: list[list[str]]) -> str:
    """A GitHub Markdown table."""
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def replace_block(path: Path, name: str, body: str) -> None:
    """Replace the text between ``<!-- name:start -->`` and ``<!-- name:end -->``."""
    text = path.read_text(encoding="utf-8")
    start, end = f"<!-- {name}:start -->", f"<!-- {name}:end -->"
    if start not in text or end not in text:
        raise ValueError(f"{path.name} has no block named {name}")
    head, rest = text.split(start, 1)
    _, tail = rest.split(end, 1)
    path.write_text(f"{head}{start}\n{body.strip()}\n{end}{tail}", encoding="utf-8", newline="\n")
