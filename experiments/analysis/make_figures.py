"""Figures for the README and the report notes, drawn from experiments/results only.

Colours: a fixed categorical order (blue, orange, aqua, yellow) for the four LightGBM
variants and greys with different line styles for the baselines, so identity never
depends on colour alone. Every line is labelled in the legend; one y-axis per panel.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from common import FIGURES, SHORT, TARGET_LABEL, config, read

INK = "#0b0b0b"
MUTED = "#898781"
GRID = "#e1e0d9"
SURFACE = "#fcfcfb"
MODEL_STYLE = {
    "pm_only": ("#2a78d6", "o", "-"),
    "wx_fc": ("#eb6834", "s", "-"),
    "wx_oracle": ("#1baf7a", "^", "--"),
    "wx_oracle_blh": ("#eda100", "D", "--"),
}
BASELINE_STYLE = {
    "B1 persistence": ("#52514e", "x", "-"),
    "B2 seasonal naive (yesterday)": ("#898781", "+", "--"),
    "B2 seasonal naive (last week)": ("#898781", "1", ":"),
    "B3 climatology": ("#b5b3aa", ".", "-."),
}
POLICY_STYLE = {
    "static": ("#52514e", "x", "-"),
    "guarded": ("#eb6834", "s", "-"),
    "scheduled": ("#2a78d6", "o", "--"),
}
HOURLY = ["h1", "h6", "h12", "h24", "h48", "h72"]


def _style(ax: plt.Axes, ylabel: str, title: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c3c2b7")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.set_ylabel(ylabel, color="#52514e", fontsize=10)
    ax.set_title(title, color=INK, fontsize=11, loc="left")


def _save(fig: plt.Figure, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.patch.set_facecolor(SURFACE)
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=150)
    plt.close(fig)
    print(f"wrote docs/figures/{name}")


def _location_name(loc_id: int) -> str:
    return config().locations.by_id(loc_id).name


def fig_coverage() -> None:
    cov = read("coverage_monthly.csv")
    locations = list(cov["location_id"].unique())
    fig, axes = plt.subplots(len(locations), 1, figsize=(9, 2.6 * len(locations)), sharex=True)
    for ax, loc in zip(list(axes), locations, strict=True):
        part = cov[cov["location_id"] == loc]
        x = pd.to_datetime(part["month"])
        ax.bar(x, part["usable_share"], width=25, color="#2a78d6")
        ax.set_ylim(0, 1)
        _style(ax, "usable share of hours", f"{_location_name(int(loc))} ({loc}): usable hours")
    _save(fig, "coverage_by_month.png")


def fig_mae_by_horizon() -> None:
    test = read("test_metrics.csv")
    primary = next(loc.id for loc in config().locations.locations if loc.role == "primary")
    part = test[(test["location_id"] == primary) & test["target"].isin(HOURLY)]
    x = list(range(len(HOURLY)))
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for method, (color, marker, line) in BASELINE_STYLE.items():
        rows = part[part["method"] == method].set_index("target").loc[HOURLY]
        ax.plot(
            x,
            rows["mae"],
            color=color,
            marker=marker,
            linestyle=line,
            linewidth=1.5,
            markersize=8,
            label=SHORT[method],
        )
    for fs, (color, marker, line) in MODEL_STYLE.items():
        rows = part[part["feature_set"] == fs].set_index("target")
        if rows.empty:
            continue
        rows = rows.loc[HOURLY]
        err = [rows["mae"] - rows["mae_lo"], rows["mae_hi"] - rows["mae"]]
        ax.errorbar(
            x,
            rows["mae"],
            yerr=err,
            color=color,
            marker=marker,
            linestyle=line,
            linewidth=2,
            markersize=6,
            capsize=3,
            label=SHORT[fs],
        )
    ax.set_xticks(x, [TARGET_LABEL[t] for t in HOURLY])
    ax.set_xlabel("forecast horizon", color="#52514e")
    ax.set_ylim(bottom=0)
    _style(
        ax,
        "MAE (µg/m³), lower is better",
        f"Test period, {_location_name(primary)}: MAE by horizon (bars: 95% block bootstrap)",
    )
    ax.legend(fontsize=8, frameon=False, ncol=2)
    _save(fig, "test_mae_by_horizon.png")


def fig_skill() -> None:
    test = read("test_metrics.csv")
    primary = next(loc.id for loc in config().locations.locations if loc.role == "primary")
    part = test[(test["location_id"] == primary) & test["target"].isin(HOURLY)]
    x = list(range(len(HOURLY)))
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.axhline(0, color="#52514e", linewidth=1)
    for fs, (color, marker, line) in MODEL_STYLE.items():
        rows = part[part["feature_set"] == fs].set_index("target")
        if rows.empty:
            continue
        rows = rows.loc[HOURLY]
        err = [
            rows["skill_mae_vs_persistence"] - rows["skill_mae_lo"],
            rows["skill_mae_hi"] - rows["skill_mae_vs_persistence"],
        ]
        ax.errorbar(
            x,
            rows["skill_mae_vs_persistence"],
            yerr=err,
            color=color,
            marker=marker,
            linestyle=line,
            linewidth=2,
            markersize=6,
            capsize=3,
            label=SHORT[fs],
        )
    ax.set_xticks(x, [TARGET_LABEL[t] for t in HOURLY])
    ax.set_xlabel("forecast horizon", color="#52514e")
    _style(
        ax,
        "skill vs B1 persistence (1 - MAE / MAE of B1)",
        f"Test period, {_location_name(primary)}: skill by weather input (0 = persistence)",
    )
    ax.legend(fontsize=8, frameon=False)
    _save(fig, "test_skill_by_weather.png")


def fig_coverage_intervals() -> None:
    test = read("test_metrics.csv")
    main = config().features.main_feature_set
    part = test[(test["feature_set"] == main) & test["target"].isin(HOURLY)]
    x = list(range(len(HOURLY)))
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.axhline(0.8, color="#52514e", linewidth=1, linestyle="--", label="nominal 0.80")
    colors = ["#2a78d6", "#eb6834"]
    markers = ["o", "s"]
    for i, loc in enumerate(part["location_id"].unique()):
        rows = part[part["location_id"] == loc].set_index("target").loc[HOURLY]
        err = [
            rows["coverage_q10_q90"] - rows["coverage_lo"],
            rows["coverage_hi"] - rows["coverage_q10_q90"],
        ]
        ax.errorbar(
            x,
            rows["coverage_q10_q90"],
            yerr=err,
            color=colors[i % 2],
            marker=markers[i % 2],
            linewidth=2,
            capsize=3,
            label=f"{_location_name(int(loc))} ({loc})",
        )
    ax.set_xticks(x, [TARGET_LABEL[t] for t in HOURLY])
    ax.set_ylim(0, 1)
    _style(
        ax,
        "share of observations inside P10 to P90",
        "Test period: coverage of the 80% interval, main model",
    )
    ax.legend(fontsize=8, frameon=False)
    _save(fig, "test_interval_coverage.png")


def fig_latency() -> None:
    test = read("test_metrics.csv")
    late = read("latency_metrics.csv")
    primary = next(loc.id for loc in config().locations.locations if loc.role == "primary")
    main = config().features.main_feature_set
    x = list(range(len(HOURLY)))
    fig, ax = plt.subplots(figsize=(9, 4.2))
    series = [
        (test, "B1 persistence", None, "#52514e", "x", "-", "B1 persistence, no delay"),
        (late, "B1 persistence", None, "#52514e", "x", ":", "B1 persistence, 72 h delay"),
        (test, None, main, "#eb6834", "s", "-", "main model, no delay"),
        (late, None, main, "#eb6834", "s", ":", "main model, 72 h delay"),
    ]
    for table, method, fs, color, marker, line, label in series:
        part = table[(table["location_id"] == primary) & table["target"].isin(HOURLY)]
        part = part[part["method"] == method] if method else part[part["feature_set"] == fs]
        rows = part.set_index("target").reindex(HOURLY)
        ax.plot(
            x,
            rows["mae"],
            color=color,
            marker=marker,
            linestyle=line,
            linewidth=2,
            markersize=7,
            label=label,
        )
    ax.set_xticks(x, [TARGET_LABEL[t] for t in HOURLY])
    ax.set_ylim(bottom=0)
    _style(
        ax, "MAE (µg/m³)", f"{_location_name(primary)}: effect of observations arriving 72 h late"
    )
    ax.legend(fontsize=8, frameon=False)
    _save(fig, "latency_sensitivity.png")


def fig_replay() -> None:
    windows = read("replay_windows.csv")
    mae_col = next(c for c in windows.columns if c.startswith("mae_h"))
    replays = list(windows["replay"].unique())
    fig, axes = plt.subplots(len(replays), 1, figsize=(9, 3.6 * len(replays)))
    axes_list = list(axes) if len(replays) > 1 else [axes]
    for ax, name in zip(axes_list, replays, strict=True):
        part = windows[windows["replay"] == name]
        for policy, (color, marker, line) in POLICY_STYLE.items():
            rows = part[part["policy"] == policy]
            x = pd.to_datetime(rows["window_start"])
            ax.plot(
                x,
                rows[mae_col],
                color=color,
                marker=marker,
                linestyle=line,
                linewidth=2,
                markersize=6,
                label=f"{policy} policy",
            )
        static = part[part["policy"] == "static"]
        x = pd.to_datetime(static["window_start"])
        ax.plot(
            x,
            static[mae_col.replace("mae_", "mae_persistence_")],
            color="#b5b3aa",
            linestyle="-.",
            linewidth=1.5,
            label="B1 persistence",
        )
        top = float(part[mae_col].max()) * 1.12
        drift = static[static["drift_alarm"]]
        perf = static[static["performance_alarm"]]
        ax.scatter(
            pd.to_datetime(drift["window_start"]),
            [top] * len(drift),
            marker="v",
            color="#d03b3b",
            s=40,
            label="drift alarm (static champion)",
        )
        ax.scatter(
            pd.to_datetime(perf["window_start"]),
            [top * 0.94] * len(perf),
            marker="*",
            color="#0b0b0b",
            s=50,
            label="performance alarm (static champion)",
        )
        loc = int(part["location_id"].iloc[0])
        _style(
            ax,
            "MAE at 24 h (µg/m³)",
            f"Replay '{name}', {_location_name(loc)}: MAE per 30-day window",
        )
        ax.set_ylim(bottom=0)
        ax.legend(fontsize=7, frameon=False, ncol=2)
    _save(fig, "replay_mae_by_window.png")


def main() -> None:
    fig_coverage()
    for step in (fig_mae_by_horizon, fig_skill, fig_coverage_intervals, fig_latency, fig_replay):
        try:
            step()
        except FileNotFoundError as exc:
            print(f"skipped {step.__name__}: {exc}")


if __name__ == "__main__":
    main()
