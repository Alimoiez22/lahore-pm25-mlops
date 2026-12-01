"""Markdown tables built from the results files. Used by the README, RESULTS and cards."""

from __future__ import annotations

import pandas as pd
from common import SHORT, TARGET_LABEL, ci, config, md_table, num, read, read_json, short_method

TARGETS = list(TARGET_LABEL)
METHOD_ORDER = [
    "B1 persistence",
    "B2 same hour yesterday",
    "B2 same hour last week",
    "B3 climatology",
    SHORT["pm_only"],
    SHORT["wx_fc"],
    SHORT["wx_oracle"],
    SHORT["wx_oracle_blh"],
]


def location_name(loc_id: int) -> str:
    return config().locations.by_id(int(loc_id)).name


def coverage_table() -> str:
    hourly = read("coverage_hourly.csv")
    status = read("coverage_status.csv")
    rows = []
    for _, r in hourly.iterrows():
        st = status[status["location_id"] == r["location_id"]].set_index("status")["days"]
        rows.append(
            [
                f"{location_name(r['location_id'])} ({r['location_id']})",
                f"{r['first_hour_utc'][:10]} to {r['last_hour_utc'][:10]}",
                num(int(r["hours_observed"])),
                num(int(r["hours_usable"])),
                num(int(st.get("complete", 0))),
                num(int(st.get("partial", 0))),
                num(int(st.get("blocked", 0))),
                num(int(st.get("revised", 0))),
                num(r["pm25_usable_mean"]),
            ]
        )
    return md_table(
        [
            "station",
            "period (UTC)",
            "hours observed",
            "hours usable",
            "complete days",
            "partial days",
            "blocked days",
            "revised days",
            "mean PM2.5 of usable hours (µg/m³)",
        ],
        rows,
    )


def split_table() -> str:
    cfg = config()
    rows = []
    for loc, split in cfg.train.splits.items():
        rows.append(
            [
                f"{location_name(int(loc))} ({loc})",
                f"{split.dev_start} to {split.dev_end}",
                ", ".join(split.fold_starts),
                f"{split.test_start} to {split.test_end}",
            ]
        )
    return md_table(
        ["station", "development period", "validation folds start", "test period"], rows
    )


def _metrics(table: pd.DataFrame, loc: int) -> pd.DataFrame:
    part = table[table["location_id"] == loc].copy()
    part["short"] = part.apply(short_method, axis=1)
    return part


def mae_table(name: str, loc: int, with_ci: bool = True) -> str:
    """MAE per target (columns) and method (rows), with the number of scored rows."""
    part = _metrics(read(name), loc)
    targets = [t for t in TARGETS if t in set(part["target"])]
    rows = []
    for method in METHOD_ORDER:
        sub = part[part["short"] == method].set_index("target")
        if sub.empty:
            continue
        cells = [method]
        for t in targets:
            if t not in sub.index:
                cells.append("not measured")
            elif with_ci and "mae_lo" in sub.columns:
                cells.append(ci(sub.loc[t, "mae"], sub.loc[t, "mae_lo"], sub.loc[t, "mae_hi"]))
            else:
                cells.append(num(sub.loc[t, "mae"]))
        rows.append(cells)
    n = part.drop_duplicates("target").set_index("target")["n"]
    rows.append(["scored forecasts (n)"] + [num(int(n[t])) for t in targets])
    return md_table(["method"] + [TARGET_LABEL[t] for t in targets], rows)


def skill_table(loc: int) -> str:
    part = _metrics(read("test_metrics.csv"), loc)
    targets = [t for t in TARGETS if t in set(part["target"])]
    rows = []
    for method in METHOD_ORDER[1:]:
        sub = part[part["short"] == method].set_index("target")
        if sub.empty:
            continue
        rows.append(
            [method]
            + [
                ci(
                    sub.loc[t, "skill_mae_vs_persistence"],
                    sub.loc[t, "skill_mae_lo"],
                    sub.loc[t, "skill_mae_hi"],
                    3,
                )
                for t in targets
            ]
        )
    return md_table(["method"] + [TARGET_LABEL[t] for t in targets], rows)


def other_metrics_table(loc: int) -> str:
    """RMSE, median AE and bias for persistence and the main model."""
    part = _metrics(read("test_metrics.csv"), loc)
    rows = []
    for t in [t for t in TARGETS if t in set(part["target"])]:
        for method in ("B1 persistence", SHORT["pm_only"], SHORT["wx_fc"]):
            sub = part[(part["short"] == method) & (part["target"] == t)]
            if sub.empty:
                continue
            r = sub.iloc[0]
            rows.append(
                [
                    TARGET_LABEL[t],
                    method,
                    num(r["mae"]),
                    num(r["rmse"]),
                    num(r["median_ae"]),
                    num(r["bias"]),
                    num(r["skill_mse_vs_persistence"], 3),
                ]
            )
    return md_table(
        ["target", "method", "MAE", "RMSE", "median AE", "bias", "MSE skill vs B1"], rows
    )


def quantile_table(loc: int) -> str:
    part = _metrics(read("test_metrics.csv"), loc)
    main = part[part["feature_set"] == config().features.main_feature_set].set_index("target")
    rows = []
    for t in [t for t in TARGETS if t in main.index]:
        r = main.loc[t]
        rows.append(
            [
                TARGET_LABEL[t],
                ci(r["coverage_q10_q90"], r["coverage_lo"], r["coverage_hi"], 3),
                num(r["mean_width_q10_q90"]),
                num(r["pinball_q10"], 2),
                num(r["pinball_q50"], 2),
                num(r["pinball_q90"], 2),
            ]
        )
    return md_table(
        [
            "target",
            "coverage of P10 to P90 (nominal 0.80)",
            "mean width (µg/m³)",
            "pinball P10",
            "pinball P50",
            "pinball P90",
        ],
        rows,
    )


def paired_table(loc: int) -> str:
    pairs = read("test_paired_differences.csv")
    part = pairs[pairs["location_id"] == loc]
    rows = []
    for comparison in part["comparison"].unique():
        sub = part[part["comparison"] == comparison].set_index("target")
        cells = [comparison]
        for t in TARGETS:
            if t in sub.index:
                r = sub.loc[t]
                cells.append(
                    ci(r["mae_difference_a_minus_b"], r["difference_lo"], r["difference_hi"])
                )
            else:
                cells.append("not measured")
        rows.append(cells)
    return md_table(
        ["MAE difference (first minus second)"] + [TARGET_LABEL[t] for t in TARGETS], rows
    )


def season_table(loc: int) -> str:
    part = _metrics(read("test_metrics_by_season.csv"), loc)
    rows = []
    for season in sorted(part["season"].unique()):
        for method in ("B1 persistence", SHORT["pm_only"], SHORT["wx_fc"], SHORT["wx_oracle"]):
            sub = part[(part["season"] == season) & (part["short"] == method)].set_index("target")
            if sub.empty:
                continue
            cells = [season, method]
            for t in TARGETS:
                cells.append(num(sub.loc[t, "mae"]) if t in sub.index else "not measured")
            rows.append(cells)
        n = part[part["season"] == season].drop_duplicates("target").set_index("target")["n"]
        rows.append(
            [season, "scored forecasts (n)"]
            + [num(int(n[t])) if t in n.index else "0" for t in TARGETS]
        )
    return md_table(["season", "method (MAE)"] + [TARGET_LABEL[t] for t in TARGETS], rows)


def exceedance_table(loc: int) -> str:
    table = read("test_exceedance.csv")
    part = table[table["location_id"] == loc]
    rows = []
    for _, r in part.iterrows():
        label = _exceedance_label(str(r["method"]))
        if label is None:
            continue
        who = " (WHO 24-hour guideline)" if bool(r["is_who_24h_guideline"]) else " (analysis only)"
        rows.append(
            [
                f"{num(r['threshold_ugm3'], 0)}{who}",
                label,
                num(int(r["n"])),
                num(int(r["observed_exceedances"])),
                num(int(r["tp"])),
                num(int(r["fp"])),
                num(int(r["fn"])),
                num(int(r["tn"])),
                num(r["precision"], 3),
                num(r["recall"], 3),
            ]
        )
    return md_table(
        [
            "threshold (µg/m³)",
            "method",
            "days",
            "days above",
            "TP",
            "FP",
            "FN",
            "TN",
            "precision",
            "recall",
        ],
        rows,
    )


def _exceedance_label(method: str) -> str | None:
    if method in ("B1 persistence", "B3 climatology"):
        return method
    if "PM2.5 and calendar only" in method:
        return SHORT["pm_only"]
    if "available at issue time" in method:
        return SHORT["wx_fc"]
    return None


def latency_table(loc: int) -> str:
    test = _metrics(read("test_metrics.csv"), loc)
    late = _metrics(read("latency_metrics.csv"), loc)
    hours = int(late["obs_latency_h"].iloc[0])
    rows = []
    for method in ("B1 persistence", "B3 climatology", SHORT["pm_only"], SHORT["wx_fc"]):
        for label, table in (("no delay", test), (f"{hours} h delay", late)):
            sub = table[table["short"] == method].set_index("target")
            if sub.empty:
                continue
            rows.append(
                [method, label]
                + [num(sub.loc[t, "mae"]) if t in sub.index else "not measured" for t in TARGETS]
            )
    n = late.drop_duplicates("target").set_index("target")["n"]
    rows.append(
        ["scored forecasts (n)", f"{hours} h delay"]
        + [num(int(n[t])) if t in n.index else "0" for t in TARGETS]
    )
    return md_table(["method (MAE)", "observations"] + [TARGET_LABEL[t] for t in TARGETS], rows)


def replay_summary_table() -> str:
    s = read("replay_summary.csv")
    rows = []
    for _, r in s.iterrows():
        diff = "reference"
        if not pd.isna(r.get("mae_minus_static")):
            diff = ci(r["mae_minus_static"], r["mae_minus_static_lo"], r["mae_minus_static_hi"])
        rows.append(
            [
                r["replay"],
                f"{location_name(r['location_id'])}",
                r["policy"],
                num(int(r["n"])),
                num(r["mae"]),
                num(r["mae_persistence"]),
                num(r["skill_vs_persistence"], 3),
                diff,
                num(int(r["retrainings_or_promotions"])),
            ]
        )
    return md_table(
        [
            "replay",
            "station",
            "policy",
            "n",
            "MAE 24 h",
            "B1 MAE",
            "skill vs B1",
            "MAE minus static [95% CI]",
            "model changes",
        ],
        rows,
    )


def replay_alarm_table() -> str:
    w = read("replay_windows.csv")
    static = w[w["policy"] == "static"]
    mae_col = next(c for c in w.columns if c.startswith("mae_h"))
    rows = []
    for _, r in static.iterrows():
        rows.append(
            [
                r["replay"],
                r["window_start"],
                num(int(r["n_issue_rows"])),
                num(int(r["n_labelled"])),
                num(r[mae_col]),
                num(r[mae_col.replace("mae_", "skill_vs_persistence_")], 3),
                num(r.get("same_season__share_features_psi_alarm"), 2),
                num(r.get("same_season__share_features_ks_alarm"), 2),
                num(r.get("recent_year__share_features_psi_alarm"), 2),
                num(r.get("recent_year__share_features_ks_alarm"), 2),
                str(r["policy_reference_scheme"]),
                num(bool(r["drift_alarm"])),
                num(bool(r["performance_alarm"])),
            ]
        )
    return md_table(
        [
            "replay",
            "window start",
            "window rows",
            "labelled rows",
            "MAE 24 h",
            "skill vs B1",
            "PSI share, same-season ref.",
            "KS share, same-season ref.",
            "PSI share, recent-year ref.",
            "KS share, recent-year ref.",
            "reference used by the policy",
            "drift alarm",
            "performance alarm",
        ],
        rows,
    )


def psi_null_table() -> str:
    t = read("psi_null_simulation.csv")
    rows = [
        [
            num(int(r["n_reference"])),
            num(int(r["n_window"])),
            num(r["mean_psi_no_shift"], 3),
            num(r["p95_psi_no_shift"], 3),
            num(r["share_at_or_above_alarm"], 3),
        ]
        for _, r in t.iterrows()
    ]
    return md_table(
        [
            "reference rows",
            "window rows",
            "mean PSI with no shift",
            "95th percentile",
            "share of draws at or above the alarm level 0.2",
        ],
        rows,
    )


def replay_actions_table() -> str:
    w = read("replay_windows.csv")
    acted = w[(w["policy"] == "guarded") & (w["action"] != "none")]
    rows = [
        [r["replay"], r["window_start"], r["labels_known_at"], r["alarm_reasons"], r["action"]]
        for _, r in acted.iterrows()
    ]
    if not rows:
        return "The guarded policy raised no proposal in any window."
    return md_table(["replay", "window start", "decision date", "alarm", "outcome"], rows)


def chosen_params_table() -> str:
    chosen = read_json("chosen_params.json")
    keys = [
        "transform",
        "n_estimators",
        "num_leaves",
        "learning_rate",
        "min_child_samples",
        "feature_fraction",
        "lambda_l2",
    ]
    rows = []
    for loc, per_target in chosen.items():
        for t in TARGETS:
            if t in per_target:
                rows.append([f"{loc}", TARGET_LABEL[t]] + [str(per_target[t].get(k)) for k in keys])
    return md_table(["station", "target", *keys], rows)


def worst_table() -> str:
    worst = read("test_worst_episodes.csv")
    main = f"yhat__{config().features.main_feature_set}"
    rows = []
    for _, r in worst.iterrows():
        rows.append(
            [
                str(r["location_id"]),
                str(r["issue_time"])[:16],
                str(r["target_time"])[:16],
                num(r["y"]),
                num(r[main]),
                num(r["b1_persistence"]),
                num(r["abs_error_main_model"]),
                num(r["abs_error_persistence"]),
            ]
        )
    return md_table(
        [
            "station",
            "issue time (UTC)",
            "target time (UTC)",
            "observed",
            "main model",
            "B1 persistence",
            "abs. error model",
            "abs. error B1",
        ],
        rows,
    )


def importance_table(loc: int, target: str = "h24", k: int = 10) -> str:
    imp = read("test_feature_importance.csv")
    part = imp[(imp["location_id"] == loc) & (imp["target"] == target)].head(k)
    return md_table(
        ["feature", "share of total gain"],
        [[r["feature"], num(r["gain_share"], 3)] for _, r in part.iterrows()],
    )


def provenance(stage: str) -> str:
    meta = read_json(f"metadata_{stage}.json")
    commit = str(meta["git_commit"])
    dirty = " with uncommitted changes" if commit.endswith("-dirty") else ""
    return (
        f"Stage `{stage}`: generated {meta['generated_utc']}, git commit "
        f"`{commit[:12]}`{dirty}, config hash `{meta['config_hash']}`, seed "
        f"{meta['seed']}, Python {meta['python']}, LightGBM {meta['packages']['lightgbm']}, "
        f"{meta['cpu_count']} logical CPUs, {num(meta['memory_gb'])} GB RAM."
    )
