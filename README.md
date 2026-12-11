# Lahore PM2.5 forecasting with MLOps

**[Project report (PDF)](report/Project_Report.pdf)** · [read it on GitHub](report/Project_Report.md)

Hourly and next-day PM2.5 forecasts for Lahore, Pakistan, built on the verified data of
[Sentinel-AQ](https://github.com/Alimoiez22/sentinel-aq): simple baselines, LightGBM
point and quantile models, an MLflow registry with guarded promotion, a FastAPI service,
and drift monitoring with delayed labels.

[![ci](https://github.com/Alimoiez22/lahore-pm25-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/Alimoiez22/lahore-pm25-mlops/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.12-blue)
![license](https://img.shields.io/badge/license-MIT-green)

**Author:** Ali Moiez. **Status:** built on 2 December 2026; design decisions and the
interpretation reviewed by the author on 9 December 2026 (see [How this was built](#how-this-was-built)).

## What it is

Sentinel-AQ publishes hourly PM2.5 for two Lahore stations and marks every location-day
as complete, partial, blocked or revised. This project asks what a forecasting model
adds on top of that pipeline when it is evaluated honestly:

- every model result stands next to three simple baselines, scored on the same forecasts;
- a feature may only use what was known when the forecast was issued, and tests enforce it;
- observed future weather appears only as a labelled upper bound;
- every number in this README is copied by a script from a results file.

## Research questions

- **RQ1.** How much do gradient-boosted models (LightGBM) improve on strong simple
  baselines at horizons of 1 to 72 hours and for the next-day mean?
- **RQ2.** How much do weather covariates help, and how large is the gap between oracle
  (observed) weather and weather that is truly available at forecast time?
- **RQ3.** Can drift monitoring detect degradation before labels arrive, and does a
  guarded retraining policy recover performance?

The tables below give the measured numbers. The interpretation, drafted by Claude from these
tables and approved by the author, is in [docs/report_notes.md](docs/report_notes.md). In
short: the model clearly beats persistence at 6 and 12 hours but misses the largest smog
spikes; archived weather forecasts did not help; and with 72-hour-old observations the model
is no better than climatology, so data latency decides whether this could run as a service.

## Data

<!-- coverage:start -->
Generated from `experiments/results/coverage_*.csv`.

| station | period (UTC) | hours observed | hours usable | complete days | partial days | blocked days | revised days | mean PM2.5 of usable hours (µg/m³) |
|---|---|---|---|---|---|---|---|---|
| US Diplomatic Post: Lahore (8664) | 2019-05-22 to 2025-02-18 | 36,409 | 34,528 | 1,464 | 429 | 16 | 0 | 131.0 |
| Model Town (4568423) | 2025-05-30 to 2026-11-14 | 11,882 | 11,495 | 489 | 40 | 0 | 0 | 94.1 |
<!-- coverage:end -->

- The two stations do not overlap in time. The reference monitor carries the headline
  results; the low-cost sensor is uncorrected and reported separately.
- Only hours of days that Sentinel-AQ published as complete (or revised) are used. Hours
  of partial and blocked days are masked.
- Real data are not committed (the reference monitor's licence is not stated on OpenAQ).
  `data/manifest.json` records row counts and SHA-256 hashes of the files used.
  `data/fixtures/` is synthetic.
- Details: [docs/DATA_CARD.md](docs/DATA_CARD.md).

## Method in short

```mermaid
flowchart LR
    S[(Sentinel-AQ<br/>verified hourly PM2.5<br/>+ publication status)] -->|pm25 extract| RAW[data/raw + manifest]
    OM[(Open-Meteo<br/>ERA5 + archived forecasts)] -->|pm25 weather| RAW
    RAW --> F[features<br/>known at issue time only]
    F --> B[baselines B1-B3]
    F --> M[LightGBM point + quantiles]
    B --> E[rolling-origin evaluation<br/>one test year, block bootstrap]
    M --> E
    M --> R[MLflow registry<br/>challenger / champion]
    R -->|guarded promotion<br/>audit log| C[champion]
    C --> API[FastAPI /forecast]
    C --> BATCH[daily batch job]
    API --> T[(forecasts table)]
    BATCH --> T
    T --> MON[monitoring<br/>drift now, errors when labels arrive]
    MON -->|proposal| H[human approval]
    H --> R
```

- **Targets.** PM2.5 at 1, 6, 12, 24, 48 and 72 hours after the issue time, and the mean
  of the next local day. Issue times: 06:00 and 18:00 local time.
- **Baselines.** B1 persistence, B2 seasonal naive (same hour yesterday, same hour last
  week), B3 climatology (hour of day by month, training data only).
- **Models.** One LightGBM model per target; point model with L1 loss; quantile models
  for P10, P50, P90. Hyperparameters chosen on validation folds only.
- **Weather, four variants.** None; archived GFS forecasts made before the issue time
  (the main model); ERA5 at the target time (upper bound); ERA5 plus boundary-layer
  height (upper bound).
- **Evaluation.** Expanding-window folds on the development period; one test year
  scored with a frozen model; MAE, RMSE, skill against persistence, pinball loss,
  interval coverage, exceedance precision and recall; 95% moving-block-bootstrap
  intervals.
- **Operations.** MLflow tracking and registry; promotion only by an explicit command
  with a named approver and a passed champion-against-challenger comparison; audit log;
  API and batch job that mark forecasts as ok, degraded or withheld from the publication
  status of their inputs; drift (PSI, KS) and delayed-label monitoring; a replay of later
  months with three retraining policies.

Full definitions: [docs/PROBLEM.md](docs/PROBLEM.md). Sources:
[docs/RESEARCH.md](docs/RESEARCH.md). Decisions: [docs/DECISIONS.md](docs/DECISIONS.md).

## Key results

All results: [docs/RESULTS.md](docs/RESULTS.md) (generated).

### What the tables show (facts only, run of 2 December 2026)

These sentences restate the generated tables below. They are not an interpretation.

Reference monitor, test year:

- At 1 hour the main model and persistence are not separated: the interval of the MAE
  difference includes zero.
- At 6, 12, 24 and 72 hours the main model has a lower MAE than persistence and the
  interval excludes zero. At 48 hours and for the next-day mean the interval includes
  zero.
- At 48 and 72 hours climatology is as good as the main model: the interval of the
  difference includes zero.
- Forecast weather did not lower the MAE at any target. At 1 and 6 hours the model with
  forecast weather was worse than the model without weather, with an interval that
  excludes zero.
- Oracle weather (upper bound) has a lower MAE than forecast weather at every target.
  Against the model without weather, the oracle's interval excludes zero at 12, 48 and
  72 hours and for the next-day mean.
- Boundary-layer height on top of oracle weather did not lower the MAE at any target.
- The P10 to P90 interval covers less than the nominal 80% at 48 hours by a wide margin
  and more than 80% at 1 hour.

Replay:

- The drift alarm fired in every window that had enough rows to be scored (10 of 13
  windows for the reference monitor, 14 of 14 for Model Town), with and without a
  performance alarm. A check made afterwards shows why this alarm cannot separate
  anything here: with about 50 rows per window, the PSI between two samples of the same
  distribution reaches the alarm level in about half of the draws
  ([docs/RESULTS.md](docs/RESULTS.md), section 6). The thresholds were not changed.
- Reference monitor: neither retraining policy is separated from never retraining; both
  intervals include zero.
- Model Town, where the first model had seen only summer: both retraining policies have
  a much lower MAE than never retraining, and both intervals exclude zero. Over the whole
  replay none of the three policies beat persistence at 24 hours.

Model Town test period and all other tables: [docs/RESULTS.md](docs/RESULTS.md).

### Test year, reference monitor

<!-- results:start -->
Generated from `experiments/results/test_metrics.csv` by `make tables`. Test period of US Diplomatic Post: Lahore (8664), 2024-02-01 to 2025-02-18. MAE in µg/m³ with a 95% block-bootstrap interval. All methods are scored on the same forecasts.

| method | 1 h | 6 h | 12 h | 24 h | 48 h | 72 h | next-day mean |
|---|---|---|---|---|---|---|---|
| B1 persistence | 22.8 [18.5, 27.7] | 83.5 [68.9, 99.3] | 95.3 [77.0, 113.4] | 62.4 [51.9, 73.8] | 75.9 [62.4, 90.1] | 78.2 [63.5, 94.9] | 44.6 [34.6, 55.3] |
| B2 same hour yesterday | 65.8 [53.9, 78.9] | 61.3 [48.0, 77.0] | 63.1 [52.0, 74.2] | 62.4 [51.9, 73.8] | 75.9 [62.4, 90.1] | 78.2 [63.5, 94.9] | 54.3 [42.4, 67.8] |
| B2 same hour last week | 79.0 [63.0, 96.7] | 81.9 [63.1, 102.4] | 80.8 [66.3, 97.2] | 79.5 [65.6, 94.7] | 79.8 [65.7, 95.4] | 78.3 [64.7, 93.7] | 64.6 [49.3, 82.5] |
| B3 climatology | 64.4 [50.8, 78.8] | 65.2 [50.3, 81.7] | 65.9 [51.9, 79.8] | 65.5 [51.9, 79.2] | 66.2 [53.3, 79.7] | 65.3 [51.9, 79.2] | 53.8 [38.9, 70.3] |
| LightGBM, no weather | 21.1 [17.0, 25.7] | 47.2 [37.2, 59.1] | 53.7 [43.3, 64.7] | 52.7 [43.7, 62.1] | 67.6 [52.3, 83.8] | 65.5 [50.5, 81.9] | 40.7 [29.8, 53.1] |
| LightGBM + forecast weather (main) | 22.4 [17.5, 28.1] | 56.5 [42.1, 75.1] | 55.7 [43.2, 70.0] | 55.3 [43.9, 67.9] | 65.6 [48.9, 84.1] | 67.2 [50.5, 85.6] | 41.0 [28.3, 56.5] |
| LightGBM + oracle weather (upper bound) | 20.9 [16.7, 25.7] | 47.2 [37.0, 58.6] | 51.1 [41.1, 61.8] | 51.1 [41.6, 61.1] | 57.2 [45.7, 70.0] | 57.1 [44.8, 70.3] | 36.0 [26.0, 47.3] |
| LightGBM + oracle weather + BLH (upper bound) | 20.8 [16.6, 25.5] | 49.1 [38.8, 61.3] | 51.7 [41.8, 62.1] | 51.0 [41.5, 61.2] | 57.7 [46.0, 71.1] | 59.2 [46.3, 73.4] | 36.9 [25.2, 49.9] |
| scored forecasts (n) | 469 | 443 | 429 | 451 | 446 | 452 | 240 |

Rows marked **upper bound** use observed (ERA5) weather at the target time. That information does not exist at issue time. They show how much better perfect weather forecasts could make the model, not what the model can do.
<!-- results:end -->

![MAE by horizon](docs/figures/test_mae_by_horizon.png)

### Paired differences (RQ1 and RQ2)

<!-- paired:start -->
Generated from `experiments/results/test_paired_differences.csv`. Negative = the first method has the lower MAE.

| MAE difference (first minus second) | 1 h | 6 h | 12 h | 24 h | 48 h | 72 h | next-day mean |
|---|---|---|---|---|---|---|---|
| main model vs B1 persistence | -0.4 [-3.0, 2.1] | -27.0 [-38.7, -15.6] | -39.6 [-53.0, -26.0] | -7.2 [-13.2, -0.4] | -10.3 [-21.6, 3.0] | -11.0 [-20.7, -0.2] | -3.6 [-12.9, 7.3] |
| main model vs B2 (yesterday) | -43.3 [-52.8, -35.1] | -4.9 [-13.9, 4.2] | -7.4 [-15.3, 2.4] | -7.2 [-13.2, -0.4] | -10.3 [-21.6, 3.0] | -11.0 [-20.7, -0.2] | -13.3 [-23.1, -2.3] |
| main model vs B3 climatology | -42.0 [-53.0, -31.7] | -8.7 [-17.7, -1.3] | -10.2 [-17.5, -4.3] | -10.2 [-16.9, -4.2] | -0.5 [-9.8, 9.0] | 1.8 [-6.3, 10.3] | -12.9 [-21.2, -6.3] |
| PM-only model vs B1 persistence | -1.7 [-3.5, 0.0] | -36.3 [-45.8, -27.6] | -41.6 [-53.6, -29.1] | -9.7 [-14.3, -5.0] | -8.4 [-18.5, 2.8] | -12.7 [-21.7, -4.0] | -3.9 [-9.7, 2.8] |
| forecast weather vs no weather | 1.3 [0.1, 2.9] | 9.3 [3.1, 16.9] | 2.0 [-1.8, 6.4] | 2.5 [-2.1, 7.9] | -1.9 [-7.5, 3.2] | 1.6 [-2.8, 5.8] | 0.3 [-4.5, 5.8] |
| oracle weather (upper bound) vs forecast weather | -1.5 [-2.9, -0.5] | -9.3 [-16.5, -3.7] | -4.6 [-9.3, -0.2] | -4.2 [-8.3, -0.6] | -8.4 [-17.1, -0.9] | -10.1 [-16.9, -4.1] | -5.0 [-10.2, -0.0] |
| oracle weather (upper bound) vs no weather | -0.2 [-0.6, 0.2] | -0.1 [-2.3, 2.0] | -2.6 [-4.1, -1.1] | -1.7 [-4.0, 0.7] | -10.3 [-15.8, -5.5] | -8.5 [-12.8, -4.6] | -4.7 [-7.4, -2.4] |
| oracle + boundary layer vs oracle | -0.1 [-0.6, 0.4] | 1.9 [-0.9, 4.9] | 0.6 [-0.9, 2.2] | -0.0 [-1.3, 1.3] | 0.4 [-1.5, 2.1] | 2.1 [0.5, 3.7] | 0.9 [-1.2, 3.2] |
<!-- paired:end -->

![Skill by weather input](docs/figures/test_skill_by_weather.png)

### Quantile forecasts of the main model

<!-- quantiles:start -->
Generated from `experiments/results/test_metrics.csv`.

| target | coverage of P10 to P90 (nominal 0.80) | mean width (µg/m³) | pinball P10 | pinball P50 | pinball P90 |
|---|---|---|---|---|---|
| 1 h | 0.876 [0.848, 0.905] | 80.3 | 5.64 | 11.29 | 6.49 |
| 6 h | 0.788 [0.739, 0.833] | 147.9 | 9.40 | 28.31 | 16.75 |
| 12 h | 0.762 [0.716, 0.809] | 148.4 | 9.72 | 28.12 | 17.28 |
| 24 h | 0.772 [0.730, 0.816] | 150.0 | 9.52 | 27.64 | 16.97 |
| 48 h | 0.590 [0.533, 0.647] | 113.2 | 10.20 | 31.63 | 22.93 |
| 72 h | 0.743 [0.687, 0.799] | 157.9 | 10.30 | 33.59 | 21.19 |
| next-day mean | 0.792 [0.717, 0.858] | 110.7 | 8.11 | 20.49 | 14.67 |
<!-- quantiles:end -->

### Simulated deployment (RQ3)

Later months are replayed in 30-day windows. Drift is known at the end of a window,
errors four days later. `static` never retrains; `guarded` retrains only after an alarm,
a (simulated) approval and a won comparison; `scheduled` retrains every window. The
first model of a replay is trained without its last 28 days (the holdout of the
comparison rule) and without quantile models, so its MAE differs slightly from the
frozen test model above.

<!-- replay:start -->
Generated from `experiments/results/replay_summary.csv`.

| replay | station | policy | n | MAE 24 h | B1 MAE | skill vs B1 | MAE minus static [95% CI] | model changes |
|---|---|---|---|---|---|---|---|---|
| primary_test_year | US Diplomatic Post: Lahore | static | 451 | 55.0 | 62.4 | 0.119 | reference | 0 |
| primary_test_year | US Diplomatic Post: Lahore | guarded | 451 | 54.5 | 62.4 | 0.128 | -0.5 [-1.3, 0.2] | 3 |
| primary_test_year | US Diplomatic Post: Lahore | scheduled | 451 | 55.1 | 62.4 | 0.117 | 0.1 [-0.9, 1.3] | 12 |
| model_town_first_smog_season | Model Town | static | 675 | 73.9 | 32.7 | -1.263 | reference | 0 |
| model_town_first_smog_season | Model Town | guarded | 675 | 43.6 | 32.7 | -0.334 | -30.4 [-42.5, -19.7] | 7 |
| model_town_first_smog_season | Model Town | scheduled | 675 | 35.3 | 32.7 | -0.080 | -38.6 [-52.8, -24.7] | 13 |
<!-- replay:end -->

![Replay](docs/figures/replay_mae_by_window.png)

Window-by-window alarms and what the guarded policy did:
[docs/RESULTS.md](docs/RESULTS.md), section 6.

### If observations arrive 72 hours late

The numbers above assume the newest observation is known at issue time. Sentinel-AQ
publishes a day about three days after it ends. The same models with observations that
are 72 hours old: [docs/RESULTS.md](docs/RESULTS.md), section 5, and

![Latency](docs/figures/latency_sensitivity.png)

## Quickstart

Requirements: [uv](https://docs.astral.sh/uv/), GNU Make, git. Docker only for the
`docker-*` targets. On Windows run `make` from Git Bash or WSL.

```bash
git clone https://github.com/Alimoiez22/lahore-pm25-mlops.git && cd lahore-pm25-mlops
make setup     # install pinned dependencies
make test      # ruff, mypy --strict, pytest (synthetic fixture)
make demo      # train -> register -> promote -> batch forecasts -> API call -> drift report
```

`make demo` uses synthetic data. Its numbers say nothing about Lahore.

Reproduce the reported numbers (needs Sentinel-AQ loaded and its database running):

```bash
make extract SENTINEL_REPO=../sentinel-aq   # verified tables -> data/raw (read-only)
make weather                                # ERA5 + archived forecasts from Open-Meteo
make manifest                               # row counts and hashes
make experiment NOTE="reason for scoring the test period"
```

`make experiment` runs coverage, feature tables, tuning, rolling-origin evaluation, the
test year, the latency run and the replay, then regenerates figures, cards and the tables
in this README. Each stage writes its results and a metadata file (package versions,
hardware, seed, git commit) into `experiments/results/`.

Work with the registry and the service on real data:

```bash
make train                                   # register a challenger
make compare                                 # champion vs challenger on the holdout
make promote APPROVED_BY="your name" REASON="why"
make forecast && make monitor                # batch forecasts, monitoring report
make serve                                   # http://127.0.0.1:8000/docs
```

Example request: `GET /forecast?location_id=8664&horizon=h24&issue_time=2024-11-05T13:00:00Z`.
Horizons: `h1`, `h6`, `h12`, `h24`, `h48`, `h72`, `nextday`.

Containers (MLflow server, API, demo): `make docker-demo`. Run once on the build machine
on 2 December 2026, on the synthetic fixture; see [Limitations](#limitations).

## Tests

| Folder | What it checks |
|---|---|
| `tests/leakage` | Features and baselines do not change when future observations, observed weather or too-recent forecasts are changed; training rows never overlap validation; climatology uses training rows only; unpublished hours are masked |
| `tests/features` | Lags, rolling statistics, calendar, weather alignment and time conventions against values worked out by hand |
| `tests/evaluation` | Metrics, block bootstrap, splits, scoring; the whole experiment on the fixture; baselines next to every model; oracle rows labelled |
| `tests/api` | Response contract, validation errors, stored forecasts, degraded and withheld cases, batch job |
| `tests/monitor` | PSI and KS against hand values, reference windows, policy, a full replay |
| `tests/registry` | Audit log, comparison rule, guarded promotion and loading through MLflow |

CI runs lint, type check, all tests, `make demo` on the fixture and
`docker compose config`.

## Repository map

| Path | Content |
|---|---|
| `config/` | locations, features, training, monitoring, guideline values |
| `src/pm25/data` | Sentinel-AQ export, weather download, loading with status mask, fixture |
| `src/pm25/features` | feature pipeline (the no-leakage rule lives here) |
| `src/pm25/baselines`, `train`, `evaluate` | baselines, LightGBM, tuning, metrics, bootstrap, experiment stages |
| `src/pm25/registry` | MLflow registry, comparison rule, audit log |
| `src/pm25/serve`, `forecast` | API, forecast engine, batch job, forecasts table |
| `src/pm25/monitor` | drift statistics, policy, replay, monitoring report |
| `experiments/results/` | every reported number, with metadata |
| `experiments/analysis/` | scripts that build figures, tables and cards from the results |
| `docs/` | research brief, problem definition, decisions, limitations, cards, results |

## Tools and why they were chosen

| Tool | What it does here | Why this one |
|---|---|---|
| LightGBM | One model per forecast horizon, plus P10, P50 and P90 models | Handles missing hours without filling them in, and trains quickly on two threads |
| pandas, NumPy, SciPy | Features, baselines, bootstrap intervals | Standard and easy to check |
| MLflow | Experiment tracking and model registry | Keeps the champion, the challenger and the record of each promotion |
| FastAPI | Serves forecasts | Each forecast is marked ok, degraded or withheld, depending on its input data |
| PSI and KS tests, written here | Drift monitoring | Two short functions with hand-checked tests, instead of a large dependency (D15) |
| SQLite, or an MLflow server in Docker | Model store | SQLite for real runs, the server for the demo |
| pytest, ruff, mypy, GitHub Actions | Tests, linting, types, CI | Leakage tests run on every push |

## Build steps

1. **Take verified data.** PM2.5 comes from Sentinel-AQ, and only days marked complete or revised are used. The export is hashed.
2. **Set the rule for features.** A feature may use only what was known when the forecast was issued, and tests enforce it.
3. **Build the baselines first:** persistence, seasonal naive and climatology.
4. **Tune on earlier winters,** freeze the model, then score one test year once.
5. **Register and serve.** A model is promoted only after a comparison and with a named approver.
6. **Replay the following months** to see whether drift alarms and retraining would have helped.

## Problems found and how they were solved

| Problem | How it showed up | What fixed it |
|---|---|---|
| Weather data can leak the future | Reanalysis weather (ERA5) for the target hour is only known afterwards | Real forecasts saved before the issue time are the only weather that counts. ERA5 is reported as an upper bound |
| Saved forecasts start only in 2024 | There is no archive to train on for 2019 to 2023 | The test year starts in February 2024, and earlier training rows use ERA5 as a stand-in. The model never saw real forecast errors in training, which may be why forecast weather did not help |
| Incomplete days | 429 of 1,909 days from the reference monitor were partial | Those hours are masked, not deleted, so the hourly grid stays regular |
| Two very different sensors | The stations do not overlap in time, and one is an uncorrected low-cost sensor | They are never pooled |
| The drift alarm fired every time | It fired in every window that could be scored | A simulation showed why: with about 50 rows per window, PSI reaches the alarm level in about half the draws with no drift at all. I kept the thresholds and reported it, since changing them afterwards would be tuning on the test |
| Late data removes the benefit | With observations 72 hours old, the model is about as good as climatology | Not solved. It means the delay in the data pipeline matters more than the model |

## Limitations

The full list is in [docs/LIMITATIONS.md](docs/LIMITATIONS.md). The most important:

- Two stations that never overlap in time; one test year each. No claim about other
  places or other years.
- The reference monitor has long gaps, and its feed ended in February 2025.
- The headline assumes real-time observations. With the pipeline's real delay of about
  three days the picture is different (latency table).
- The forecast-weather model was trained on ERA5 as a stand-in, because archived
  forecasts start in 2024.
- The replay is a simulation with a simulated approver and about a dozen decisions per
  station. For the reference monitor it runs over the test year.
- The drift alarm as configured fired in almost every window and is not informative at
  this window size.
- The Docker path (`make docker-demo`) was run once, on the synthetic fixture only, not on
  the real Lahore data.
- Fire counts and PM10 are not used.

## How this was built

This project was built with **Claude Code** (Anthropic's AI coding assistant) on
**2 December 2026**, in one working session. The author gave the brief
([docs/PROJECT_BRIEF.md](docs/PROJECT_BRIEF.md)) and the rules (no invented numbers,
verified citations, no leakage, real git history). The assistant wrote the code, the
tests and the documents, ran the experiments and chose the design details while the
author was away.

- The git history shows the real dates. Nothing is backdated.
- Every design choice the assistant made is listed in
  [docs/DECISIONS.md](docs/DECISIONS.md). The author reviewed and accepted all 25 on
  9 December 2026; the reason for D08 (fire counts) was changed.
- Citations were checked against official records by an automated step; several were
  checked at the level of the bibliographic record only ([docs/RESEARCH.md](docs/RESEARCH.md)).
- The interpretation in [docs/report_notes.md](docs/report_notes.md) was drafted by the
  assistant from the generated tables and approved by the author on 9 December 2026. The
  author's own motivation (box 1) is still to be written.

## Credits and data attribution

- **Air-quality data** on [OpenAQ](https://openaq.org), through
  [Sentinel-AQ](https://github.com/Alimoiez22/sentinel-aq). Original providers: the US
  Department of State / AirNow (US Diplomatic Post Lahore; AirNow describes such data as
  not fully verified or validated) and AirGradient (Model Town; data provided by
  [AirGradient](https://www.airgradient.com) via OpenAQ, CC BY 4.0).
- **Weather data** by [Open-Meteo.com](https://open-meteo.com) (CC BY 4.0; Zippenfenig
  2023, doi 10.5281/zenodo.7970649). ERA5: contains modified Copernicus Climate Change
  Service information (Hersbach et al. 2020). Archived forecasts: NOAA GFS as served by
  Open-Meteo. Values are those of the grid cell that Open-Meteo returns for the station
  coordinates; they were turned into features here.
- **Guideline values:** WHO Global Air Quality Guidelines 2021.
- **Software:** LightGBM, MLflow, FastAPI, pandas, NumPy, SciPy, matplotlib, uv.
- References: [docs/references.bib](docs/references.bib).
- Code: [MIT](LICENSE).
