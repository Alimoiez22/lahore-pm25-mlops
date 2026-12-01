# Lahore PM2.5 forecasting with MLOps

Hourly and next-day PM2.5 forecasts for Lahore, Pakistan, built on the verified data of
[Sentinel-AQ](https://github.com/Alimoiez22/sentinel-aq): simple baselines, LightGBM
point and quantile models, an MLflow registry with guarded promotion, a FastAPI service,
and drift monitoring with delayed labels.

[![ci](https://github.com/Alimoiez22/lahore-pm25-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/Alimoiez22/lahore-pm25-mlops/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.12-blue)
![license](https://img.shields.io/badge/license-MIT-green)

**Author:** Ali Moiez. **Status:** built on 2 December 2026; design decisions are waiting
for the author's review (see [How this was built](#how-this-was-built)).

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

The tables below give the measured numbers. What they mean is for the author to write
(`docs/report_notes.md`).

## Data

<!-- coverage:start -->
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

### Test year, reference monitor

<!-- results:start -->
<!-- results:end -->

![MAE by horizon](docs/figures/test_mae_by_horizon.png)

### Paired differences (RQ1 and RQ2)

<!-- paired:start -->
<!-- paired:end -->

![Skill by weather input](docs/figures/test_skill_by_weather.png)

### Quantile forecasts of the main model

<!-- quantiles:start -->
<!-- quantiles:end -->

### Simulated deployment (RQ3)

Later months are replayed in 30-day windows. Drift is known at the end of a window,
errors four days later. `static` never retrains; `guarded` retrains only after an alarm,
a (simulated) approval and a won comparison; `scheduled` retrains every window.

<!-- replay:start -->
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

Containers (MLflow server, API, demo): `make docker-demo`. This path was not run on the
build machine; see [Limitations](#limitations).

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
- The Docker image was not built and the Compose stack was not started on the build
  machine; only `docker compose config` was run.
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
  [docs/DECISIONS.md](docs/DECISIONS.md) as "proposed by Claude, author to review".
  Until the author has reviewed them they are proposals.
- Citations were checked against official records by an automated step; several were
  checked at the level of the bibliographic record only ([docs/RESEARCH.md](docs/RESEARCH.md)).
- The interpretation of the results and any report text are the author's work and are
  not in this repository yet ([docs/report_notes.md](docs/report_notes.md)).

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
