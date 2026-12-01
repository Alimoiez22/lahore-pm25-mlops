# Project brief (as written by the author)

Clean copy of the author's brief for this project. Saved 2026-12-02.
Where the brief says "stop for review" or "decide with me", the build went ahead with the
author away; every such decision is listed in docs/DECISIONS.md as "proposed by Claude,
author to review".

# PROJECT 4: Lahore PM2.5 Forecasting with MLOps
## LightGBM, MLflow, FastAPI and Drift Monitoring on Verified Air-Quality Data

Read CLAUDE.md first and follow it strictly.

## 1. Context
Project 2 (Sentinel-AQ) at [PATH] produces VERIFIED hourly and daily air-quality data
for Lahore with publication status (complete/partial/blocked/revised). This project
trains and operates a forecasting model ON TOP of that pipeline: "a reliable pipeline,
then an honestly evaluated, monitored model." Train only on data Sentinel-AQ marked
complete or revised-and-verified; document how partial data is handled.

## 2. Research questions
RQ1 How much do gradient-boosted models (LightGBM) improve on strong simple baselines
for PM2.5 forecasts at horizons of 1–72 hours (and next-day mean)?
RQ2 How much do meteorological covariates help, and how large is the gap between
oracle observed weather (an upper bound) and information truly available at
forecast time?
RQ3 Can drift monitoring detect degradation (e.g., the transition into smog season)
before labels arrive, and does a guarded retraining policy recover performance?

## Milestone R: Research (do first, then stop)
Follow the research protocol. Project-specific questions:
1. What drives Lahore / Punjab PM2.5 (seasonality, winter inversions, crop-residue burning,
wind, humidity, boundary-layer height)? Use peer-reviewed sources only.
2. State of the art for short-term PM2.5 forecasting: which models, features, horizons
and evaluation protocols are standard? Which baselines are hard to beat?
3. Forecast evaluation methodology: rolling-origin evaluation, horizon-specific metrics,
probabilistic forecasts (quantiles, coverage), leakage pitfalls in time series.
4. Free meteorological data: verify the availability, licence, variables, and historical
vs historical-FORECAST options of candidate sources (e.g., Open-Meteo, ERA5).
Using observed future weather is leakage: decide with me how to treat it.
5. Optional covariate: fire activity (e.g., NASA FIRMS). Verify access terms; keep optional.
6. MLOps practice: experiment tracking, model registry, champion/challenger, monitoring with
delayed labels, data and model drift; verify current MLflow and Evidently APIs.
7. WHO 2021 guideline values to express forecasts as exceedance risk.
Seed sources to verify (cite only if verified):
- Ke et al. "LightGBM." NeurIPS 2017.
- Hyndman & Athanasopoulos. "Forecasting: Principles and Practice" (evaluation,
baselines, time-series cross-validation).
- Kaufman, Rosset & Perlich. "Leakage in Data Mining." ACM TKDD 2012.
- Sculley et al. "Hidden Technical Debt in Machine Learning Systems." NeurIPS 2015.
- Breck et al. "The ML Test Score." IEEE Big Data 2017.
- Shankar et al. "Operationalizing Machine Learning: An Interview Study." 2022.
- WHO Global Air Quality Guidelines 2021.
- Peer-reviewed studies on Lahore / Indo-Gangetic Plain air pollution and PM2.5
forecasting (find, verify and cite; do not guess titles).
- Official docs: MLflow, Evidently, FastAPI, LightGBM, the chosen weather source.

## 3. Problem definition (docs/PROBLEM.md)
- Locations: Lahore stations from Sentinel-AQ with sufficient history (report coverage).
- Targets: hourly PM2.5 at horizons {1, 6, 12, 24, 48, 72} h and next-day daily mean.
- Forecast issue time: fixed daily issue times; features use ONLY information available at
issue time (enforced by tests).
- Exceedance view: probability or flag of exceeding WHO 24-hour guideline (from config).

## 4. Features
Lags and rolling statistics of PM2.5 (and PM10 if available), cross-station signals,
calendar (hour, weekday, month, season), meteorology per the decision in R
(available-at-issue-time version as the main result; oracle version labelled as an
upper bound only), optional fire counts. Feature definitions versioned in
config/features.yaml; feature sets written as versioned Parquet with a data hash.

## 5. Baselines (mandatory) and models
B1 persistence (last value); B2 seasonal naive (same hour yesterday / last week);
B3 climatology (hour-of-day × month mean from training data only).
Models: LightGBM point forecasts per horizon (or a horizon feature; justify),
LightGBM quantile models (P10/P50/P90). Hyperparameters tuned on validation folds only.

## 6. Evaluation protocol
Rolling-origin (expanding window) evaluation over time; final test period touched once.
Metrics per horizon: MAE, RMSE, median AE, skill score vs persistence, quantile loss,
interval coverage and width, exceedance precision/recall. Bootstrap confidence
intervals. Breakdown by season (smog season vs others) and station. Error analysis of
worst episodes. MODEL_CARD.md and DATA_CARD.md generated from results.

## 7. MLOps components
- MLflow tracking + registry (Docker): params, metrics, feature-set hash, git commit,
plots. `make train` registers a "challenger".
- Champion/challenger on the same holdout; promotion only by explicit command
(guarded, never automatic), recorded in an audit log.
- FastAPI service: /forecast (location, horizon), /health, /model-info; pydantic schemas;
input validation; structured logs; forecasts logged to a table.
- Daily batch forecast job (`make forecast`) writing to a forecasts table.
- Monitoring (Evidently or equivalent, API verified): feature drift and prediction drift per
window; performance once labels arrive (delayed labels). Simulate deployment by replaying
later months, including the onset of smog season.
- Retraining policy: drift + performance thresholds → retraining PROPOSAL; a human
approves; the challenger must beat the champion before promotion.
- Integration with Sentinel-AQ: if publication status for input data is partial/blocked,
the forecast is marked degraded or withheld (documented rule).
- Docker Compose for everything; GitHub Actions: lint, tests, tiny training run on
fixtures, API contract tests.

## 8. Repository layout
lahore-pm25-mlops/ CLAUDE.md README.md Makefile docker-compose.yml
config/{locations,features,train,monitoring,guidelines}.yaml
src/pm25/{data,features,baselines,train,evaluate,registry,serve,monitor,forecast}/
tests/{leakage,features,evaluation,api}/ experiments/{results,analysis}
docs/{RESEARCH.md,references.bib,PROBLEM.md,MODEL_CARD.md,DATA_CARD.md,DECISIONS.md,
LIMITATIONS.md,report_notes.md}

## 9. Milestones
R  Research brief (stop for review; decide the weather-leakage policy with me)
M0 Stack (Sentinel-AQ DB access, MLflow, API skeleton), Makefile, CI, fixtures
M1 Data extraction from Sentinel-AQ with publication-status filtering + coverage report
M2 Weather (and optional fire) ingestion with the agreed availability rules
M3 Feature pipeline + leakage tests (no future information at issue time)
M4 Baselines B1–B3 + rolling-origin evaluation framework
M5 LightGBM + quantile models; answers RQ1 and RQ2
M6 MLflow tracking/registry + champion/challenger + audit log
M7 FastAPI + daily batch forecasts + API tests
M8 Monitoring with delayed labels + simulated later months; answers RQ3
M9 Guarded retraining loop end to end
M10 Docs: README quickstart, generated results tables, model/data cards, LIMITATIONS

## 10. Definition of done
`make setup && make demo` trains on fixtures, registers a model, serves a forecast and
produces a drift report. `make experiment` reproduces every reported number. Baselines
always shown next to models. Oracle-weather results clearly labelled as upper bounds.
No number without a source file.

Start with Milestone R.
