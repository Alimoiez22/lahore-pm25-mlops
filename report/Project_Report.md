# Lahore PM2.5 Forecasting with MLOps

Air-quality forecasts next to simple baselines, served through an API

**Ali Moiez** | Machine learning engineering project, 2026

[Download as PDF](Project_Report.pdf) | [Repository](https://github.com/Alimoiez22/lahore-pm25-mlops)

I forecast Lahore's PM2.5 from 1 to 72 hours ahead with LightGBM, next to three simple baselines, and built the model registry, API and monitoring around it.

| 55.7 | 95.3 | 7 | 3 |
|---|---|---|---|
| main model error, 12 h* | persistence error, 12 h* | forecast targets | simple baselines |

\* Mean absolute error in µg/m³, reference monitor, February 2024 to February 2025.

## The problem

A forecast is only useful if it beats a simple guess and uses only what was known at the time. I wanted to measure what a model really adds on top of a verified data pipeline.

## Results

Mean absolute error in µg/m³ at the reference monitor (lower is better):

| Method | 1 h | 6 h | 12 h | 24 h | 48 h | 72 h |
|---|---:|---:|---:|---:|---:|---:|
| Persistence | 22.8 | 83.5 | 95.3 | 62.4 | 75.9 | 78.2 |
| Climatology | 64.4 | 65.2 | 65.9 | 65.5 | 66.2 | 65.3 |
| LightGBM, no weather | 21.1 | 47.2 | 53.7 | 52.7 | 67.6 | 65.5 |
| LightGBM, forecast weather (main) | 22.4 | 56.5 | 55.7 | 55.3 | 65.6 | 67.2 |

- The main model beats persistence at 6, 12, 24 and 72 hours. At 1 and 48 hours the difference is not clear.
- At 48 and 72 hours, climatology (a simple average by hour and month) is as good as the model.
- Adding forecast weather did not lower the error clearly at any target.
- If observations arrive 72 hours late, the model is no better than climatology.

## Charts

![Forecast error by hours ahead](../docs/figures/test_mae_by_horizon.png)

*Forecast error by hours ahead*

![What happens when data arrives late](../docs/figures/latency_sensitivity.png)

*What happens when data arrives late*

## Data

Verified hourly PM2.5 from my Sentinel-AQ pipeline (two Lahore stations, via OpenAQ) and weather data by Open-Meteo.com.

## Tools

| Tool | What it does here | Why this one |
|---|---|---|
| LightGBM | One model per forecast horizon, plus P10, P50 and P90 models | Handles missing hours without filling them in, and trains quickly on two threads |
| pandas, NumPy, SciPy | Features, baselines, bootstrap intervals | Standard and easy to check |
| MLflow | Experiment tracking and model registry | Keeps the champion, the challenger and the record of each promotion |
| FastAPI | Serves forecasts | Each forecast is marked ok, degraded or withheld, depending on its input data |
| PSI and KS tests, written here | Drift monitoring | Two short functions with hand-checked tests, instead of a large dependency (D15) |
| SQLite, or an MLflow server in Docker | Model store | SQLite for real runs, the server for the demo |
| pytest, ruff, mypy, GitHub Actions | Tests, linting, types, CI | Leakage tests run on every push |

## How I built it

1. **Take verified data.** PM2.5 comes from Sentinel-AQ, and only days marked complete or revised are used. The export is hashed.
2. **Set the rule for features.** A feature may use only what was known when the forecast was issued, and tests enforce it.
3. **Build the baselines first:** persistence, seasonal naive and climatology.
4. **Tune on earlier winters,** freeze the model, then score one test year once.
5. **Register and serve.** A model is promoted only after a comparison and with a named approver.
6. **Replay the following months** to see whether drift alarms and retraining would have helped.

## Problems found and how they were handled

| Problem | How it showed up | What fixed it |
|---|---|---|
| Weather data can leak the future | Reanalysis weather (ERA5) for the target hour is only known afterwards | Real forecasts saved before the issue time are the only weather that counts. ERA5 is reported as an upper bound |
| Saved forecasts start only in 2024 | There is no archive to train on for 2019 to 2023 | The test year starts in February 2024, and earlier training rows use ERA5 as a stand-in. The model never saw real forecast errors in training, which may be why forecast weather did not help |
| Incomplete days | 429 of 1,909 days from the reference monitor were partial | Those hours are masked, not deleted, so the hourly grid stays regular |
| Two very different sensors | The stations do not overlap in time, and one is an uncorrected low-cost sensor | They are never pooled |
| The drift alarm fired every time | It fired in every window that could be scored | A simulation showed why: with about 50 rows per window, PSI reaches the alarm level in about half the draws with no drift at all. I kept the thresholds and reported it, since changing them afterwards would be tuning on the test |
| Late data removes the benefit | With observations 72 hours old, the model is about as good as climatology | Not solved. It means the delay in the data pipeline matters more than the model |

## Limits

- Two stations that never overlap in time, and one test year each.
- Headline results assume up-to-date observations. The real pipeline is about three days behind.
- The drift alarm fired in every window that could be scored, so it is not useful at this size.

## How this was built

Built with Claude Code (Anthropic's AI coding assistant) on 2 December 2026. I gave the brief and the rules. The assistant wrote the code, tests and documents and ran the experiments. I reviewed and accepted the 25 design decisions, and approved the interpretation in the repository, on 9 December 2026.

---

Report drafted in December 2026 with an AI assistant (Claude) from this repository's documentation and result files.
