# Problem definition

All values that can change are in `config/*.yaml`. This file explains them. Numbers about
the data are in `docs/DATA_CARD.md` and `docs/RESULTS.md` (both generated).

## 1. Locations

| id | station | role |
|---|---|---|
| 8664 | US Diplomatic Post: Lahore, reference monitor | primary: headline results |
| 4568423 | Model Town, AirGradient low-cost sensor, uncorrected | secondary: reported separately |

The stations are the two that Sentinel-AQ holds. They do not overlap in time (the first
ends in February 2025, the second starts in May 2025), so they are never pooled and no
cross-station feature can be built. Neither measures PM10.

## 2. Time conventions

- An hourly stamp marks the END of the measured hour, in UTC (as in OpenAQ and
  Sentinel-AQ).
- Local time is Asia/Karachi, UTC+5, no daylight saving time.
- The local day of a stamp is the date of (stamp minus 1 hour) in local time. The day
  2024-11-05 therefore has the stamps 2024-11-04 20:00 UTC to 2024-11-05 19:00 UTC.
- Period boundaries in `config/train.yaml` are at 00:00 UTC of the named date.

## 3. Targets

- Hourly: PM2.5 of the hour stamped `t0 + h` for `h` in {1, 6, 12, 24, 48, 72}.
- Daily: the mean of the next local calendar day, exactly as Sentinel-AQ published it
  (only for days published with a mean, which needs at least 18 hours).

## 4. Issue times and what is known

- Hourly targets are issued at 06:00 and 18:00 local time (01:00 and 13:00 UTC). The
  next-day mean is issued at 18:00 local time.
- At issue time `t0` the forecaster knows:
  1. PM2.5 observations stamped at or before `t0 - latency`. The headline uses
     `latency = 0` (a real-time feed). A second run uses 72 hours, the measured median
     arrival lag of the archive files behind Sentinel-AQ.
  2. The calendar (hour, weekday, day of year) of the issue time and of the target time.
  3. Weather forecasts that were made before `t0` (see section 6).
- Models are TRAINED on every hour as a possible issue time, to have enough rows. They
  are EVALUATED only at the fixed issue times.

## 5. Use of Sentinel-AQ publication status

- Usable days: status `complete` or `revised`. (No day in the current export is
  `revised`.)
- Hours of `partial` or `blocked` days are masked: never a label, a lag or a baseline
  value. The model sees a missing value instead, which LightGBM handles natively.
- A row is eligible for training and scoring only if the observation at the issue time
  (after the latency shift) is usable.
- Serving rule: `ok` if that observation is usable; `degraded` if it is not but at least
  one usable observation exists in the previous 24 hours (a forecast is returned and
  marked); `withheld` if there is none (no number is returned).

## 6. Weather and the leakage rule

| Feature set | Weather used for the target time | Available at issue time? |
|---|---|---|
| `pm_only` | none | yes |
| `wx_fc` (main) | Open-Meteo Previous Runs API, model GFS, the forecast made `N x 24` hours before the target time, `N = floor(h / 24) + 1` | yes: made 12 to 24 hours before the issue time for the configured horizons |
| `wx_oracle` | ERA5 reanalysis at the target time | **no: upper bound only** |
| `wx_oracle_blh` | as above plus ERA5 boundary-layer height | **no: upper bound only** |

- For the next-day mean the forecast made 72 hours before each hour of the target day is
  used (the latest hour of the target day is at most 47 hours after any issue time that
  maps to it).
- The forecast archive starts in January 2024. Training rows whose target time is
  earlier use ERA5 as a stand-in. Evaluation rows may never use the stand-in: the
  evaluation code raises an error if one is present.
- Variables: 2 m temperature, relative humidity, dew point, precipitation, surface
  pressure, 10 m wind speed and direction (as u and v components), plus 24-hour means of
  temperature and wind speed and the 24-hour precipitation sum ending at the target time.

## 7. Baselines (always reported, scored on the same rows as the models)

- B1 persistence: the last known value. For the next-day mean: the newest 24-hour mean.
- B2 seasonal naive: the newest known value at the same hour of day ("yesterday") and at
  the same hour of the week ("last week"). For the next-day mean: the newest finished
  day and the same weekday a week earlier. At a 24-hour horizon "same hour yesterday" is
  the same number as persistence.
- B3 climatology: mean per hour of day and month of the training rows only (per month
  for the next-day mean).

## 8. Models

- One LightGBM model per target (direct strategy), not one model with a horizon feature:
  the weather features and the relation between lags and target differ by horizon, and
  one table per target keeps the leakage tests simple.
- Point model: L1 objective. Quantile models: 0.1, 0.5 and 0.9, sorted per forecast so
  that they cannot cross.
- Hyperparameters: 12 random candidates per target, chosen on the validation folds with
  the `pm_only` features, then used for every feature set.

## 9. Evaluation protocol

- Development period: rolling-origin evaluation with an expanding training window. A
  fold trains on rows whose target time is before the fold start and validates on issue
  times from the fold start whose target time is before the fold end.
- Test period: the model is trained once on the whole development period and scored on
  the test period. Every run that scores the test period is appended to
  `experiments/results/test_touch_log.jsonl`.
- Common support: a row is scored only if the label and the observation-based baselines
  exist, so all methods are compared on identical rows. The number of rows is reported.

Metrics, per target:

| Metric | Definition |
|---|---|
| MAE | mean of abs(forecast - observed) |
| RMSE | square root of the mean squared error |
| median AE | median of abs(forecast - observed) |
| bias | mean of (forecast - observed) |
| skill vs persistence | 1 - MAE / MAE of B1 (also the MSE form) |
| pinball loss at level q | mean of max(q (y - f), (q - 1)(y - f)) |
| coverage | share of observations inside [P10, P90]; nominal 0.80 |
| width | mean of P90 - P10 |
| exceedance precision / recall | for "next-day mean above threshold", forecast = point forecast |

- Confidence intervals: moving block bootstrap over issue days, blocks of 7 days, 1,000
  resamples, 95% percentile interval. Paired differences between two methods are
  bootstrapped on the same resamples.
- Breakdowns: smog season (October to February, by the month of the target time) against
  the rest of the year; the two stations separately.
- Exceedance thresholds: 15 µg/m³ is the WHO 24-hour guideline. 75 and 150 µg/m³ are
  analysis thresholds chosen for this project; they are not WHO values.

## 10. Monitoring and retraining (RQ3)

- Window: 30 days. Monitored target: 24 hours.
- Drift per feature: population stability index against a reference sample (alarm at
  0.2) and a two-sample Kolmogorov-Smirnov test (alpha 0.01). Calendar features are not
  monitored. Drift alarm: at least 30% of the features have a PSI alarm, or the PSI of
  the forecasts is at least 0.2.
- Two references are always computed: the last 365 days of training data, and the same
  calendar window in earlier training years. The policy uses the second and falls back
  to the first when training has no such days.
- Labels arrive 4 days after the window ends. Performance alarm: window MAE at least
  1.25 times the champion's holdout MAE at training time, or skill against persistence
  below 0.
- Policy: an alarm raises a retraining PROPOSAL. After approval a challenger is trained
  without the last 28 days, compared with the champion on those 28 days, and promoted
  only if the mean MAE ratio over the targets is at most 0.98.
- The replay compares three policies on the same windows: never retrain (static), the
  guarded policy above, and retraining every window without a guard (scheduled). In the
  replay the approval step is simulated and labelled as such.
