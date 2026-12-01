# Research brief (Milestone R)

Written 2026-12-02 by Claude Code for the author to review. Every source cited here was
opened in an official record on that day (Crossref, the proceedings page, arXiv, WHO
IRIS, Zenodo or the tool's own documentation). Keys in square brackets point to
`docs/references.bib`. Where only the bibliographic record was opened and the text was
not read, this is said ("record only") and no claim about the content is made.

The brief asks to stop after this milestone and to decide the weather-leakage policy
together with the author. The author was away, so the build continued. The decisions that
were taken without him are listed in `docs/DECISIONS.md` as "proposed by Claude, author to
review". **The author should check two or three citations by hand before quoting them.**

## 1. Research questions

- RQ1. How much do gradient-boosted models (LightGBM) improve on strong simple baselines
  for PM2.5 forecasts at horizons of 1 to 72 hours and for the next-day mean?
- RQ2. How much do weather covariates help, and how large is the gap between oracle
  (observed) weather and weather information that truly exists at forecast time?
- RQ3. Can drift monitoring detect degradation, for example at the start of the smog
  season, before labels arrive, and does a guarded retraining policy recover performance?

## 2. Background

### 2.1 What drives PM2.5 in Lahore and the Indo-Gangetic Plain

- A regional model study finds that PM2.5 rises across the whole plain towards winter.
  Its abstract names lower temperature, a much shallower boundary layer and weaker winds,
  which together cut the ventilation of the air by about a factor of four, and biomass
  burning in the north-west of the plain after the monsoon [ojha2020widespread].
- A second model study that covers Pakistan, India and Bangladesh reports the highest
  levels after the monsoon (October to December) and in winter (January to February),
  with the fire contribution largest after the monsoon [mogno2021seasonal].
- Crop-residue fires after the rice harvest are a documented source for the region. For
  Delhi, between 7% and 78% of the largest observed PM2.5 increases in the 2012 to 2016
  post-monsoon seasons were attributed to agricultural fires, depending on year and
  emission inventory; the same abstract notes that satellites miss small fires
  [cusworth2018quantifying]. Fire activity and aerosol load both rose over 2002 to 2016
  [jethva2019connecting].
- For Lahore itself, measurements from October to December 2019 give a December mean of
  168 µg/m³, higher values at higher humidity and lower temperature, and sources that
  include vehicles, crop-residue burning, other biomass burning, dust and industry
  [mohyuddin2024haze]. An earlier study reports negative correlations of PM2.5 with
  wind speed and temperature and a traffic-related daily cycle [rasheed2015measurement].

Design consequence: temperature, humidity, wind and boundary-layer height are the
physically motivated covariates; the season and the hour of day must be features; fire
counts are a plausible optional covariate.

### 2.2 Short-term PM2.5 forecasting: what is usual

- Studies on Pakistani cities found in this search work with daily values and
  statistical or ensemble models [iftikhar2024shortterm; qureshi2025hybrid;
  bhatti2021sarima]. Their abstracts do not mention weather covariates or a persistence
  baseline.
- For Delhi, a neural network on weather and hourly pollution data forecasts up to four
  days ahead; the reported correlation falls from 0.79 to 0.88 on the same day to 0.49
  to 0.68 on day four [agarwal2020ann]. Skill that decays with the horizon is the
  expected pattern.
- LightGBM has been used to estimate hourly PM2.5 from weather in China
  [zhong2021robust]. That is estimation of the current value, not a forecast with a lead
  time, so it is not a benchmark for this project.
- LightGBM itself is described in [ke2017lightgbm] (record only).
- **Not found:** a peer-reviewed study for South Asia that forecasts hourly PM2.5 at 1 to
  72 hours with machine learning and reports a persistence baseline. This means "not
  found in one search session". It is not a claim that none exists.

### 2.3 Forecast evaluation

- Simple baselines (naive, seasonal naive) and time-series cross-validation on a
  "rolling forecasting origin" are textbook practice [hyndman2021fpp3, sections 5.2 and
  5.10]. Out-of-sample evaluation is reviewed in [tashman2000out] and cross-validation
  for time series in [bergmeir2012use] (both record only).
- Quantile forecasts are scored with the quantile score, also called pinball loss
  [hyndman2021fpp3, section 5.9]. The loss goes back to quantile regression
  [koenker1978regression]; proper scoring rules are treated in [gneiting2007strictly]
  (both record only).
- Skill relative to a reference forecast: [hyndman2021fpp3, section 5.9];
  [murphy1988skill] for the mean-squared-error form (record only).
- Forecast errors are correlated in time, so confidence intervals use a block bootstrap
  [kunsch1989jackknife; politis1994stationary] (record only).
- Leakage is formalised in [kaufman2012leakage] (record only). In a forecasting setting
  the typical forms are: features computed from values after the issue time, statistics
  (for example a climatology) computed on the whole data set, training labels that
  overlap the validation period, and weather "forecasts" that are in fact observations.

### 2.4 MLOps practice

- [sculley2015hidden] and [breck2017mltest] (record only) are the standard references
  for technical debt in ML systems and for a test rubric that includes data tests, model
  tests and monitoring.
- An interview study with 18 ML engineers names velocity, validation and versioning as
  the things that decide whether deployments succeed [shankar2022operationalizing;
  peer-reviewed version shankar2024noidea].
- Drift: dataset shift [quinonero2009dataset], concept drift [gama2014survey], two-sample
  tests for shift detection [rabanser2019failing] (all record only). The population
  stability index is analysed statistically in [yurdakul2020psi] (record only).

### 2.5 WHO guideline values

The WHO 2021 guidelines [who2021aqg] set 15 µg/m³ for the 24-hour mean and 5 µg/m³ for
the annual mean of PM2.5. The 24-hour level is a 99th percentile, which allows 3 to 4
exceedance days per year. These values were confirmed on WHO web pages (a WHO press note
and a WHO feature page); the guideline PDF itself could not be opened by the tool (HTTP
403). Sentinel-AQ uses the same values.

## 3. Data and tool facts (official documentation, checked 2026-12-02)

### 3.1 Weather: Open-Meteo

| Product | What it is | Period | Available at issue time? |
|---|---|---|---|
| Historical Weather API, `models=era5` | ERA5 reanalysis, 0.25 degree, hourly [hersbach2020era5] | 1940 to now, published about 5 days late | **No.** Observation-like and late |
| Historical Weather API, default "best match" | Mix of ECMWF IFS, ERA5 and ERA5-Land | varies | No. For recent dates it is not ERA5: a probe for Lahore returned IFS values. Calls must pass `models=era5` if the text says "ERA5" |
| Historical Forecast API | The first hours of successive model runs stitched together | from about 2022, depends on the model | Not a forecast with a lead time. Close to an analysis |
| Previous Runs API | `<variable>_previous_dayN` = the value predicted N x 24 hours before the valid time, N = 1 to 7 | most models from January 2024 | **Yes**, if N is large enough for the horizon |

Probes made by this project on 2026-12-02 for the Lahore coordinates
(`previous-runs-api.open-meteo.com`, model `gfs_seamless`): temperature exists from
March 2021; humidity, dew point, precipitation, surface pressure, wind speed and wind
direction exist from 2024-01-19 12:00 UTC for `previous_day1` and from 2024-01-22 12:00
UTC for `previous_day4`. Boundary-layer height returned no values for any date. ERA5
(`models=era5`) returned all eight variables including boundary-layer height from
2019-05-01.

Licence and terms: data are CC BY 4.0; credit and a link are required, for example
"Weather data by Open-Meteo.com". The free tier is for non-commercial use and needs no
key; limits are 600 calls per minute, 5,000 per hour and 10,000 per day. Open-Meteo asks
to be cited as [zippenfenig2023openmeteo]. ERA5 moved to a CC BY licence on the Climate
Data Store on 2 July 2025; the requested acknowledgement is "Contains modified Copernicus
Climate Change Service information".

Sources: https://open-meteo.com/en/docs/historical-weather-api,
https://open-meteo.com/en/docs/historical-forecast-api,
https://open-meteo.com/en/docs/previous-runs-api, https://open-meteo.com/en/licence,
https://open-meteo.com/en/terms.

### 3.2 Fire activity: NASA FIRMS

The API needs a free MAP_KEY obtained with an e-mail address; daily text files need an
Earthdata login. Near-real-time data arrive within about 3 hours. Source:
https://firms.modaps.eosdis.nasa.gov/api/map_key/. This project does not register
accounts on the author's behalf, so fire counts are not used (DECISIONS D08).

### 3.3 Air-quality data

- OpenAQ terms require attribution to OpenAQ and to the original providers
  (https://docs.openaq.org/about/terms).
- AirGradient shares data with OpenAQ under CC BY 4.0 and asks for the wording "Data
  provided by AirGradient via OpenAQ"
  (https://www.airgradient.com/documentation/data-ownership-and-sharing/).
- AirNow's data-use guidelines describe observational data as not fully verified or
  validated and ask that analyses say so (https://docs.airnowapi.org/docs/DataUseGuidelines.pdf).
- The US State Department network started in Beijing in 2008 and covered 43 cities by
  May 2019 [dhammapala2019analysis]. A news report by Eos says the embassy air-quality
  page was taken down on 4 March 2025
  (https://eos.org/research-and-developments/404-air-quality-data-from-u-s-embassies-removed).
  The Lahore series in Sentinel-AQ ends on 2025-02-18.
- Low-cost optical sensors need correction. Uncorrected PurpleAir sensors overestimated
  PM2.5 by about 40% in most of the United States [barkjohn2021purpleair]; uncorrected
  sensors in India had normalised errors of at least 40% and benefited from seasonal
  calibration [campmier2023seasonally]; a Plantower sensor in Kanpur showed different
  errors by season [zheng2018field]. No peer-reviewed evaluation of the AirGradient Open
  Air sensor was found.

### 3.4 MLflow, Evidently, FastAPI, LightGBM

- MLflow 3.18.0: model stages are deprecated; versions are addressed by alias
  (`set_registered_model_alias`, `models:/<name>@<alias>`). `log_model` takes `name=`;
  `artifact_path` is deprecated. The file store is in maintenance mode and SQLite is the
  default local backend (https://mlflow.org/docs/latest/ml/model-registry/workflow/,
  https://mlflow.org/docs/latest/self-hosting/architecture/backend-store/).
- Evidently 0.7.23: `Report([DataDriftPreset()]).run(current, reference)`; default tests
  are Kolmogorov-Smirnov for small numerical samples and Wasserstein distance for large
  ones; PSI is available (https://docs.evidentlyai.com/metrics/explainer_drift).
- FastAPI 0.165.0: lifespan events and `TestClient`
  (https://fastapi.tiangolo.com/advanced/events/,
  https://fastapi.tiangolo.com/tutorial/testing/).
- LightGBM 4.7.0: `objective=quantile` with `alpha`
  (https://lightgbm.readthedocs.io/en/stable/Parameters.html).

## 4. Related work

| Source | Place, data | Method | Horizon | Baseline reported | Relation to this project |
|---|---|---|---|---|---|
| iftikhar2024shortterm | Lahore and three other cities, daily | ensemble of time-series models | 15 days | not in abstract | same city, daily only |
| qureshi2025hybrid | four Pakistani cities, daily | STL plus ML ensemble | 1 day | not in abstract | daily, with uncertainty measures |
| bhatti2021sarima | Lahore | SARIMA | not hourly multi-horizon | not in abstract | statistical model |
| agarwal2020ann | Delhi, 32 sites, hourly | neural network plus weather | 0 to 4 days | not in abstract | skill decay by horizon |
| zhong2021robust | China, hourly | LightGBM on weather | none (estimation) | not applicable | same model family, different task |
| dhammapala2019analysis | 29 US diplomatic posts | random forest analysis | none | not applicable | same kind of monitor |

## 5. Gap

What was not found in the sources above: an evaluation for Lahore that (a) forecasts
hourly PM2.5 at several horizons, (b) reports strong naive baselines next to the model,
(c) separates weather that is truly available at issue time from observed weather, and
(d) continues into operation (registry, monitoring with delayed labels, guarded
retraining). This project tries to do those four things on a small scale. It makes no
claim of novelty beyond that.

## 6. Design implications

1. Because naive baselines are standard and often strong [hyndman2021fpp3], persistence,
   seasonal naive and climatology are computed for every result table, on the same rows.
2. Because evaluation must respect time order [hyndman2021fpp3; tashman2000out], model
   choice uses expanding-window folds and the test year is scored once.
3. Because ERA5 is published about 5 days late, ERA5 at the target time is future
   information. It is used only as a labelled upper bound.
4. Because the Previous Runs API stores what was predicted N days before, it is the
   "available at issue time" weather. Because it starts in January 2024, the test period
   starts on 2024-02-01, and training rows before the archive use ERA5 as a stand-in
   (the "perfect prog" idea: train on analysed weather, apply to forecasts).
5. Because boundary-layer height is physically important [ojha2020widespread] but has no
   archived forecast, it appears only in a second oracle variant.
6. Because errors are autocorrelated, intervals come from a moving block bootstrap
   [kunsch1989jackknife].
7. Because quantile forecasts are scored with pinball loss and coverage
   [hyndman2021fpp3], P10, P50 and P90 are trained and both are reported.
8. Because almost every Lahore day exceeds the WHO 24-hour level, the guideline
   threshold alone gives a trivial classification task; two higher analysis thresholds
   are added and clearly marked as not being WHO values.
9. Because low-cost sensors need correction and the Model Town sensor is uncorrected,
   the two stations are never pooled and the reference monitor carries the headline.
10. Because seasons shift every feature, drift is measured against two references (the
    last training year and the same season in earlier years), and an alarm only raises
    a proposal that a person must approve [breck2017mltest; shankar2022operationalizing].
11. Because MLflow stages are deprecated, the registry uses the aliases `champion` and
    `challenger`.
12. Because the drift statistics are few and simple, they are implemented and tested in
    this repository (PSI, KS) and Evidently is not a dependency.

## 7. Evaluation plan

See `docs/PROBLEM.md` for the exact definitions. In short: fixed issue times at 06:00
and 18:00 local time; horizons 1, 6, 12, 24, 48, 72 hours and the next-day mean;
development period with four expanding folds; one test year; MAE, RMSE, median absolute
error, skill against persistence, pinball loss, interval coverage and width, exceedance
precision and recall; block-bootstrap intervals; breakdown by season and by station; a
sensitivity run with observations that arrive 72 hours late; a replay of the test year
and of Model Town's first smog season with three retraining policies.

## 8. Threats to validity

- One reference monitor and one low-cost sensor, at different times. No spatial claim.
- One test year. A year with unusual weather or fire activity would change the numbers.
- The reference monitor has long gaps (see `docs/DATA_CARD.md`); rows with missing
  inputs or labels are not scored, which may favour easier periods.
- Training on ERA5 and testing on forecasts mixes two weather sources. The gap between
  the oracle and the forecast variant includes this mismatch, not only forecast error.
- ERA5 and GFS are grid values, not measurements at the station.
- The headline assumes observations are known at issue time. In the Sentinel-AQ batch
  pipeline they arrive about three days later; the latency run measures that case.
- Thresholds of the monitoring policy are rules of thumb fixed in advance, not tuned.
- The builder (an AI assistant) could see results while writing code. The test period
  was not used to choose features, hyperparameters or thresholds, and every run that
  scored it is logged in `experiments/results/test_touch_log.jsonl`.

## 9. Unverified leads (not cited as evidence)

- The WHO guideline PDF and its tables on NCBI Bookshelf could not be opened (HTTP 403).
  The values in section 2.5 come from WHO web pages.
- Records verified but text not read, and therefore not used for any claim: Stone et al.
  2010 (source apportionment, Lahore, doi 10.1016/j.atmosenv.2009.12.015); Anjum et al.
  2021 (review, Pakistan, doi 10.1016/j.jhazmat.2020.123943); Perez et al. 2000 (hours
  ahead, Santiago, doi 10.1016/S1352-2310(99)00316-7); Rashid and Atif 2026 (Lahore,
  weather and deep learning, doi 10.1016/j.atmosenv.2026.122110); San Martini et al. 2015
  (diplomatic facilities in China, doi 10.1016/j.atmosenv.2015.03.060); Zaini et al. 2022
  (Malaysia, one hour ahead, doi 10.1038/s41598-022-21769-1). The author should read
  Perez 2000 and Rashid and Atif 2026 first.
- Candidates seen only in search summaries: arXiv 2511.11185, arXiv 2607.07279, PeerJ
  Computer Science doi 10.7717/peerj-cs.3162 (Lahore), MDPI Processes 10(10):2117.
- AirGradient evaluations: only conference abstracts were found.
- NASA FIRMS product DOIs and algorithm papers were not checked.
- The licence field of the two OpenAQ location records was not read from the API (it
  needs a key); the licences in `config/locations.yaml` come from Sentinel-AQ.
