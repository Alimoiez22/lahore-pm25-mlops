# Limitations

Plain statements of what this project does not show. Numbers are in `docs/RESULTS.md`.

## Data

1. **Two stations, never at the same time.** One reference monitor (2019-05 to 2025-02)
   and one low-cost sensor (2025-05 to 2026-11). Nothing can be said about other places
   in Lahore, and no cross-station feature could be built.
2. **Long gaps at the reference monitor.** About a third of its hours are missing or
   masked, with whole months absent (see `docs/DATA_CARD.md`). Forecasts are scored only
   where the inputs and the label exist, so the scored set is not a random sample of
   the year.
3. **The low-cost sensor is not corrected.** Its values are what the device reported.
   Results for Model Town describe forecasting that sensor's readings, not the true
   concentration.
4. **The reference monitor's data are described by AirNow as not fully verified**, and
   the feed ended in 2025. The model for station 8664 cannot be used on new data.
5. **No PM10, no fire counts, no measured weather.** Weather comes from model grids
   (ERA5 at 0.25 degree; GFS as served by Open-Meteo), not from the stations.
6. **Real data are not in the repository.** A fresh clone can run the tests and the demo
   on synthetic data. Reproducing the reported numbers needs Sentinel-AQ built and
   loaded first (`make extract`), then `make weather` and `make experiment`.

## Evaluation

7. **One test year per station.** The intervals describe sampling variation inside that
   year, not variation between years.
8. **The headline assumes observations are known at issue time.** In the Sentinel-AQ
   batch pipeline a day is published about three days after it ends. The latency table
   shows the same models with observations that are 72 hours old. That table, not the
   headline, describes what is possible on top of the archive today.
9. **Forecast weather is trained on a stand-in.** Before January 2024 no archived
   forecasts exist, so the forecast-weather model learned from ERA5 and was then applied
   to GFS forecasts. The measured gap between the oracle and the forecast variant mixes
   forecast error with the difference between two weather models.
10. **The oracle is an upper bound for this model and these variables only**, not for
    forecasting in general.
11. **Hyperparameters were tuned without weather features** and reused for every feature
    set. Settings tuned per feature set could differ.
12. **Quantile models are not calibrated after training.** Their coverage is reported as
    measured.
13. **Exceedance at 15 µg/m³ is close to trivial in Lahore.** The two higher thresholds
    are project choices, not WHO values.
14. **Accuracy of degraded forecasts was not measured.**
15. **Model Town has a short history**: one smog season in development, and a test
    period that covers mostly summer and autumn.

## Monitoring and retraining

16. **The replay is a simulation.** Approval is simulated. Label delay is a fixed four
    days. Real operations would have late and revised days.
17. **For station 8664 the replay period is the test period.** The thresholds were fixed
    before the first run and not changed, but this is one pass over one year.
18. **Thirty-day windows give about a dozen decisions per replay.** Statements such as
    "the alarm came before the degradation" rest on very few events.
19. **Thresholds are rules of thumb.** PSI 0.2 and the others were not tuned and are not
    claimed to be optimal.
19a. **The drift alarm did not discriminate.** It fired in every window with enough rows.
    A simulation made after the replay (`psi_null_simulation.csv`) shows that with about
    50 rows per window and 10 bins, PSI reaches 0.2 in about half of the draws when
    nothing has changed. The monitored sample (two issue times a day for 30 days) is too
    small for this statistic at this threshold. The thresholds were left as they were,
    because changing them after seeing the replay would not be an honest test. RQ3 is
    therefore answered only in part: the retraining policies were measured, but "drift
    detection before labels arrive" was not shown to work.
20. **The replay does not go through the MLflow registry.** It uses the same comparison
    function and writes the same audit events, but keeps models in memory. The registry
    path is exercised by `make demo`, `make train`, `make promote` and the tests.

## Engineering

21. **The Docker path was run once, by hand.** `make docker-demo` was run on the build
    machine on 2 December 2026: the image built, the demo finished on the synthetic
    fixture, and the API (`/health`, `/forecast`) and the MLflow server answered. It is
    not run in CI and was not run on the real Lahore data. The same demo runs without
    Docker (`make demo`) and in CI.
22. **The API serves from files.** It answers for any past issue time in the exported
    data. There is no live feed and no authentication.
23. **The forecasts table is SQLite**, which suits one writer.
24. **Single machine, small data.** Nothing here was tested at scale.

## Process

25. **Built in one working session with an AI assistant** (see the README). The author
    was away during the build; the design decisions in `docs/DECISIONS.md` are proposals
    until he has reviewed them.
26. **Citations were checked by an automated step.** Several are marked "record only" in
    `docs/RESEARCH.md`: their text was not read.
26a. **The replay stage ran with one uncommitted change in the working tree**: a caption
    in `experiments/analysis/make_readme_tables.py`. No file under `src/` or `config/`
    differed from the recorded commit. `metadata_replay.json` shows the commit with the
    suffix `-dirty` for this reason. The tune stage carries the same suffix: it ran while
    tests, formatting changes and a rename (`test_fold` to `final_fold`) were not yet
    committed. It was not rerun afterwards.
27. **The AI assistant saw results while writing code.** The test period was not used to
    choose features, hyperparameters or thresholds. `test_touch_log.jsonl` lists every
    run that scored it.
