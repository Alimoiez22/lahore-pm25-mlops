# Report notes (outline and material only)

This file is for the author. It holds an outline, pointers to generated tables and
figures, and questions to answer. It does not contain the report. Every "Interpretation"
box is empty on purpose: the author writes it.

## How to use this file

1. Read `docs/RESEARCH.md` and check two or three citations by hand.
2. Go through `docs/DECISIONS.md`; mark each decision accepted or changed, in your own
   words.
3. Read `docs/RESULTS.md` next to the figures in `docs/figures/`.
4. Fill the interpretation boxes below, then write the report from them.

## Outline

### 1. Introduction
- The problem: PM2.5 in Lahore; why a forecast is only as good as the data under it.
- Link to Sentinel-AQ: verified data with publication status.
- The three research questions (README).

> **Interpretation: to be written by the author.** Why this problem matters to you; what
> you expected before seeing the results.

### 2. Background and related work
- Material: `docs/RESEARCH.md` sections 2 to 5, `docs/references.bib`.
- Remember which sources are "record only": read them before relying on them.

> **Interpretation: to be written by the author.**

### 3. Data
- Material: `docs/DATA_CARD.md`, figure `coverage_by_month.png`, RESULTS section 1.
- Facts to state: two stations, their periods, the gaps, the masked hours, no overlap.

> **Interpretation: to be written by the author.** What do the gaps mean for what can be
> concluded?

### 4. Method
- Material: `docs/PROBLEM.md` (targets, issue times, leakage rule, baselines, models,
  protocol, metrics), `tests/leakage` (how the rule is enforced).
- Design implications to carry over (from `docs/RESEARCH.md` section 6). Rewrite each in
  the form "because of X, I chose Y" in your own words:
  1. Naive baselines are standard and often strong, so they are in every table.
  2. Evaluation must respect time order, so folds expand and the test year is scored once.
  3. ERA5 is published about five days late, so it is future information: upper bound only.
  4. The Previous Runs archive stores what was predicted before the event, so it is the
     weather that counts as available.
  5. The archive starts in 2024, so the test period starts in February 2024 and earlier
     training rows use ERA5 as a stand-in.
  6. Boundary-layer height has no archived forecast, so it appears only in a second
     oracle variant.
  7. Errors are correlated in time, so intervals use a block bootstrap.
  8. Almost every day exceeds the WHO level, so two higher analysis thresholds are added.
  9. The low-cost sensor is uncorrected, so stations are never pooled.
  10. Seasons shift every feature, so drift is measured against two references and an
      alarm only raises a proposal.

> **Interpretation: to be written by the author.** Which of these decisions would you
> defend most strongly, and which would you change with more time?

### 5. Results for RQ1 (models against baselines)
- Material: RESULTS section 4 (development folds) and section 5 (test); figure
  `test_mae_by_horizon.png`; paired differences table; season table; worst episodes.
- Questions to answer from the tables:
  - At which horizons does the interval of the paired difference to persistence exclude
    zero, and in which direction?
  - Which baseline is the strongest at each horizon?
  - Do the development folds and the test year tell the same story?
  - How do the errors differ between the smog season and the rest of the year?
  - What do the largest errors have in common (dates, levels)?

> **Interpretation: to be written by the author.**

### 6. Results for RQ2 (weather: forecast against oracle)
- Material: figure `test_skill_by_weather.png`; paired rows "forecast weather vs no
  weather", "oracle weather vs forecast weather", "oracle + boundary layer vs oracle";
  feature importance table.
- Questions:
  - Does forecast weather change the MAE at any horizon by more than its interval?
  - How large is the oracle gap, and how much of it could be the ERA5-to-GFS mismatch
    (LIMITATIONS item 9)?
  - Does boundary-layer height add anything beyond the other oracle variables?

> **Interpretation: to be written by the author.**

### 7. Probabilistic forecasts and exceedance
- Material: quantile table, figure `test_interval_coverage.png`, exceedance table.
- Questions: is the 80% interval too narrow or too wide, and at which horizons? What
  does the table at 15 µg/m³ show, and why are the other thresholds there?

> **Interpretation: to be written by the author.**

### 8. Operations and RQ3 (monitoring, retraining)
- Material: RESULTS section 6; figure `replay_mae_by_window.png`;
  `experiments/results/replay_audit_log.jsonl`; `docs/MODEL_CARD.md`.
- Questions:
  - In how many windows did the drift alarm fire, under each reference? In how many of
    those did the performance alarm fire as well?
  - Did any drift alarm come in a window before the first performance alarm?
  - What did the guarded policy do, and how does its MAE compare with never retraining
    and with always retraining? Do the intervals of the differences exclude zero?
  - How many decisions is this based on (LIMITATIONS item 18)?

> **Interpretation: to be written by the author.**

### 9. The cost of late data
- Material: latency table, figure `latency_sensitivity.png`.
- Question: what is left of the model's advantage when observations are 72 hours old?

> **Interpretation: to be written by the author.**

### 10. Limitations and future work
- Material: `docs/LIMITATIONS.md`.

> **Interpretation: to be written by the author.** Which limitation matters most for a
> reader who wants to trust these numbers?

### 11. How the project was built
- State plainly: built with Claude Code on 2026-12-02; what you directed, what you
  reviewed, what you changed afterwards.

> **To be written by the author.**

## Checklist before quoting any number
- [ ] The number is in `docs/RESULTS.md` or a file in `experiments/results/`.
- [ ] The row is not an "upper bound" row, or it is quoted as an upper bound.
- [ ] The station and the period are named.
- [ ] The interval is quoted with the number.

## Interview preparation (questions an examiner might ask)
1. Why is using ERA5 at the target time leakage, and how do your tests prove you avoided it?
2. Why is persistence hard to beat at one hour and easy to beat at 72 hours (or not)?
3. Why a block bootstrap instead of resampling single forecasts?
4. What does it mean that the forecast-weather model was trained on ERA5?
5. Why does a drift alarm against a whole-year reference fire in most months?
6. Why is the challenger trained without the last 28 days?
7. What would you need to run this as a real service, given the 72-hour data delay?
