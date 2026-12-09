# Report notes (outline and material only)

This file is for the author. It holds an outline, pointers to generated tables and
figures, and questions to answer. It does not contain the report. On 2026-12-09 Claude drafted
the interpretation boxes from the generated tables, and the author approved them the same day.
Box 1 is the author's own and is still open.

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

> **Interpretation (drafted by Claude, approved by the author on 2026-12-09: "Yes, approve all").** Most published PM2.5 forecasting work reports skill against weak references; the sources in RESEARCH sections 2 to 5 agree that persistence and seasonal-naive baselines are strong at short horizons and must be in every table. What this project adds is the data side: every training hour comes from a verified publication status (Sentinel-AQ), and weather counts only if it was forecast before the issue time.

### 3. Data
- Material: `docs/DATA_CARD.md`, figure `coverage_by_month.png`, RESULTS section 1.
- Facts to state: two stations, their periods, the gaps, the masked hours, no overlap.

> **Interpretation (drafted by Claude, approved by the author on 2026-12-09: "Yes, approve all").** The two stations never overlap, so nothing here can be checked across stations, and the low-cost sensor cannot correct or extend the reference monitor. The reference monitor's test year holds a single smog season, and 429 of its 1,909 days with data were partial and masked. Every conclusion is therefore about one monitor and one winter of testing; the intervals capture sampling noise, not how a different year would look.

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

> **Interpretation (drafted by Claude, approved by the author on 2026-12-09: "Yes, approve all").** The decision I would defend most strongly is the availability rule for weather: only Previous Runs forecasts made before the issue time count, ERA5 is an upper bound, and tests enforce it. The one I would change with more time is training the forecast-weather model on ERA5 before 2024 (D07). The model never saw forecast errors during training, which is the most likely reason forecast weather made it worse at short horizons (section 6).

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

> **Interpretation (drafted by Claude, approved by the author on 2026-12-09: "Yes, approve all").** The model clearly beats persistence at 6 and 12 hours (MAE lower by 27.0 and 39.6 µg/m³), and only narrowly at 24 and 72 hours (7.2 and 11.0, with upper interval ends near zero). At 1 hour, 48 hours and for the next-day mean it is not separated from persistence. The strongest baseline changes with the horizon: persistence at 1 hour, same hour yesterday at 6 to 12 hours, climatology at 48 and 72 hours, where the model is no better than climatology. The development folds agree up to 24 hours, but there the model also led at 48 and 72 hours (48 h: 49.6 against 58.0 for climatology), so the test year was harder at long horizons than the earlier winters. Errors in the smog season are two to three times those of the rest of the year (24 h: 72.2 against 29.6). All ten largest errors at the reference monitor are smog-season spikes of 357 to 715 µg/m³ that the model under-predicted by 270 to 460; the bias is negative at every horizon (-23 at 24 hours). The model is reliable for ordinary days and misses the extreme episodes that matter most.

### 6. Results for RQ2 (weather: forecast against oracle)
- Material: figure `test_skill_by_weather.png`; paired rows "forecast weather vs no
  weather", "oracle weather vs forecast weather", "oracle + boundary layer vs oracle";
  feature importance table.
- Questions:
  - Does forecast weather change the MAE at any horizon by more than its interval?
  - How large is the oracle gap, and how much of it could be the ERA5-to-GFS mismatch
    (LIMITATIONS item 9)?
  - Does boundary-layer height add anything beyond the other oracle variables?

> **Interpretation (drafted by Claude, approved by the author on 2026-12-09: "Yes, approve all").** Forecast weather did not help at any horizon and made the model worse at 1 and 6 hours (MAE up by 1.3 and 9.3). Oracle weather, which is not available in practice, beat forecast weather at every target and beat the no-weather model at 12, 48 and 72 hours and for the next-day mean (by up to 10.3 at 48 hours). So weather carries useful information for PM2.5 in Lahore, but archived GFS forecasts, used the way this model was trained, do not deliver it. This design cannot say how much of the gap is forecast error and how much is the ERA5-to-GFS mismatch in training (LIMITATIONS item 9). Boundary-layer height added nothing beyond the other oracle variables.

### 7. Probabilistic forecasts and exceedance
- Material: quantile table, figure `test_interval_coverage.png`, exceedance table.
- Questions: is the 80% interval too narrow or too wide, and at which horizons? What
  does the table at 15 µg/m³ show, and why are the other thresholds there?

> **Interpretation (drafted by Claude, approved by the author on 2026-12-09: "Yes, approve all").** The 80% interval is too wide at 1 hour (88% coverage), about right at 6 to 24 hours and for the next-day mean (76 to 79%, intervals that include 80%), and too narrow at 48 hours (59%) and 72 hours (74%). At 15 µg/m³ every one of the 240 test days exceeded the WHO guideline, so precision and recall are 1.0 for every method and say nothing; that is why the 75 and 150 thresholds are there. At 150 µg/m³ the model without weather caught the most high days (recall 0.936, against 0.835 for persistence).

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

> **Interpretation (drafted by Claude, approved by the author on 2026-12-09: "Yes, approve all").** The drift alarm fired in every window that could be scored (10 of 13 for the reference monitor, 14 of 14 for Model Town), so it could not warn before the performance alarm in any useful sense. The post-hoc simulation explains why: with about 50 rows per window, PSI reaches 0.2 in about half the draws even with no shift. For RQ3 the answer is no, not at this window size. At the reference monitor, neither retraining policy is separated from never retraining (guarded -0.5 [-1.3, 0.2]). At Model Town, where the first model had seen only summer, retraining clearly helped (guarded -30.4, scheduled -38.6, both intervals below zero), but no policy beat persistence over the whole replay. These conclusions rest on a handful of promotion decisions (three at the reference monitor).

### 9. The cost of late data
- Material: latency table, figure `latency_sensitivity.png`.
- Question: what is left of the model's advantage when observations are 72 hours old?

> **Interpretation (drafted by Claude, approved by the author on 2026-12-09: "Yes, approve all").** With observations 72 hours old, the model's advantage disappears: its MAE becomes about that of climatology at every horizon (for example 63.5 against 65.8 at 24 hours). The model is only useful if verified data arrive within hours, so the data pipeline's latency, not the model, decides whether this could be a service.

### 10. Limitations and future work
- Material: `docs/LIMITATIONS.md`.

> **Interpretation (drafted by Claude, approved by the author on 2026-12-09: "Yes, approve all").** For a reader deciding whether to trust these numbers, the main limitation is that the test is one winter at one monitor. A second smog season could change which horizons the model wins, and the largest errors all come from that season.

### 11. How the project was built
- State plainly: built with Claude Code on 2026-12-02; what you directed, what you
  reviewed, what you changed afterwards.

> **Interpretation (drafted by Claude, approved by the author on 2026-12-09: "Yes, approve all").** The project was built with Claude Code on 2 December 2026 from my brief, while I was away. Claude made the design decisions to get it running end to end and logged each one as proposed. On 9 December I reviewed the decision log, and the interpretation in this file was drafted by Claude from the generated tables and approved by me. The audit log still shows the one real promotion as made by Claude Code on 2 December; it is left unchanged because an audit log must not be rewritten.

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
