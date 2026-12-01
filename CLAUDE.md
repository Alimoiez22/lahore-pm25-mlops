# Working rules for this repository

## What this is
Project 4 of a portfolio for data-engineering master's applications: PM2.5 forecasting
for Lahore on top of the verified data of Sentinel-AQ (Project 2). Readers are professors
who value rigor, honest evaluation and reproducibility over feature count. The full
brief is in `docs/PROJECT_BRIEF.md`.

## Rules
1. NEVER FAKE RESULTS. Every number in README and docs comes from a file in
   `experiments/results/` that the code wrote. If something was not measured, write
   "not measured". Regenerate tables with `make docs`; do not type numbers by hand.
2. NO LEAKAGE. A feature may use only what is known at the issue time. Observed future
   weather may appear only in `wx_oracle*` feature sets, labelled as an upper bound.
   Any change to `src/pm25/features/` must keep `tests/leakage` green, and new inputs
   need a new leakage test.
3. THE TEST PERIOD IS NOT A TUNING SET. Choose features, hyperparameters and thresholds
   on the development folds. Every run of the test stage is logged in
   `experiments/results/test_touch_log.jsonl`; give a reason with `NOTE="..."`.
4. BASELINES ALWAYS. B1 to B3 are reported next to every model result.
5. VERIFY CITATIONS. Only sources whose official record was opened go into
   `docs/references.bib`. Everything else goes under "Unverified leads".
6. DECISIONS go into `docs/DECISIONS.md` with reason, evidence, alternatives and status.
   Proposals by the assistant are marked "proposed by Claude, author to review".
7. DO NOT WRITE THE AUTHOR'S REPORT PROSE OR LETTERS. Method descriptions, generated
   tables, figures and factual statements are fine. Interpretation is the author's;
   leave the placeholders in `docs/report_notes.md`.
8. REAL HISTORY. Commit with the real date. No backdating.
9. NO SECRETS, NO REAL DATA IN GIT. `data/raw/` is ignored; `data/manifest.json` holds
   hashes. The fixture is synthetic.
10. CODE QUALITY. Python 3.12, type hints, `make test` (ruff, mypy --strict, pytest)
    must pass. Config lives in `config/*.yaml`.
11. PLAIN ENGLISH in all documents. No hype words.

## Commands
`make help` lists every target. The usual loop: `make test`, `make demo`,
`make experiment` (needs `data/raw`), `make docs`.
