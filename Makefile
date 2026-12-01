# Every step of the project is one `make` target. `make help` lists them.
# Local targets use uv (https://docs.astral.sh/uv/). Docker is only needed for the
# docker-* targets. Run make from Git Bash, WSL, Linux or macOS.

UV = uv run
SENTINEL_REPO ?= ../sentinel-aq
export OMP_NUM_THREADS ?= 2

.PHONY: help setup fixtures extract weather manifest lint fmt typecheck test demo \
        experiment tune-cv final-test replay figures tables cards docs psi-null train compare promote \
        forecast monitor serve mlflow-ui docker-build docker-demo docker-down clean

## help: list the targets
help:
	@grep -E '^## ' Makefile | sed 's/^## /  /'

## setup: install the pinned dependencies into .venv
setup:
	uv sync --locked

## fixtures: regenerate the synthetic fixture and its config
fixtures:
	$(UV) python scripts/make_fixtures.py

## extract: export the verified tables from a running Sentinel-AQ database (SENTINEL_REPO=...)
extract:
	bash scripts/extract_local.sh $(SENTINEL_REPO)

## weather: download ERA5 and archived forecasts from Open-Meteo (no key needed)
weather:
	$(UV) pm25 weather

## manifest: write data/manifest.json (row counts and SHA-256 of every raw file)
manifest:
	$(UV) pm25 manifest

## lint: ruff lint and format check
lint:
	$(UV) ruff check .
	$(UV) ruff format --check .

## fmt: apply ruff formatting and safe fixes
fmt:
	$(UV) ruff check --fix .
	$(UV) ruff format .

## typecheck: mypy --strict
typecheck:
	$(UV) mypy

## test: lint, types and the whole test suite (synthetic fixture only)
test: lint typecheck
	$(UV) pytest

## demo: train, register, promote, batch-forecast, serve and monitor on the fixture
demo:
	$(UV) pm25 demo

## experiment: reproduce every reported number, figure and table from data/raw
experiment: tune-cv final-test replay docs

## tune-cv: coverage, feature tables, tuning and rolling-origin evaluation (development period)
tune-cv:
	$(UV) pm25 experiment --stage coverage
	$(UV) pm25 experiment --stage features
	$(UV) pm25 experiment --stage tune
	$(UV) pm25 experiment --stage cv

## final-test: score the test period (every run is appended to test_touch_log.jsonl)
final-test:
	$(UV) pm25 experiment --stage test --note "$(NOTE)"
	$(UV) pm25 experiment --stage latency

## replay: simulated deployment with drift monitoring and retraining policies
replay:
	$(UV) pm25 experiment --stage replay

## docs: figures, README tables, model card and data card from the results files
docs: psi-null figures cards tables

figures:
	$(UV) python experiments/analysis/make_figures.py

cards:
	$(UV) python experiments/analysis/make_cards.py

tables:
	$(UV) python experiments/analysis/make_readme_tables.py

## train: train and register a challenger for the primary station (real data)
train:
	$(UV) pm25 train

## compare: champion versus challenger on the holdout
compare:
	$(UV) pm25 compare

## promote: guarded promotion; needs APPROVED_BY="your name" and REASON="..."
promote:
	$(UV) pm25 promote --approved-by "$(APPROVED_BY)" --reason "$(REASON)"

## forecast: daily batch forecasts of the newest day into the forecasts table
forecast:
	$(UV) pm25 forecast

## monitor: drift and performance report for the newest window
monitor:
	$(UV) pm25 monitor

## serve: start the API on http://127.0.0.1:8000 (docs at /docs)
serve:
	$(UV) pm25 serve

## mlflow-ui: open the local MLflow store on http://127.0.0.1:5000
mlflow-ui:
	$(UV) mlflow ui --backend-store-uri sqlite:///runtime/real/mlflow.db --port 5000

## docker-build: build the image
docker-build:
	docker compose build api

## docker-demo: MLflow server + demo on the fixture + API, all in containers
docker-demo: docker-build
	docker compose up -d --wait mlflow
	docker compose run --rm app pm25 demo
	docker compose up -d --wait api
	@echo "API: http://127.0.0.1:8000/docs   MLflow: http://127.0.0.1:5000"

## docker-down: stop the containers (volumes are kept)
docker-down:
	docker compose --profile tools down

## clean: remove local runtime files of the fixture (never touches data/raw)
clean:
	rm -rf runtime/fixture .pytest_cache .mypy_cache .ruff_cache

## psi-null: post hoc check of PSI on small samples (see LIMITATIONS 19a)
psi-null:
	$(UV) python experiments/analysis/psi_null_check.py
