# CreditLab command shortcuts. Every target calls the `creditlab` CLI, pytest, ruff or streamlit.
# Python 3.11-3.13. Run `make setup` once; it creates .venv in the project root.

PY      ?= python3.11
VENV    := .venv
BIN     := $(VENV)/bin
export PATH := $(abspath $(BIN)):$(PATH)

.PHONY: help setup demo app app-research api test test-fast lint validate reproduce \
        warehouse reconcile report reports browser-test audit clean-fast

help:
	@echo "make setup        create .venv and install pinned dependencies (dashboard + dev tools)"
	@echo "make demo         open the dashboard on the committed demo snapshot (no download, no pipeline)"
	@echo "make app          open the dashboard (research artifacts if present, else the demo snapshot)"
	@echo "make api          start the read-only API on http://127.0.0.1:8000 (docs at /docs)"
	@echo "make test         full pytest suite (tests needing the dataset or artifacts skip if absent)"
	@echo "make test-fast    unit tests only (no dataset, no artifacts)"
	@echo "make lint         ruff"
	@echo "make validate     warehouse build, SQL reconciliation and artifact checks (needs artifacts)"
	@echo "make reproduce    full research pipeline (download + ~20 minutes on 8 cores)"
	@echo "make reports      Excel workbook and Power BI build package (research artifacts, else demo snapshot)"
	@echo "make browser-test Playwright browser tests against a running dashboard (needs Chrome)"
	@echo "make audit        dependency vulnerability audit (pip-audit)"

$(BIN)/python:
	$(PY) -m venv $(VENV)
	$(BIN)/python -m pip install --upgrade pip

setup: $(BIN)/python
	$(BIN)/pip install -r requirements-lock.txt -r requirements-api.txt -r requirements-dev-extra.txt
	$(BIN)/pip install --no-deps -e .

demo: $(BIN)/python
	CREDITLAB_DATA=demo $(BIN)/streamlit run app/streamlit_app.py

app: $(BIN)/python
	$(BIN)/streamlit run app/streamlit_app.py

app-research: $(BIN)/python
	CREDITLAB_DATA=research $(BIN)/streamlit run app/streamlit_app.py

api: $(BIN)/python
	$(BIN)/uvicorn creditlab.api.app:app --host 127.0.0.1 --port 8000

test:
	$(BIN)/pytest -q

test-fast:
	$(BIN)/pytest -q -m "not needs_data and not needs_artifacts and not slow and not browser"

lint:
	$(BIN)/ruff check .

warehouse:
	$(BIN)/creditlab warehouse

reconcile:
	$(BIN)/creditlab reconcile

# v1 checksums: files changed by design in v2 (D25 test protocol, timestamps) are excluded here and
# compared value by value in tests/test_baseline_v1.py, which the pytest line runs.
V1_CHANGED := metrics/(run_manifest|selection|test_evaluation)\.json|metrics/(reliability_tables|test_metrics)\.csv|predictions/test_predictions\.parquet

validate: warehouse reconcile
	cd artifacts && grep -v -E '$(V1_CHANGED)' ../results/baseline_v1/SHA256SUMS_original_artifacts.txt \
	  | shasum -a 256 -c --ignore-missing --quiet -
	$(BIN)/pytest -q -m "needs_artifacts"

reproduce:
	$(BIN)/creditlab all

report:
	$(BIN)/creditlab report

reports:
	$(BIN)/creditlab reports --source auto

browser-test:
	$(BIN)/pytest -q -m browser tests/browser

audit:
	$(BIN)/pip-audit -r requirements-lock.txt --desc off

clean-fast:
	rm -rf artifacts/_fast
