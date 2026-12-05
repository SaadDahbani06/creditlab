# Upgrade Status (v2)

Branch `upgrade/v2`. A requirement is **Done** only after its check ran and passed; the check is
named in the last column. Nothing is pushed or merged without the owner's approval.

| # | Requirement | Status | Evidence / check |
|---|---|---|---|
| 1 | Baseline audit, `docs/UPGRADE_AUDIT.md` | Done | fresh-clone `creditlab all` (762 s), 133 tests, ruff; 37/40 byte-identical, rest timestamps only |
| 2a | Test protocol: only frozen models scored on test (H1, D25) | Done | `tests/test_studies.py::test_only_frozen_models_scored_on_test`; frozen values identical to v1 |
| 2b | Credit-scoring diagnostics: KS, gains/lift, deciles, Brier decomposition, slope-fixed intercept (M2) | Done | `tests/test_diagnostics.py` (hand examples, two KS routes) |
| 2c | Subgroup metrics with CIs; with/without demographics robustness on validation (M3) | Done | `studies/subgroups_test.csv`, `demographics_robustness.json`; tests |
| 2d | Repeated-split variability (M4) | Done | `studies/split_variability_summary.json` (30 splits) |
| 2e | TreeSHAP + stability (M6) | Done | additivity error 2e-6; Spearman 0.95 mean over 10 refits |
| 2f | Matched-retention policy research, risk-appetite sensitivity (H2) | Done | `tests/test_retention.py` (exact tie expectation vs brute force) |
| 2g | Semi-analytic tails and stratified factor sampling (H4, D26) | Done | RMSE study; `tests/test_stress_lab.py` |
| 2h | Provenance: dirty flag in manifests (H5) | Done | `run_manifest.json` `git_dirty`; warehouse/demo manifests |
| 3a | Star-schema warehouse, atomic publish, read-only readers (M5, D28) | Done | `tests/test_warehouse.py` incl. forced-failure test |
| 3b | Analytical SQL + Python reconciliation | Done | `creditlab reconcile`: 37/37 checks |
| 4a | Stress lab engine, Euler ES contributions, variance decomposition | Done | contributions sum to ES within 2e-7 NTD; bivariate-normal closed form test |
| 4b | Uncertainty-sources comparison artifact and chart | Done | `stresslab/uncertainty_sources.csv`; Uncertainty page chart; browser screenshot |
| 5 | Dashboard (8 views) | Done | `tests/test_app.py` (research and demo modes, filters, live run, no-source message); browser tests |
| 6a | Power BI build package + HTML preview | Done (no .pbix) | `tests/test_reports.py`: every expected measure recomputed with DuckDB SQL; keys and orphans checked; demo-built data byte-identical |
| 6b | Excel report | Done | `tests/test_reports.py`: every formula cell evaluated by an independent evaluator; LGD, cure and CCF inputs drive EL exactly |
| 7a | FastAPI | Done | `tests/test_api.py` (8 routes, validation, LGD linearity under CRN) |
| 7b | Docker | Written, not built | Docker not installed locally; health check script verified against a running API; CI job builds the image |
| 7c | CI, Dependabot | Written | not executed (needs a push) |
| 7d | Dependency audit | Done | pip-audit 2026-12-05: no known vulnerabilities in the three requirement files after removing pycel (CVE-2024-53924) |
| 8 | Browser tests, screenshots | Done | `tests/browser/test_browser.py` (Playwright, Chrome); screenshots in `artifacts/browser/` |
| 9 | README, product tour, docs consolidation | Done | README (17 sections, verified numbers); `docs/tour/` static tour and demo script; 56-s captioned GIF (screenshots, not a recording); banner, icon, result charts and screenshots built by `tools/build_readme_assets.py`; new docs: ARCHITECTURE, DATA, METHODS, MODEL_VALIDATION, VALIDATION_REPORT, DEPLOY, API, SECURITY |
| 9b | v1 results preserved | Done | `make validate`: 34/40 v1 checksums identical; 6 changed by design, values identical (`tests/test_baseline_v1.py`) |
| 9c | Fresh-clone reproduction | Done | clone → `make setup` → `make reproduce` 944 s → `make test` 266 passed (before the 6 baseline tests were added) |
| 10 | Private materials (outside repo) | Done | kept outside the repository; not tracked |
| 11 | Final audit, privacy audit | Done | `pytest` 272 passed (incl. 19 browser tests); ruff clean; link check of 31 tracked docs: 0 broken; dashboard verified in a clean venv with only `requirements.txt`; privacy grep of tracked files clean; history findings reported to the owner |
