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
| 4b | Uncertainty-sources comparison artifact and chart | In progress | |
| 5 | Dashboard (8 views) | Not started | |
| 6a | Power BI build package + HTML preview | Not started | |
| 6b | Excel report | Not started | |
| 7a | FastAPI | Code written | tests pending |
| 7b | Docker | Written, not built | Docker not installed locally; CI job builds it |
| 7c | CI, Dependabot | Written | not executed (needs a push) |
| 7d | Dependency audit | Not started | |
| 8 | Browser tests, screenshots | Not started | |
| 9 | README, product tour, docs consolidation | Not started | |
| 10 | Private materials (outside repo) | Not started | `~/creditlab-private/` |
| 11 | Final audit, privacy audit | Not started | |
