# Model validation and remediation

This document records how the findings of `docs/INDEPENDENT_REVIEW.md` were addressed in v2.
Results are in `docs/VALIDATION_REPORT.md`; decisions are in `docs/DECISIONS.md`. Changes made after
the test results were known are recorded there as dated post-hoc decisions (D25–D32).

## Validation framework

| Layer | What is checked | Where |
|---|---|---|
| Data | schema, ranges, codes, duplicates, split balance | `data/validate.py`, `tests/test_data.py` |
| Leakage | features from the observation window only; preprocessing fitted on train; tuning by CV on train; calibrators on out-of-fold train predictions | review §1; `tests/test_preprocessing.py` |
| Selection | validation-only rules; only frozen models scored on test | `models/evaluate.py`, `tests/test_studies.py` |
| Performance | AUC, AP, KS, Brier (decomposed), log loss, deciles, gains, calibration, paired bootstrap, split variability | `models/diagnostics.py`, `research/studies.py` |
| Fairness (descriptive) | subgroup calibration and AUC with CIs; with/without demographics on validation | `studies/subgroups_test.csv`, `demographics_robustness.json` |
| Explanations | TreeSHAP additivity and stability | `models/explain.py` |
| Risk engine | closed forms, semi-analytic tails, RMSE study, contribution additivity | `tests/test_risk.py`, `tests/test_stress_lab.py`, `tests/test_contributions.py` |
| Consumers | warehouse integrity, SQL reconciliation, Excel and Power BI reconciliation | `tests/test_warehouse.py`, `tests/test_reports.py` |

## Remediation matrix

Status **Resolved**: the weakness no longer applies to the reported results. **Mitigated**: it
still applies but is now measured or bounded and disclosed. **Disclosed**: it cannot be fixed
with this dataset and is stated wherever the affected result appears.

| # | Review finding | Action in v2 | Evidence | Status |
|---|---|---|---|---|
| 1 | Test split scored for every candidate (§1.4) | Phase 2 scores only the frozen models and the dummy (D25); v1 frozen values unchanged | `test_only_frozen_models_scored_on_test`; `test_metrics.csv` has 3 rows | Resolved for future runs; v1 exposure disclosed |
| 2 | Test exposure before the D9 rule change (§2.1) | Kept and disclosed; test split called "historical, inspected", never "untouched"; no result reselected | README, RESEARCH_REPORT §5, MODEL_CARD | Disclosed |
| 3 | Calibration design mismatch: OOF calibrators from 80% models applied to a 100% refit (§1.3) | Recorded as a limitation; recalibration effects are reported with bootstrap CIs and none is distinguishable from zero | RESEARCH_REPORT §5, LIMITATIONS | Disclosed |
| 4 | D15: Policy B cutoff rule changed (§2.2) | Kept and disclosed; risk-appetite sensitivity across 6–14% targets with cutoffs chosen on validation | `studies/appetite_sensitivity.csv`, VALIDATION_REPORT §6 | Mitigated |
| 5 | Weak random baseline for policies (§5.1) | Matched-retention comparison against logistic, repayment-history, utilization and PAY_0-then-limit rules and random, with paired CIs | `decisions/retention.py`, `tests/test_retention.py`, VALIDATION_REPORT §6 | Resolved |
| 6 | Money comparisons driven by cohort size (§5.2) | Policies compared at equal retention; bad rates rather than totals | VALIDATION_REPORT §6 | Resolved |
| 7 | Policy C's empty cohort is an identity (§5.3) | Bound r/(r + LGD) stated; C presented as an identity, not a finding | dashboard Policy page (`app/site/policy.py`) | Resolved |
| 8 | Money figures conditional on "missed payment = loss" (§6.1) | Every money figure labelled hypothetical; cure-rate assumption added (D30) with sensitivity; Excel and Power BI carry the label | dashboard, `risk/stress_lab.py`, reports | Disclosed (cannot be estimated) |
| 9 | Correlation unestimated; PDs treated as exact (§6.2) | VaR shown as a function of ρ; uncertainty-sources study compares assumption, estimation and simulation effects | `stresslab/uncertainty_sources.csv`, VALIDATION_REPORT §8 | Mitigated (measured); ρ still unestimable |
| 10 | Monte Carlo factor error: correlated tails about 1% low (§3.2) | Semi-analytic reference for every scenario; stratified factor sampling in the Stress Lab (D26); RMSE study | `risk/scenario_semi_analytic.csv`, `factor_sampling_summary.csv` | Resolved for the lab; v1 scenarios kept for reproducibility with the gap reported |
| 11 | Provenance: no commit recorded (§4.2) | Manifests record commit and a dirty-tree flag; demo export refuses a dirty tree | `run_manifest.json`, `demo/snapshot/manifest.json` | Resolved |
| 12 | Single-split dependence (§4.3) | 30 repeated stratified splits with hyperparameters fixed | `split_variability_summary.json`, VALIDATION_REPORT §3 | Mitigated |
| 13 | Group AUC CIs missing (§6, lesser) | Subgroup metrics with bootstrap CIs; small groups flagged | `studies/subgroups_test.csv` | Resolved |
| 14 | Policy D tail metrics from one draw (§6, lesser) | Superseded by the exact tie-expectation retention analysis | `decisions/retention.py` | Resolved |
| 15 | External validity: one period, unknown sampling, random split (§6.5) | Stated in README, MODEL_CARD, LIMITATIONS; no claim beyond this sample | docs | Disclosed (cannot be fixed with this data) |

## The review's correction list (§7)

| # | Correction | Done in |
|---|---|---|
| 1 | Accurate description of D9 instead of "untouched" | v1 (kept) |
| 2 | Qualify NTD figures as conditional | v1 (kept), extended to Excel, Power BI, API |
| 3 | VaR/ES as a function of ρ, not a headline | v2 dashboard Risk and Stress Lab pages; sensitivity curves |
| 4 | Policy B bad rate with CI; ≈10% is the built-in target | v2 VALIDATION_REPORT §6 |
| 5 | Transparent equal-size rule comparator | v2 matched retention (four rules) |
| 6 | r/(r+LGD) bound; C's emptiness is an identity | v1 (kept) |
| 7 | "Well calibrated" means to this sample's base rate | v2 VALIDATION_REPORT §2 |
| 8 | Commit the code and record the commit | v2 manifests |
| 9 | Score only frozen models on test | v2 D25 |
| 10 | Semi-analytic or QMC tails for ρ > 0 | v2 D26 (semi-analytic + stratified) |
| 11 | Repeated-split variability | v2 studies |
| 12 | Cure / roll-to-loss assumption with sensitivity | v2 D30 (cure rate in the Stress Lab and API) |

## Open items

* A temporal or external validation sample does not exist for this dataset; no amount of
  resampling replaces it.
* LGD, cure and correlation remain assumptions. The project measures how much they matter
  (they dominate the tail) instead of estimating them.
* The fairness audit is descriptive. It finds small but significant calibration gaps by sex and
  larger ones for undocumented codes. No mitigation is applied, because the project makes no
  lending decisions.
