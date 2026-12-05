# Methods

A map from each method to its mathematics (`docs/MATHEMATICS.md`), code and results. Results are in
`docs/RESEARCH_REPORT.md` (v1 research), `docs/RESEARCH_EXTENSION.md` (PD-uncertainty extension) and
`docs/VALIDATION_REPORT.md` (v2 validation studies).

| Area | Method | Maths | Code | Result |
|---|---|---|---|---|
| Split | stratified 60/20/20, seeded, made once | — | `data/preprocess.py` | DATA.md |
| Features | row-wise repayment, utilization and payment-ratio features from the observation window | — | `data/preprocess.py` | DATA_DICTIONARY.md |
| Models | L2 logistic regression; XGBoost with shallow trees and strong regularisation | §2–3 | `models/tune.py` | RESEARCH_REPORT §4 |
| Tuning | randomized/grid search with stratified 5-fold CV on train, log-loss objective | §2–3 | `models/tune.py` | RESEARCH_REPORT §4 |
| Calibration | sigmoid and isotonic on out-of-fold train predictions; kept only with a bootstrap-supported validation gain | §5 | `models/calibrate.py` | not selected |
| Selection | validation log loss per family, then across families; max-F1 threshold on validation | §4 | `models/evaluate.py` | XGBoost (raw) |
| Test protocol | frozen models and dummy only (D25) | — | `models/evaluate.py` | VALIDATION_REPORT §1 |
| Diagnostics | ROC-AUC, AP, KS (two routes), Brier and its decomposition, log loss, ECE, intercept/slope, deciles, gains | §4, §11 | `models/diagnostics.py` | VALIDATION_REPORT §1–2 |
| Uncertainty of metrics | paired bootstrap; 30 repeated splits | — | `models/evaluate.py`, `research/studies.py` | VALIDATION_REPORT §1, §3 |
| Subgroups | calibration and AUC by sex, age, education, marriage with bootstrap CIs; small groups flagged | — | `research/studies.py` | VALIDATION_REPORT §4 |
| Demographic robustness | refit with demographics on validation (audit only) | — | `research/studies.py` | VALIDATION_REPORT §4 |
| Explanations | exact TreeSHAP (`pred_contribs`), bootstrap-refit stability | — | `models/explain.py` | VALIDATION_REPORT §5 |
| Expected loss | EL = Σ PD × LGD × EAD, EAD = drawn + CCF × undrawn | §6 | `risk/expected_loss.py` | RESEARCH_REPORT §7 |
| Dependence | one-factor Gaussian copula | §8 | `risk/simulation.py` | RESEARCH_REPORT §8 |
| Tail measures | VaR, ES (Rockafellar–Uryasev form), batch-means SE | §9 | `risk/var_es.py` | RESEARCH_REPORT §8 |
| Variance reduction | common random numbers; stratified factor sampling | §13 | `risk/simulation.py` | VALIDATION_REPORT §7 |
| Reference values | semi-analytic VaR/ES by conditional-normal quadrature | §14 | `risk/simulation.py` | VALIDATION_REPORT §7 |
| Risk allocation | Euler ES contributions with tie correction; variance decomposition | §15–16 | `risk/contributions.py` | dashboard Risk page |
| Stress testing | odds multiplier, LGD, CCF, utilization shock, cure, ρ, confidence, paths, seed | §7, §17 | `risk/stress_lab.py` | dashboard Stress Lab |
| PD uncertainty | 200 bootstrap refits, seed and re-tuned refits, propagated to VaR | — | `research/pd_uncertainty.py` | RESEARCH_EXTENSION |
| Uncertainty sources | VaR range from simulation, estimation and assumption sources on one scale | — | `risk/stress_lab.py` | VALIDATION_REPORT §8 |
| Policies (v1) | hypothetical policies A–D | §10 | `decisions/policies.py` | RESEARCH_REPORT §9 |
| Policies (v2) | matched retention against model and rule rankings, exact tie expectation, Wilson CIs, paired bootstrap; risk-appetite sensitivity | §12 | `decisions/retention.py` | VALIDATION_REPORT §6 |
| Warehouse | DuckDB star schema, enforced keys, integrity SQL, atomic publish | — | `data/warehouse.py` | DATA.md |
| Reconciliation | 13 SQL queries vs independent pandas (37 checks) | — | `data/reconcile.py` | VALIDATION_REPORT §9 |
| Reporting | formula-driven Excel; Power BI star schema with DAX; both reconciled in tests | — | `reporting/excel_report.py`, `reporting/powerbi.py` | `reports/`, `powerbi/` |

Studies added in v2 after the test results were known are labelled *post-hoc* (D27). They
describe the frozen models; none of them changes a model, threshold or reported v1 result.
