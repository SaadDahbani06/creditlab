# Upgrade Audit (v1 → v2)

*Audit date: 2026-12-05. Scope: the full repository at commit `93bc5c5` (tag `v1-baseline` is
`0ac9c8d`), the research configuration, the frozen outputs in `results/baseline_v1/`, and every
document in `docs/`. The audit was carried out before any code was changed. Findings are ranked
**Critical / High / Medium / Low**.*

## 1. Baseline run (measured before any change)

Fresh clone of `https://github.com/SaadDahbani06/creditlab` (main, `93bc5c5`), new virtual
environment from `requirements-lock.txt` (Python 3.11.15, macOS 15 arm64, 8 cores, 8 GB RAM).

| Check | Command | Result |
|---|---|---|
| Install | `pip install -r requirements-lock.txt && pip install --no-deps -e .` | OK; `pip check`: no broken requirements |
| Full pipeline | `/usr/bin/time -l creditlab all` | exit 0; 762 s wall (fetch 2.5, prepare 4.9, train 28.7, evaluate 20.0, simulate 13.9, policy 3.7, uncertainty 685.1, report 1.9 s); peak RSS 1.15 GB; no warnings logged |
| Tests | `pytest -q` | 133 passed in 14.1 s |
| Lint | `ruff check .` | all checks passed |
| Raw data | `shasum -a 256 data/raw/uci_350_data.csv` | matches the frozen checksum (`70b04919…7b20`) |

### 1.1 Reproduction against the frozen baseline

`shasum -a 256 -c results/baseline_v1/SHA256SUMS_original_artifacts.txt` from `artifacts/`:
**37 of 40 artifacts byte-identical.** The three that differ (`run_manifest.json`,
`selection.json`, `test_evaluation.json`) contain run timestamps; with the timestamp keys removed,
`selection.json` and `test_evaluation.json` are identical. `creditlab report` regenerated
`docs/RESEARCH_REPORT.md`, `docs/MODEL_CARD.md` and `docs/RESEARCH_EXTENSION.md` with **zero diff**.
The PD-uncertainty extension reproduced its published figures (99% VaR across refits 72.2–77.1M
independent, 110.6–116.5M at ρ = 0.04; between-model variance share 22.6% and 0.5%).
Conclusion: the v1 results reproduce bit for bit from a fresh clone on this platform.

## 2. Existing architecture

```
creditlab fetch → prepare → train → evaluate → simulate → policy → uncertainty → report
     │             │          │         │           │          │           │           │
 UCI 350 raw   validation  5-fold   validation   EL, MC     policies   bootstrap   figures +
 (immutable,   + 60/20/20  training  selection   VaR/ES,    A–D on     refits +    generated
 hash-checked) split, SQL  CV, OOF   frozen →    stress,    test,      nested MC,  tables in
               EDA         calib.    test once   ρ grid     cutoff on  variance    docs/
                                                            validation decomposition
```

* Package `src/creditlab/` with sub-packages `data`, `models`, `risk`, `decisions`, `research`,
  `reporting`, `utils`, and a single CLI entry point (`creditlab`).
* Configuration in YAML (`configs/default.yaml` research, `configs/fast.yaml` smoke, inheriting).
  One master seed; named sub-seeds via SHA-256.
* Artifacts under `artifacts/` (git-ignored) with a run manifest (config fingerprint, seed,
  environment, `git rev-parse HEAD`).
* Streamlit site: four read-only pages (`app/site/`), eight legacy interactive pages
  (`app/legacy/`), shared design system in `reporting/dashboard.py`.
* DuckDB: one table `accounts` (processed parquet) and a `train_accounts` view; eleven
  exploratory queries in `sql/analysis.sql`, run on the training split only.
* 133 collected tests (99 test functions, some parametrized).

## 3. Current strengths

1. **Selection discipline is structural.** `evaluate` writes `selection.json` from validation
   data before the test split is loaded; tests check split disjointness, the training-ID hash and
   that scaler statistics are training-only.
2. **Calibration is assessed honestly.** Calibrators are fitted on training out-of-fold scores and
   rejected unless a bootstrap CI supports the gain.
3. **The risk engine is mathematically sound.** The independent review recomputed VaR/ES with a
   different estimator and a semi-analytic one-factor integral; everything matched within Monte
   Carlo error.
4. **The PD-estimation-uncertainty extension is a genuine research contribution**: bootstrap
   refits, nested simulation with common random numbers, an exact law-of-total-variance
   decomposition and noise-free semi-analytic checks.
5. **Disclosure culture.** Decisions D9 and D15 (post-hoc rule changes) are documented, the frozen
   baseline has checksums, and an unusually candid independent review is part of the repository.
6. **Determinism.** Reruns are bit-for-bit identical on the same machine and environment.

## 4. Findings

### Critical

None. No finding invalidates the predictive results or the risk-engine implementation. The
issues below concern evaluation hygiene, emphasis, missing analyses and engineering.

### High

| ID | Finding | Evidence | Planned remedy |
|---|---|---|---|
| H1 | **Every candidate is scored on the test split in every run**, exposing a seven-model test leaderboard (the mechanism behind D9). | `evaluate.predict_all` on test; `test_metrics.csv` has 7 rows; review §1.4 | Score only the frozen models and the dummy in phase 2; write any other candidate's test scores to a sealed file that the report and site never read. Recorded as a dated post-hoc protocol decision. |
| H2 | **The policy analysis overstates decision value.** Random selection is the only comparator, Policy B's ≈10% test bad rate is close to true by construction, the 10% target has no sensitivity analysis, and Policy D's tail metrics come from a single random draw. | `decisions/compare.py`; review §2.2, §5 | Matched-retention comparison of XGBoost, logistic regression, repayment-history and utilization heuristics, a transparent two-variable rule, and a random reference distribution; Wilson and bootstrap CIs; risk-appetite sensitivity 6–14%; an explanation of why the validation target transfers to an exchangeable test split. |
| H3 | **Money figures are not interpretable in level.** The target is a missed payment, not a charge-off, yet each event is treated as a 60% loss (EL ≈ 23.8% of drawn balance per month). | review §6 weakness 1 | Label every NTD figure as conditional on "missed payment = charge-off at the assumed LGD"; add an explicit, labelled roll-to-loss (cure) assumption to the stress lab with sensitivity. |
| H4 | **Correlated tail estimates carry factor-sampling bias for the fixed seed** (base-correlated VaR 99 ≈ 1% low, ES ≈ 1.6% low); no variance reduction and no semi-analytic reference column in the simulate outputs. | review §3.2 | Stratified factor sampling option; semi-analytic VaR/ES next to every Monte Carlo value for ρ > 0; a measured comparison of RMSE against the semi-analytic reference across seeds before any claim of improvement. |
| H5 | **Provenance cannot tie artifacts to code.** The frozen baseline manifest records `git_commit: null`; the current manifest records `HEAD` but not whether the working tree was dirty. | `results/baseline_v1/metrics/run_manifest.json`; `utils/config.py` | Record commit and dirty flag; refuse to label a run "clean" when the tree is dirty; add a run ID and per-artifact checksums. |
| H6 | **A fresh clone cannot show anything.** The dashboard needs the full pipeline (about 13 minutes including the uncertainty stage) and the dataset download. | `README.md` quick start | A small, redistributable aggregate demo snapshot (no account-level rows) with a manifest, and a `make demo` path that needs no download. |

### Medium

| ID | Finding | Evidence | Planned remedy |
|---|---|---|---|
| M1 | Calibration out-of-fold scores come from 80%-data models while the calibrator is applied to a 100%-data refit, which can understate what recalibration achieves. | review §1.3 | Wording qualification (no rerun of the frozen selection). |
| M2 | Missing standard credit-scoring diagnostics: KS statistic, lift and gains, performance by risk decile; the "calibration intercept" is the intercept of the joint (intercept + slope) fit rather than the slope-fixed calibration-in-the-large intercept. | `models/evaluate.py`, `models/calibrate.py` | Add KS, gains/lift, decile tables, slope-fixed intercept, confusion matrices per split; compute for the frozen models only. |
| M3 | Subgroup audit is descriptive: no confidence intervals, no calibration by group, no robustness study with demographic predictors. | `models/audit.py`; review lesser issues | Group AUC/Brier/calibration with bootstrap CIs and sample sizes; with/without-demographics robustness model evaluated on validation only, labelled exploratory. |
| M4 | All headline metrics come from one random split; split-to-split variability is only in the review prose. | review §4.3 | A repeated-split variability study (fixed hyperparameters), explicitly labelled as variability analysis and not independent validation. |
| M5 | DuckDB is a single flat table rebuilt on every connection; there is no schema documentation, no reconciliation with Python, and no read-only access path. | `data/sql_analysis.py` | Star-schema warehouse built atomically into a new file, Parquet exports, documented grain and keys, analytical SQL with Python reconciliation tests, read-only connections for the site and API. |
| M6 | No SHAP values and no explanation stability check. | `models/explain.py` | Exact TreeSHAP via XGBoost's built-in `pred_contribs` (no new dependency), dependence summaries, rank stability across bootstrap refits. |
| M7 | The main site has no interactive stress testing (moved to legacy in D22). | `app/site/`, D22 | A bounded, cached Stress Testing Lab with precomputed scenarios clearly separated from live runs. |
| M8 | No CI, Docker, Dependabot, API, dependency-vulnerability audit or license. | repository root | GitHub Actions (fast PR checks separate from research reproduction), Dockerfile, Dependabot, FastAPI read-only API, `pip-audit` report. License: owner decision (manual step). |
| M9 | Some prose numbers are hand-written and can go stale. | review §4.2.5 | Move headline numbers into generated blocks; add a claims check that compares prose numbers with artifacts. |

### Low

| ID | Finding | Evidence | Planned remedy |
|---|---|---|---|
| L1 | `connect()` interpolates the parquet path into SQL (escaped). Internal path only, so low risk. | `data/sql_analysis.py` | Use parameter binding where DuckDB supports it; keep paths internal. |
| L2 | Model artifacts are joblib pickles; loading them is safe only for files this project wrote. | `models/train.py` | Never load models from user input (site/API read aggregate artifacts only); document. |
| L3 | The virtual environment breaks if the folder is moved (absolute paths). | review §4.2.3 | Already documented; Makefile `setup` recreates it. |
| L4 | Existing commit metadata contains a personal email address. | `git log --format=%ae` | Reported to the owner; history is not rewritten without permission. New commits use the GitHub noreply address. |
| L5 | `config_source` breaks for configs outside the project (handled by a fallback). | `utils/config.py` | None needed. |

## 5. Security review (pre-upgrade)

* No secrets, tokens or credentials in tracked files (searched for keys, tokens, `.env`).
* The dataset is downloaded at run time and not redistributed (CC BY 4.0 permits redistribution
  with attribution, but the repository chose not to; the demo snapshot will contain only
  aggregates).
* No network listener other than Streamlit's local server.
* Risks introduced by planned features: an API that runs simulations (needs bounded inputs and
  timeouts), and model pickles (must never be loaded from untrusted paths).

## 6. Documentation inconsistencies found

* `README.md` claims "133 tests": confirmed (133 collected).
* `docs/DECISIONS.md` D17 describes `app/overview.py` and `app/pages/`, superseded by D22
  (`app/site/`, `app/legacy/`). Historical entries are kept; D22 is the current description.
* `docs/MILESTONE_STATUS.md` milestone 8 says "nothing has been committed or published"; D24
  supersedes it. Historical, kept as is.

## 7. Prioritised plan

1. Baseline run and this audit (done first).
2. Research validation: H1, H2, H3, H4, M2, M3, M4, M6, with every post-hoc change recorded in
   `docs/DECISIONS.md` and evaluation status labels on every new artifact.
3. Data engineering: M5, H5.
4. Quantitative analytics: stress lab engine, uncertainty-source comparison, risk contributions.
5. Dashboard (M7), Power BI build package, Excel report.
6. API, Docker, CI, Dependabot, dependency audit (M8).
7. Verification: numerical cross-checks, reconciliation, browser tests, screenshots.
8. Presentation: README, product tour, documentation consolidation (M9).

Progress is tracked in [UPGRADE_STATUS.md](UPGRADE_STATUS.md).
