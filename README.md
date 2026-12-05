<p align="center"><img src="docs/assets/banner.svg" alt="CreditLab: Credit Risk Intelligence and Portfolio Stress Testing" width="100%"></p>

# CreditLab

**Credit Risk Intelligence & Portfolio Stress Testing**

CreditLab estimates how likely each of 6,000 credit-card accounts is to miss its next payment, then
asks what those probabilities imply for losses across the whole portfolio, and how much of that
answer depends on the data versus on assumptions. It is a reproducible research platform: a
validated modelling pipeline, a Monte Carlo risk engine with a stress-testing lab, a SQL
warehouse, an eight-page dashboard, a read-only API, and Excel and Power BI reporting, all built
on a public dataset of 30,000 Taiwanese cardholders from 2005.

[Run locally](#8-run-locally) · [Data source](docs/DATA.md) · [Model evaluation](docs/VALIDATION_REPORT.md) ·
[Research findings](docs/RESEARCH_REPORT.md) · [Product tour](docs/tour/index.html) · Live demo: not deployed

> **Independent research, not a lending system.** CreditLab makes no decision about any real person
> and is not an underwriting, pricing or regulatory product. Only the probability of default is
> estimated from data. Every loss figure rests on stated, hypothetical assumptions about loss given
> default, exposure and default correlation.

<p align="center"><img src="docs/assets/screenshots/overview.png" alt="CreditLab dashboard overview page" width="100%"></p>

**Product tour (56 seconds).** Captioned screenshots of the dashboard running on the demo snapshot;
a slideshow, not a screen recording. The same tour as a web page: [docs/tour/](docs/tour/index.html) (open it locally, or serve `docs/` with GitHub Pages).

<p align="center"><img src="docs/assets/creditlab-tour.gif" alt="Captioned tour of the CreditLab dashboard, eight slides" width="100%"></p>

## 1. What CreditLab does

1. **Predicts default.** Logistic regression and gradient-boosted trees (XGBoost) estimate each
   account's probability of default (PD) from six months of repayment history. Every modelling
   choice is made on a validation split before the test split is scored.
2. **Checks the predictions.** Discrimination, calibration, subgroup gaps, explanation stability,
   repeated-split variability, and comparisons against simple rules, with confidence intervals.
3. **Turns PDs into portfolio risk.** A one-factor Monte Carlo engine produces the loss
   distribution, Value at Risk (VaR), Expected Shortfall (ES) and each risk band's contribution.
4. **Stress-tests the assumptions.** A lab re-runs the simulation with your default-odds shock,
   loss given default, exposure, cure rate, correlation and confidence level, using the same random
   numbers as the baseline so that differences come from the assumptions.
5. **Asks how much to trust the tail.** It compares the effect of simulation error, model
   estimation error and assumptions on the 99% VaR, on one scale.

## 2. Explore an example scenario

Run `make demo` and follow along. All numbers below come from the verified artifacts.

1. **Risk page: switch between independent and correlated defaults.** Each account keeps the same
   PD, so expected loss stays at 69.9M NTD (hypothetical). With independent defaults the 99% VaR
   is 74.8M: losses barely vary from month to month. With a small common factor (asset correlation
   0.04) bad months cluster: the loss standard deviation rises from 2.1M to 16.8M and the 99% VaR to
   114.6M (ES 122.8M). The noise-free one-factor value is 114.8M.
2. **Same page, "Where the tail comes from".** With correlation, the lowest-PD accounts carry far
   more of the tail than of the average loss: a bad common factor raises small PDs proportionally
   more. The band contributions add up to the portfolio ES exactly.
3. **Stress Lab: set the default odds multiplier to 1.5 and run** (10,000 months, seed 20051001).
   Expected loss rises to 90.4M and the 99% VaR from 114.2M to 140.9M (+23%), with a Monte Carlo
   standard error of 1.05M. (On the full research data the same run gives 114.9M → 141.7M; the demo
   snapshot shuffles account order, so the random draws differ within Monte Carlo error.)
4. **Uncertainty page.** Moving the assumed correlation between 0.02 and 0.08 shifts the 99% VaR
   across a 36.1M range. Re-estimating the model on 200 bootstrap samples moves it across 5.8M,
   and Monte Carlo error across 2.3M. The tail is decided by what the data cannot tell us.

<p align="center"><img src="docs/assets/finding-dependence.svg" alt="Loss distributions with independent and correlated defaults" width="90%"></p>

## 3. What questions the dashboard answers

| Page | Question |
|---|---|
| Overview | What did the research find, and which numbers are observed, estimated, hypothetical or simulated? |
| Portfolio | Who misses payments? Where do exposure and expected loss sit? (cohort explorer with filters and CSV export) |
| Models | How do the two models compare on discrimination, calibration, subgroups and explanations? |
| Risk | What does the loss distribution look like, and which risk bands drive the tail? |
| Stress Lab | What happens to expected loss, VaR and ES under my assumptions? (live simulation) |
| Uncertainty | How much do estimation, simulation and assumptions each move the tail? |
| Policy | Does the model select lower-risk accounts than simple rules at the same retention? |
| Data & Method | Where does every number come from, and what are the limits? |

## 4. Key verified research findings

| Finding | Evidence |
|---|---|
| XGBoost ranks risk slightly better than logistic regression: test AUC 0.790 (95% CI 0.777–0.804) vs 0.780; paired difference +0.010 (CI +0.004 to +0.016), positive in 30 of 30 repeated splits | [VALIDATION_REPORT §1, §3](docs/VALIDATION_REPORT.md) |
| The edge is small. KS slightly favours logistic regression (0.437 vs 0.433), and at equal retention the two models select equally risky cohorts | [§1, §6](docs/VALIDATION_REPORT.md) |
| Both models are calibrated to this sample (XGBoost test slope 1.04, ECE 0.013). Recalibration did not help | [§2](docs/VALIDATION_REPORT.md) |
| Against a one-line repayment-history rule, the model's cohort is 2.4 points less risky when 57.9% of accounts are kept (CI 1.7–3.0); against random selection the gap looks larger (9.9% vs 22.1%) but random is a weak baseline | [§6](docs/VALIDATION_REPORT.md) |
| The PDs are slightly too low for men (−1.8 pp, CI −3.3 to −0.2) and too high for women (+1.2 pp), although sex is not a model input. Adding demographics adds no predictive value | [§4](docs/VALIDATION_REPORT.md) |
| Correlation leaves expected loss unchanged but raises the 99% VaR by 53%, from 74.8M to 114.6M (hypothetical) | [§7](docs/VALIDATION_REPORT.md) |
| Assumptions dominate tail risk: correlation moves the 99% VaR about 6 times more than PD estimation and about 16 times more than Monte Carlo error | [§8](docs/VALIDATION_REPORT.md) |
| Stratified factor sampling cuts the VaR simulation error about threefold at no extra cost | [§7](docs/VALIDATION_REPORT.md) |

<p align="center"><img src="docs/assets/finding-uncertainty-sources.svg" alt="Range of the 99% VaR by source of uncertainty" width="90%"></p>

Studies added in v2 after the test results were known are labelled post-hoc and select nothing
([D27](docs/DECISIONS.md)). The test split was displayed once in v1 before a disclosed rule change
([D9](docs/DECISIONS.md)), so it is called a historical test split, not an untouched one.

## 5. Technology stack

| Layer | Tools | Why |
|---|---|---|
| Modelling | scikit-learn, XGBoost | a transparent baseline and a strong tabular learner; exact TreeSHAP |
| Numerics | NumPy, SciPy, pandas | vectorised simulation, quadrature for noise-free tail values |
| Data | DuckDB | in-process analytical SQL with enforced keys; no server |
| Dashboard | Streamlit, Plotly | Python-native pages with interactive charts |
| API | FastAPI, Pydantic | typed, validated, self-documenting read-only endpoints |
| Reporting | openpyxl, Power BI (DAX, Power Query) | formula-driven workbook; a reconciled BI build package |
| Quality | pytest, Playwright, ruff, pip-audit | unit, integration, browser and dependency checks |
| Delivery | Docker, GitHub Actions, Dependabot, Make | one-command setup, CI and updates (CI not yet run) |

## 6. Architecture

```mermaid
flowchart LR
    UCI[(UCI dataset<br/>30,000 accounts)] --> P[Research pipeline<br/>creditlab all]
    P --> A[(Versioned artifacts)]
    A --> W[(DuckDB star schema)]
    W --> R[SQL reconciliation<br/>37 checks]
    A --> D[(Demo snapshot)]
    A --> UI[Streamlit dashboard]
    A --> API[FastAPI, read-only]
    A --> XL[Excel and Power BI]
    D --> UI
    D --> API
    D --> XL
```

The pipeline runs `fetch → prepare → train → evaluate → simulate → policy → uncertainty → studies
→ stresslab → warehouse → reconcile → report`. Every consumer reads artifacts read-only; none
recomputes a research result. Details: [ARCHITECTURE.md](docs/ARCHITECTURE.md),
[DATA.md](docs/DATA.md) (schema, grain, keys, lineage).

## 7. Application screenshots

| | |
|---|---|
| <img src="docs/assets/screenshots/stress-lab.png" alt="Stress Lab live run"><br>**Stress Lab.** Live run against the baseline with common random numbers | <img src="docs/assets/screenshots/risk.png" alt="Risk page"><br>**Risk.** Loss distribution, VaR and ES, exceedance curve |
| <img src="docs/assets/screenshots/uncertainty.png" alt="Uncertainty page"><br>**Uncertainty.** What moves the 99% VaR | <img src="docs/assets/screenshots/policy.png" alt="Policy page"><br>**Policy.** Matched-retention comparison with simple rules |
| <img src="docs/assets/screenshots/models.png" alt="Models page"><br>**Models.** Discrimination, calibration, subgroups, SHAP | <img src="docs/assets/screenshots/portfolio.png" alt="Portfolio page"><br>**Portfolio.** Cohort explorer with filters and export |

Screenshots come from the Playwright browser tests (`make browser-test`), on the demo snapshot. The
layout also works on a phone ([example](docs/assets/screenshots/stress-lab-phone.png)).

## 8. Run locally

Python 3.11–3.13. No API keys, accounts or paid services.

```bash
git clone https://github.com/SaadDahbani06/creditlab.git && cd creditlab
make setup      # .venv with pinned dependencies
make demo       # dashboard on the committed demo snapshot: no download, no pipeline
make api        # read-only API on http://127.0.0.1:8000 (docs at /docs)
make test       # full test suite
```

The demo snapshot (0.73 MB of aggregates and anonymised PD/limit/balance vectors) supports every
page, including live stress runs. `make help` lists all targets. Docker: `docker compose up`
(written, not yet built locally; see [DEPLOY.md](docs/DEPLOY.md)).

## 9. Reproduce the research

```bash
make reproduce  # downloads the public dataset, then runs every stage
make validate   # warehouse, SQL reconciliation, v1 checksums, artifact tests
make reports    # Excel workbook and Power BI build package
```

Measured on an 8-core Apple M2 laptop from a fresh clone: `make reproduce` took 944 s, of
which the PD-uncertainty extension (200 bootstrap refits per model family) took 721 s, the
validation studies 65 s, the stress lab 60 s, and all other stages 97 s. The fast configuration
(`creditlab all --config configs/fast.yaml`) writes to `artifacts/_fast/` for smoke tests.

Seeds, configuration fingerprints, package versions, the git commit and a dirty-tree flag are
recorded with every run. The v1 outputs are frozen with checksums in
[results/baseline_v1/](results/baseline_v1/); 34 of 40 are byte-identical after v2, and the other
6 changed by design, with every remaining value equal to v1 (`tests/test_baseline_v1.py`).

## 10. SQL analytics

`creditlab warehouse` builds an 11-table DuckDB star schema (accounts, models, risk bands,
scenarios; predictions, exposure, metrics, scenario results, segment risk) with declared primary
keys and eight integrity checks, published atomically. Thirteen analytical queries in
[sql/warehouse_analysis.sql](sql/warehouse_analysis.sql) (default rates by status and
utilization, roll rates, risk deciles, concentration, scenario comparison) are reconciled against
independent pandas code: 37 of 37 checks pass. Schema diagram: [DATA.md](docs/DATA.md).

## 11. Power BI and Excel reporting

* **Excel** ([reports/creditlab_risk_report.xlsx](reports/creditlab_risk_report.xlsx)): eight
  sheets. Expected loss is an Excel formula on named LGD, CCF and cure inputs, so changing an
  assumption updates the workbook. A test evaluates every formula cell with an independent parser
  and matches the Python values.
* **Power BI** ([powerbi/](powerbi/)): an aggregate star schema (8 tables), Power Query scripts,
  DAX measures, a theme, a three-page report specification, expected values for every measure and
  a build guide. Every expected value is recomputed with DuckDB SQL in the tests. The `.pbix` file
  itself has to be built in Power BI Desktop ([BUILD_GUIDE.md](powerbi/BUILD_GUIDE.md)); the
  [HTML preview](powerbi/preview/index.html) is a matplotlib rendering of the same data, not
  Power BI.

## 12. Model validation

Validation-only selection, frozen-model-only test scoring (D25), paired bootstrap intervals, 30
repeated splits, subgroup metrics with intervals, SHAP stability and matched-retention policy
comparisons. [MODEL_VALIDATION.md](docs/MODEL_VALIDATION.md) maps each weakness found by the
[independent review](docs/INDEPENDENT_REVIEW.md) to its fix, evidence and remaining status.
[MODEL_CARD.md](docs/MODEL_CARD.md) summarises the model.

## 13. Security and automated verification

* 272 tests (unit, integration, dashboard, API, reports, browser, v1 preservation), lint and a dependency audit.
  All pass locally; the GitHub Actions workflows are written but have not run yet.
* `pip-audit` on 2026-12-05: no known vulnerabilities in the pinned requirements. One test
  dependency with an unfixed advisory was removed during the upgrade.
* The API returns aggregates only, validates every input, caps simulation size and concurrency,
  and has no write paths. The Docker image runs as a non-root user.
* Details and residual risks: [SECURITY.md](docs/SECURITY.md).

## 14. Research limitations

* The target is a missed payment, not a charge-off. Loss given default, recoveries and cures are
  not observed, so all money figures are hypothetical.
* One observation period and random (not chronological) splits: no out-of-time test, and default
  correlation cannot be estimated.
* Existing accounts of one bank in 2005, with an undocumented sampling design and a 22% default
  rate: no claim extends to other portfolios or applicants.
* The test split was viewed once before a disclosed rule change (D9).
* The fairness audit is descriptive.

Full list: [LIMITATIONS.md](docs/LIMITATIONS.md) and [ASSUMPTIONS.md](docs/ASSUMPTIONS.md).

## 15. Deployment

Not deployed. The dashboard runs on Streamlit Community Cloud from the demo snapshot with
`CREDITLAB_DATA=demo`, and the product tour is a static page for GitHub Pages; both are described
in [DEPLOY.md](docs/DEPLOY.md) but neither has been set up. The API is meant for local use or
behind a gateway.

## 16. Future research directions

* Tail dependence beyond the Gaussian copula (for example a t-copula) and stochastic LGD with
  PD–LGD correlation.
* Multi-period data to estimate default correlation and to validate out of time.
* Applicant data with reject inference.
* Bayesian or conformal PD intervals carried through to portfolio risk.
* Group-aware recalibration and its effect on the calibration gaps found by sex.

## 17. Data attribution and licensing

Data: Yeh, I. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning Repository.
<https://doi.org/10.24432/C55S3H>. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The raw data are downloaded at run time
and not redistributed; the demo snapshot contains derived aggregates and three anonymised columns
for the 6,000 test accounts, shared under the same licence.

Author: **Saad Dahbani** ([GitHub](https://github.com/SaadDahbani06) ·
[write-up](https://saaddahbani.com/work/creditlab)). Parts of the v2 upgrade were implemented with
an AI coding assistant, as recorded in the commit trailers.

No software licence has been chosen yet, so the code is under the author's copyright until one is
added.

## Documentation

| Document | Contents |
|---|---|
| [RESEARCH_REPORT.md](docs/RESEARCH_REPORT.md) | v1 research report with generated tables and figures |
| [RESEARCH_EXTENSION.md](docs/RESEARCH_EXTENSION.md) | PD estimation uncertainty and tail risk (post-hoc extension) |
| [VALIDATION_REPORT.md](docs/VALIDATION_REPORT.md) | v2 validation results, including unfavourable findings |
| [MODEL_VALIDATION.md](docs/MODEL_VALIDATION.md) | Validation framework and remediation matrix |
| [INDEPENDENT_REVIEW.md](docs/INDEPENDENT_REVIEW.md) | Independent methodological review of v1 |
| [MODEL_CARD.md](docs/MODEL_CARD.md) | Model details, performance, subgroup audit, intended use |
| [METHODS.md](docs/METHODS.md) · [MATHEMATICS.md](docs/MATHEMATICS.md) | Methods map and derivations |
| [ARCHITECTURE.md](docs/ARCHITECTURE.md) · [DATA.md](docs/DATA.md) · [DATA_DICTIONARY.md](docs/DATA_DICTIONARY.md) | System design, warehouse schema and lineage, variables |
| [ASSUMPTIONS.md](docs/ASSUMPTIONS.md) · [LIMITATIONS.md](docs/LIMITATIONS.md) | Every assumption and limit |
| [DECISIONS.md](docs/DECISIONS.md) | Dated design decisions, including disclosed post-hoc changes |
| [API.md](docs/API.md) · [DEPLOY.md](docs/DEPLOY.md) · [SECURITY.md](docs/SECURITY.md) | API reference, running and hosting, security review |
| [UPGRADE_AUDIT.md](docs/UPGRADE_AUDIT.md) · [UPGRADE_STATUS.md](docs/UPGRADE_STATUS.md) · [MILESTONE_STATUS.md](docs/MILESTONE_STATUS.md) | Starting-point audit and verification trackers |
| [tour/](docs/tour/index.html) | Static product tour and demo script |
