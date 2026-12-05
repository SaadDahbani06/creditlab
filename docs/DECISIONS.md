# Implementation Decisions

Decisions made during implementation, with the reason for each. Numbered in the order they were made.

## D1. Project root and version control
The project lives in `~/creditlab` with its own `git init` (branch `main`), so it is independent
of any enclosing repository. Nothing is pushed anywhere.

## D2. Python 3.11 and dependency pinning
Python 3.11 satisfies the "3.11+" requirement and has wheels for every dependency.
`pyproject.toml` carries compatibility ranges; `requirements-lock.txt` pins the exact
verified versions. The code license is left for the project owner to choose; the dataset
license (CC BY 4.0) is documented in `data/README.md`.

## D3. One master seed, named sub-seeds
`seed` in the config is the only seed. Each stage derives its own seed with
`sha256(f"{seed}:{name}")`, so adding a random step in one stage cannot shift another
stage's random stream.

## D4. Two configurations
`configs/default.yaml` produces the research results. `configs/fast.yaml` inherits from it,
reduces CV folds, search iterations and simulation counts, and writes to `artifacts/_fast/`
so a smoke test can never overwrite research artifacts.

## D5. CLI stage boundaries
`train` sees only the training split (tuning by training CV, calibration by training
out-of-fold predictions). `evaluate` first makes every selection on the validation split,
saves it, and only then scores the test split. This ordering makes "the test set was not used
for selection" structural rather than a convention.

## D6. Official variable names
Raw columns `X1..X23` are renamed with the official UCI names, including the gap `PAY_0, PAY_2, …`
(there is no `PAY_1`), so results can be compared with the literature.

## D7. Undocumented codes are kept, not reinterpreted
Status codes -2 and 0, EDUCATION 0/5/6 and MARRIAGE 0 are undocumented. Secondary sources
interpret them ("no consumption", "revolving"), but the source does not, so the project treats
them as observed categories. Logistic regression uses one-hot categories (codes ≥ 3 grouped);
trees use the ordinal value and can isolate any code.

## D8. Row-wise engineered features; six-month payment ratio
Engineered features depend only on the same row, so they cannot leak across splits. They are
computed inside the model pipelines. The payment-to-bill ratio is aggregated over six months
because the source does not say which statement each payment settles.

## D9. Calibration selection rule tightened (disclosed change)
The first rule (calibrated variant must lower validation log loss and not raise Brier) selected
logistic + sigmoid on a validation log-loss change of −0.00004, whose paired-bootstrap 95% CI
[−0.00014, +0.00006] includes zero. Test metrics had been printed in that first run. The rule was
then tightened to also require the bootstrap CI of the log-loss change to lie below zero. The
change was motivated by the validation CI. The primary model (`xgboost_raw`) is the same under
both rules, and logistic raw and sigmoid have identical test AUC and log loss to four decimals.

## D10. Log loss as the selection metric; class weights evaluated and rejected
Probabilities feed the risk engine, so selection uses a proper scoring rule. Balanced class
weights left CV ROC-AUC essentially unchanged but worsened CV log loss: 0.557 vs 0.432 for
logistic, 0.523 vs 0.425 for XGBoost. Oversampling was not used.

## D11. Portfolio = test split with out-of-sample PDs
The risk engine and policy lab use the 6,000 test accounts, whose PDs come from a model that
never saw them. In-sample training PDs would understate risk dispersion.

## D12. EAD default = drawn balance + CCF × undrawn limit
This uses the observed September balance, keeps limit and EAD distinct, and is the standard
credit-conversion-factor form. `limit_fraction` is available and reported in the sensitivity grid.

## D13. Simulation design
Simulation uses a one-factor Gaussian latent variable model with ρ = 0 as the exact independent
case (same draws). Factor and idiosyncratic streams come from separate child seeds, so results do
not depend on chunk size (tested). Common random numbers are used across scenarios. Plain Monte
Carlo was kept rather than antithetic factor draws, to keep standard errors simple. Because the
factor sample of one seed can shift correlated means by a few SE, the factor z-score and a 30-seed
unbiasedness check are reported.

## D14. Expected Shortfall estimator
ES is computed as VaR + mean excess / (1 − α) (Rockafellar–Uryasev), algebraically identical to
the Acerbi–Tasche tie-correct formula. The first implementation used the count form and a test
caught a floating-point violation of ES ≥ VaR (n·α = 2000 × 0.95 ≠ 1900 exactly).

## D15. Policy B cutoff rule (disclosed change)
The first implementation chose B's cutoff by maximising realized hypothetical contribution on
validation. On inspecting the validation economics, every account had negative expected one-month
contribution (highest break-even PD 0.024 < lowest model PD 0.035), so that rule degenerates to
"retain almost nobody". The default was changed to a revenue-independent risk-appetite rule:
the largest cutoff whose retained validation accounts have an observed default rate ≤ 10%. The
original rule remains available (`policy.b_rule: max_realized_contribution`). No test-split
policy result existed before the change, because the first run stopped on the empty policy-C cohort.

## D16. Empty cohorts are valid outcomes
Retaining nobody (policy C at plausible margins) is reported as zero exposure and zero loss rather
than raised as an error.

## D17. Dashboard structure
`app/streamlit_app.py` is a router (`st.navigation`) so pages have proper titles and URLs. The
overview lives in `app/overview.py` and the other pages in `app/pages/`. The dashboard reads
artifacts and never trains. The Stress Testing and Policy Lab pages re-run the same library
functions with user-chosen hypothetical inputs.

## D18. Jupyter kernel inside the virtual environment
The notebook kernel is registered with `--sys-prefix` (inside `.venv`) so that nothing is written
to the user's global Jupyter configuration.

## D19. Figures copied into docs/
`creditlab report` copies `artifacts/figures/*.png` to `docs/figures/` so the research report
renders without the git-ignored artifacts directory.

## D20. Wording corrected: the test split is not "untouched" (2026-11-19, post-hoc)
The research report described the test split as "untouched" and said the D9 rule change happened
"before any downstream analysis". Both statements omitted that test metrics had already been
displayed (as D9 itself records). The wording in `RESEARCH_REPORT.md`, `MATHEMATICS.md` and
`MODEL_CARD.md` was corrected. No number changed. The original outputs are frozen with checksums in
`results/baseline_v1/`.

## D21. PD-estimation-uncertainty extension is post-hoc and exploratory (2026-11-19)
The extension (`docs/RESEARCH_EXTENSION.md`) was designed after every original test result was
known. It reuses the training split (bootstrap) and the test-split portfolio, and it selects
nothing using test labels. Its findings are descriptive analyses of the existing data, not an
independent validation. No new untouched data exists for this project.

## D22. Research site simplified to four read-only pages (2026-11-20)
The eight-page dashboard, with its scenario sliders, seed inputs and simulation-count controls,
was replaced by a four-page read-only site (`app/site/`): Overview, Predictive Modeling, Portfolio
Risk & Findings, and Methodology & Limitations. Every number is read from saved artifacts and the
site runs no simulation. The v1 pages, including the Stress Testing and Policy Lab tools, were moved
unchanged to `app/legacy/`. They still run on their own and are still tested, and the risk and
policy code they call is untouched. Policy Lab was dropped from the main site because its money
comparisons are mostly implied by the assumptions (`docs/INDEPENDENT_REVIEW.md` §5).

## D23. Personal notes kept out of the repository (2026-11-20; wording revised 2026-12-05)
Personal, non-research notes are stored outside the project folder, and their file patterns are
listed in `.gitignore`. `docs/PRESENTATION.md`, a first-person talk script, was removed in v2; the
README walkthrough and the product tour replace it.

## D24. Published to GitHub (2026-11-20)
The repository was published at https://github.com/SaadDahbani06/creditlab, superseding D1's
"nothing is pushed anywhere". The tag `v1-baseline` marks the checkpoint commit taken before the
research extension, so the original state stays one command away (`git checkout v1-baseline`).
Raw data, processed data and generated artifacts are not committed (`.gitignore`); `creditlab all`
rebuilds them. The frozen original outputs are in `results/baseline_v1/`. No license has been
chosen yet, so default copyright applies until the owner adds one.

## D25. Only frozen models are scored on the test split (2026-12-05, post-hoc protocol change)
v1 scored all seven candidates on the test split in every run, which exposed a test leaderboard of
variants that were never selected (`INDEPENDENT_REVIEW.md` §1.4; the mechanism behind D9). From v2,
phase 2 of `evaluate` scores only each family's frozen model and the base-rate dummy. Effect,
verified against `results/baseline_v1/`: `test_metrics.csv`, `test_predictions.parquet` and the
test rows of `reliability_tables.csv` lose the non-selected candidates; every value for the frozen
models is identical, and every risk, policy and uncertainty artifact is byte-identical. The v1
leaderboard stays visible in the frozen baseline for the record.

## D26. Semi-analytic reference and stratified factor sampling (2026-12-05, post-hoc)
The fixed-seed correlated tails in v1 sit about 1% (VaR 99) to 1.6% (ES 99) low because of the
factor sample (`INDEPENDENT_REVIEW.md` §3.2). v2 adds (a) `scenario_semi_analytic.csv`, a noise-free
one-factor VaR/ES next to every configured scenario, and (b) a `stratified` factor-sampling option
(one draw from each of n equal-probability strata). The configured v1 scenarios keep plain sampling,
so their numbers reproduce exactly; the Stress Testing Lab uses stratified sampling. Measured before
adopting it (`stresslab/factor_sampling_summary.csv`, 12 seeds × 10,000 paths): VaR 99 RMSE against
the semi-analytic value fell from 0.90M to 0.30M NTD at ρ = 0.04 and from 2.06M to 0.63M at
ρ = 0.12; ES 99 RMSE fell from 0.86M to 0.28M and from 2.31M to 0.23M.

## D27. v2 validation studies are post-hoc and exploratory (2026-12-05)
The `studies` stage adds credit-scoring diagnostics (KS, gains/lift, deciles, Brier decomposition,
slope-fixed calibration intercept), subgroup metrics with bootstrap CIs, a with-demographics
robustness model (evaluated on validation only and never a candidate), repeated-split variability
(hyperparameters fixed), exact TreeSHAP with bootstrap stability, and matched-retention policy
research with risk-appetite sensitivity. All were designed after the v1 test results were known.
None selects a model, calibration, threshold or policy. The test split appears only descriptively
and is not an independent evaluation; the repeated-split study measures variability of the protocol
and is not a validation either.

## D28. Analytical warehouse (2026-12-05)
A DuckDB star schema (`creditlab warehouse`) replaces ad hoc access for analytics: documented grain
and keys, primary keys enforced, integrity checks, Parquet exports and a manifest with checksums.
It is built in a temporary file and moved into place only after every check passes, so a failed
build leaves the previous warehouse intact (tested). The site and API open it read-only. Only frozen
models enter the warehouse. Sensitive attributes are kept in `dim_account` for aggregate audit
queries only; the warehouse is local and git-ignored.

## D29. Demo snapshot with anonymised portfolio vectors (2026-12-05)
To let a fresh clone run the site and API without downloading the data or running the pipeline,
`creditlab demo-export` writes `demo/snapshot/`: aggregate artifacts by explicit allow-list, plus
the minimum the Stress Testing Lab needs to simulate, namely for the 6,000 test accounts the primary
model's PD, the credit limit and the latest statement balance, shuffled and without IDs or other
attributes. These derive from the UCI dataset (CC BY 4.0, attribution in the snapshot manifest).
Deleting `demo/snapshot/portfolio/` disables live simulation in demo mode; the site then shows only
the precomputed scenarios.

## D30. Roll-to-loss (cure) assumption in the Stress Testing Lab (2026-12-05)
`INDEPENDENT_REVIEW.md` weakness 1: the target is a missed payment, not a charge-off. The lab adds a
labelled `cure_rate` input: the share of missed-payment events assumed to cure with no loss, so the
effective loss per event is LGD × (1 − cure) × EAD. It is deterministic (an expected cure share, not
a random cure), it is not estimated, and it does not change any v1 table. All v1 money figures remain
conditional on "missed payment = charge-off at the assumed LGD".

## D31. New dependencies (2026-12-05)
Optional extras, each with one purpose: `api` (FastAPI 0.165.2, Pydantic 2.14.4) for the read-only
API; `reports` (openpyxl 3.1.5) for the Excel report; `dev` adds httpx (API tests), pip-audit
(dependency audit) and Playwright (browser tests, run against the installed Chrome). Exact versions
are pinned in `requirements-api.txt` and `requirements-dev-extra.txt`; `pip check` passes with the
core lock file unchanged. SHAP values come from XGBoost's built-in TreeSHAP (`pred_contribs`), so no
`shap` package is added.

## D32. Interactive tools return to the main site, bounded and labelled (2026-12-05)
D22 removed the interactive pages because their money comparisons were mostly implied by the
assumptions. v2 brings back one interactive tool, the Stress Testing Lab, built on
`creditlab.risk.stress_lab`: every input is bounded and validated, results are cached, baseline and
scenario share random numbers, every result is labelled as precomputed or live, and the page states
that scenarios are sensitivity analyses rather than forecasts. Policy research returns as
matched-retention comparisons (no money totals that depend on cohort size). The v1 tools stay in
`app/legacy/`. The site reads either research artifacts or the demo snapshot (`creditlab.app_data`).
