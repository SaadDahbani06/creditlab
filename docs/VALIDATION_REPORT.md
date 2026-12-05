# Validation report (v2)

All figures below come from the artifacts of the current build (`artifacts/metrics/`), produced
by `creditlab all` on the `upgrade/v2` branch. Models were frozen on validation; the test split
is the historical test split, already inspected in v1 (D9), so test figures are reported with that
qualification. Studies marked *post-hoc* (D27) describe the frozen models and select nothing.

## 1. Discrimination

| Model | Split | ROC-AUC | PR-AUC (AP) | KS | Brier | Log loss |
|---|---|---|---|---|---|---|
| XGBoost (primary) | validation | 0.784 | 0.555 | 0.439 | 0.1338 | 0.4269 |
| Logistic | validation | 0.772 | 0.540 | 0.443 | 0.1354 | 0.4332 |
| XGBoost (primary) | test | 0.790 | 0.559 | 0.433 | 0.1335 | 0.4244 |
| Logistic | test | 0.780 | 0.539 | 0.437 | 0.1355 | 0.4322 |
| Dummy (base rate) | test | 0.500 | 0.221 | 0 | 0.1723 | 0.5284 |

Paired bootstrap on test, XGBoost − logistic: ROC-AUC +0.010 (95% CI +0.004 to +0.016), AP
+0.021 (+0.007 to +0.034), Brier −0.0020 (−0.0032 to −0.0008), log loss −0.0079 (−0.0114 to −0.0044).

**Finding.** XGBoost is better on every proper scoring rule and on AUC, but by a small margin. KS
slightly favours logistic regression on both validation and test (0.437 vs 0.433 on test): the
two models separate the score distributions almost equally well at the single best threshold.
In-sample (training) AUC is 0.815 for XGBoost and 0.780 for logistic; the XGBoost gap between
training and test (0.025) shows mild overfitting that the validation-chosen regularisation keeps
small.

## 2. Calibration

| Model | Split | ECE | Intercept (slope fixed at 1) | Slope | Mean PD − default rate |
|---|---|---|---|---|---|
| XGBoost | test | 0.0127 | −0.002 | 1.04 | +0.0003 |
| Logistic | test | 0.0127 | −0.017 | 0.99 | +0.0023 |

Brier decomposition on test (XGBoost): reliability 0.0002, resolution 0.0377, uncertainty 0.1723.
Almost all of the Brier score is the irreducible base-rate uncertainty; miscalibration
contributes about 0.15% of it. "Well calibrated" means calibrated to this sample's base rate. A
population with a different default rate would need recalibration.

## 3. Split variability (post-hoc, 30 repeated stratified splits, hyperparameters fixed)

| Quantity | Mean | SD | Range |
|---|---|---|---|
| XGBoost test AUC | 0.787 | 0.004 | 0.780–0.794 |
| Logistic test AUC | 0.777 | 0.005 | 0.768–0.786 |
| AUC difference | +0.009 | 0.003 | +0.004 to +0.017 (positive in 30/30) |
| Log-loss difference | −0.0069 | 0.0015 | −0.0111 to −0.0044 |

The reported test AUC (0.790) sits in the upper half of the split-to-split range. The ranking of
the two models does not depend on the split.

## 4. Subgroups (test, primary model; bootstrap 95% CIs)

| Group | n | Observed rate | Mean PD | PD − observed (CI) | AUC (CI) |
|---|---|---|---|---|---|
| Male | 2,378 | 25.1% | 23.3% | −1.8 pp (−3.3 to −0.2) | 0.782 (0.758–0.804) |
| Female | 3,622 | 20.2% | 21.4% | +1.2 pp (+0.1 to +2.4) | 0.794 (0.775–0.812) |
| Age 21–29 | 1,981 | 23.0% | 23.9% | +1.0 pp (−0.7 to +2.5) | 0.792 (0.768–0.816) |
| Age 50+ | 567 | 26.1% | 23.2% | −2.9 pp (−6.4 to +0.2) | 0.755 (0.711–0.799) |
| Education undocumented (0,4,5,6) | 89 | 7.9% | 16.9% | +9.0 pp (+3.4 to +14.8) | n/a (small) |
| Marriage undocumented (0,3) | 85 | 14.1% | 25.7% | +11.6 pp (+4.4 to +18.9) | n/a (small) |

**Finding.** The model does not use sex, age, education or marital status, yet its PDs are
slightly too low for men and slightly too high for women, with intervals that exclude zero. The
gaps are small (under 2 percentage points) but real in this sample. Accounts with undocumented
education or marital codes are overpredicted by about 9–12 points (small groups). The 50+ age band
has the lowest AUC, and its interval overlaps the others.

**With and without demographics (validation, research audit only).** Adding the four attributes
changes AUC by −0.00003 for XGBoost (CI −0.0018 to +0.0016) and +0.0018 for logistic (CI −0.0011
to +0.0048). The attributes add no measurable predictive value, while they move individual PDs by
about 1.1–1.6 points on average. The demographic models are never candidates.

## 5. Explanations (post-hoc, validation)

Exact TreeSHAP for XGBoost: additivity error at most 2 × 10⁻⁶. Top features by mean |SHAP|:
`PAY_0` (0.327), `N_MONTHS_DELAYED` (0.248), `MAX_DELAY` (0.226), `BILL_AMT1` (0.093),
`PAY_AMT2` (0.093). Across 10 bootstrap refits, the feature ranking has mean Spearman correlation
0.95 (minimum 0.92), and on average 4 of the top 5 features agree. Repayment history dominates;
SHAP values describe how the model uses correlated inputs, not causal effects.

## 6. Hypothetical selection policies (post-hoc, test)

Matched retention: every ranking keeps the same share of accounts, so differences in the retained
bad rate come from ranking quality only (ties broken by exact expectation over random orderings).

| Ranking | Bad rate at 50% retained | at 70% | at 90% |
|---|---|---|---|
| XGBoost PD | 8.7% | 11.7% | 16.7% |
| Logistic PD | 8.9% | 11.7% | 16.9% |
| Repayment-history rule | 12.5% | 12.7% | 17.5% |
| PAY_0 then credit limit | 12.9% | 13.1% | 16.8% |
| Utilization rule | 18.6% | 20.2% | 21.5% |
| Random | 22.1% | 22.1% | 22.1% |

At Policy B's retention (57.9%), XGBoost vs logistic: +0.06 pp (CI −0.49 to +0.66), no
difference. XGBoost vs the repayment-history rule: −2.4 pp (−3.0 to −1.7). XGBoost vs the
utilization rule: −9.0 pp (−10.1 to −7.8).

**Finding.** The real comparison is not against random selection (22.1%) but against a simple
rule. A one-line repayment-history rule gets most of the way. The model's edge over it is
8.0 points when 30% of accounts are kept, 3.8 at 50%, 2.4 at 57.9% and 1.0 at 70%. The two
models are indistinguishable at the tested levels of 50%, 57.9% and 70%; only at 30% is XGBoost better (−1.8 pp,
CI −2.6 to −0.9).

**Risk appetite.** Policy B targets a 10% observed bad rate on validation. On test, it keeps
57.9% of accounts at a 9.9% bad rate (CI 9.0–11.0%). That match is expected by construction:
validation and test are exchangeable random splits and the model is calibrated, so it shows that
calibration transfers, not that the policy adds value. Across 30 repeated splits, Policy B's test
bad rate is 9.98% ± 0.44 and its retention 57.2% ± 3.1. At a 6% target, the logistic cutoff keeps
only 44 test accounts (bad rate 9.1%, CI 3.6–21.2%): very low targets are unstable.

## 7. Risk engine accuracy

| Check | Result |
|---|---|
| EL, closed form vs account-level sum | equal (69,914,948.15 NTD) |
| Monte Carlo VaR 99 vs semi-analytic, baseline | 114.62M vs 114.77M; gap 0.2 MC standard errors |
| VaR 99 RMSE over 12 seeds × 10,000 paths, ρ 0.04 | plain 0.90M; stratified factor 0.30M |
| VaR 99 RMSE, ρ 0.12 | plain 2.06M; stratified 0.63M |
| ES 99 RMSE, ρ 0.12 | plain 2.31M; stratified 0.23M |
| Euler ES contributions | sum to portfolio ES within 2 × 10⁻⁷ NTD |
| Contribution formula | matches a bivariate-normal closed form in tests |
| Systematic share of loss variance | 98.5% at ρ 0.04; 0% at ρ 0 |

The v1 configured scenarios (plain sampling, fixed seed) sit slightly below the noise-free
reference for ρ > 0 (decision D26); the Stress Lab uses stratified factor sampling.

## 8. What drives the tail (post-hoc)

Width of the range of baseline 99% VaR (reference 114.8M) produced by each source of uncertainty:

| Source | Category | VaR 99 range width |
|---|---|---|
| Monte Carlo error, plain, 20,000 paths | simulation | 2.3M |
| Monte Carlo error, stratified, 10,000 paths | simulation | 1.1M |
| Model refit, seed only (20 refits) | estimation | 0.5M |
| PD bootstrap refits (200, 95% range) | estimation | 5.8M |
| Model refit with re-tuning (20 refits) | estimation | 6.1M |
| PD level, odds ×0.8 to ×1.25 | assumption | 27.5M |
| Asset correlation 0.02 to 0.08 | assumption | 36.1M |
| LGD 0.45 to 0.75 | assumption | 57.4M |

**Finding.** Assumptions dominate. A plausible range of correlation moves the 99% VaR about six
times more than PD estimation uncertainty and about 16 times more than simulation error.
Better models or more simulation paths would barely change the tail; the unobserved loss
parameters decide it.

## 9. Data engineering checks

| Check | Result |
|---|---|
| Warehouse integrity queries | 8 of 8 return zero |
| SQL vs pandas reconciliation | 37 of 37 checks pass |
| Excel formulas (independent evaluator) vs Python | equal to 1e-9 relative; all formula cells evaluate |
| Power BI expected measures vs DuckDB SQL on exported CSVs | equal to 1e-9 relative |
| Demo snapshot vs research reports | Power BI data byte-identical |
| v1 results preserved | 34 of 40 checksummed v1 artifacts byte-identical; the other 6 changed by design (D25 removed non-selected models from test outputs; timestamps) and every remaining value equals v1 (`tests/test_baseline_v1.py`) |
| Fresh clone | `make setup`, `make reproduce` (944 s: `uncertainty` 721 s, `studies` 65 s, `stresslab` 60 s, other stages 97 s), `make test` 266 passed |
