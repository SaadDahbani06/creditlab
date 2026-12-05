# Report specification (three pages)

Canvas 16:9, theme `theme/creditlab.json`. Every page carries a text box: "Independent research
on public 2005 data. Money figures are hypothetical; only PD is estimated."

## Page 1 · Executive Credit Risk Overview

| Visual | Fields / measures |
|---|---|
| Card row | Account Count, Observed Default Rate, Average PD, Exposure-Weighted PD, Expected Loss (Hypothetical) |
| Clustered column | Axis DimRiskBand[label]; values Observed Default Rate, Average PD |
| Line + markers | FactDecile (split = test): x mean_pd, y observed_default_rate, legend model_id; a 45° reference line |
| Card | Decile Calibration Error (one model selected) |
| Slicers | DimModel[model_id] (single select) |

## Page 2 · Portfolio Segmentation and Concentration

| Visual | Fields / measures |
|---|---|
| Matrix | Rows sep_status; columns utilization_band; values Observed Default Rate, Account Count (conditional formatting on the rate) |
| Bar | Expected Loss (Hypothetical) by sep_status |
| 100% stacked bar | EL Share of Portfolio by DimRiskBand[label] |
| Cards | Top Band EL Concentration, Total EAD (Hypothetical) |
| What-if | LGD Parameter and CCF Parameter sliders; card Expected Loss at Selected LGD |
| Slicers | limit_band, DimRiskBand[label] |

## Page 3 · Stress Testing and Model Monitoring

| Visual | Fields / measures |
|---|---|
| Stacked bar | Scenario Expected Loss and (Scenario VaR 99 − Scenario Expected Loss) by DimScenario[scenario_id], sorted by sort_order |
| Table | scenario_id, description, Scenario VaR 99, VaR Change vs Baseline, VaR % Change vs Baseline |
| Clustered column | ES Contribution Share by DimRiskBand[label], legend scenario_id (baseline, independent_defaults) |
| Table | FactModelMetric: model_id × split × metric (values), with split labels "train (in-sample)", "validation", "test (historical)" |

Interactions: scenario slicer filters the table and the contribution chart only.
