# Power BI data model

Aggregate star schema exported by `creditlab reports` to `powerbi/data/` (no account-level rows).

```mermaid
erDiagram
    DimRiskBand ||--o{ FactPortfolioCell : risk_band_id
    DimRiskBand ||--o{ FactSegmentRisk : risk_band_id
    DimScenario ||--o{ FactScenarioResult : scenario_id
    DimScenario ||--o{ FactSegmentRisk : scenario_id
    DimModel ||--o{ FactModelMetric : model_id
    DimModel ||--o{ FactDecile : model_id
```

| Table | Grain | Key | Notes |
|---|---|---|---|
| DimRiskBand | PD band | `risk_band_id` | bands 0–5%, 5–10%, 10–20%, 20–35%, 35–50%, ≥ 50% |
| DimScenario | stress-lab scenario | `scenario_id` | assumptions (odds multiplier, LGD, ρ, CCF, utilization, cure) |
| DimModel | frozen model | `model_id` | `is_primary` marks the model used by the risk engine |
| FactPortfolioCell | PD band × September status × utilization band × limit band | `cell_id` | counts, defaults, PD sums, hypothetical EAD/EL, exposure components |
| FactScenarioResult | scenario | `scenario_id` | EL, VaR 99, ES 99, unexpected loss, loss SD (Python engine) |
| FactSegmentRisk | scenario × PD band | (`scenario_id`, `risk_band_id`) | Euler ES 99 contributions |
| FactModelMetric | model × split × metric | (`model_id`, `split`, `metric`) | train (in-sample), validation, test |
| FactDecile | model × split × decile | (`model_id`, `split`, `decile`) | calibration by decile |

Relationships: single direction, many-to-one, from each fact to its dimensions (cardinality as in
the diagram). `FactPortfolioCell[sep_status]`, `[utilization_band]` and `[limit_band]` are
degenerate dimensions used directly as slicers.

Aggregation semantics to respect (the expected values assume them):

* Rates are ratios of sums (`DIVIDE(SUM(defaults), SUM(accounts))`), never averages of cell rates.
* Exposure-weighted PD is `SUM(pd_ead_sum) / SUM(ead_ntd)`, where `pd_ead_sum` is Σ PDᵢ × EADᵢ
  within each cell.
* Scenario and model-metric measures are meaningful with one scenario or model in context.
