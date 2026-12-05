# Data

## Source

UCI Machine Learning Repository, dataset 350, *Default of Credit Card Clients* (Yeh and Lien, 2009;
DOI 10.24432/C55S3H; licence CC BY 4.0). `creditlab fetch` downloads it and records its SHA-256.
The raw file is not committed.

| Property | Value |
|---|---|
| Accounts | 30,000 existing credit-card accounts of one bank in Taiwan |
| Observation window | April–September 2005 (six monthly statements) |
| Outcome | missed payment on the bill due the following month (October 2005) |
| Default rate | 22.12% (6,636 of 30,000) |
| Columns | 25 (`ID`, 23 inputs, target); no missing values; `ID` unique |
| Currency | New Taiwan dollars (NTD) |

Variable definitions, undocumented codes and engineered features: `docs/DATA_DICTIONARY.md`.

**What the data cannot tell us.** The target is a missed payment, not a charge-off, so loss given
default, recoveries and cures are not observed. There is one outcome month, so default
correlation and macroeconomic sensitivity cannot be estimated. The sampling design of the 30,000
accounts is not documented. These gaps are why every money figure in the project is hypothetical.

## Validation checks (`creditlab prepare`, `artifacts/metrics/data_validation.json`)

Row and column counts, missing values, unique IDs, value ranges, the distribution of each
repayment-status code, undocumented codes in `PAY_*`, `EDUCATION` and `MARRIAGE` (kept as
recorded and grouped in the subgroup audit), negative bills, bills above the limit, and exact
duplicate feature rows (including duplicates with conflicting labels). The checks report; they
do not drop rows.

## Split

Stratified by the target, seeded, made once in `prepare` and stored with the processed data.

| Split | Accounts | Defaults | Rate | Used for |
|---|---|---|---|---|
| train | 18,000 | 3,982 | 22.12% | fitting, tuning (cross-validation), calibrator fitting (out-of-fold) |
| validation | 6,000 | 1,327 | 22.12% | every choice: model variant, primary model, thresholds, policy cutoffs |
| test | 6,000 | 1,327 | 22.12% | reporting the frozen models; the risk-engine portfolio |

The split is random, not temporal: validation and test come from the same months as training.
The test split was inspected in v1 before a disclosed rule change (D9), so it is described as a
historical test split, not as untouched.

## Warehouse (`creditlab warehouse` → `data/processed/creditlab_warehouse.duckdb`)

```mermaid
erDiagram
    dim_account ||--|| fact_account_performance : account_id
    dim_account ||--o{ fact_model_predictions : account_id
    dim_model ||--o{ fact_model_predictions : model_id
    dim_risk_band ||--o{ fact_model_predictions : risk_band_id
    dim_account ||--o| fact_account_exposure : account_id
    dim_risk_band ||--o{ fact_account_exposure : risk_band_id
    dim_model ||--o{ fact_model_metrics : model_id
    dim_scenario ||--o{ fact_scenario_results : scenario_id
    dim_scenario ||--o{ fact_segment_risk : scenario_id
    dim_risk_band ||--o{ fact_segment_risk : risk_band_id
```

| Table | Grain | Primary key | Rows |
|---|---|---|---|
| `dim_run` | pipeline build | `run_id` | 1 |
| `dim_account` | account | `account_id` | 30,000 |
| `dim_model` | frozen model (incl. reference dummy) | `model_id` | 3 |
| `dim_risk_band` | PD band | `risk_band_id` | 6 |
| `dim_scenario` | scenario (configured v1 + stress lab) | `scenario_id` | 13 |
| `fact_account_performance` | account × observation window | `account_id` | 30,000 |
| `fact_model_predictions` | account × model (validation and test) | (`account_id`, `model_id`) | 36,000 |
| `fact_account_exposure` | test account, baseline assumptions | `account_id` | 6,000 |
| `fact_model_metrics` | model × split × metric | (`model_id`, `split`, `metric`) | 54 |
| `fact_scenario_results` | scenario × metric (long format) | (`scenario_id`, `metric`) | 422 |
| `fact_segment_risk` | lab scenario × PD band | (`scenario_id`, `risk_band_id`) | 48 |

Primary keys are declared in the DDL, so DuckDB enforces uniqueness. `dim_run` is a one-row
provenance table (commit, dirty flag, configuration fingerprint, seed, package versions). After
loading, eight integrity queries must each return zero: predictions without an account or a
model, exposure rows outside the test split, PDs outside [0, 1], negative exposure, split
mismatches, and scenario or segment rows without a matching scenario or band. The build writes a temporary file and replaces the published one only
if every check passes; a forced-failure test confirms the old file survives a failed build.

`creditlab reconcile` runs the 13 analytical queries in `sql/warehouse_analysis.sql` and checks
them against independent pandas computations: 37 checks, 37 passed in the current build.

## Lineage

```
UCI zip ──fetch──▶ data/raw (sha256) ──prepare──▶ data/processed/*.parquet (split, features)
   ──train/evaluate──▶ artifacts/models, artifacts/predictions, artifacts/metrics
   ──simulate/policy/uncertainty/studies/stresslab──▶ artifacts/metrics/{risk,policy,uncertainty,studies,stresslab}
   ──warehouse──▶ creditlab_warehouse.duckdb ──reconcile──▶ artifacts/metrics/reconciliation.json
   ──demo-export──▶ demo/snapshot (aggregates + anonymised vectors, manifest with sha256 and commit)
   ──reports──▶ reports/creditlab_risk_report.xlsx, powerbi/data/*.csv
```

## Demo snapshot (`demo/snapshot/`, committed)

About 100 files, 0.73 MB: aggregate metrics, curves, deciles, scenario results, loss histograms,
the warehouse SQL outputs and the test-portfolio vectors needed for live stress runs (PD, credit
limit and September balance for the 6,000 test accounts, shuffled, without IDs or other fields).
`manifest.json` lists every file with its SHA-256 and the commit it was exported from. The export
refuses to run on a dirty working tree unless `--allow-dirty` is given.
