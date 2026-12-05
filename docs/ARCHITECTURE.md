# Architecture

CreditLab is one Python package (`src/creditlab`, about 7,700 lines) driven by a CLI. Research
stages write versioned artifacts; every consumer (dashboard, API, warehouse, Excel and Power BI
exports, documentation tables) reads those artifacts and never recomputes or changes a research
result.

```mermaid
flowchart LR
    UCI[(UCI dataset 350<br/>30,000 accounts)] --> fetch
    subgraph Research pipeline - creditlab all
        fetch --> prepare --> train --> evaluate --> simulate --> policy
        policy --> uncertainty --> studies --> stresslab
    end
    stresslab --> A[(artifacts/<br/>metrics, predictions,<br/>models, figures)]
    A --> warehouse[(DuckDB star schema<br/>atomic publish)]
    warehouse --> reconcile[SQL vs pandas<br/>37 checks]
    A --> report[docs tables<br/>creditlab report]
    A --> demo[(demo/snapshot<br/>aggregates + anonymised vectors)]
    A --> reports[Excel workbook<br/>Power BI package]
    demo --> reports
    A --> app[Streamlit dashboard<br/>8 pages]
    demo --> app
    A --> api[FastAPI<br/>read-only]
    demo --> api
```

## Stages

| Stage | Module | Output |
|---|---|---|
| `fetch` | `data/fetch.py` | raw CSV and metadata, SHA-256 recorded |
| `prepare` | `data/preprocess.py`, `data/validate.py` | stratified 60/20/20 split, engineered features, validation report |
| `train` | `models/tune.py`, `models/train.py`, `models/calibrate.py` | tuned logistic and XGBoost models, calibrators |
| `evaluate` | `models/evaluate.py`, `models/audit.py` | validation-only selection; test scoring of the frozen models only (D25) |
| `simulate` | `risk/*` | EL, Monte Carlo VaR/ES for the configured scenarios |
| `policy` | `decisions/*` | v1 hypothetical policies A–D |
| `uncertainty` | `research/pd_uncertainty.py` | bootstrap and seed refits (post-hoc extension) |
| `studies` | `research/studies.py`, `models/diagnostics.py`, `models/explain.py`, `decisions/retention.py` | diagnostics, subgroups, SHAP, matched-retention policy research, split variability (post-hoc, D27) |
| `stresslab` | `risk/stress_lab.py`, `risk/contributions.py` | eight lab scenarios, sensitivities, Euler contributions, uncertainty sources |
| `warehouse` / `reconcile` | `data/warehouse.py`, `data/reconcile.py` | DuckDB star schema; SQL reconciliation |
| `report` | `reporting/generate.py` | tables injected into the research docs |
| `reports` | `reporting/excel_report.py`, `reporting/powerbi.py` | Excel workbook, Power BI build package |
| `demo-export` | `reporting/demo_export.py` | committed demo snapshot with manifest |

`creditlab all` runs the stages in the order of the table, from `fetch` to `report`. Each stage
reads only the artifacts of earlier stages, so a stage can be rerun alone.

## Design rules

1. **Validation decides, test reports.** Every choice is made on the validation split. Only the
   frozen models and the reference dummy are scored on test (D25). Post-hoc studies are labelled
   and select nothing (D27).
2. **Frozen v1 outputs stay reproducible.** Plain Monte Carlo keeps the v1 random stream, so the
   configured scenarios reproduce bit for bit; new methods (stratified sampling, semi-analytic
   tails) are added beside them (D26). `results/baseline_v1/` holds the v1 outputs with checksums.
3. **Consumers are read-only.** The dashboard, API and exporters open artifacts and the warehouse
   read-only. The warehouse is built in a temporary file, checked by integrity SQL, then moved
   into place with `os.replace` (D28).
4. **One data-source abstraction.** `app_data.Source` serves either the research artifacts or the
   committed demo snapshot (`CREDITLAB_DATA=research|demo|auto`). The snapshot contains aggregates
   and anonymised, shuffled portfolio vectors (PD, limit, September balance) with no identifiers
   (D29).
5. **Assumptions are labelled where they are used.** Money figures always carry the hypothetical
   status; only PD is estimated from data.
6. **Provenance.** Run manifests record the git commit, a dirty-tree flag, the configuration
   fingerprint, seeds and package versions.

## Package layout

```
src/creditlab/
  cli.py            stage runner
  app_data.py       data source (research artifacts | demo snapshot)
  data/             fetch, preprocess, validate, sql_analysis, warehouse, reconcile
  models/           tune, train, calibrate, evaluate, audit, baselines, diagnostics, explain
  risk/             assumptions, expected_loss, simulation, var_es, stress, stress_lab, contributions
  decisions/        policies (v1), compare, retention (matched-retention research)
  research/         pd_uncertainty, studies
  reporting/        figures, doc tables, dashboard helpers, demo export, Excel, Power BI
  api/app.py        FastAPI service
app/                Streamlit entry point, 8 site pages, legacy v1 pages
sql/                analysis.sql (v1), warehouse_analysis.sql (q01–q13)
powerbi/            Power BI build package
reports/            Excel workbook
demo/snapshot/      committed demo data
tests/              unit, integration, app, API, report and browser tests
```

## Quality gates

| Gate | Command | Runs in CI |
|---|---|---|
| Lint | `make lint` (ruff) | yes |
| Unit and integration tests | `make test` | yes (demo snapshot; tests that need the dataset or artifacts skip) |
| Fast pipeline | `creditlab all --config configs/fast.yaml` | yes |
| Browser tests | `make browser-test` (Playwright) | yes |
| Dependency audit | `make audit` | yes |
| Docker build | `docker build .` | yes |
| Full reproduction | `make reproduce` | manual workflow (`research.yml`) |

The CI workflows are written but have not run yet, because the branch has not been pushed.
