# Building the CreditLab Power BI report

**Status.** This folder is a complete build package: data, Power Query scripts, DAX measures,
theme, report specification, expected measure values and an HTML preview. No `.pbix` file is
included because Power BI Desktop (Windows only) was not available where the package was
produced; the steps below are the remaining manual work.

## 1. Refresh the data (optional)

```bash
make reports                 # or: creditlab reports --source research|demo
```

This rewrites `powerbi/data/*.csv`, `powerbi/expected_measures.csv` and
`powerbi/preview/index.html` from the research artifacts (or the demo snapshot).

## 2. Build in Power BI Desktop (about 30–45 minutes)

1. **Get Data → Blank query → Advanced editor.** Create a text parameter `DataFolder` with the
   full path of `powerbi/data\` (trailing backslash). Then create one query per file in
   `powerquery/` (paste each `.pq` file; name the query after the file).
2. **Model view.** Create the relationships in `MODEL.md` (many-to-one, single direction).
   Hide the key columns on the fact tables. Sort `DimScenario[scenario_id]` by `sort_order`.
3. **Measures.** Create a table `_Measures` (Enter data, one dummy column) and paste the measures
   from `dax/measures.dax`. Set formats: rates as percentage (1 decimal), money as whole numbers.
4. **What-if parameters.** Modeling → New parameter → Numeric range: `LGD Parameter`
   (0.10–1.00, step 0.05, default 0.60) and `CCF Parameter` (0–1, step 0.05, default 0.50).
5. **Theme.** View → Themes → Browse for themes → `theme/creditlab.json`.
6. **Pages.** Build the three pages in `REPORT_SPEC.md`.
7. **Check the numbers.** With no filters, the cards must match `expected_measures.csv`
   (rows with `filter_context = all`); with one risk band selected, the rows for that band; and
   so on. Example: Account Count 6,000; Observed Default Rate 22.1%; Expected Loss (Hypothetical)
   69.9M (NTD).
8. Save as `CreditLab.pbix`. Commit it only if you want the binary in the repository.

## 3. Refresh strategy

The tables are small (largest: 250 cells). Use Import mode. After rerunning the pipeline, run
`make reports` and press Refresh in Power BI Desktop. The Power BI Service is not needed.

## Preview

`preview/index.html` is a static HTML page generated from the same CSVs with matplotlib. It shows
the intended content of the three pages and **is not a Power BI rendering**.
