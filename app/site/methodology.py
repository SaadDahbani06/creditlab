"""Data, methodology, provenance and limitations."""

from __future__ import annotations

import streamlit as st

from creditlab.reporting import dashboard as d
from creditlab.utils.config import PROJECT_ROOT

src = d.source()
REPO = "https://github.com/SaadDahbani06/creditlab/blob/main/"
d.page_header(
    "Data and methodology",
    "Where every number comes from",
    "Dataset provenance and validation, the training and evaluation protocol, the analytical "
    "warehouse, run provenance, and the limitations that bound every conclusion.")
d.mode_banner(src)

st.header("Dataset", anchor=False)
d.evidence("observed")
val = src.json("metrics/data_validation.json") if src.exists("metrics/data_validation.json") else None
st.markdown(
    "**Default of Credit Card Clients** (Yeh, 2009), UCI Machine Learning Repository, "
    "[doi:10.24432/C55S3H](https://doi.org/10.24432/C55S3H), licensed CC BY 4.0. 30,000 cardholders of a "
    "Taiwanese bank; six monthly records (April to September 2005) of repayment status, statement balance and "
    "payment amount; target: default on the October 2005 payment. It is not a modern or US portfolio, a "
    "longitudinal loan-performance record or a live monitoring feed.")
if val:
    d.table(["Validation check", "Result"], [
        ["Rows × columns", f"{val['rows']:,} × {val['columns']}"],
        ["Missing values", f"{val['missing_values']}"],
        ["Unique account IDs", "yes" if val["id_unique"] else "no"],
        ["Default rate", d.pct(val["default_rate"], 2)],
        ["Undocumented repayment codes (−2, 0)", "present; kept as observed categories (D7)"],
        ["Undocumented EDUCATION / MARRIAGE codes",
         f"{sum(val['undocumented_education'].values()):,} / {sum(val['undocumented_marriage'].values()):,} rows"],
        ["Accounts with a negative statement balance", f"{val['accounts_with_any_negative_bill']:,}"],
        ["Accounts with a balance above the limit", f"{val['accounts_with_any_bill_over_limit']:,}"],
        ["Rows in duplicate feature vectors", f"{val['rows_in_duplicate_feature_groups']:,}"],
    ])
if src.exists("metrics/split_summary.json"):
    sp = src.json("metrics/split_summary.json")
    d.table(["Split", "Accounts", "Defaults", "Default rate"],
            [[r["split"], f"{r['n']:,}", f"{r['defaults']:,}", d.pct(r["default_rate"], 2)] for r in sp])
    st.caption("Stratified random 60/20/20 split by client. Not a chronological backtest: every split covers the "
               "same months.")

st.header("Protocol", anchor=False)
d.steps([
    ("Train", "Hyperparameters chosen by 5-fold cross-validation on the training split, scored by log loss. "
     "Fitted preprocessing lives inside the pipelines, so validation and test rows never inform it."),
    ("Select on validation", "Calibration variant, primary model and classification thresholds are chosen on "
     "validation and written to selection.json before the test split is loaded."),
    ("Score test once", "Only the frozen models and a base-rate baseline are scored on test (D25). Test metrics "
     "were viewed once in v1 before the disclosed D9 rule change, so the split is not called untouched."),
    ("Label post-hoc work", "Studies added later (uncertainty extension, v2 studies) describe frozen models or "
     "protocol variability and select nothing (D21, D27). No independent external data exist."),
])

st.header("Analytical warehouse", anchor=False)
st.markdown(
    "A DuckDB star schema with documented grain and enforced keys: dimensions for accounts, frozen models, PD "
    "bands, scenarios and runs; facts for account performance, model predictions, exposures, model metrics, "
    "scenario results and segment tail contributions. It is rebuilt atomically (a failed build leaves the "
    "previous one untouched) and read only through read-only connections.")
if src.exists("metrics/reconciliation.json"):
    rec = src.json("metrics/reconciliation.json")
    st.markdown(f"**SQL ↔ Python reconciliation:** {rec['n_checks'] - rec['n_failed']} of {rec['n_checks']} checks "
                "pass (split sizes, decile rates, expected-loss totals and formula, concentration, exposure-weighted "
                "PD, model metrics, scenario VaR, Euler contributions).")
sql_file = PROJECT_ROOT / "sql" / "warehouse_analysis.sql"
if sql_file.exists():
    with st.expander("Example query: risk deciles of the test portfolio (window functions, NTILE)"):
        text = sql_file.read_text()
        start = text.find("-- name: q05_risk_deciles_primary")
        end = text.find("-- name: q06", start)
        st.code(text[start:end].strip(), language="sql")
if src.exists("metrics/warehouse_sql/q13_data_quality_reconciliation.csv"):
    q = src.csv("metrics/warehouse_sql/q13_data_quality_reconciliation.csv")
    with st.expander("Data-quality reconciliation query output"):
        st.dataframe(q, hide_index=True, width="stretch")

st.header("Run provenance", anchor=False)
prov = []
if src.exists("manifest.json"):
    m = src.json("manifest.json")
    prov = [["Data source", "demo snapshot"], ["Snapshot created (UTC)", m.get("created_utc", "?")],
            ["Code commit", (m.get("git_commit") or "not recorded")[:12]],
            ["Uncommitted changes at export", str(m.get("git_dirty"))],
            ["Config fingerprint", m.get("config_fingerprint", "?")], ["Master seed", str(m.get("seed", "?"))],
            ["Files (SHA-256 recorded)", f"{len(m.get('sha256', {}))}"]]
elif src.exists("metrics/run_manifest.json"):
    m = src.json("metrics/run_manifest.json")
    env = m.get("environment", {})
    stages = m.get("stages", {})
    prov = [["Data source", "research artifacts"], ["Code commit", (env.get("git_commit") or "not recorded")[:12]],
            ["Uncommitted changes", str(env.get("git_dirty"))], ["Config fingerprint", m.get("config_fingerprint", "?")],
            ["Master seed", str(m.get("seed", "?"))], ["Python", env.get("python", "?")],
            ["Last stage completed (UTC)", max((s.get("completed_utc", "") for s in stages.values()), default="?")]]
if prov:
    d.table(["Item", "Value"], prov)

st.header("Limitations", anchor=False)
st.markdown(
    "1. **The target is a missed payment, not a credit loss.** Money figures assume every missed payment becomes "
    "a 60% charge-off on drawn balance plus half the undrawn limit; they are conditional and not interpretable "
    "in level.\n"
    "2. **Correlation is not estimable** from one outcome month; tail figures are outputs of the assumed ρ.\n"
    "3. **External validity:** one period, one bank, a 22% default rate far above typical card portfolios, and an "
    "undocumented sampling design. Calibration holds for this sample, not necessarily for any population.\n"
    "4. **Evaluation hygiene:** random splits from the same month; the test split was viewed once before D9; all "
    "later analyses are post-hoc. No genuinely independent data exist.\n"
    "5. **Fairness:** the subgroup audit is descriptive. Nothing here is a fairness certification or a legal or "
    "regulatory assessment.")

st.header("Documentation", anchor=False)
docs = [("Research report", "docs/RESEARCH_REPORT.md"), ("PD-uncertainty extension", "docs/RESEARCH_EXTENSION.md"),
        ("Model validation", "docs/MODEL_VALIDATION.md"), ("Mathematics", "docs/MATHEMATICS.md"),
        ("Data and warehouse", "docs/DATA.md"), ("Assumptions", "docs/ASSUMPTIONS.md"),
        ("Limitations", "docs/LIMITATIONS.md"), ("Decisions log", "docs/DECISIONS.md"),
        ("Independent review", "docs/INDEPENDENT_REVIEW.md"), ("API", "docs/API.md")]
st.markdown(" · ".join(f"[{t}]({REPO}{p})" for t, p in docs))
d.footer_src(src)
