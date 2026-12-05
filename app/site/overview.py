"""Overview: what CreditLab does and what it found, readable in under a minute."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from creditlab.reporting import dashboard as d

src = d.source()
sel = src.json("metrics/selection.json")
ev = src.json("metrics/test_evaluation.json")
boot = src.csv("metrics/test_bootstrap_ci.csv")
el = src.json("metrics/risk/expected_loss_summary.json")
val = src.json("metrics/data_validation.json") if src.exists("metrics/data_validation.json") else {"rows": 30000}
primary, logit = sel["primary_model"], sel["families"]["logistic"]["model"]
pm, lm = ev["test_metrics"][primary], ev["test_metrics"][logit]
ci = boot[(boot.model == primary) & (boot.metric == "roc_auc")].iloc[0]
diff = boot[(boot.model == f"{primary} - {logit}") & (boot.metric == "roc_auc")].iloc[0]

d.page_header(
    "Credit risk research",
    "CreditLab",
    "How well can six months of repayment history predict whether a credit-card account misses "
    "its next payment, and how much should we trust the portfolio tail-risk numbers built on those "
    f"predictions? A reproducible study of {val['rows']:,} Taiwanese cardholders (UCI, 2005).")
d.mode_banner(src)

lab = src.csv("metrics/stresslab/lab_scenarios.csv").set_index("scenario_id") \
    if src.exists("metrics/stresslab/lab_scenarios.csv") else None
stats = [
    (f"{pm['roc_auc']:.3f}", "Test ROC-AUC, XGBoost",
     f"95% CI {ci.ci_low:.3f}–{ci.ci_high:.3f}; logistic regression {lm['roc_auc']:.3f}"),
    (f"{el['observed_defaults_in_portfolio'] / el['n_accounts']:.1%}", "Observed default rate",
     f"{el['observed_defaults_in_portfolio']:,} of {el['n_accounts']:,} test accounts; mean predicted PD {el['mean_pd']:.1%}"),
    (d.m(el["total_el"]), "Expected one-month loss",
     "hypothetical: missed payment treated as a 60% charge-off on drawn + 50% of undrawn limit"),
]
if lab is not None:
    stats.append((d.m(lab.loc["baseline", "var"]), "99% VaR, correlated defaults",
                  f"hypothetical, ρ = 0.04; {d.m(lab.loc['independent_defaults', 'var'])} if defaults were independent"))
d.stats(stats)
d.evidence("observed", "estimated", "hypothetical", "simulated")

st.header("Principal findings", anchor=False)
findings = [
    ("The model ranks risk well, and gradient boosting adds only a little",
     f"XGBoost reaches test AUC {pm['roc_auc']:.3f} against {lm['roc_auc']:.3f} for logistic regression "
     f"(paired difference {diff.boot_mean:+.3f}, 95% CI {diff.ci_low:+.3f} to {diff.ci_high:+.3f}). Across "
     "30 re-randomised splits the gap was positive every time, but it is about one hundredth of AUC."),
    ("Probabilities are calibrated to this sample",
     f"Test calibration slope {pm['calibration_slope']:.2f} (ideal 1); expected calibration error "
     f"{pm['ece']:.3f}. Post-hoc recalibration did not improve validation log loss by a supported margin. "
     "Calibration holds for this sample's 22% default rate, which is far above typical card portfolios."),
]
if src.exists("metrics/stresslab/uncertainty_sources.csv"):
    us = src.csv("metrics/stresslab/uncertainty_sources.csv").set_index("source")
    pdw = us.loc[us.index.str.startswith("PD estimation"), "width"].iloc[0]
    rhow = us.loc[us.index.str.startswith("Asset correlation"), "width"].iloc[0]
    mcw = us.loc[us.index.str.startswith("Monte Carlo error, plain"), "width"].iloc[0]
    findings.append((
        "Assumptions, not the model, dominate tail risk",
        f"Changing the assumed correlation from 0.02 to 0.08 moves the 99% VaR by {d.m(rhow)}, about "
        f"{rhow / pdw:.0f} times the 95% range from re-estimating the model on bootstrap samples "
        f"({d.m(pdw)}) and {rhow / mcw:.0f} times the Monte Carlo error ({d.m(mcw)})."))
if src.exists("metrics/studies/retention_curves.csv"):
    rc = src.csv("metrics/studies/retention_curves.csv")
    pick = lambda r, q: rc[(rc.ranking == r) & (rc.retention.round(2) == q)].observed_default_rate.iloc[0]  # noqa: E731
    findings.append((
        "Against simple rules, the model's edge in selecting accounts is modest",
        f"Keeping the lowest-risk 60% of test accounts, the XGBoost ranking gives an observed default "
        f"rate of {pick('xgboost_pd', 0.6):.1%}, logistic regression {pick('logistic_pd', 0.6):.1%}, a "
        f"repayment-history rule {pick('repayment_rule', 0.6):.1%} and random selection "
        f"{pick('random', 0.6):.1%}."))
for title, body in findings:
    st.markdown(f"**{title}.** {body}")

if lab is not None:
    st.header("Baseline versus stressed risk", anchor=False)
    order = ["independent_defaults", "baseline", "mild_adverse", "higher_dependence", "severe_adverse"]
    names = {"independent_defaults": "Independent defaults", "baseline": "Baseline (ρ 0.04)",
             "mild_adverse": "Default odds ×1.5", "higher_dependence": "Correlation 0.12",
             "severe_adverse": "Odds ×2.5, LGD 0.75"}
    t = lab.loc[order]
    fig = go.Figure()
    fig.add_bar(y=[names[i] for i in order], x=t["expected_loss"] / 1e6, orientation="h",
                name="Expected loss", marker_color=d.BLUE,
                hovertemplate="%{y}: EL %{x:.1f}M<extra></extra>")
    fig.add_bar(y=[names[i] for i in order], x=(t["var"] - t["expected_loss"]) / 1e6, orientation="h",
                name="Unexpected loss to 99% VaR", marker_color=d.RED,
                hovertemplate="%{y}: VaR − EL %{x:.1f}M<extra></extra>")
    fig.update_layout(barmode="stack")
    fig.update_xaxes(title="Hypothetical one-month loss (NTD millions)")
    d.chart(fig, "Expected loss and unexpected loss to the 99% VaR, by scenario", 330)
    st.caption("Stacked bar = 99% VaR. Precomputed with 20,000 paths and stratified factor sampling; "
               "the Stress Lab page lets you change the assumptions.")

st.header("What it is, and what it is not", anchor=False)
d.steps([
    ("Estimated from data", "Probability of default for each account, from logistic regression and "
     "XGBoost, with every choice frozen on a validation split before the test split was scored."),
    ("Assumed, and labelled", "Loss given default, exposure at default, default correlation and stress "
     "multipliers. The data contain none of them, so every money figure is conditional on them."),
    ("Not a lending system", "No decision about any real person. Policy comparisons are aggregate, "
     "hypothetical research on a 2005 sample."),
])
d.note("Limitations that matter most: the target is a missed payment rather than a charge-off; one "
       "observation month, so default correlation cannot be estimated; random (not chronological) "
       "splits; the test split was viewed once before a disclosed rule change (D9), and no independent "
       "external data exist.")
d.footer_src(src)
