"""Hypothetical policy research: matched-retention comparisons and risk-appetite sensitivity."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from creditlab.reporting import dashboard as d

src = d.source()
d.page_header(
    "Hypothetical policy research",
    "Does the model pick better cohorts than a simple rule?",
    "Each ranking keeps the lowest-risk share of the 6,000 test accounts. Comparing rankings at the "
    "same retention level removes the size effect that makes most money comparisons between "
    "policies mechanical. Everything here is aggregate research: no individual account is approved, "
    "declined or scored for a decision.")
d.mode_banner(src)
d.evidence("observed", "estimated", "post-hoc")

LABEL = {"xgboost_pd": "XGBoost PD", "logistic_pd": "Logistic PD", "repayment_rule": "Repayment-history rule",
         "utilization_rule": "Utilization rule", "pay0_limit_rule": "PAY_0 then credit limit",
         "random": "Random (reference)"}
COLOR = {"xgboost_pd": d.RED, "logistic_pd": d.BLUE, "repayment_rule": d.GREEN, "utilization_rule": "#8A8A8A",
         "pay0_limit_rule": "#5B5B5B", "random": "#BDBDBD"}

if d.require(src, ["metrics/studies/retention_curves.csv"], "Matched-retention curves"):
    rc = src.csv("metrics/studies/retention_curves.csv")
    st.header("Observed default rate at matched retention", anchor=False)
    show = st.multiselect("Rankings", list(LABEL), default=["xgboost_pd", "logistic_pd", "repayment_rule", "random"],
                          format_func=LABEL.get, key="pol_rank")
    fig = go.Figure()
    for r in show:
        t = rc[rc.ranking == r].sort_values("retention")
        fig.add_scatter(x=t.retention, y=t.ci_high, mode="lines", line={"width": 0}, showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=t.retention, y=t.ci_low, mode="lines", line={"width": 0}, fill="tonexty",
                        fillcolor="rgba(0,0,0,0.06)", showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=t.retention, y=t.observed_default_rate, mode="lines+markers", name=LABEL[r],
                        line={"color": COLOR[r], "width": 2, "dash": "dot" if r == "random" else "solid"},
                        hovertemplate="keep %{x:.0%}: default rate %{y:.1%}<extra>" + LABEL[r] + "</extra>")
    fig.update_xaxes(title="Share of the test cohort retained (lowest risk first)", tickformat=".0%")
    fig.update_yaxes(title="Observed default rate of retained cohort", tickformat=".0%")
    d.chart(fig, "Retention versus observed default rate (95% intervals shaded)", 400)
    st.caption("Intervals: Wilson 95% for the rankings, 2.5–97.5% of 1,000 random cohorts for the reference. "
               "Ties in rule scores are resolved as the expectation over random tie-breaking (exact). No ranking "
               "was fitted on the test split.")
    d.download(rc, "creditlab_retention_curves.csv", key="dl_rc")

if src.exists("metrics/studies/retention_paired_differences.csv"):
    pdiff = src.csv("metrics/studies/retention_paired_differences.csv")
    st.subheader("XGBoost versus each alternative, same accounts resampled", anchor=False)
    rows = []
    for x in pdiff.itertuples():
        other = x.comparison.split(" - ")[1]
        rows.append([f"{x.retention:.0%}", LABEL.get(other, other), f"{x.difference * 100:+.1f} pp",
                     f"[{x.ci_low * 100:+.1f}, {x.ci_high * 100:+.1f}]"])
    d.table(["Retention", "Compared with", "Default-rate difference", "95% CI (paired bootstrap)"], rows)
    st.markdown("Negative numbers favour XGBoost. Against random selection the model's cohort is far better, "
                "but any informative feature beats random. Against a transparent repayment rule the gain is a "
                "few percentage points, and against logistic regression it is indistinguishable from zero.")

if src.exists("metrics/studies/appetite_sensitivity.csv"):
    st.header("Risk-appetite sensitivity", anchor=False)
    a = src.csv("metrics/studies/appetite_sensitivity.csv")
    fig = go.Figure()
    for m, col in (("xgboost_raw", d.RED), ("logistic_raw", d.BLUE)):
        t = a[a.model == m]
        fig.add_scatter(x=t.target_bad_rate, y=t.test_bad_rate, mode="markers+lines", name=f"{'XGBoost' if 'xgb' in m else 'Logistic'}: test outcome",
                        line={"color": col, "width": 2},
                        error_y={"type": "data", "symmetric": False, "array": t.test_ci_high - t.test_bad_rate,
                                 "arrayminus": t.test_bad_rate - t.test_ci_low, "thickness": 1})
    fig.add_scatter(x=[0.05, 0.15], y=[0.05, 0.15], mode="lines", name="Target", line={"color": d.NEUTRAL, "dash": "dot"})
    fig.update_xaxes(title="Target bad rate (cutoff chosen on validation)", tickformat=".0%")
    fig.update_yaxes(title="Observed test bad rate", tickformat=".0%")
    d.chart(fig, "The test outcome lands on whatever target was chosen", 360)
    spl = ""
    if src.exists("metrics/studies/split_variability_summary.json"):
        sv = src.json("metrics/studies/split_variability_summary.json")
        b = sv["summary"]["policy_b_test_bad_rate"]
        spl = f" Across {sv['n_splits']} re-randomised splits it gave {b['mean']:.1%} ± {b['sd']:.1%}."
    lo, hi = a["target_bad_rate"].min(), a["target_bad_rate"].max()
    st.markdown(
        "**Why this is not evidence of decision value.** The cutoff is the largest PD whose retained *validation* "
        "accounts meet the target. Validation and test are random splits of the same month, and the model is "
        "calibrated to this sample, so the test bad rate is expected to land near the target, which it does for "
        f"every target from {lo:.0%} to {hi:.0%}. That confirms calibration transfers between exchangeable splits. "
        "The 10% target in the original Policy B (decision D15) was therefore close to true by construction." + spl)

with st.expander("Money comparisons from v1 (hypothetical economics)"):
    if src.exists("metrics/policy/policy_comparison.csv"):
        pc = src.csv("metrics/policy/policy_comparison.csv")
        d.table(["Policy", "Share kept", "Observed default rate", "Expected net contribution (NTD)"],
                [[x.description, d.pct(x.share_selected), d.pct(x.observed_default_rate) if x.observed_default_rate == x.observed_default_rate else "—",
                  d.m(x.expected_net_contribution)] for x in pc.itertuples()])
    be = src.json("metrics/policy/break_even_revenue_rate.json") \
        if src.exists("metrics/policy/break_even_revenue_rate.json") else None
    bound = (f" The highest break-even PD of any account is {be['max_break_even_pd']:.3f}, below the lowest model "
             f"PD ({be['min_model_pd']:.3f}).") if be else ""
    st.markdown("Under the assumed one-month economics (1.5% monthly revenue on drawn balance, 60% LGD) every "
                "account has negative expected contribution, so totals shrink with cohort size whatever the "
                "model does, and 'retain if contribution > 0' keeps nobody: break-even PD is at most "
                "r/(r + LGD)." + bound + " These rows are algebra on assumptions, kept for the record "
                "(independent review §5).")
d.footer_src(src)
