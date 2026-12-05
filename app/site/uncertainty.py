"""Model uncertainty research: how much does PD estimation error move tail-risk estimates?"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from creditlab.reporting import dashboard as d

src = d.source()
d.page_header(
    "Model uncertainty research",
    "How much should we trust a 99% VaR?",
    "A reported VaR treats every PD as exact. Here the model is re-estimated on 200 bootstrap samples "
    "of the training data, every refitted model is pushed through the same simulation (common random "
    "numbers), and the resulting spread is compared with the other sources of uncertainty.")
d.mode_banner(src)
d.evidence("post-hoc", "estimated", "simulated", "hypothetical")

# ----------------------------------------------------------------------------- headline chart
if d.require(src, ["metrics/stresslab/uncertainty_sources.csv"], "The uncertainty-source comparison"):
    us = src.csv("metrics/stresslab/uncertainty_sources.csv")
    us = us.iloc[::-1]
    color = {"simulation": d.NEUTRAL, "estimation": d.BLUE, "assumption": d.RED}
    fig = go.Figure()
    for cat, nm in (("simulation", "Simulation error"), ("estimation", "Model estimation"), ("assumption", "Assumption")):
        t = us[us.category == cat]
        fig.add_bar(y=t.source, x=t.width / 1e6, base=t.var_99_low / 1e6, orientation="h", name=nm,
                    marker_color=color[cat],
                    customdata=np.c_[t.var_99_low / 1e6, t.var_99_high / 1e6],
                    hovertemplate="%{y}<br>%{customdata[0]:.1f}M to %{customdata[1]:.1f}M<extra></extra>")
    ref = float(us.reference_var_99.iloc[0]) / 1e6
    fig.add_vline(x=ref, line={"color": d.INK, "dash": "dot", "width": 1},
                  annotation_text=f"baseline {ref:.1f}M", annotation_position="bottom right",
                  annotation_font={"size": 11, "color": d.INK})
    fig.update_layout(legend={"orientation": "h", "y": -0.2, "yanchor": "top", "x": 0})
    fig.update_xaxes(title="99% VaR range (NTD millions, hypothetical)")
    d.chart(fig, "Range of the 99% VaR attributable to each source (baseline ρ = 0.04, LGD 0.60)", 420)
    pdw = us.loc[us.source.str.startswith("PD estimation"), "width"].iloc[0]
    rhow = us.loc[us.source.str.startswith("Asset correlation"), "width"].iloc[0]
    lgdw = us.loc[us.source.str.startswith("LGD"), "width"].iloc[0]
    mcw = us.loc[us.source.str.startswith("Monte Carlo error, plain"), "width"].iloc[0]
    st.markdown(
        f"**The finding.** Re-estimating the model moves the 99% VaR within a 95% range of {d.m(pdw)}. That is "
        f"real but secondary: plausible alternative correlation assumptions (0.02–0.08) move it by {d.m(rhow)} "
        f"and LGD (0.45–0.75) by {d.m(lgdw)}, while the Monte Carlo error of the original 20,000-path run is "
        f"{d.m(mcw)}. Ranges answer different questions (precision of an estimate versus dependence on a "
        "choice), so they are compared for scale and never added.")

# ----------------------------------------------------------------------------- across-model distribution
st.header("VaR across 200 refitted models", anchor=False)
summ = src.json("metrics/uncertainty/summary.json") if src.exists("metrics/uncertainty/summary.json") else None
sel = src.json("metrics/selection.json")
fam = sel["primary_family"]
if summ is not None:
    c1, c2 = st.columns(2, gap="large")
    for col, rho in ((c1, "0.0"), (c2, "0.04")):
        f = f"metrics/uncertainty/risk_per_model_{fam}_rho{rho}.csv"
        if not src.exists(f):
            continue
        v = src.csv(f)["var_99"] / 1e6          # one row per bootstrap refit
        r = summ["families"][fam]["risk"][f"rho_{float(rho)}"]
        fixed = r["references"]["original_fit"]["var_99"] / 1e6
        mix = r["mixture"]["var_99"] / 1e6
        fig = go.Figure(go.Histogram(x=v, nbinsx=30, marker_color=d.BLUE if rho == "0.0" else d.RED,
                                     hovertemplate="%{x:.1f}M: %{y} models<extra></extra>"))
        if fixed:
            fig.add_vline(x=fixed, line={"color": d.INK, "width": 1.5}, annotation_text=f"fixed-PD {fixed:.1f}M")
        if mix:
            fig.add_vline(x=mix, line={"color": d.INK, "dash": "dash", "width": 1}, annotation_text=f"mixture {mix:.1f}M",
                          annotation_position="bottom right")
        fig.update_xaxes(title="99% VaR of a refitted model (NTD millions)")
        fig.update_yaxes(title="Models")
        lab = "independent defaults" if rho == "0.0" else "correlated, ρ = 0.04"
        d.chart(fig, f"Spread of 99% VaR across refits ({lab})", 320, container=col)
    rows = []
    for rho in ("0.0", "0.04"):
        r = summ["families"][fam]["risk"][f"rho_{float(rho)}"]
        a = r["across_models"]["var_99"]
        rows.append([f"ρ = {float(rho):g}", d.m(a["p2_5"]) + " – " + d.m(a["p97_5"]), d.m(a["sd"], 2),
                     d.pct(r["decomposition"]["share_between"])])
    d.table(["Setting", "95% range of VaR 99%", "SD across refits", "Share of loss variance from PD estimation"], rows)
    st.markdown("**Why the share collapses under correlation.** With independent defaults the loss distribution "
                "is narrow, so moving every PD a little is visible (22.6% of loss variance). With a common factor, "
                "the systematic swings dominate (98.5% of loss variance) and PD estimation becomes a rounding error "
                "in variance terms, even though its effect on the VaR in money is about the same.")
    mech = src.json("metrics/uncertainty/mechanism.json") if src.exists("metrics/uncertainty/mechanism.json") else None
    if mech and fam in mech:
        m_ = mech[fam]
        st.markdown(f"**Mechanism.** Most of the disagreement between refits is a portfolio-wide shift in PDs, and "
                    f"{m_['r2_mean_pd_on_train_default_rate']:.0%} of the variation in the portfolio's mean PD across "
                    "refits is explained by sampling noise in each bootstrap sample's default rate. Folding the "
                    "uncertainty into one mixture distribution changes the VaR by less than 0.5%.")

# ----------------------------------------------------------------------------- variance decomposition
st.header("Systematic versus idiosyncratic risk", anchor=False)
if src.exists("metrics/stresslab/variance_decomposition.csv"):
    vd = src.csv("metrics/stresslab/variance_decomposition.csv")
    fig = go.Figure()
    fig.add_bar(x=[f"{r:g}" for r in vd.rho], y=vd.systematic_share, name="Systematic (common factor)", marker_color=d.RED)
    fig.add_bar(x=[f"{r:g}" for r in vd.rho], y=1 - vd.systematic_share, name="Idiosyncratic (individual defaults)",
                marker_color=d.BLUE)
    fig.update_layout(barmode="stack")
    fig.update_xaxes(title="Asset correlation ρ")
    fig.update_yaxes(title="Share of loss variance", tickformat=".0%")
    d.chart(fig, "Law of total variance: Var L = Var(E[L | F]) + E[Var(L | F)]", 320)
    st.caption("Computed by quadrature over the factor (no simulation). Even ρ = 0.02 makes the common factor "
               "about 97% of loss variance in a portfolio of 6,000 accounts.")

if src.exists("metrics/uncertainty/rho_grid.csv"):
    rg = src.csv("metrics/uncertainty/rho_grid.csv")
    fig = go.Figure()
    fig.add_scatter(x=rg.rho, y=rg.var_99_p97_5 / 1e6, mode="lines", line={"width": 0}, showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=rg.rho, y=rg.var_99_p2_5 / 1e6, mode="lines", line={"width": 0}, fill="tonexty",
                    fillcolor="rgba(200,16,46,0.15)", name="95% range across refits")
    fig.add_scatter(x=rg.rho, y=rg.fixed_var_99 / 1e6, mode="lines+markers", name="Fixed PDs", line={"color": d.RED, "width": 2})
    fig.update_xaxes(title="Asset correlation ρ")
    fig.update_yaxes(title="99% VaR (NTD millions)")
    d.chart(fig, "Correlation dominates; the estimation band stays narrow", 320)

with st.expander("Mathematical outline"):
    st.markdown(
        "Outer level: draw training samples with replacement, refit the frozen specification, obtain PD vectors "
        "p⁽¹⁾…p⁽ᴮ⁾ for the same test portfolio. Inner level: simulate losses for every p⁽ᵇ⁾ with the same factor "
        "and idiosyncratic draws. The law of total variance over models gives Var L = E_b[Var(L | p⁽ᵇ⁾)] + "
        "Var_b(E[L | p⁽ᵇ⁾]); the second term's share is the 'share from PD estimation'. A semi-analytic "
        "one-factor calculation (integrating a conditional normal over the factor) gives noise-free VaR for each "
        "model, which shows that inner Monte Carlo noise is under 1% of the across-model variance. Details: "
        "docs/RESEARCH_EXTENSION.md.")
d.footer_src(src)
