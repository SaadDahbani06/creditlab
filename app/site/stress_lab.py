"""Stress Testing Lab: precomputed scenarios, a live scenario builder, and sensitivities."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from creditlab.reporting import dashboard as d
from creditlab.risk.stress_lab import CONFIDENCE_LEVELS, StressInputs, run_lab

src = d.source()
d.page_header(
    "Stress testing lab",
    "Change the assumptions, watch the tail move",
    "Every input below is an assumption the data cannot estimate. The lab re-runs the portfolio "
    "simulation on the 6,000 test accounts with your inputs and compares it with the baseline using "
    "the same random numbers, so differences come from the assumptions, not from simulation noise.")
d.mode_banner(src)
d.note("<b>Hypothetical scenarios, not forecasts.</b> The odds multiplier, LGD, exposure, cure and "
       "correlation inputs are not estimated from macroeconomic data, and the dataset could not identify "
       "such effects. Results show sensitivity to assumptions.")

NAMES = {"baseline": "Baseline", "independent_defaults": "Independent defaults", "mild_adverse": "Mild adverse",
         "severe_adverse": "Severe adverse", "higher_dependence": "Higher dependence", "higher_lgd": "Higher LGD",
         "higher_utilization": "Higher utilization", "partial_cure": "Partial cure"}

# ----------------------------------------------------------------------------- precomputed
st.header("Prepared scenarios", anchor=False)
d.evidence("precomputed", "simulated", "hypothetical")
lab = src.csv("metrics/stresslab/lab_scenarios.csv") if src.exists("metrics/stresslab/lab_scenarios.csv") else None
if lab is not None:
    rows = []
    for x in lab.itertuples():
        rows.append([NAMES.get(x.scenario_id, x.scenario_id), x.description, d.m(x.expected_loss), d.m(x.var),
                     d.m(x.es), f"{x.var_pct_change_vs_baseline:+.0%}" if x.scenario_id != "baseline" else "—"])
    d.table(["Scenario", "Assumptions", "Expected loss", "VaR 99%", "ES 99%", "VaR vs baseline"], rows, highlight={0})
    st.caption("Precomputed by `creditlab stresslab` (20,000 paths, stratified factor sampling, common random "
               "numbers). Baseline: frozen PDs, LGD 0.60, CCF 0.50, ρ 0.04.")

# ----------------------------------------------------------------------------- live builder
st.header("Build a scenario", anchor=False)
d.evidence("live", "simulated", "hypothetical")


@st.cache_data(show_spinner=False, max_entries=8)
def portfolio(root: str, mode: str) -> pd.DataFrame:
    return src.portfolio()


@st.cache_data(show_spinner=False, max_entries=64)
def simulate(inputs: tuple, root: str, mode: str) -> dict:
    x = StressInputs(**dict(inputs))
    r = run_lab(portfolio(root, mode), x, keep_losses=True)
    edges = np.linspace(0, float(np.quantile(r["losses"], 0.9995)) * 1.05, 81)
    r["hist"], r["edges"] = np.histogram(r["losses"], edges)[0], edges
    r.pop("losses")
    return r


if not src.has_portfolio():
    st.info("Live simulation needs the test-portfolio vectors, which this data source does not include. "
            "The prepared scenarios and sensitivities on this page are still available.")
else:
    with st.form("scenario"):
        c1, c2, c3 = st.columns(3, gap="large")
        odds = c1.slider("Default odds multiplier", 0.5, 3.0, 1.5, 0.05,
                         help="PD′ = m·PD / (1 − PD + m·PD): shifts every account's log-odds by log m and keeps PD in [0, 1].")
        rho = c1.slider("Asset correlation ρ", 0.0, 0.30, 0.04, 0.01,
                        help="Strength of the common factor. Not estimable from one outcome month; Basel's retail card formula uses 0.04.")
        lgd = c2.slider("Loss given default", 0.0, 1.0, 0.60, 0.05, help="Share of exposure lost when an account defaults.")
        cure = c2.slider("Cure rate", 0.0, 0.9, 0.0, 0.05,
                         help="Share of missed payments assumed to cure with no loss. Effective loss = LGD × (1 − cure) × EAD.")
        ccf = c3.slider("Credit conversion factor", 0.0, 1.0, 0.50, 0.05, help="Share of the undrawn limit drawn by default.")
        drawn = c3.slider("Utilization shock", 0.0, 0.5, 0.0, 0.05,
                          help="Share of the undrawn limit drawn before default, on top of the CCF.")
        c4, c5, c6 = st.columns(3, gap="large")
        conf = c4.selectbox("Confidence level", CONFIDENCE_LEVELS, index=2, format_func=lambda a: f"{a:.1%}")
        paths = c5.selectbox("Simulated months", [5_000, 10_000, 20_000], index=1, format_func=lambda n: f"{n:,}")
        seed = c6.number_input("Random seed", min_value=0, max_value=2**31 - 1, value=20051001, step=1)
        go_ = st.form_submit_button("Run simulation", type="primary")
    if go_ or "lab_last" in st.session_state:
        if go_:
            st.session_state["lab_last"] = dict(odds_multiplier=odds, rho=rho, lgd=lgd, cure_rate=cure, ccf=ccf,
                                                drawn_increase=drawn, confidence=conf, n_sims=int(paths), seed=int(seed))
        spec = st.session_state["lab_last"]
        base_spec = {**asdict(StressInputs()), "confidence": spec["confidence"], "n_sims": spec["n_sims"],
                     "seed": spec["seed"]}
        with st.spinner("Simulating baseline and scenario with common random numbers…"):
            b = simulate(tuple(sorted(base_spec.items())), str(src.root), src.mode)
            s = simulate(tuple(sorted({**base_spec, **spec}.items())), str(src.root), src.mode)
        a = spec["confidence"]
        kpis = []
        for key, label in (("expected_loss", "Expected loss"), ("unexpected_loss", f"Unexpected loss ({a:.1%})"),
                           ("var", f"VaR {a:.1%}"), ("es", f"ES {a:.1%}")):
            delta = s[key] - b[key]
            pct_ = delta / b[key] if b[key] else float("nan")
            kpis.append((d.m(s[key]), label, f"baseline {d.m(b[key])}; change {delta / 1e6:+.1f}M ({pct_:+.0%})"))
        d.stats(kpis)
        fig = go.Figure()
        for r_, col, nm in ((b, d.BLUE, "Baseline"), (s, d.RED, "Your scenario")):
            e = r_["edges"] / 1e6
            fig.add_scatter(x=(e[:-1] + e[1:]) / 2, y=r_["hist"] / r_["hist"].sum(), mode="lines", name=nm,
                            line={"color": col, "width": 2, "shape": "hvh"}, fill="tozeroy",
                            fillcolor="rgba(44,111,176,0.10)" if nm == "Baseline" else "rgba(200,16,46,0.10)")
            fig.add_vline(x=r_["var"] / 1e6, line={"color": col, "dash": "dash", "width": 1})
        fig.update_xaxes(title="Hypothetical one-month loss (NTD millions)")
        fig.update_yaxes(title="Share of simulated months", tickformat=".1%")
        d.chart(fig, "Loss distributions (dashed lines: VaR)", 360)
        st.caption(
            f"Live run: {spec['n_sims']:,} months each, seed {spec['seed']}, stratified factor sampling, "
            f"{b['seconds'] + s['seconds']:.1f} s. Monte Carlo standard error of the scenario VaR "
            f"{d.m(s['var_mc_se'], 2)}; noise-free one-factor check {d.m(s['var_semi_analytic'])} "
            f"(MC {d.m(s['var'])}). Mean PD {s['mean_pd']:.1%}, total EAD {d.m(s['total_ead'], 0)}.")

# ----------------------------------------------------------------------------- sensitivities
st.header("One assumption at a time", anchor=False)
d.evidence("precomputed", "hypothetical")
if d.require(src, ["metrics/stresslab/sensitivity_curves.csv"], "Sensitivity curves"):
    sc = src.csv("metrics/stresslab/sensitivity_curves.csv")
    labels = {"odds_multiplier": "Default odds multiplier", "lgd": "Loss given default", "rho": "Asset correlation ρ",
              "ccf": "Credit conversion factor", "cure_rate": "Cure rate", "drawn_increase": "Utilization shock"}
    cols = st.columns(3, gap="medium")
    for i, (param, label) in enumerate(labels.items()):
        t = sc[sc.parameter == param]
        fig = go.Figure()
        fig.add_scatter(x=t.value, y=t.var_99 / 1e6, mode="lines+markers", name="VaR 99%", line={"color": d.RED, "width": 2})
        fig.add_scatter(x=t.value, y=t.expected_loss / 1e6, mode="lines+markers", name="Expected loss",
                        line={"color": d.BLUE, "width": 2})
        fig.update_xaxes(title=label)
        fig.update_yaxes(title="NTD millions", rangemode="tozero")
        fig.update_layout(showlegend=(i == 0))
        d.chart(fig, label, 260, container=cols[i % 3])
    st.caption("Each curve varies one input around the baseline (LGD 0.60, CCF 0.50, ρ 0.04). Computed "
               "semi-analytically (no simulation noise). Correlation moves VaR while leaving expected loss "
               "flat; LGD, cure and exposure scale both proportionally.")
if src.exists("metrics/stresslab/heatmap_rho_odds.csv"):
    hm = src.csv("metrics/stresslab/heatmap_rho_odds.csv")
    z = hm.pivot(index="rho", columns="odds_multiplier", values="var_99") / 1e6
    fig = go.Figure(go.Heatmap(z=z.values, x=[f"×{c:g}" for c in z.columns], y=[f"{r:g}" for r in z.index],
                               colorscale=[[0, "#F3E7E9"], [1, d.RED]], colorbar={"title": "VaR 99% (M)"},
                               text=np.round(z.values, 0), texttemplate="%{text:.0f}",
                               hovertemplate="ρ %{y}, odds %{x}: VaR %{z:.1f}M<extra></extra>"))
    fig.update_xaxes(title="Default odds multiplier")
    fig.update_yaxes(title="Asset correlation ρ")
    d.chart(fig, "99% VaR (NTD millions) by correlation and default-odds stress", 360)

# ----------------------------------------------------------------------------- simulation uncertainty
st.header("How precise are the simulated numbers?", anchor=False)
d.evidence("simulated", "post-hoc")
if d.require(src, ["metrics/stresslab/factor_sampling_summary.csv"], "The simulation-error study"):
    fs = src.csv("metrics/stresslab/factor_sampling_summary.csv")
    d.table(["ρ", "Factor sampling", "VaR 99% RMSE", "VaR 99% SD across seeds", "ES 99% RMSE"],
            [[f"{x.rho:g}", x.method, d.m(x.var_rmse, 2), d.m(x.var_sd, 2), d.m(x.es_rmse, 2)] for x in fs.itertuples()])
    st.caption("12 seeds × 10,000 months per setting; error measured against the noise-free semi-analytic value. "
               "Stratifying the common factor (one draw per equal-probability slice of the normal distribution) "
               "cuts the error about threefold at no extra cost, which is why the lab uses it.")
d.footer_src(src)
