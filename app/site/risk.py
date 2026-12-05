"""Portfolio risk: loss distribution, VaR and ES, dependence, and where the tail comes from."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from creditlab.reporting import dashboard as d

src = d.source()
d.page_header(
    "Portfolio risk",
    "From default probabilities to a loss distribution",
    "Each test account gets its out-of-sample PD. A hypothetical loss of LGD × EAD is applied when it "
    "defaults, and 20,000 simulated months show how total loss is distributed. Defaults are either "
    "independent or linked by one common factor (asset correlation ρ).")
d.mode_banner(src)
d.note("<b>Read every money figure as conditional.</b> The target is a missed payment, not a charge-off. "
       "Treating each missed payment as a 60% loss of drawn balance plus half the undrawn limit gives a "
       "monthly loss rate no real lender would see; the figures show how risk measures respond to "
       "assumptions, not what this portfolio would lose.")
d.evidence("estimated", "hypothetical", "simulated", "precomputed")

with st.expander("Definitions"):
    st.markdown(
        "* **Expected loss (EL)** = Σ PDᵢ × LGD × EADᵢ: the mean of the loss distribution.\n"
        "* **Value at Risk (VaR α)**: the loss exceeded in only (1 − α) of simulated months "
        "(the α-quantile).\n"
        "* **Expected Shortfall (ES α)**: the average loss in those worst (1 − α) months; ES ≥ VaR.\n"
        "* **Unexpected loss** = VaR − EL: the buffer above the average needed at level α.\n"
        "* **Exceedance probability** P(L > x): the share of simulated months with loss above x.")


def histograms():
    if src.exists("metrics/stresslab/lab_loss_histograms.npz"):
        return src.npz("metrics/stresslab/lab_loss_histograms.npz")
    if src.exists("metrics/stresslab/lab_losses.npz"):
        z = src.npz("metrics/stresslab/lab_losses.npz")
        hi = max(float(np.quantile(v, 0.9995)) for v in z.values())
        edges = np.linspace(0, hi, 81)
        out = {"edges": edges}
        for k, v in z.items():
            out[k] = np.histogram(np.clip(v, 0, hi), edges)[0]
        return out
    return None


if d.require(src, ["metrics/stresslab/lab_scenarios.csv"], "The loss distribution"):
    lab = src.csv("metrics/stresslab/lab_scenarios.csv").set_index("scenario_id")
    h = histograms()
    st.header("Loss distribution", anchor=False)
    which = st.radio("Default dependence", ["baseline", "independent_defaults"], horizontal=True,
                     format_func=lambda s: {"baseline": "Correlated (ρ = 0.04)",
                                            "independent_defaults": "Independent (ρ = 0)"}[s], key="risk_dep")
    r = lab.loc[which]
    if h is not None:
        e = h["edges"] / 1e6
        mid = (e[:-1] + e[1:]) / 2
        cnt = np.asarray(h[which], float)
        dens = cnt / cnt.sum()
        tail = mid >= r["var"] / 1e6
        fig = go.Figure()
        fig.add_bar(x=mid[~tail], y=dens[~tail], marker_color=d.BLUE, name="Simulated months",
                    width=(e[1] - e[0]), hovertemplate="%{x:.1f}M: %{y:.2%}<extra></extra>")
        fig.add_bar(x=mid[tail], y=dens[tail], marker_color=d.RED, name="Worst 1% (ES region)",
                    width=(e[1] - e[0]), hovertemplate="%{x:.1f}M: %{y:.2%}<extra></extra>")
        for i, (v, lab_, dash) in enumerate(((r["expected_loss"], "EL", "dot"), (r["var"], "VaR 99%", "solid"),
                                             (r["es"], "ES 99%", "dash"))):
            fig.add_vline(x=v / 1e6, line={"color": d.INK, "dash": dash, "width": 1.2})
            fig.add_annotation(x=v / 1e6, y=0.97 - 0.1 * i, yref="paper", text=f"{lab_} {v / 1e6:.1f}M",
                               showarrow=False, xanchor="left", xshift=5, bgcolor="rgba(255,255,255,0.9)",
                               font={"size": 11, "color": d.INK})
        nz = [np.nonzero(np.asarray(h[k]))[0].max() for k in ("baseline", "independent_defaults")]
        fig.update_layout(barmode="overlay", bargap=0,
                          legend={"orientation": "h", "y": -0.22, "yanchor": "top", "x": 0})
        fig.update_xaxes(title="Hypothetical one-month loss (NTD millions)", range=[0, e[max(nz) + 2] * 1.02])
        fig.update_yaxes(title="Share of simulated months", tickformat=".1%")
        d.chart(fig, "Simulated loss distribution, test portfolio (20,000 months)", 380)
        c1, c2 = st.columns([3, 2], gap="large")
        exceed = 1 - np.cumsum(dens)
        fig = go.Figure()
        for k, col, nm in (("independent_defaults", d.BLUE, "Independent"), ("baseline", d.RED, "Correlated ρ 0.04")):
            ck = np.asarray(h[k], float)
            fig.add_scatter(x=e[1:], y=np.maximum(1 - np.cumsum(ck / ck.sum()), 1e-5), mode="lines",
                            name=nm, line={"color": col, "width": 2})
        fig.update_yaxes(type="log", title="P(loss > x)", tickformat=".0%")
        fig.update_xaxes(title="Loss threshold x (NTD millions)", range=[0, e[max(nz) + 2] * 1.02])
        d.chart(fig, "Loss exceedance probability", 330, container=c1)
        with c2:
            d.table(["", "Independent", "Correlated"], [
                ["Expected loss", d.m(lab.loc['independent_defaults', 'expected_loss']), d.m(lab.loc['baseline', 'expected_loss'])],
                ["Loss SD", d.m(lab.loc['independent_defaults', 'loss_sd']), d.m(lab.loc['baseline', 'loss_sd'])],
                ["VaR 99%", d.m(lab.loc['independent_defaults', 'var']), d.m(lab.loc['baseline', 'var'])],
                ["  semi-analytic check", d.m(lab.loc['independent_defaults', 'var_semi_analytic']), d.m(lab.loc['baseline', 'var_semi_analytic'])],
                ["ES 99%", d.m(lab.loc['independent_defaults', 'es']), d.m(lab.loc['baseline', 'es'])],
                ["Unexpected loss (99%)", d.m(lab.loc['independent_defaults', 'unexpected_loss']), d.m(lab.loc['baseline', 'unexpected_loss'])],
            ])
            st.markdown("Correlation leaves **expected loss unchanged** (each account's PD is preserved) but "
                        "makes bad months cluster: the loss SD rises about eightfold and the 99% VaR by about "
                        f"{lab.loc['baseline', 'var'] / lab.loc['independent_defaults', 'var'] - 1:.0%}.")

    st.header("Where the tail comes from", anchor=False)
    d.evidence("simulated", "hypothetical")
    seg = src.csv("metrics/stresslab/lab_segments.csv")
    bands = {1: "<5%", 2: "5–10%", 3: "10–20%", 4: "20–35%", 5: "35–50%", 6: "≥50%"}
    fig = go.Figure()
    for sc, col, nm in (("independent_defaults", d.BLUE, "Independent"), ("baseline", d.RED, "Correlated ρ 0.04")):
        s = seg[seg.scenario_id == sc]
        fig.add_bar(x=[bands[b] for b in s.risk_band_id], y=s.es_99_contribution_ntd / s.es_99_contribution_ntd.sum(),
                    name=f"Share of ES 99% · {nm}", marker_color=col)
    s = seg[seg.scenario_id == "baseline"]
    fig.add_scatter(x=[bands[b] for b in s.risk_band_id], y=s.expected_loss_ntd / s.expected_loss_ntd.sum(),
                    mode="markers", name="Share of expected loss", marker={"color": d.INK, "size": 10, "symbol": "line-ew-open"})
    fig.update_layout(barmode="group")
    fig.update_xaxes(title="PD band")
    fig.update_yaxes(title="Share", tickformat=".0%")
    d.chart(fig, "Contribution of each PD band to 99% Expected Shortfall (Euler allocation)", 360)
    st.markdown("With independent defaults, each band's share of tail loss tracks its share of expected "
                "loss. With correlation, the low-PD bands carry much more of the tail than of the average: "
                "a bad common factor raises small PDs proportionally more. Contributions add up exactly to "
                "the portfolio ES (checked to within 0.000001 NTD).")

if src.exists("metrics/risk/scenario_semi_analytic.csv"):
    st.header("Configured scenarios (v1, plain Monte Carlo)", anchor=False)
    d.evidence("simulated", "hypothetical")
    sa = src.csv("metrics/risk/scenario_semi_analytic.csv")
    d.table(["Scenario", "ρ", "VaR 99% (MC)", "VaR 99% (semi-analytic)", "Gap in MC SE", "ES 99% (MC)", "ES 99% (semi-analytic)"],
            [[x.scenario, f"{x.rho:g}", d.m(x.var_99_mc), d.m(x.var_99_semi_analytic), f"{x.var_99_gap_in_mc_se:+.1f}",
              d.m(x.es_99_mc), d.m(x.es_99_semi_analytic)] for x in sa.itertuples()])
    st.caption("The v1 scenarios keep their original fixed-seed plain sampling so they reproduce exactly. For "
               "ρ > 0 their tails sit slightly below the noise-free reference because of the factor sample; "
               "the Stress Lab uses stratified factor sampling, which removes most of this error (decision D26).")
d.footer_src(src)
