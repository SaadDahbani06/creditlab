"""Portfolio intelligence: who defaults, where exposure sits, and how risk is ranked."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from creditlab.reporting import dashboard as d

src = d.source()
d.page_header(
    "Portfolio intelligence",
    "Who misses payments, and where the exposure sits",
    "Descriptive patterns come from the 18,000-account training split (so they never inform the "
    "test evaluation). Risk segments, concentration and actual-versus-predicted rates use the "
    "6,000-account test portfolio scored out of sample.")
d.mode_banner(src)

# ----------------------------------------------------------------------------- repayment behaviour
st.header("Repayment history is the strongest signal", anchor=False)
d.evidence("observed")
c1, c2 = st.columns(2, gap="large")
if src.exists("metrics/warehouse_sql/q02_default_by_latest_status.csv"):
    s = src.csv("metrics/warehouse_sql/q02_default_by_latest_status.csv")
    fig = go.Figure(go.Bar(x=s["september_status"], y=s["observed_default_rate"], marker_color=d.BLUE,
                           customdata=s[["accounts"]],
                           hovertemplate="%{x}<br>default rate %{y:.1%}<br>%{customdata[0]:,} accounts<extra></extra>"))
    fig.update_yaxes(title="Observed default rate", tickformat=".0%")
    fig.update_xaxes(title="Repayment status in September 2005")
    d.chart(fig, "Default rate by latest repayment status (training split)", 340, container=c1)
if src.exists("metrics/warehouse_sql/q04_utilization_bands.csv"):
    u = src.csv("metrics/warehouse_sql/q04_utilization_bands.csv")
    u["band"] = u["utilization_band"].str[3:]
    fig = go.Figure(go.Bar(x=u["band"], y=u["observed_default_rate"], marker_color=d.BLUE,
                           customdata=u[["accounts"]],
                           hovertemplate="%{x}<br>default rate %{y:.1%}<br>%{customdata[0]:,} accounts<extra></extra>"))
    fig.update_yaxes(title="Observed default rate", tickformat=".0%")
    fig.update_xaxes(title="Statement balance / credit limit, September")
    d.chart(fig, "Default rate by credit utilization (training split)", 340, container=c2)
if src.exists("metrics/warehouse_sql/q03_roll_rates_aug_to_sep.csv"):
    r = src.csv("metrics/warehouse_sql/q03_roll_rates_aug_to_sep.csv")
    d.table(["Months late in August", "Accounts", "Worsened in September", "Improved", "Default rate next month"],
            [[f"{int(x.aug_delay)}{'+' if x.aug_delay == 3 else ''}", f"{int(x.accounts):,}",
              d.pct(x.share_worsened), d.pct(x.share_improved), d.pct(x.observed_default_rate)]
             for x in r.itertuples()])
    st.caption("Status codes −2 and 0 are not documented by the source; they are grouped with 0 here.")

# ----------------------------------------------------------------------------- cohort explorer
st.header("Cohort explorer (test portfolio)", anchor=False)
d.evidence("observed", "estimated", "hypothetical")
if d.require(src, ["metrics/studies/portfolio_cube.csv"], "The cohort explorer"):
    cube = src.csv("metrics/studies/portfolio_cube.csv")
    f1, f2, f3, f4 = st.columns(4)
    opts = {c: sorted(cube[c].unique()) for c in ("pd_band", "sep_status", "utilization_band", "limit_band")}
    pick = {
        "pd_band": f1.multiselect("PD band", opts["pd_band"], default=opts["pd_band"], key="f_pd"),
        "sep_status": f2.multiselect("September status", opts["sep_status"], default=opts["sep_status"], key="f_st"),
        "utilization_band": f3.multiselect("Utilization", opts["utilization_band"],
                                           default=opts["utilization_band"], key="f_ut"),
        "limit_band": f4.multiselect("Credit limit (NTD)", opts["limit_band"], default=opts["limit_band"], key="f_lim"),
    }
    sub = cube
    for col, vals in pick.items():
        sub = sub[sub[col].isin(vals)]
    if sub.empty:
        st.info("No accounts match these filters.")
    else:
        n, dflt = int(sub["accounts"].sum()), int(sub["observed_defaults"].sum())
        d.stats([
            (f"{n:,}", "Accounts selected", f"{n / cube['accounts'].sum():.1%} of the test portfolio"),
            (d.pct(dflt / n), "Observed default rate", f"{dflt:,} missed payments"),
            (d.pct(sub["pd_sum"].sum() / n), "Mean predicted PD", "primary model, out of sample"),
            (d.m(sub["expected_loss_ntd"].sum()), "Hypothetical expected loss",
             f"{sub['expected_loss_ntd'].sum() / cube['expected_loss_ntd'].sum():.1%} of portfolio EL"),
        ])
        by = st.radio("Break down by", ["pd_band", "sep_status", "utilization_band", "limit_band"],
                      horizontal=True, key="f_by",
                      format_func=lambda c: {"pd_band": "PD band", "sep_status": "September status",
                                             "utilization_band": "Utilization", "limit_band": "Credit limit"}[c])
        g = sub.groupby(by).agg(accounts=("accounts", "sum"), defaults=("observed_defaults", "sum"),
                                pd_sum=("pd_sum", "sum"), ead=("ead_ntd", "sum"),
                                el=("expected_loss_ntd", "sum")).reset_index()
        g["observed_default_rate"] = g["defaults"] / g["accounts"]
        g["mean_pd"] = g["pd_sum"] / g["accounts"]
        fig = go.Figure()
        fig.add_bar(x=g[by], y=g["observed_default_rate"], name="Observed default rate", marker_color=d.BLUE)
        fig.add_bar(x=g[by], y=g["mean_pd"], name="Mean predicted PD", marker_color=d.RED)
        fig.update_layout(barmode="group")
        fig.update_yaxes(title="Rate", tickformat=".0%")
        d.chart(fig, "Observed default rate versus mean predicted PD", 340)
        out = g[[by, "accounts", "defaults", "observed_default_rate", "mean_pd", "ead", "el"]].rename(
            columns={"ead": "hypothetical_ead_ntd", "el": "hypothetical_expected_loss_ntd"})
        st.dataframe(out, hide_index=True, width="stretch",
                     column_config={"observed_default_rate": st.column_config.NumberColumn(format="%.3f"),
                                    "mean_pd": st.column_config.NumberColumn(format="%.3f"),
                                    "hypothetical_ead_ntd": st.column_config.NumberColumn(format="%.0f"),
                                    "hypothetical_expected_loss_ntd": st.column_config.NumberColumn(format="%.0f")})
        d.download(out, f"creditlab_cohort_by_{by}.csv")

# ----------------------------------------------------------------------------- deciles and concentration
st.header("Risk deciles and concentration", anchor=False)
d.evidence("estimated", "hypothetical")
if src.exists("metrics/warehouse_sql/q05_risk_deciles_primary.csv"):
    dec = src.csv("metrics/warehouse_sql/q05_risk_deciles_primary.csv")
    c1, c2 = st.columns(2, gap="large")
    fig = go.Figure()
    fig.add_bar(x=dec["decile"], y=dec["observed_default_rate"], name="Observed", marker_color=d.BLUE)
    fig.add_scatter(x=dec["decile"], y=dec["mean_pd"], name="Mean predicted PD", mode="lines+markers",
                    line={"color": d.RED, "width": 2}, marker={"size": 7})
    fig.update_xaxes(title="PD decile (1 = riskiest 10%)", dtick=1)
    fig.update_yaxes(title="Default rate", tickformat=".0%")
    d.chart(fig, "Actual versus predicted default rate by decile (test)", 340, container=c1)
    fig = go.Figure()
    fig.add_scatter(x=[0] + list(dec["decile"] * 10), y=[0] + list(dec["cumulative_capture"]),
                    mode="lines+markers", name="XGBoost ranking", line={"color": d.RED, "width": 2})
    fig.add_scatter(x=[0, 100], y=[0, 1], mode="lines", name="Random", line={"color": d.NEUTRAL, "dash": "dot"})
    fig.update_xaxes(title="Share of accounts reviewed, riskiest first (%)")
    fig.update_yaxes(title="Share of all defaults captured", tickformat=".0%")
    d.chart(fig, "Gains: defaults captured by the riskiest accounts", 340, container=c2)
    d.download(dec, "creditlab_risk_deciles_test.csv", key="dl_dec")
if src.exists("metrics/warehouse_sql/q07_risk_band_concentration.csv"):
    b = src.csv("metrics/warehouse_sql/q07_risk_band_concentration.csv").dropna(subset=["accounts"])
    b = b[b["accounts"] > 0]
    d.table(["PD band", "Accounts", "Mean PD", "Share of EAD", "Share of expected loss"],
            [[x.pd_band, f"{int(x.accounts):,}", f"{x.mean_pd:.3f}", d.pct(x.share_of_ead),
              d.pct(x.share_of_expected_loss)] for x in b.itertuples()])
if src.exists("metrics/warehouse_sql/q08_exposure_concentration.csv"):
    c = src.csv("metrics/warehouse_sql/q08_exposure_concentration.csv").iloc[0]
    st.caption(f"Exposure concentration (hypothetical EAD): the largest 1% of accounts hold "
               f"{c.share_ead_top_1pct:.1%} of EAD, the largest 10% hold {c.share_ead_top_10pct:.1%}. "
               f"Herfindahl index {c.ead_herfindahl:.5f}, equivalent to {c.effective_number_of_accounts:,.0f} "
               "equally sized accounts: the portfolio is granular, so single-name concentration is not a driver.")
d.footer_src(src)
