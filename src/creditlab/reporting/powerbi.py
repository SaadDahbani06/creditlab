"""Power BI build package: star-schema CSV exports, expected measure values and an HTML preview.

Power BI Desktop is not available in the development environment (it runs on Windows only), so no
.pbix file is produced. Instead this module writes everything a Power BI author needs to build the
three report pages reproducibly (powerbi/BUILD_GUIDE.md): curated aggregate tables, the values each
DAX measure must return (computed here with the same aggregation semantics and reconciled with
DuckDB in tests), and a static HTML preview generated from the same exports with matplotlib. The
preview is labelled as such and is not a Power BI rendering.
"""

from __future__ import annotations

import html
import io
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from creditlab.app_data import Source

TABLES = ["DimRiskBand", "DimScenario", "DimModel", "FactPortfolioCell", "FactScenarioResult",
          "FactSegmentRisk", "FactModelMetric", "FactDecile"]


def _band_id(labels: pd.Series, bands: list[float]) -> pd.Series:
    lows = labels.map(lambda s: float(s.strip("[(").split(",")[0]))
    return lows.map(lambda lo: int(np.argmin(np.abs(np.asarray(bands[:-1]) - lo))) + 1)


def export_tables(src: Source, out: Path) -> dict[str, pd.DataFrame]:
    sel = src.json("metrics/selection.json")
    bands = [0.0, 0.05, 0.10, 0.20, 0.35, 0.50, 1.0]
    dim_band = pd.DataFrame({"risk_band_id": range(1, len(bands)), "pd_low": bands[:-1], "pd_high": bands[1:],
                             "label": [f"{lo:.0%}–{hi:.0%}" for lo, hi in zip(bands[:-1], bands[1:], strict=True)]})
    cube = src.csv("metrics/studies/portfolio_cube.csv").copy()
    cube.insert(0, "risk_band_id", _band_id(cube.pop("pd_band"), bands))
    cube.insert(0, "cell_id", range(1, len(cube) + 1))
    lab = src.csv("metrics/stresslab/lab_scenarios.csv")
    dim_scen = lab[["scenario_id", "description", "odds_multiplier", "lgd", "rho", "ccf", "drawn_increase",
                    "cure_rate"]].copy()
    dim_scen.insert(1, "sort_order", range(1, len(dim_scen) + 1))
    fact_scen = lab[["scenario_id", "expected_loss", "var", "es", "unexpected_loss", "loss_sd",
                     "var_semi_analytic"]].rename(columns={"var": "var_99", "es": "es_99"})
    seg = src.csv("metrics/stresslab/lab_segments.csv")
    diag = src.csv("metrics/studies/diagnostics_summary.csv")
    frozen = sorted({d["model"] for d in sel["families"].values()})
    dim_model = pd.DataFrame({"model_id": frozen, "family": [m.split("_")[0] for m in frozen],
                              "is_primary": [m == sel["primary_model"] for m in frozen]})
    mcols = ["roc_auc", "average_precision", "ks", "brier", "log_loss", "calibration_slope", "ece"]
    fact_metric = diag.melt(id_vars=["model", "split"], value_vars=mcols, var_name="metric",
                            value_name="value").rename(columns={"model": "model_id"})
    dec = src.csv("metrics/studies/deciles.csv")
    fact_dec = dec[["model", "split", "group", "n", "defaults", "mean_pd", "observed_default_rate"]].rename(
        columns={"model": "model_id", "group": "decile"})
    tables = {"DimRiskBand": dim_band, "DimScenario": dim_scen, "DimModel": dim_model,
              "FactPortfolioCell": cube, "FactScenarioResult": fact_scen, "FactSegmentRisk": seg,
              "FactModelMetric": fact_metric, "FactDecile": fact_dec}
    out.mkdir(parents=True, exist_ok=True)
    for name, t in tables.items():
        t.to_csv(out / f"{name}.csv", index=False, float_format="%.15g")
    return tables


def expected_measures(t: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Values the DAX measures in powerbi/dax/measures.dax must return, by filter context.

    Aggregation semantics follow the DAX definitions: SUM over the filtered fact rows, DIVIDE for
    ratios, and the baseline scenario fixed with REMOVEFILTERS on DimScenario.
    """
    c, fs, seg, fm, fd = (t["FactPortfolioCell"], t["FactScenarioResult"], t["FactSegmentRisk"],
                          t["FactModelMetric"], t["FactDecile"])
    rows = []

    def add(measure, context, value):
        rows.append({"measure": measure, "filter_context": context, "expected_value": float(value)})

    def portfolio(sub: pd.DataFrame, ctx: str):
        n, d_ = sub["accounts"].sum(), sub["observed_defaults"].sum()
        ead = sub["ead_ntd"].sum()
        add("Account Count", ctx, n)
        add("Observed Default Rate", ctx, d_ / n)
        add("Average PD", ctx, sub["pd_sum"].sum() / n)
        add("Total EAD (Hypothetical)", ctx, ead)
        add("Exposure-Weighted PD", ctx, sub["pd_ead_sum"].sum() / ead)
        add("Expected Loss (Hypothetical)", ctx, sub["expected_loss_ntd"].sum())
        add("EL Share of Portfolio", ctx, sub["expected_loss_ntd"].sum() / c["expected_loss_ntd"].sum())

    portfolio(c, "all")
    for b in sorted(c["risk_band_id"].unique()):
        portfolio(c[c["risk_band_id"] == b], f"DimRiskBand[risk_band_id]={b}")
    top = c["risk_band_id"].max()
    add("Top Band EL Concentration", "all", c.loc[c["risk_band_id"] == top, "expected_loss_ntd"].sum()
        / c["expected_loss_ntd"].sum())
    add("Expected Loss at Selected LGD", "LGD=0.45, CCF=0.50",
        0.45 * (c["pd_drawn_sum"].sum() + 0.5 * c["pd_undrawn_sum"].sum()))
    base = fs.set_index("scenario_id").loc["baseline"]
    for s in fs["scenario_id"]:
        r = fs.set_index("scenario_id").loc[s]
        ctx = f"DimScenario[scenario_id]={s}"
        add("Scenario VaR 99", ctx, r["var_99"])
        add("VaR Change vs Baseline", ctx, r["var_99"] - base["var_99"])
        add("VaR % Change vs Baseline", ctx, r["var_99"] / base["var_99"] - 1)
        add("Scenario Expected Loss", ctx, r["expected_loss"])
        sub = seg[seg["scenario_id"] == s]
        top_band = sub["risk_band_id"].min()
        add("ES Contribution Share", f"{ctx}, DimRiskBand[risk_band_id]={top_band}",
            sub.loc[sub["risk_band_id"] == top_band, "es_99_contribution_ntd"].sum() / sub["es_99_contribution_ntd"].sum())
    for m in fm["model_id"].unique():
        v = fm[(fm["model_id"] == m) & (fm["split"] == "test") & (fm["metric"] == "roc_auc")]["value"].iloc[0]
        add("Test ROC-AUC", f"DimModel[model_id]={m}", v)
        sub = fd[(fd["model_id"] == m) & (fd["split"] == "test")]
        add("Decile Calibration Error", f"DimModel[model_id]={m}, split=test",
            (sub["n"] * (sub["observed_default_rate"] - sub["mean_pd"]).abs()).sum() / sub["n"].sum())
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- HTML preview
def _svg(fig) -> str:
    buf = io.StringIO()
    fig.savefig(buf, format="svg", bbox_inches="tight")
    return buf.getvalue()[buf.getvalue().find("<svg"):]


def preview_html(t: dict[str, pd.DataFrame], exp: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False})
    RED, BLUE, GRAY = "#C8102E", "#2C6FB0", "#9A9A9A"
    v = exp[exp["filter_context"] == "all"].set_index("measure")["expected_value"]
    c, band = t["FactPortfolioCell"], t["DimRiskBand"].set_index("risk_band_id")
    g = c.groupby("risk_band_id").agg(n=("accounts", "sum"), d=("observed_defaults", "sum"),
                                      pd_=("pd_sum", "sum"), el=("expected_loss_ntd", "sum"))
    figs = {}
    fig, ax = plt.subplots(figsize=(6, 2.6))
    x = np.arange(len(g))
    ax.bar(x - 0.2, g["d"] / g["n"], 0.4, color=BLUE, label="Observed default rate")
    ax.bar(x + 0.2, g["pd_"] / g["n"], 0.4, color=RED, label="Average PD")
    ax.set_xticks(x, [band.loc[i, "label"] for i in g.index])
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.legend(frameon=False)
    figs["p1"] = _svg(fig)
    plt.close(fig)
    st = c.groupby("sep_status").agg(n=("accounts", "sum"), el=("expected_loss_ntd", "sum"))
    fig, ax = plt.subplots(figsize=(6, 2.6))
    ax.barh(st.index, st["el"] / 1e6, color=RED)
    ax.set_xlabel("Hypothetical expected loss (NTD millions)")
    figs["p2"] = _svg(fig)
    plt.close(fig)
    fs = t["FactScenarioResult"].merge(t["DimScenario"], on="scenario_id")
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.barh(fs["scenario_id"], fs["expected_loss"] / 1e6, color=BLUE, label="Expected loss")
    ax.barh(fs["scenario_id"], (fs["var_99"] - fs["expected_loss"]) / 1e6, left=fs["expected_loss"] / 1e6,
            color=RED, label="Unexpected loss to VaR 99%")
    ax.set_xlabel("NTD millions (hypothetical)")
    ax.legend(frameon=False, loc="lower right")
    figs["p3"] = _svg(fig)
    plt.close(fig)
    fd = t["FactDecile"]
    fig, ax = plt.subplots(figsize=(4.2, 3))
    for m, col in zip(sorted(fd["model_id"].unique()), (BLUE, RED), strict=False):
        s = fd[(fd["model_id"] == m) & (fd["split"] == "test")]
        ax.plot(s["mean_pd"], s["observed_default_rate"], "o-", color=col, label=m, ms=4)
    ax.plot([0, 0.8], [0, 0.8], ":", color=GRAY)
    ax.set_xlabel("Mean PD (decile)")
    ax.set_ylabel("Observed rate")
    ax.legend(frameon=False)
    figs["p4"] = _svg(fig)
    plt.close(fig)

    def kpi(label, value):
        return f'<div class="k"><div class="v">{html.escape(value)}</div><div class="l">{html.escape(label)}</div></div>'

    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>CreditLab · Power BI report preview</title>
<style>body{{font-family:Segoe UI,Helvetica,Arial,sans-serif;color:#161616;margin:0;background:#F4F4F4}}
.banner{{background:#161616;color:#fff;padding:10px 24px;font-size:13px}}
.page{{background:#fff;max-width:1100px;margin:24px auto;padding:20px 28px;border:1px solid #E2E2E2}}
h1{{font-size:20px;margin:0 0 4px}} h2{{font-size:14px;color:#6B6B6B;font-weight:600;margin:0 0 14px}}
.ks{{display:flex;flex-wrap:wrap;gap:12px;margin:10px 0 16px}}
.k{{flex:1 1 150px;border-top:3px solid #C8102E;padding:8px 10px;background:#FAFAFA}}
.v{{font-size:22px;font-weight:600}} .l{{font-size:12px;color:#6B6B6B}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:16px}}
svg{{max-width:100%;height:auto}} .note{{font-size:12px;color:#6B6B6B;margin-top:10px}}</style></head><body>
<div class="banner">HTML preview generated from the Power BI export CSVs with matplotlib on
{datetime.now(UTC).strftime('%Y-%m-%d')}. It is not a Power BI rendering; build the report in Power BI
Desktop with powerbi/BUILD_GUIDE.md. Money figures are hypothetical.</div>
<div class="page"><h1>1 · Executive Credit Risk Overview</h1><h2>Test portfolio, out-of-sample PDs</h2>
<div class="ks">{kpi("Account count", f"{v['Account Count']:,.0f}")}{kpi("Observed default rate", f"{v['Observed Default Rate']:.1%}")}
{kpi("Average PD", f"{v['Average PD']:.1%}")}{kpi("Exposure-weighted PD", f"{v['Exposure-Weighted PD']:.1%}")}
{kpi("Expected loss (hypothetical)", f"{v['Expected Loss (Hypothetical)'] / 1e6:,.1f}M")}</div>
<div class="grid"><div>{figs['p1']}<div class="note">Observed default rate vs average PD by PD band.</div></div>
<div>{figs['p4']}<div class="note">Calibration by decile (test). Decile calibration error:
{', '.join(f"{r.filter_context.split('=')[1].split(',')[0]} {r.expected_value:.3f}" for r in exp[exp.measure == 'Decile Calibration Error'].itertuples())}.</div></div></div></div>
<div class="page"><h1>2 · Portfolio Segmentation and Concentration</h1><h2>Where expected loss sits</h2>
<div class="ks">{kpi("Top PD band share of EL", f"{v['Top Band EL Concentration']:.1%}")}
{kpi("Total EAD (hypothetical)", f"{v['Total EAD (Hypothetical)'] / 1e6:,.0f}M")}</div>
<div class="grid"><div>{figs['p2']}<div class="note">Expected loss by September repayment status.</div></div></div></div>
<div class="page"><h1>3 · Stress Testing and Model Monitoring</h1><h2>Scenario results from the Python engine</h2>
<div class="grid"><div>{figs['p3']}<div class="note">Stacked bar = 99% VaR (20,000 months, stratified factor sampling).</div></div></div></div>
</body></html>"""
    path.write_text(page)


def build_powerbi(src: Source, root: Path) -> dict:
    export_tables(src, root / "data")
    # Expected values are computed from the CSVs as written, i.e. from exactly what Power BI imports.
    tables = {t: pd.read_csv(root / "data" / f"{t}.csv") for t in TABLES}
    exp = expected_measures(tables)
    exp.to_csv(root / "expected_measures.csv", index=False, float_format="%.15g")
    (root / "preview").mkdir(parents=True, exist_ok=True)
    preview_html(tables, exp, root / "preview" / "index.html")
    return {"tables": {k: len(v) for k, v in tables.items()}, "measures": len(exp)}
