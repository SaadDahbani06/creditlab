"""Model performance: discrimination, calibration, practical differences, explanations, subgroups."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from creditlab.reporting import dashboard as d

src = d.source()
sel = src.json("metrics/selection.json")
boot = src.csv("metrics/test_bootstrap_ci.csv")
logit, xgb = sel["families"]["logistic"]["model"], sel["families"]["xgboost"]["model"]
NAMES = {"dummy_raw": "Base-rate baseline", logit: "Logistic regression", xgb: "XGBoost"}
COLORS = {"dummy_raw": d.NEUTRAL, logit: d.BLUE, xgb: d.RED}

d.page_header(
    "Model performance",
    "Logistic regression versus gradient-boosted trees",
    "Both models estimate the probability that an account misses its next payment from six months of "
    "repayment status, balances and payments. Sensitive attributes (sex, age, marriage, education) are "
    "not inputs. Hyperparameters were tuned by cross-validation on the training split, every choice "
    "was frozen on validation, and only the frozen models were then scored on the test split.")
d.mode_banner(src)

# ----------------------------------------------------------------------------- metrics by split
st.header("Performance by split", anchor=False)
d.evidence("estimated")
if d.require(src, ["metrics/studies/diagnostics_summary.csv"], "Split-by-split diagnostics"):
    diag = src.csv("metrics/studies/diagnostics_summary.csv")
    labels = {"train": "Training (in-sample, optimistic)", "validation": "Validation (selection split)",
              "test": "Test (historical; viewed once before D9)"}
    tabs = st.tabs([labels[s] for s in ("test", "validation", "train")])
    for tab, split in zip(tabs, ("test", "validation", "train"), strict=True):
        with tab:
            t = diag[diag.split == split].set_index("model")
            rows = []
            for m in (logit, xgb):
                r = t.loc[m]
                cell = f"{r.roc_auc:.3f}"
                if split == "test":
                    b = boot[(boot.model == m) & (boot.metric == "roc_auc")].iloc[0]
                    cell += f'<span class="ci">[{b.ci_low:.3f}, {b.ci_high:.3f}]</span>'
                rows.append([NAMES[m], cell, f"{r.average_precision:.3f}", f"{r.ks:.3f}", f"{r.brier:.4f}",
                             f"{r.log_loss:.4f}", f"{r.calibration_slope:.2f}",
                             f"{r.calibration_intercept_slope_fixed:+.3f}"])
            d.table(["Model", "ROC-AUC", "PR-AUC", "KS", "Brier", "Log loss", "Cal. slope",
                     "Cal. intercept (slope 1)"], rows, highlight={1})
            if split == "train":
                st.caption("In-sample: the models were fitted on these rows, so these numbers overstate "
                           "out-of-sample performance (XGBoost most).")
    diff = boot[boot.model == f"{xgb} - {logit}"].set_index("metric")
    sv = src.json("metrics/studies/split_variability_summary.json") \
        if src.exists("metrics/studies/split_variability_summary.json") else None
    msg = (f"**Is XGBoost meaningfully better?** On the test split the paired-bootstrap difference is "
           f"ΔAUC {diff.loc['roc_auc', 'boot_mean']:+.3f} (95% CI {diff.loc['roc_auc', 'ci_low']:+.3f} to "
           f"{diff.loc['roc_auc', 'ci_high']:+.3f}) and Δlog loss {diff.loc['log_loss', 'boot_mean']:+.4f}. ")
    if sv:
        s = sv["summary"]
        msg += (f"Over {sv['n_splits']} re-randomised splits with the same hyperparameters, ΔAUC was "
                f"{s['delta_auc']['mean']:+.3f} ± {s['delta_auc']['sd']:.3f} and positive in "
                f"{s['delta_auc_positive_share']:.0%} of splits; XGBoost's own test AUC ranged "
                f"{s['xgboost_test_auc']['min']:.3f}–{s['xgboost_test_auc']['max']:.3f}. ")
    msg += ("So the improvement is statistically consistent but small: about one hundredth of AUC, and "
            "on the Policy page the two models select almost equally good cohorts.")
    st.markdown(msg)

# ----------------------------------------------------------------------------- curves
st.header("Discrimination", anchor=False)
d.evidence("estimated")
if d.require(src, ["metrics/studies/curves.csv"], "ROC and precision-recall curves"):
    cv = src.csv("metrics/studies/curves.csv")
    split = st.radio("Split", ["test", "validation"], horizontal=True, key="curve_split")
    roc, pr = go.Figure(), go.Figure()
    for m in ("dummy_raw", logit, xgb):
        c = cv[(cv.split == split) & (cv.model == m)]
        r, p = c[c.curve == "roc"], c[c.curve == "pr"]
        roc.add_scatter(x=r.x, y=r.y, mode="lines", name=NAMES[m],
                        line={"color": COLORS[m], "width": 2, "dash": "dot" if m == "dummy_raw" else "solid"})
        if len(p):
            pr.add_scatter(x=p.x, y=p.y, mode="lines", name=NAMES[m], line={"color": COLORS[m], "width": 2})
    roc.update_xaxes(title="False positive rate", range=[0, 1])
    roc.update_yaxes(title="True positive rate", range=[0, 1.02])
    pr.update_xaxes(title="Recall (share of defaulters flagged)", range=[0, 1])
    pr.update_yaxes(title="Precision", range=[0, 1.02])
    c1, c2 = st.columns(2, gap="large")
    d.chart(roc, f"ROC curve ({split})", 360, container=c1)
    d.chart(pr, f"Precision–recall curve ({split})", 360, container=c2)

if src.exists("metrics/studies/diagnostics_summary.csv"):
    t = diag[diag.split == "test"].set_index("model")
    st.subheader("Confusion matrices at the validation-chosen threshold (test)", anchor=False)
    c1, c2 = st.columns(2, gap="large")
    for col, m in ((c1, logit), (c2, xgb)):
        r = t.loc[m]
        with col:
            st.markdown(f"**{NAMES[m]}**, flag if PD ≥ {r.threshold_validation_max_f1:.3f} (max-F1 on validation)")
            d.table(["", "Predicted no default", "Predicted default"],
                    [["Observed no default", f"{int(r.cm_tn):,}", f"{int(r.cm_fp):,}"],
                     ["Observed default", f"{int(r.cm_fn):,}", f"{int(r.cm_tp):,}"]])
    st.caption("A threshold turns PDs into flags for illustration only; the risk engine uses the PDs themselves.")

# ----------------------------------------------------------------------------- calibration
st.header("Calibration", anchor=False)
d.evidence("estimated")
rel = src.csv("metrics/reliability_tables.csv")
fig = go.Figure()
fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect calibration",
                line={"color": d.NEUTRAL, "dash": "dot", "width": 1}, hoverinfo="skip")
for m in (logit, xgb):
    r = rel[(rel.split == "test") & (rel.model == m)]
    fig.add_scatter(x=r.mean_predicted, y=r.observed_rate, mode="lines+markers", name=NAMES[m],
                    line={"color": COLORS[m], "width": 2}, marker={"size": 8},
                    error_y={"type": "data", "array": 1.96 * r.observed_se, "thickness": 1, "width": 3},
                    customdata=np.c_[r.n],
                    hovertemplate="mean PD %{x:.3f}<br>observed %{y:.3f}<br>n = %{customdata[0]}<extra></extra>")
fig.update_xaxes(title="Mean predicted PD (decile of accounts)", range=[0, 0.85])
fig.update_yaxes(title="Observed default rate", range=[0, 0.85])
c1, c2 = st.columns([3, 2], gap="large")
d.chart(fig, "Reliability diagram, test split (95% binomial intervals)", 380, container=c1)
with c2:
    if src.exists("metrics/studies/diagnostics_summary.csv"):
        t = diag[diag.split == "test"].set_index("model")
        d.table(["Brier decomposition (test)", "XGBoost", "Logistic"], [
            ["Reliability (lower is better)", f"{t.loc[xgb, 'brier_reliability']:.4f}", f"{t.loc[logit, 'brier_reliability']:.4f}"],
            ["Resolution (higher is better)", f"{t.loc[xgb, 'brier_resolution']:.4f}", f"{t.loc[logit, 'brier_resolution']:.4f}"],
            ["Uncertainty (data only)", f"{t.loc[xgb, 'brier_uncertainty']:.4f}", f"{t.loc[logit, 'brier_uncertainty']:.4f}"],
            ["Expected calibration error", f"{t.loc[xgb, 'ece']:.3f}", f"{t.loc[logit, 'ece']:.3f}"],
        ])
    st.markdown("Discrimination (ranking) and calibration (level) are different properties: AUC and KS "
                "ignore the level of the PDs entirely, while expected loss uses it directly. Both models "
                "are close to the diagonal; most of XGBoost's Brier advantage is resolution, not reliability.")

# ----------------------------------------------------------------------------- explanations
st.header("What the model uses", anchor=False)
d.evidence("estimated", "post-hoc")
if d.require(src, ["metrics/studies/shap_importance_validation.csv"], "SHAP explanations"):
    imp = src.csv("metrics/studies/shap_importance_validation.csv").head(12)[::-1]
    stab = src.json("metrics/studies/shap_stability.json")
    c1, c2 = st.columns(2, gap="large")
    fig = go.Figure(go.Bar(x=imp.mean_abs_shap, y=imp.feature, orientation="h", marker_color=d.RED,
                           hovertemplate="%{y}: mean |SHAP| %{x:.3f} log-odds<extra></extra>"))
    fig.update_xaxes(title="Mean |SHAP value| (log-odds), validation")
    d.chart(fig, "XGBoost global importance (exact TreeSHAP)", 400, container=c1)
    with c2:
        dep = src.csv("metrics/studies/shap_dependence_validation.csv")
        feat = st.selectbox("Dependence for feature", dep.feature.unique().tolist(), key="shap_feat")
        dd = dep[dep.feature == feat]
        fig = go.Figure(go.Scatter(x=dd.x_mean, y=dd.mean_shap, mode="lines+markers",
                                   line={"color": d.RED, "width": 2}, customdata=np.c_[dd.n],
                                   hovertemplate="value %{x:.2f}<br>mean SHAP %{y:+.3f}<br>n = %{customdata[0]}<extra></extra>"))
        fig.update_xaxes(title=f"{feat} (decile mean)")
        fig.update_yaxes(title="Mean SHAP (log-odds)")
        d.chart(fig, f"How {feat} moves predicted risk", 330, container=c2)
    st.caption(f"Stability across {stab['n_bootstrap_refits']} bootstrap refits: Spearman rank correlation "
               f"of global importance {stab['spearman_rank_corr_mean']:.2f} on average (minimum "
               f"{stab['spearman_rank_corr_min']:.2f}); {stab['top5_overlap_mean']:.1f} of the top 5 features "
               "recur. SHAP values describe the model, not causes; credit is split arbitrarily among "
               "correlated inputs such as PAY_0, MAX_DELAY and N_MONTHS_DELAYED.")
if src.exists("metrics/logistic_coefficients.csv"):
    with st.expander("Logistic regression coefficients (standardised inputs)"):
        co = src.csv("metrics/logistic_coefficients.csv").head(15)
        d.table(["Feature", "Coefficient", "Odds ratio per SD"],
                [[x.feature, f"{x.coefficient:+.3f}", f"{x.odds_ratio_per_sd:.2f}"] for x in co.itertuples()])

# ----------------------------------------------------------------------------- subgroups
st.header("Subgroup audit", anchor=False)
d.evidence("estimated", "post-hoc")
if d.require(src, ["metrics/studies/subgroups_test.csv"], "The subgroup audit"):
    sg = src.csv("metrics/studies/subgroups_test.csv")
    rows = []
    for x in sg.itertuples():
        auc = "not reported" if np.isnan(x.roc_auc) else f"{x.roc_auc:.3f}<span class='ci'>[{x.roc_auc_ci_low:.3f}, {x.roc_auc_ci_high:.3f}]</span>"
        rows.append([f"{x.attribute}: {x.group}", f"{x.n:,}", d.pct(x.observed_default_rate), d.pct(x.mean_pd),
                     f"{x.pd_minus_observed:+.3f}<span class='ci'>[{x.pd_minus_observed_ci_low:+.3f}, {x.pd_minus_observed_ci_high:+.3f}]</span>",
                     auc])
    d.table(["Group (test split)", "n", "Observed rate", "Mean PD", "PD − observed [95% CI]", "AUC [95% CI]"], rows)
    st.caption("Sensitive attributes are not model inputs; this table only describes how the primary model "
               "performs across groups. Intervals come from 500 group-level bootstrap resamples; groups with "
               "fewer than 30 defaults or non-defaults get no AUC. Differences are descriptive and do not "
               "establish fairness or its absence, and nothing here is a legal or compliance assessment.")
    if src.exists("metrics/studies/demographics_robustness.json"):
        rb = src.json("metrics/studies/demographics_robustness.json")["rows"]
        st.markdown("**Robustness study (validation split only):** refitting the frozen specifications *with* "
                    "the sensitive attributes changes validation AUC by " + "; ".join(
                        f"{r['family']} {r['delta_auc']:+.4f} (95% CI {r['delta_auc_ci_low']:+.4f} to {r['delta_auc_ci_high']:+.4f})"
                        for r in rb) + ". These models are audit instruments only and are never candidates.")
d.footer_src(src)
