"""`studies` stage: validation studies added in v2 (post-hoc, exploratory; decision D27).

Every study here describes models that were already frozen on validation, or measures the
variability of the published protocol. None of them selects a model, calibration, threshold or
policy, and none is an independent validation: no new data exists for this project.

Studies (outputs in artifacts/metrics/studies/):
  1. diagnostics      KS, gains/lift, risk deciles, Brier decomposition, slope-fixed calibration
                      intercept and confusion matrices for the frozen models on train (in-sample,
                      optimistic), validation and test.
  2. subgroups        primary-model AUC, Brier and calibration-in-the-large by sensitive group on
                      test, with group-stratified bootstrap 95% CIs and sample sizes.
  3. demographics     robustness: the frozen specifications refitted WITH sensitive predictors,
                      compared on VALIDATION only. Research audit, never a candidate model.
  4. split_variability  the frozen specifications refitted on re-randomised 60/20/20 splits.
                      Measures split-to-split variability, which the test bootstrap CI ignores.
  5. explanations     exact TreeSHAP (XGBoost ``pred_contribs``) on validation, dependence
                      summaries, and rank stability of global importance across bootstrap refits.
  6. retention        matched-retention policy research and risk-appetite sensitivity
                      (``creditlab.decisions.retention``).
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import xgboost as xgb
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from creditlab.data.preprocess import TARGET, load_processed, load_split, model_input_columns
from creditlab.decisions.retention import (
    RANKINGS,
    appetite_sensitivity,
    paired_difference,
    ranking_scores,
    retention_curves,
)
from creditlab.models.audit import group_labels
from creditlab.models.diagnostics import (
    brier_decomposition,
    calibration_intercept_fixed_slope,
    confusion_at,
    decile_table,
    gains_curve,
    ks_from_distributions,
    ks_statistic,
)
from creditlab.models.evaluate import probability_metrics
from creditlab.models.train import load_model
from creditlab.models.tune import logistic_pipeline, xgboost_pipeline
from creditlab.utils.config import Config, read_json, update_manifest, write_json
from creditlab.utils.logging import get_logger

log = get_logger(__name__)
STATUS = ("post-hoc exploratory (decision D27): describes frozen models or protocol variability; "
          "selects nothing; the test split was already inspected in v1 and is not independent")
SENSITIVE = ["SEX", "AGE", "MARRIAGE", "EDUCATION"]


def _frozen(cfg: Config) -> tuple[dict, str, str]:
    sel = read_json(cfg.artifacts / "metrics" / "selection.json")
    return sel, sel["families"]["xgboost"]["model"], sel["families"]["logistic"]["model"]


def _params(cfg: Config, model: str) -> dict:
    meta = read_json(cfg.artifacts / "models" / "training_metadata.json")
    return meta["models"][model.replace("_sigmoid", "_raw").replace("_isotonic", "_raw")]["params"]


def _preds(cfg: Config, split: str) -> pd.DataFrame:
    return pd.read_parquet(cfg.artifacts / "predictions" / f"{split}_predictions.parquet")


# ----------------------------------------------------------------------------- 1. diagnostics
def diagnostics(cfg: Config, out) -> dict:
    sel, xg, lg = _frozen(cfg)
    feats = model_input_columns(cfg)
    train = load_split(cfg, "train")
    frames = {
        "train": (train[TARGET].to_numpy(int),
                  {m: load_model(cfg, m).predict_proba(train[feats])[:, 1] for m in (xg, lg)}),
    }
    for split in ("validation", "test"):
        p = _preds(cfg, split)
        frames[split] = (p["y"].to_numpy(int), {m: p[f"p_{m}"].to_numpy() for m in (xg, lg)})
    thresholds = {sel["families"][f]["model"]: sel["families"][f]["threshold_max_f1"]
                  for f in ("xgboost", "logistic")}
    summary, deciles, gains = [], [], []
    for split, (y, preds) in frames.items():
        for m, p in preds.items():
            ks = ks_statistic(y, p)
            pm = probability_metrics(y, p)
            bd = brier_decomposition(y, p)
            summary.append({
                "split": split, "model": m,
                "evaluation_label": {"train": "in-sample (optimistic)", "validation":
                                     "selection split", "test": "historical test split (inspected)"}[split],
                "n": int(y.size), "defaults": int(y.sum()), **pm,
                "ks": ks["ks"], "ks_threshold": ks["ks_threshold"],
                "ks_crosscheck": ks_from_distributions(y, p),
                "calibration_intercept_slope_fixed": calibration_intercept_fixed_slope(y, p),
                "brier_reliability": bd["reliability"], "brier_resolution": bd["resolution"],
                "brier_uncertainty": bd["uncertainty"],
                "threshold_validation_max_f1": thresholds[m],
                **{f"cm_{k}": v for k, v in confusion_at(y, p, thresholds[m]).items()},
            })
            d = decile_table(y, p)
            d.insert(0, "model", m)
            d.insert(0, "split", split)
            deciles.append(d)
            g = gains_curve(y, p)
            g.insert(0, "model", m)
            g.insert(0, "split", split)
            gains.append(g)
    pd.DataFrame(summary).to_csv(out / "diagnostics_summary.csv", index=False)
    pd.concat(deciles).to_csv(out / "deciles.csv", index=False)
    pd.concat(gains).to_csv(out / "gains.csv", index=False)
    return {"rows": len(summary)}


def _downsample(x: np.ndarray, y: np.ndarray, k: int = 250) -> tuple[np.ndarray, np.ndarray]:
    idx = np.unique(np.r_[np.linspace(0, x.size - 1, k).astype(int), x.size - 1])
    return x[idx], y[idx]


def curves(cfg: Config, out) -> None:
    """ROC and precision-recall curve points (aggregate, down-sampled) for the site and API."""
    from sklearn.metrics import precision_recall_curve, roc_curve

    sel, xg, lg = _frozen(cfg)
    rows = []
    for split in ("validation", "test"):
        p = _preds(cfg, split)
        y = p["y"].to_numpy(int)
        for m in (xg, lg, "dummy_raw"):
            fpr, tpr, _ = roc_curve(y, p[f"p_{m}"])
            a, b = _downsample(fpr, tpr)
            rows += [{"split": split, "model": m, "curve": "roc", "x": u, "y": v} for u, v in zip(a, b, strict=True)]
            if m != "dummy_raw":
                prec, rec, _ = precision_recall_curve(y, p[f"p_{m}"])
                a, b = _downsample(rec[::-1], prec[::-1])
                rows += [{"split": split, "model": m, "curve": "pr", "x": u, "y": v} for u, v in zip(a, b, strict=True)]
    pd.DataFrame(rows).to_csv(out / "curves.csv", index=False)


def portfolio(cfg: Config, out) -> None:
    """Aggregate cube of the 6,000-account test portfolio for the site's cohort filters.

    Cells are (PD band x September status x utilization band x credit-limit band) with counts,
    observed defaults, PD sums and HYPOTHETICAL base-case EAD and EL. No account-level rows.
    """
    sel, xg, _ = _frozen(cfg)
    test = load_split(cfg, "test")
    acc = pd.read_parquet(cfg.artifacts / "metrics" / "risk" / "account_expected_loss.parquet")
    df = test.merge(acc, on="ID", how="inner", validate="one_to_one")
    bands = cfg["risk"]["risk_bands"]
    df["pd_band"] = pd.cut(df["pd"], bands, right=False, include_lowest=True).astype(str)
    df["sep_status"] = np.select([df["PAY_0"] <= -1, df["PAY_0"] == 0, df["PAY_0"] == 1, df["PAY_0"] >= 2],
                                 ["paid duly / no use (-2, -1)", "code 0 (revolving)", "1 month late",
                                  "2+ months late"], "other")
    df["utilization_band"] = pd.cut(df["UTIL_1"], [-np.inf, 0, 0.1, 0.5, 0.9, 1.0, np.inf], right=False,
                                    labels=["< 0", "0-10%", "10-50%", "50-90%", "90-100%", "> 100%"]).astype(str)
    df["limit_band"] = pd.cut(df["LIMIT_BAL"], [0, 50_000, 150_000, 300_000, np.inf], right=False,
                              labels=["< 50k", "50k-150k", "150k-300k", ">= 300k"]).astype(str)
    keys = ["pd_band", "sep_status", "utilization_band", "limit_band"]
    # Exposure components: EAD = drawn + CCF x undrawn, so EL = LGD (1 - cure) (sum PD x drawn +
    # CCF x sum PD x undrawn) is linear in the assumptions and can be recomputed from these sums.
    df["drawn"] = np.maximum(df["BILL_AMT1"].astype(float), 0.0)
    df["undrawn"] = np.maximum(df["LIMIT_BAL"].astype(float) - df["drawn"], 0.0)
    df["pd_drawn"], df["pd_undrawn"], df["pd_ead"] = df["pd"] * df["drawn"], df["pd"] * df["undrawn"], df["pd"] * df["ead"]
    cube = df.groupby(keys, observed=True).agg(
        accounts=("ID", "size"), observed_defaults=("DEFAULT_NEXT_MONTH", "sum"), pd_sum=("pd", "sum"),
        ead_ntd=("ead", "sum"), expected_loss_ntd=("el", "sum"), limit_ntd=("LIMIT_BAL", "sum"),
        drawn_ntd=("drawn", "sum"), undrawn_ntd=("undrawn", "sum"), pd_drawn_sum=("pd_drawn", "sum"),
        pd_undrawn_sum=("pd_undrawn", "sum"), pd_ead_sum=("pd_ead", "sum")).reset_index()
    cube.to_csv(out / "portfolio_cube.csv", index=False)
    dist = []
    for col, edges in (("UTIL_1", np.linspace(-0.2, 1.4, 33)), ("pd", np.linspace(0, 1, 41)),
                       ("ead", np.linspace(0, float(np.quantile(df["ead"], 0.99)), 31))):
        for flag in (0, 1):
            h, e = np.histogram(np.clip(df.loc[df["DEFAULT_NEXT_MONTH"] == flag, col], edges[0], edges[-1]), edges)
            dist += [{"variable": col, "observed_default": flag, "bin_low": e[i], "bin_high": e[i + 1],
                      "count": int(h[i])} for i in range(len(h))]
    pd.DataFrame(dist).to_csv(out / "portfolio_distributions.csv", index=False)


# ----------------------------------------------------------------------------- 2. subgroups
def subgroups(cfg: Config, out, reps: int = 500) -> pd.DataFrame:
    sel, xg, _ = _frozen(cfg)
    test = load_split(cfg, "test")
    p = _preds(cfg, "test").set_index("ID").loc[test["ID"], f"p_{xg}"].to_numpy()
    y = test[TARGET].to_numpy(int)
    rng = cfg.rng("subgroup_bootstrap")
    rows = []
    for attr, lab in group_labels(test).items():
        for g in sorted(lab.unique()):
            m = (lab == g).to_numpy()
            yy, pp = y[m], p[m]
            n, d = int(m.sum()), int(yy.sum())
            ok = d >= 30 and n - d >= 30
            boot_auc, boot_cal, boot_brier = [], [], []
            for _ in range(reps):
                idx = rng.integers(0, n, n)
                yb, pb = yy[idx], pp[idx]
                boot_cal.append(pb.mean() - yb.mean())
                boot_brier.append(np.mean((pb - yb) ** 2))
                if ok and yb.min() != yb.max():
                    boot_auc.append(roc_auc_score(yb, pb))
            q = lambda a, lo: float(np.quantile(a, lo)) if len(a) else np.nan  # noqa: E731
            rows.append({
                "attribute": attr, "group": g, "n": n, "defaults": d,
                "observed_default_rate": float(yy.mean()), "mean_pd": float(pp.mean()),
                "pd_minus_observed": float(pp.mean() - yy.mean()),
                "pd_minus_observed_ci_low": q(boot_cal, 0.025), "pd_minus_observed_ci_high": q(boot_cal, 0.975),
                "brier": float(np.mean((pp - yy) ** 2)),
                "brier_ci_low": q(boot_brier, 0.025), "brier_ci_high": q(boot_brier, 0.975),
                "roc_auc": float(roc_auc_score(yy, pp)) if ok else np.nan,
                "roc_auc_ci_low": q(boot_auc, 0.025) if ok else np.nan,
                "roc_auc_ci_high": q(boot_auc, 0.975) if ok else np.nan,
                "small_sample": not ok or n < 500,
            })
    t = pd.DataFrame(rows)
    t.to_csv(out / "subgroups_test.csv", index=False)
    return t


# ----------------------------------------------------------------------------- 3. demographics
def _logistic_with_demo(cfg: Config, params: dict) -> Pipeline:
    base = logistic_pipeline(cfg, **params)
    prep = base.named_steps["prep"]
    cols = prep.named_steps["columns"]
    transformers = [*cols.transformers,
                    ("demo_cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False,
                                               min_frequency=20), ["SEX", "MARRIAGE", "EDUCATION"]),
                    ("demo_age", StandardScaler(), ["AGE"])]
    new_cols = ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=True)
    prep.steps[-1] = ("columns", new_cols)
    return base


def _xgb_with_demo(cfg: Config, params: dict) -> Pipeline:
    base = xgboost_pipeline(cfg, **params)
    prep = base.named_steps["prep"]
    keep = prep.named_steps["columns"].transformers[0][2]
    prep.steps[-1] = ("columns", ColumnTransformer([("keep", "passthrough", [*keep, *SENSITIVE])],
                                                   remainder="drop", verbose_feature_names_out=False))
    return base


def demographics(cfg: Config, out, reps: int = 1000) -> pd.DataFrame:
    sel, xg, lg = _frozen(cfg)
    feats = model_input_columns(cfg)
    train, val = load_split(cfg, "train"), load_split(cfg, "validation")
    yv = val[TARGET].to_numpy(int)
    pv = _preds(cfg, "validation").set_index("ID").loc[val["ID"]]
    rows, rng = [], cfg.rng("demographics_bootstrap")
    for fam, model, builder in (("xgboost", xg, _xgb_with_demo), ("logistic", lg, _logistic_with_demo)):
        pipe = builder(cfg, _params(cfg, model)).fit(train[[*feats, *SENSITIVE]], train[TARGET])
        p_demo = pipe.predict_proba(val[[*feats, *SENSITIVE]])[:, 1]
        p_base = pv[f"p_{model}"].to_numpy()
        n = yv.size
        d_auc, d_ll = [], []
        for _ in range(reps):
            idx = rng.integers(0, n, n)
            yb = yv[idx]
            d_auc.append(roc_auc_score(yb, p_demo[idx]) - roc_auc_score(yb, p_base[idx]))
            d_ll.append(log_loss(yb, p_demo[idx], labels=[0, 1]) - log_loss(yb, p_base[idx], labels=[0, 1]))
        labels = group_labels(val)
        gap = {}
        for attr in ("SEX", "AGE_BAND"):
            for g in sorted(labels[attr].unique()):
                m = (labels[attr] == g).to_numpy()
                gap[f"{attr}={g}"] = {"base_pd_minus_obs": float(p_base[m].mean() - yv[m].mean()),
                                      "demo_pd_minus_obs": float(p_demo[m].mean() - yv[m].mean())}
        rows.append({
            "family": fam, "split": "validation",
            "auc_without_demographics": roc_auc_score(yv, p_base),
            "auc_with_demographics": roc_auc_score(yv, p_demo),
            "delta_auc": roc_auc_score(yv, p_demo) - roc_auc_score(yv, p_base),
            "delta_auc_ci_low": float(np.quantile(d_auc, 0.025)), "delta_auc_ci_high": float(np.quantile(d_auc, 0.975)),
            "log_loss_without": log_loss(yv, p_base), "log_loss_with": log_loss(yv, p_demo),
            "delta_log_loss_ci_low": float(np.quantile(d_ll, 0.025)), "delta_log_loss_ci_high": float(np.quantile(d_ll, 0.975)),
            "mean_abs_pd_change": float(np.mean(np.abs(p_demo - p_base))),
            "group_calibration": gap,
        })
    write_json(out / "demographics_robustness.json", {"status": STATUS, "use": "research audit only; "
               "never a candidate model, never used for any decision", "rows": rows})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- 4. split variability
def _one_split(cfg: Config, df: pd.DataFrame, seed: int, params: dict[str, dict],
               target_bad_rate: float) -> dict:
    feats = model_input_columns(cfg)
    y = df[TARGET]
    rest, test = train_test_split(df.index, test_size=0.2, stratify=y, random_state=seed)
    tr, va = train_test_split(rest, test_size=0.25, stratify=y.loc[rest], random_state=seed + 1)
    rec = {"seed": seed}
    preds = {}
    for fam, builder in (("xgboost", xgboost_pipeline), ("logistic", logistic_pipeline)):
        pipe = builder(cfg, **params[fam]).fit(df.loc[tr, feats], y.loc[tr])
        pt, pv = pipe.predict_proba(df.loc[test, feats])[:, 1], pipe.predict_proba(df.loc[va, feats])[:, 1]
        preds[fam] = (pv, pt)
        yt = y.loc[test].to_numpy()
        rec[f"{fam}_test_auc"] = roc_auc_score(yt, pt)
        rec[f"{fam}_test_log_loss"] = log_loss(yt, pt)
        rec[f"{fam}_test_brier"] = brier_score_loss(yt, pt)
    rec["delta_auc"] = rec["xgboost_test_auc"] - rec["logistic_test_auc"]
    rec["delta_log_loss"] = rec["xgboost_test_log_loss"] - rec["logistic_test_log_loss"]
    t = appetite_sensitivity(preds["xgboost"][0], y.loc[va].to_numpy(), preds["xgboost"][1],
                             y.loc[test].to_numpy(), [target_bad_rate]).iloc[0]
    rec["policy_b_test_bad_rate"] = float(t.get("test_bad_rate", np.nan))
    rec["policy_b_test_retention"] = float(t.get("test_retention", np.nan))
    return rec


def split_variability(cfg: Config, out) -> pd.DataFrame:
    scfg = cfg.raw.get("studies", {})
    n_splits = int(scfg.get("n_splits", 30))
    sel, xg, lg = _frozen(cfg)
    params = {"xgboost": _params(cfg, xg), "logistic": _params(cfg, lg)}
    df = load_processed(cfg)
    seeds = [cfg.sub_seed(f"split_variability_{k}") for k in range(n_splits)]
    rows = Parallel(n_jobs=int(scfg.get("n_jobs", 4)))(
        delayed(_one_split)(cfg, df, s, params, cfg["policy"]["b_target_bad_rate"]) for s in seeds)
    t = pd.DataFrame(rows)
    t.to_csv(out / "split_variability.csv", index=False)
    summ = {c: {"mean": float(t[c].mean()), "sd": float(t[c].std(ddof=1)), "min": float(t[c].min()),
                "max": float(t[c].max())} for c in t.columns if c != "seed"}
    summ["delta_auc_positive_share"] = float((t["delta_auc"] > 0).mean())
    write_json(out / "split_variability_summary.json", {"status": STATUS, "n_splits": n_splits,
               "note": "hyperparameters fixed at the frozen values; variability analysis, not "
                       "independent validation", "summary": summ})
    return t


# ----------------------------------------------------------------------------- 5. explanations
def _shap(pipe: Pipeline, X: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    Xt = pipe.named_steps["prep"].transform(X)
    booster = pipe.named_steps["clf"].get_booster()
    contrib = booster.predict(xgb.DMatrix(Xt), pred_contribs=True)
    return contrib, list(Xt.columns)


def explanations(cfg: Config, out) -> dict:
    sel, xg, _ = _frozen(cfg)
    feats = model_input_columns(cfg)
    val, train = load_split(cfg, "validation"), load_split(cfg, "train")
    pipe = load_model(cfg, xg)
    if not hasattr(pipe, "named_steps"):  # calibrated wrapper: explain the refitted base pipeline
        pipe = pipe.calibrated_classifiers_[0].estimator
    contrib, names = _shap(pipe, val[feats])
    phi, bias = contrib[:, :-1], contrib[:, -1]
    # Check: SHAP values plus bias reproduce the model margin (log-odds) exactly.
    Xt = pipe.named_steps["prep"].transform(val[feats])
    margin = pipe.named_steps["clf"].get_booster().predict(xgb.DMatrix(Xt), output_margin=True)
    additivity_error = float(np.max(np.abs(phi.sum(axis=1) + bias - margin)))
    imp = pd.DataFrame({"feature": names, "mean_abs_shap": np.abs(phi).mean(axis=0),
                        "mean_shap": phi.mean(axis=0)}).sort_values("mean_abs_shap", ascending=False)
    imp.to_csv(out / "shap_importance_validation.csv", index=False)
    dep = []
    for f in imp["feature"].head(6):
        j = names.index(f)
        x = Xt[f].to_numpy(float)
        q = np.unique(np.quantile(x, np.linspace(0, 1, 11)))
        b = np.clip(np.searchsorted(q, x, side="right") - 1, 0, max(q.size - 2, 0))
        for k in np.unique(b):
            m = b == k
            dep.append({"feature": f, "bin": int(k), "x_mean": float(x[m].mean()),
                        "x_low": float(x[m].min()), "x_high": float(x[m].max()), "n": int(m.sum()),
                        "mean_shap": float(phi[m, j].mean())})
    pd.DataFrame(dep).to_csv(out / "shap_dependence_validation.csv", index=False)

    # Stability: global importance from bootstrap refits with the frozen hyperparameters.
    n_boot = int(cfg.raw.get("studies", {}).get("shap_bootstrap", 10))
    rng = cfg.rng("shap_stability")
    params = _params(cfg, xg)
    ref = imp.set_index("feature")["mean_abs_shap"]
    corrs, top5 = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, len(train), len(train))
        bp = xgboost_pipeline(cfg, **params).fit(train.iloc[idx][feats], train.iloc[idx][TARGET])
        c, nm = _shap(bp, val[feats])
        s = pd.Series(np.abs(c[:, :-1]).mean(axis=0), index=nm).reindex(ref.index)
        corrs.append(spearmanr(ref.to_numpy(), s.to_numpy()).statistic)
        top5.append(len(set(ref.index[:5]) & set(s.sort_values(ascending=False).index[:5])))
    res = {"status": STATUS, "split": "validation", "model": xg, "additivity_max_abs_error": additivity_error,
           "n_bootstrap_refits": n_boot, "spearman_rank_corr_mean": float(np.mean(corrs)),
           "spearman_rank_corr_min": float(np.min(corrs)), "top5_overlap_mean": float(np.mean(top5)),
           "top5_reference": ref.index[:5].tolist(),
           "note": "SHAP values describe the model's use of correlated inputs; they are not causal "
                   "effects, and credit is split arbitrarily among highly correlated features."}
    write_json(out / "shap_stability.json", res)
    return res


# ----------------------------------------------------------------------------- 6. retention
def retention(cfg: Config, out) -> dict:
    sel, xg, lg = _frozen(cfg)
    test, val = load_split(cfg, "test"), load_split(cfg, "validation")
    pt = _preds(cfg, "test").set_index("ID").loc[test["ID"]]
    pv = _preds(cfg, "validation").set_index("ID").loc[val["ID"]]
    y = test[TARGET].to_numpy(int)
    scores = ranking_scores(test, pt[f"p_{xg}"].to_numpy(), pt[f"p_{lg}"].to_numpy())
    grid = [round(q, 2) for q in np.arange(0.1, 1.0001, 0.05)]
    curves = retention_curves(scores, y, grid, cfg.rng("retention_random"))
    curves.to_csv(out / "retention_curves.csv", index=False)
    b_share = float(read_json(cfg.artifacts / "metrics" / "policy" /
                              "policy_threshold_selection.json")["validation_share_retained"])
    rng = cfg.rng("retention_paired")
    pairs = []
    for q in sorted({0.3, 0.5, round(b_share, 3), 0.7}):
        for other in [r for r in RANKINGS if r != "xgboost_pd"]:
            d = paired_difference(scores["xgboost_pd"], scores[other], y, q, 500, rng)
            pairs.append({"retention": q, "comparison": f"xgboost_pd - {other}", **d})
    pd.DataFrame(pairs).to_csv(out / "retention_paired_differences.csv", index=False)
    targets = cfg.raw.get("studies", {}).get("appetite_targets", [0.06, 0.08, 0.10, 0.12, 0.14])
    app = []
    for _fam, model in (("xgboost", xg), ("logistic", lg)):
        a = appetite_sensitivity(pv[f"p_{model}"].to_numpy(), val[TARGET].to_numpy(int),
                                 pt[f"p_{model}"].to_numpy(), y, targets,
                                 cfg["policy"]["pd_threshold_grid_size"])
        a.insert(0, "model", model)
        app.append(a)
    pd.concat(app).to_csv(out / "appetite_sensitivity.csv", index=False)
    write_json(out / "retention_meta.json", {
        "status": STATUS, "policy_b_validation_share": b_share,
        "rankings": {k: v for k, v in __import__("creditlab.decisions.retention",
                     fromlist=["RANKING_LABELS"]).RANKING_LABELS.items()},
        "exchangeability_note": "Policy B's cutoff targets an observed validation bad rate. Validation "
            "and test are random splits of the same period and the model is calibrated to this "
            "sample, so the test bad rate is expected to be close to the target. This confirms that "
            "calibration transfers between exchangeable splits; it is not evidence of decision value."})
    return {"rows": len(curves)}


# ----------------------------------------------------------------------------- run
def run_studies(cfg: Config) -> dict:
    out = cfg.artifact_dir("metrics") / "studies"
    out.mkdir(parents=True, exist_ok=True)
    timings = {}
    for name, fn in (("diagnostics", diagnostics), ("curves", curves), ("portfolio", portfolio),
                     ("subgroups", subgroups),
                     ("demographics", demographics), ("retention", retention),
                     ("explanations", explanations), ("split_variability", split_variability)):
        t0 = time.perf_counter()
        fn(cfg, out)
        timings[name] = round(time.perf_counter() - t0, 1)
        log.info("study %-18s done in %.1fs", name, timings[name])
    write_json(out / "index.json", {"status": STATUS, "timings_seconds": timings})
    update_manifest(cfg, "studies", {"timings_seconds": timings})
    return timings
