"""v2 protocol and study artifacts (need a completed `creditlab all`)."""

from __future__ import annotations

import pandas as pd
import pytest

from creditlab.utils.config import read_json


@pytest.fixture(scope="module")
def studies(cfg):
    d = cfg.artifacts / "metrics" / "studies"
    if not (d / "index.json").exists():
        pytest.skip("run `creditlab studies`")
    return d


@pytest.mark.needs_artifacts
def test_only_frozen_models_scored_on_test(cfg):
    ev = read_json(cfg.artifacts / "metrics" / "test_evaluation.json")
    sel = read_json(cfg.artifacts / "metrics" / "selection.json")
    frozen = {d["model"] for d in sel["families"].values()} | {"dummy_raw"}
    assert set(ev["test_metrics"]) == frozen
    cols = pd.read_parquet(cfg.artifacts / "predictions" / "test_predictions.parquet").columns
    assert {c for c in cols if c.startswith("p_")} == {f"p_{m}" for m in frozen}
    assert set(pd.read_csv(cfg.artifacts / "metrics" / "test_metrics.csv")["model"]) == frozen


@pytest.mark.needs_artifacts
def test_every_study_is_labelled_post_hoc(studies):
    for f in ("index.json", "split_variability_summary.json", "shap_stability.json",
              "demographics_robustness.json", "retention_meta.json"):
        assert "post-hoc" in read_json(studies / f)["status"]


@pytest.mark.needs_artifacts
def test_diagnostics_consistency(studies, cfg):
    d = pd.read_csv(studies / "diagnostics_summary.csv")
    tm = pd.read_csv(cfg.artifacts / "metrics" / "test_metrics.csv").set_index("model")
    t = d[d["split"] == "test"].set_index("model")
    for m in t.index:
        assert t.loc[m, "roc_auc"] == pytest.approx(tm.loc[m, "roc_auc"], abs=1e-12)
    assert (d["ks"] - d["ks_crosscheck"]).abs().max() < 1e-12
    # Training metrics are in-sample and must be labelled as optimistic.
    assert (d.loc[d["split"] == "train", "evaluation_label"] == "in-sample (optimistic)").all()


@pytest.mark.needs_artifacts
def test_shap_additivity_and_stability(studies):
    s = read_json(studies / "shap_stability.json")
    assert s["additivity_max_abs_error"] < 1e-4
    assert 0 <= s["spearman_rank_corr_min"] <= s["spearman_rank_corr_mean"] <= 1


@pytest.mark.needs_artifacts
def test_subgroup_intervals_contain_point_estimates(studies):
    t = pd.read_csv(studies / "subgroups_test.csv")
    assert (t["pd_minus_observed_ci_low"] <= t["pd_minus_observed"] + 1e-12).all()
    assert (t["pd_minus_observed"] <= t["pd_minus_observed_ci_high"] + 1e-12).all()
    ok = t["roc_auc"].notna()
    assert (t.loc[ok, "roc_auc_ci_low"] <= t.loc[ok, "roc_auc"]).all()


@pytest.mark.needs_artifacts
def test_appetite_targets_met_on_validation(studies):
    a = pd.read_csv(studies / "appetite_sensitivity.csv").dropna(subset=["cutoff"])
    assert (a["validation_bad_rate"] <= a["target_bad_rate"] + 1e-12).all()


@pytest.mark.needs_artifacts
def test_split_variability_shape(studies, cfg):
    t = pd.read_csv(studies / "split_variability.csv")
    assert len(t) == cfg.raw.get("studies", {}).get("n_splits", 30)
    assert t["xgboost_test_auc"].between(0.7, 0.85).all()
