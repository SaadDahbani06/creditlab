"""Credit-scoring diagnostics: hand-calculated examples and independent cross-checks."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import logit
from sklearn.metrics import roc_auc_score

from creditlab.models.diagnostics import (
    brier_decomposition,
    calibration_intercept_fixed_slope,
    confusion_at,
    decile_table,
    gains_curve,
    ks_from_distributions,
    ks_statistic,
    wilson_interval,
)


def test_ks_hand_example():
    # Scores sorted: 0.1 (good), 0.35 (bad), 0.4 (good), 0.8 (bad).
    # TPR - FPR is 0.5 at threshold 0.8, 0 at 0.4 and 0.5 at 0.35, so KS = 0.5.
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.4, 0.35, 0.8])
    assert ks_statistic(y, p)["ks"] == pytest.approx(0.5)
    assert ks_from_distributions(y, p) == pytest.approx(0.5)


def test_ks_two_routes_agree_and_is_invariant_to_monotone_transforms():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 3000)
    p = np.clip(0.3 * y + rng.normal(0.35, 0.2, y.size), 0, 1)
    ks = ks_statistic(y, p)["ks"]
    # Two independent computations (ROC curve vs empirical CDFs) give the same value.
    assert ks == pytest.approx(ks_from_distributions(y, p), abs=1e-12)
    # KS is a ranking measure: a strictly increasing transform of the scores leaves it unchanged,
    # exactly as it leaves ROC-AUC unchanged (so calibration cannot change either).
    q = p**3
    assert ks_statistic(y, q)["ks"] == pytest.approx(ks, abs=1e-12)
    assert roc_auc_score(y, q) == pytest.approx(roc_auc_score(y, p), abs=1e-12)


def test_decile_table_totals_and_monotone_perfect_ranking():
    y = np.array([0] * 80 + [1] * 20)
    p = np.r_[np.linspace(0.01, 0.4, 80), np.linspace(0.6, 0.99, 20)]
    t = decile_table(y, p)
    assert t["n"].sum() == 100 and t["defaults"].sum() == 20
    assert t["cum_capture_rate"].iloc[-1] == pytest.approx(1.0)
    # Perfect ranking: the top two deciles hold every default.
    assert t.loc[t["group"] <= 2, "defaults"].sum() == 20
    assert t["lift"].iloc[0] == pytest.approx(1.0 / 0.2)
    assert t["ks_at_group"].max() == pytest.approx(1.0)


def test_gains_curve_endpoints():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 500)
    p = rng.random(500)
    g = gains_curve(y, p)
    assert g["capture_rate"].iloc[0] == 0 and g["capture_rate"].iloc[-1] == pytest.approx(1.0)
    assert (np.diff(g["capture_rate"]) >= -1e-12).all()


def test_fixed_slope_intercept_exact_for_constant_prediction():
    # Constant PD 0.2 against an observed rate of 0.25: the MLE of the intercept is
    # logit(0.25) - logit(0.2) in closed form.
    y = np.array([1] * 25 + [0] * 75)
    p = np.full(100, 0.2)
    assert calibration_intercept_fixed_slope(y, p) == pytest.approx(logit(0.25) - logit(0.2), abs=1e-9)


def test_brier_decomposition_exact_when_bins_are_constant():
    # Two distinct predicted values, so each quantile bin holds one constant prediction and the
    # Murphy identity Brier = reliability - resolution + uncertainty holds exactly.
    y = np.array([0, 0, 0, 1, 0, 1, 1, 1])
    p = np.array([0.2, 0.2, 0.2, 0.2, 0.7, 0.7, 0.7, 0.7])
    d = brier_decomposition(y, p, n_bins=2)
    assert d["binned_residual"] == pytest.approx(0.0, abs=1e-12)


def test_confusion_counts_by_hand():
    y = np.array([1, 0, 1, 0])
    p = np.array([0.9, 0.8, 0.2, 0.1])
    assert confusion_at(y, p, 0.5) == {"tn": 1, "fp": 1, "fn": 1, "tp": 1}


def test_wilson_interval_reference_values():
    # 10 successes in 100 trials: Wilson 95% interval [0.0552, 0.1744] (standard reference).
    lo, hi = wilson_interval(10, 100)
    assert lo == pytest.approx(0.0552, abs=1e-4) and hi == pytest.approx(0.1744, abs=1e-4)
    assert wilson_interval(0, 50)[0] == pytest.approx(0.0, abs=1e-12)


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        ks_statistic([0, 1], [0.5, 1.5])
    with pytest.raises(ValueError):
        ks_statistic([1, 1], [0.2, 0.4])
