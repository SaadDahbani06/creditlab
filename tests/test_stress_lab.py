"""Stress Testing Lab engine and stratified factor sampling."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from creditlab.risk.simulation import factor_draws, simulate_portfolio
from creditlab.risk.stress_lab import (
    StressInputs,
    compare,
    run_lab,
    semi_analytic_point,
    stressed_exposure,
)


@pytest.fixture()
def port():
    rng = np.random.default_rng(7)
    n = 800
    limit = rng.choice([20_000, 50_000, 100_000, 200_000], n).astype(float)
    bal = np.minimum(rng.integers(-1_000, 150_000, n), limit * 1.1)
    return pd.DataFrame({"pd": np.clip(rng.beta(2, 7, n), 0.005, 0.95),
                         "LIMIT_BAL": limit, "BILL_AMT1": bal})


@pytest.mark.parametrize("bad", [
    {"odds_multiplier": 0.0}, {"lgd": 1.5}, {"ccf": -0.1}, {"rho": 0.6}, {"cure_rate": 1.0},
    {"n_sims": 100}, {"n_sims": 60_000}, {"confidence": 0.9}, {"factor_sampling": "sobol"},
    {"seed": -1}, {"lgd": float("nan")},
])
def test_inputs_are_bounded(bad):
    with pytest.raises(ValueError):
        StressInputs(**bad)


def test_stressed_exposure_hand_calc():
    # limit 100, drawn 40 -> undrawn 60; u = 0.5 -> drawn' 70, undrawn' 30; CCF 0.5 -> EAD 85.
    assert stressed_exposure([100.0], [40.0], 0.5, 0.5)[0] == pytest.approx(85.0)
    # Negative balance counts as zero drawn; over-limit balances are kept in full.
    assert stressed_exposure([100.0], [-10.0], 0.0, 0.0)[0] == 0.0
    assert stressed_exposure([100.0], [120.0], 1.0, 0.0)[0] == pytest.approx(120.0)


def test_expected_loss_equals_sum_pd_lgd_ead(port):
    x = StressInputs(n_sims=2_000, rho=0.0)
    r = run_lab(port, x)
    ead = stressed_exposure(port["LIMIT_BAL"], port["BILL_AMT1"], 0.5, 0.0)
    assert r["expected_loss"] == pytest.approx(float(np.sum(port["pd"] * 0.6 * ead)), rel=1e-12)
    assert r["unexpected_loss"] == pytest.approx(r["var"] - r["expected_loss"])
    assert r["es"] >= r["var"]


def test_zero_lgd_and_full_cure_bound(port):
    r = run_lab(port, StressInputs(lgd=0.0, n_sims=1_000))
    assert r["expected_loss"] == 0 and r["var"] == 0 and r["es"] == 0


def test_losses_scale_exactly_with_lgd_under_common_random_numbers(port):
    # Same seed and size: every simulated path scales linearly with LGD, so VaR and ES do too.
    a = run_lab(port, StressInputs(lgd=0.6, n_sims=3_000, rho=0.04))
    b = run_lab(port, StressInputs(lgd=0.3, n_sims=3_000, rho=0.04))
    assert b["var"] == pytest.approx(0.5 * a["var"], rel=1e-12)
    assert b["es"] == pytest.approx(0.5 * a["es"], rel=1e-12)
    c = compare(port, StressInputs(n_sims=3_000), StressInputs(n_sims=3_000, lgd=0.9))
    assert c["pct_change"]["expected_loss"] == pytest.approx(0.5, rel=1e-12)


def test_compare_requires_common_random_numbers(port):
    with pytest.raises(ValueError):
        compare(port, StressInputs(seed=1, n_sims=1_000), StressInputs(seed=2, n_sims=1_000))


def test_extreme_valid_probabilities():
    port = pd.DataFrame({"pd": [0.0, 1.0, 0.5], "LIMIT_BAL": [100.0, 100.0, 100.0],
                         "BILL_AMT1": [100.0, 100.0, 100.0]})
    r = run_lab(port, StressInputs(n_sims=1_000, lgd=1.0, ccf=0.0, rho=0.1))
    # Account 1 always defaults (loss 100), account 0 never, account 2 half the time.
    assert r["expected_loss"] == pytest.approx(150.0)
    assert r["var"] == pytest.approx(200.0)


def test_stratified_draws_cover_each_stratum_once():
    rng = np.random.default_rng(0)
    n = 1_000
    f = factor_draws(rng, n, "stratified")
    u = np.sort(norm.cdf(f))
    # Exactly one draw in each interval [k/n, (k+1)/n).
    np.testing.assert_array_equal(np.floor(u * n).astype(int), np.arange(n))


def test_plain_sampling_reproduces_v1_stream(port):
    p, w = port["pd"].to_numpy(), port["LIMIT_BAL"].to_numpy() * 0.3
    a = simulate_portfolio(p, w, 2_000, rho=0.12, seed=11)
    b = simulate_portfolio(p, w, 2_000, rho=0.12, seed=11, factor_sampling="plain")
    np.testing.assert_array_equal(a.losses, b.losses)


def test_stratified_sampling_preserves_marginal_pd(port):
    p, w = port["pd"].to_numpy(), np.ones(len(port))
    r = simulate_portfolio(p, w, 20_000, rho=0.2, seed=5, factor_sampling="stratified")
    se = np.sqrt(p * (1 - p) / 20_000)
    assert np.max(np.abs(r.account_default_freq - p) / se) < 5.5   # max over 800 accounts
    assert abs(np.mean((r.account_default_freq - p) / se)) < 0.5


def test_segment_losses_add_up_to_total(port):
    p, w = port["pd"].to_numpy(), port["LIMIT_BAL"].to_numpy() * 0.3
    seg = (p > 0.2).astype(int)
    W = np.zeros((len(p), 2))
    W[seg == 0, 0], W[seg == 1, 1] = w[seg == 0], w[seg == 1]
    r = simulate_portfolio(p, w, 1_500, rho=0.04, seed=3, segment_weights=W)
    np.testing.assert_allclose(r.segment_losses.sum(axis=1), r.losses, rtol=1e-12)


def test_semi_analytic_independent_mean_is_exact(port):
    x = StressInputs(rho=0.0)
    r = semi_analytic_point(port, x)
    assert r["mean"] == pytest.approx(r["expected_loss"], rel=1e-12)


def test_monte_carlo_agrees_with_semi_analytic_within_error(port):
    x = StressInputs(rho=0.08, n_sims=20_000, factor_sampling="stratified")
    r = run_lab(port, x)
    # The semi-analytic reference ignores right-tail skew of L|F (small for 800 accounts), so
    # allow 5 Monte Carlo standard errors plus 2% of the value.
    assert abs(r["var"] - r["var_semi_analytic"]) < 5 * r["var_mc_se"] + 0.02 * r["var"]
