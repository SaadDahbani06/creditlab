"""ES contributions and one-factor variance decomposition: closed forms and exact identities."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import multivariate_normal, norm

from creditlab.risk.contributions import (
    es_contributions,
    segment_weight_matrix,
    tail_weights,
    variance_decomposition_one_factor,
)
from creditlab.risk.var_es import expected_shortfall


def test_tail_weights_reproduce_es_with_ties():
    # Many tied zero losses and ties at the VaR atom.
    L = np.array([0.0] * 900 + [5.0] * 60 + [7.0] * 30 + [9.0] * 10)
    for a in (0.9, 0.95, 0.99):
        w = tail_weights(L, a)
        assert w.min() >= 0
        assert w.sum() == pytest.approx(1.0, abs=1e-12)
        assert w @ L == pytest.approx(expected_shortfall(L, a), rel=1e-12)


def test_es_contributions_add_up_exactly():
    rng = np.random.default_rng(3)
    G = rng.exponential(1.0, size=(5000, 4)) * np.array([1.0, 2.0, 0.5, 3.0])
    c = es_contributions(G, 0.99)
    assert c["total"] == pytest.approx(c["es_direct"], rel=1e-12)
    assert c["total"] == pytest.approx(expected_shortfall(G.sum(axis=1), 0.99), rel=1e-12)


def test_segment_weight_matrix_rows():
    W, labels = segment_weight_matrix([2.0, 3.0, 5.0], ["a", "b", "a"])
    assert labels == ["a", "b"]
    np.testing.assert_array_equal(W, [[2.0, 0.0], [0.0, 3.0], [5.0, 0.0]])


def test_variance_independent_equals_closed_form():
    p = np.array([0.1, 0.2, 0.3])
    w = np.array([10.0, 20.0, 5.0])
    d = variance_decomposition_one_factor(p, w, 0.0)
    assert d["total_variance"] == pytest.approx(np.sum(w**2 * p * (1 - p)))
    assert d["systematic_share"] == 0.0


def test_variance_one_factor_matches_bivariate_normal_closed_form():
    # Homogeneous portfolio: n accounts, PD p, loss w each. With asset correlation rho,
    # P(both default) = Phi_2(t, t; rho), t = Phi^{-1}(p), so
    # Var(L) = w^2 [ n p (1 - p) + n (n - 1) (Phi_2(t, t; rho) - p^2) ].
    n, p, w, rho = 200, 0.15, 3.0, 0.08
    t = norm.ppf(p)
    p2 = multivariate_normal(mean=[0, 0], cov=[[1, rho], [rho, 1]]).cdf([t, t])
    closed = w**2 * (n * p * (1 - p) + n * (n - 1) * (p2 - p**2))
    d = variance_decomposition_one_factor(np.full(n, p), np.full(n, w), rho, n_grid=4001)
    assert d["total_variance"] == pytest.approx(closed, rel=1e-5)
    assert d["mean"] == pytest.approx(n * p * w, rel=1e-9)
    assert 0 < d["systematic_share"] < 1
