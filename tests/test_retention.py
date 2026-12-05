"""Matched-retention policy research: exact tie handling and validation-only cutoffs."""

from __future__ import annotations

import numpy as np
import pytest

from creditlab.decisions.retention import (
    appetite_sensitivity,
    paired_difference,
    retained_default_rate,
)


def test_ties_resolved_as_expectation_over_random_tie_breaks():
    # Scores [1, 1, 1, 2], outcomes [1, 0, 0, 1]; retain half (2 accounts). The boundary group is
    # the three tied accounts with one default: choosing 2 of 3 at random retains 2/3 defaults in
    # expectation, so the expected rate is (2/3) / 2 = 1/3.
    r = retained_default_rate([1, 1, 1, 2], [1, 0, 0, 1], 0.5)
    assert r["defaults"] == pytest.approx(2 / 3)
    assert r["rate"] == pytest.approx(1 / 3)


def test_tie_expectation_matches_brute_force_average():
    rng = np.random.default_rng(4)
    s = rng.integers(0, 4, 60).astype(float)
    y = rng.integers(0, 2, 60)
    q = 0.37
    exact = retained_default_rate(s, y, q)["rate"]
    k = q * 60
    sims = []
    for _ in range(20_000):
        jitter = s + rng.random(60) * 1e-6          # random tie-break
        order = np.argsort(jitter)
        full = int(np.floor(k))
        frac = k - full
        d = y[order[:full]].sum() + frac * y[order[full]]
        sims.append(d / k)
    assert exact == pytest.approx(np.mean(sims), abs=3e-3)


def test_perfect_ranking_retains_no_defaults_until_goods_run_out():
    y = np.array([0] * 70 + [1] * 30)
    score = np.r_[np.zeros(70), np.ones(30)]
    assert retained_default_rate(score, y, 0.7)["rate"] == pytest.approx(0.0)
    assert retained_default_rate(score, y, 1.0)["rate"] == pytest.approx(0.3)


def test_paired_difference_of_identical_rankings_is_zero():
    rng = np.random.default_rng(5)
    s, y = rng.random(400), rng.integers(0, 2, 400)
    d = paired_difference(s, s, y, 0.5, 50, rng)
    assert d["difference"] == 0 and d["ci_low"] == 0 and d["ci_high"] == 0


def test_appetite_cutoff_respects_target_on_validation():
    rng = np.random.default_rng(6)
    pv = rng.beta(2, 6, 4000)
    yv = (rng.random(4000) < pv).astype(int)
    pt = rng.beta(2, 6, 4000)
    yt = (rng.random(4000) < pt).astype(int)
    t = appetite_sensitivity(pv, yv, pt, yt, [0.08, 0.12, 0.16])
    assert (t["validation_bad_rate"] <= t["target_bad_rate"] + 1e-12).all()
    assert t["cutoff"].is_monotonic_increasing
    assert (t["test_ci_low"] <= t["test_bad_rate"]).all() and (t["test_bad_rate"] <= t["test_ci_high"]).all()
