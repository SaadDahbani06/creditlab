"""Matched-retention policy research (HYPOTHETICAL, aggregate, post-hoc).

Question: if a fixed share q of the test cohort is retained (the lowest-risk accounts under some
ranking), what observed default rate results, and how much better is a model ranking than simple
rules at the SAME retention level? Comparing at equal cohort size removes the size effect that
makes money comparisons across policies A-D mostly algebra (docs/INDEPENDENT_REVIEW.md §5.2).

Rankings compared (higher score = riskier; none is fitted on the test split):
  xgboost_pd        primary model PD (frozen, selected on validation)
  logistic_pd       logistic regression PD (frozen)
  repayment_rule    10 * N_MONTHS_DELAYED + MAX_DELAY, then PAY_0  (pre-specified heuristic)
  utilization_rule  UTIL_1, latest statement balance / credit limit  (pre-specified heuristic)
  pay0_limit_rule   PAY_0, then lower LIMIT_BAL is riskier (the transparent two-variable rule
                    used in the independent review)
  random            uniformly random retention (reference distribution, not a competitor)

Ties: many accounts share a heuristic score. Rather than breaking ties arbitrarily, the default
rate is computed as its expectation under uniformly random tie-breaking: the boundary tie group
contributes a fraction of its accounts with that group's default rate. The result is exact and
deterministic.

Risk-appetite sensitivity: for each target bad rate, policy B's cutoff is chosen on VALIDATION
(largest PD cutoff whose retained validation accounts meet the target) and then applied to test.
Validation and test are exchangeable random splits of the same period, and the model is
calibrated to this sample, so the test bad rate is expected to land near the target. That makes
the result a check that calibration transfers between random splits, not evidence of decision
value. Status: post-hoc exploratory analysis (decision D27).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from creditlab.models.diagnostics import wilson_interval

RANKINGS = ["xgboost_pd", "logistic_pd", "repayment_rule", "utilization_rule", "pay0_limit_rule"]
RANKING_LABELS = {
    "xgboost_pd": "XGBoost PD (selected model)",
    "logistic_pd": "Logistic regression PD",
    "repayment_rule": "Repayment-history rule",
    "utilization_rule": "Utilization rule",
    "pay0_limit_rule": "PAY_0 then credit limit",
    "random": "Random retention (reference)",
}


def ranking_scores(df: pd.DataFrame, pd_xgb, pd_logit) -> dict[str, np.ndarray]:
    """Risk scores (higher = riskier) for each ranking. ``df`` needs the engineered features."""
    pay0 = df["PAY_0"].to_numpy(float)
    limit = df["LIMIT_BAL"].to_numpy(float)
    # Lexicographic orders are encoded as one score; the secondary key is scaled into (0, 1).
    lim_rank = (pd.Series(-limit).rank(method="dense").to_numpy() - 1)
    lim_rank = lim_rank / (lim_rank.max() + 1)
    pay_rank = (pd.Series(pay0).rank(method="dense").to_numpy() - 1)
    pay_rank = pay_rank / (pay_rank.max() + 1)
    return {
        "xgboost_pd": np.asarray(pd_xgb, float),
        "logistic_pd": np.asarray(pd_logit, float),
        "repayment_rule": 10 * df["N_MONTHS_DELAYED"].to_numpy(float)
        + df["MAX_DELAY"].to_numpy(float) + pay_rank,
        "utilization_rule": df["UTIL_1"].to_numpy(float),
        "pay0_limit_rule": pay0 + lim_rank,
    }


def retained_default_rate(score, y, q: float) -> dict[str, float]:
    """Expected observed default rate when retaining the lowest-risk share q (random tie-breaks)."""
    score = np.asarray(score, float)
    y = np.asarray(y, int)
    n = y.size
    k = q * n
    if k <= 0:
        return {"retained": 0.0, "defaults": 0.0, "rate": np.nan}
    order = np.argsort(score, kind="stable")
    s, yy = score[order], y[order]
    # Unique score groups in ascending order with their sizes and default counts.
    uniq, start, counts = np.unique(s, return_index=True, return_counts=True)
    group_def = np.add.reduceat(yy, start)
    cum_n = np.cumsum(counts)
    j = int(np.searchsorted(cum_n, k, side="left"))   # boundary group index
    j = min(j, uniq.size - 1)
    full_n = cum_n[j - 1] if j > 0 else 0
    full_def = group_def[:j].sum() if j > 0 else 0
    frac = (k - full_n) / counts[j]
    defaults = full_def + frac * group_def[j]
    return {"retained": float(k), "defaults": float(defaults), "rate": float(defaults / k)}


def retention_curves(scores: dict[str, np.ndarray], y, grid, rng: np.random.Generator,
                     n_random: int = 1000) -> pd.DataFrame:
    """Observed default rate by retention share for every ranking, with Wilson 95% intervals."""
    y = np.asarray(y, int)
    n = y.size
    rows = []
    for name, sc in scores.items():
        for q in grid:
            r = retained_default_rate(sc, y, q)
            k = int(round(r["retained"]))
            lo, hi = wilson_interval(int(round(r["defaults"])), k)
            rows.append({"ranking": name, "retention": q, "n_retained": k,
                         "observed_default_rate": r["rate"], "ci_low": lo, "ci_high": hi})
    for q in grid:
        k = int(round(q * n))
        rates = np.array([y[rng.choice(n, k, replace=False)].mean() for _ in range(n_random)])
        rows.append({"ranking": "random", "retention": q, "n_retained": k,
                     "observed_default_rate": float(rates.mean()),
                     "ci_low": float(np.quantile(rates, 0.025)),
                     "ci_high": float(np.quantile(rates, 0.975))})
    return pd.DataFrame(rows)


def paired_difference(score_a, score_b, y, q: float, reps: int, rng: np.random.Generator) -> dict:
    """Bootstrap CI of rate(a) - rate(b) at retention q (same resampled accounts for both)."""
    y = np.asarray(y, int)
    a, b = np.asarray(score_a, float), np.asarray(score_b, float)
    n = y.size
    point = retained_default_rate(a, y, q)["rate"] - retained_default_rate(b, y, q)["rate"]
    diffs = np.empty(reps)
    for r in range(reps):
        idx = rng.integers(0, n, n)
        diffs[r] = (retained_default_rate(a[idx], y[idx], q)["rate"]
                    - retained_default_rate(b[idx], y[idx], q)["rate"])
    return {"difference": float(point), "ci_low": float(np.quantile(diffs, 0.025)),
            "ci_high": float(np.quantile(diffs, 0.975))}


def appetite_sensitivity(val_pd, val_y, test_pd, test_y, targets, grid_size: int = 199) -> pd.DataFrame:
    """Choose B's cutoff on validation for each target bad rate; report the test outcome."""
    val_pd, val_y = np.asarray(val_pd, float), np.asarray(val_y, int)
    test_pd, test_y = np.asarray(test_pd, float), np.asarray(test_y, int)
    qs = np.linspace(0.01, 0.99, grid_size)
    grid = np.unique(np.r_[np.quantile(val_pd, qs), 1.0 + 1e-12])
    val_bad = np.array([val_y[val_pd < t].mean() if np.any(val_pd < t) else np.nan for t in grid])
    rows = []
    for target in targets:
        ok = np.where(val_bad <= target)[0]
        if ok.size == 0:
            rows.append({"target_bad_rate": target, "cutoff": np.nan})
            continue
        t = float(grid[ok.max()])
        m = test_pd < t
        k, d = int(m.sum()), int(test_y[m].sum())
        lo, hi = wilson_interval(d, k)
        rows.append({
            "target_bad_rate": target, "cutoff": t,
            "validation_retention": float(np.mean(val_pd < t)),
            "validation_bad_rate": float(val_bad[ok.max()]),
            "test_retention": float(m.mean()), "test_n_retained": k, "test_defaults": d,
            "test_bad_rate": d / k if k else np.nan, "test_ci_low": lo, "test_ci_high": hi,
            "test_mean_pd_retained": float(test_pd[m].mean()) if k else np.nan,
        })
    return pd.DataFrame(rows)
