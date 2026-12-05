"""Credit-scoring diagnostics for the frozen models: KS, gains and lift, risk deciles, and
calibration measures that complement ``creditlab.models.calibrate``.

These functions describe models that were already selected on validation. Nothing here is used
to choose a model, a calibration method or a threshold.

Definitions (y = 1 means default; p = predicted PD; larger p = riskier):

* KS statistic: the largest vertical gap between the score distributions of defaulters and
  non-defaulters, ``KS = max_t |F_1(t) - F_0(t)| = max_t (TPR(t) - FPR(t))``. It is a pure
  ranking measure, like ROC-AUC, and is unaffected by calibration.
* Gains (cumulative capture): share of all defaults found in the riskiest k% of accounts.
* Lift: default rate in a group divided by the overall default rate.
* Calibration intercept with the slope fixed at 1 (calibration-in-the-large on the logit scale):
  the ``a`` that solves ``sum_i [y_i - expit(a + logit p_i)] = 0``. ``a = 0`` means the mean
  predicted odds match the observed odds. This differs from the intercept of the joint
  ``a + b * logit p`` fit, which is reported separately by ``calibration_intercept_slope``.
* Murphy decomposition of the Brier score over bins:
  ``Brier ≈ reliability - resolution + uncertainty`` (exact only when predictions are constant
  within bins; the binned residual is reported).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit
from sklearn.metrics import confusion_matrix, roc_curve

EPS = 1e-6


def _arrays(y, p) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    if y.shape != p.shape or y.ndim != 1:
        raise ValueError("y and p must be 1-D arrays of equal length")
    if not set(np.unique(y)).issubset({0, 1}):
        raise ValueError("y must be 0/1")
    if not np.all(np.isfinite(p)) or p.min() < 0 or p.max() > 1:
        raise ValueError("p must be finite and in [0, 1]")
    return y, p


def ks_statistic(y, p) -> dict[str, float]:
    """KS statistic and the score at which it is attained."""
    y, p = _arrays(y, p)
    if y.min() == y.max():
        raise ValueError("KS needs both classes")
    fpr, tpr, thr = roc_curve(y, p)
    k = int(np.argmax(tpr - fpr))
    return {"ks": float(tpr[k] - fpr[k]), "ks_threshold": float(thr[k]),
            "tpr_at_ks": float(tpr[k]), "fpr_at_ks": float(fpr[k])}


def ks_from_distributions(y, p) -> float:
    """Independent KS computation from the two empirical CDFs (used as a cross-check)."""
    y, p = _arrays(y, p)
    grid = np.unique(p)
    s1, s0 = np.sort(p[y == 1]), np.sort(p[y == 0])
    f1 = np.searchsorted(s1, grid, side="right") / s1.size
    f0 = np.searchsorted(s0, grid, side="right") / s0.size
    return float(np.max(np.abs(f0 - f1)))


def decile_table(y, p, n_groups: int = 10) -> pd.DataFrame:
    """Performance by risk group. Group 1 holds the riskiest accounts (highest PD).

    Accounts are ranked by PD (descending, stable sort) and cut into ``n_groups`` groups of
    as-equal-as-possible size. Tied PDs at a boundary may fall in adjacent groups; the table is
    still exact for the ranking used.
    """
    y, p = _arrays(y, p)
    n = y.size
    order = np.argsort(-p, kind="stable")
    group = np.empty(n, dtype=int)
    group[order] = np.minimum((np.arange(n) * n_groups) // n, n_groups - 1) + 1
    base = y.mean()
    df = pd.DataFrame({"group": group, "y": y, "p": p})
    g = df.groupby("group")
    t = pd.DataFrame({
        "n": g.size(), "defaults": g["y"].sum(), "observed_default_rate": g["y"].mean(),
        "mean_pd": g["p"].mean(), "min_pd": g["p"].min(), "max_pd": g["p"].max(),
    }).reset_index()
    t["lift"] = t["observed_default_rate"] / base
    t["cum_share_accounts"] = t["n"].cumsum() / n
    t["cum_defaults"] = t["defaults"].cumsum()
    t["cum_capture_rate"] = t["cum_defaults"] / y.sum()
    t["cum_default_rate"] = t["cum_defaults"] / t["n"].cumsum()
    t["cum_lift"] = t["cum_default_rate"] / base
    non_def = (t["n"] - t["defaults"]).cumsum() / (n - y.sum())
    t["ks_at_group"] = t["cum_capture_rate"] - non_def
    t["observed_minus_predicted"] = t["observed_default_rate"] - t["mean_pd"]
    return t


def gains_curve(y, p, n_points: int = 101) -> pd.DataFrame:
    """Cumulative capture of defaults versus share of accounts reviewed (riskiest first)."""
    y, p = _arrays(y, p)
    order = np.argsort(-p, kind="stable")
    cum = np.cumsum(y[order]) / y.sum()
    share = np.arange(1, y.size + 1) / y.size
    pts = np.linspace(0, 1, n_points)
    idx = np.clip(np.ceil(pts * y.size).astype(int) - 1, 0, y.size - 1)
    capture = np.where(pts == 0, 0.0, cum[idx])
    return pd.DataFrame({"share_reviewed": pts, "capture_rate": capture,
                         "random_capture": pts,
                         "lift": np.where(pts > 0, capture / np.maximum(pts, 1e-12), np.nan),
                         "share_check": np.where(pts == 0, 0.0, share[idx])})


def calibration_intercept_fixed_slope(y, p) -> float:
    """Intercept ``a`` of ``logit P(y=1) = a + 1 * logit(p)`` by maximum likelihood."""
    y, p = _arrays(y, p)
    z = logit(np.clip(p, EPS, 1 - EPS))

    def score(a: float) -> float:
        return float(np.sum(y - expit(a + z)))

    return float(brentq(score, -20.0, 20.0))


def brier_decomposition(y, p, n_bins: int = 10) -> dict[str, float]:
    """Murphy decomposition over quantile bins of p."""
    y, p = _arrays(y, p)
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    if edges.size < 2:
        edges = np.array([p.min(), p.max() + 1e-12])
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, edges.size - 2)
    base = y.mean()
    rel = res = 0.0
    for b in range(edges.size - 1):
        m = idx == b
        if not m.any():
            continue
        w = m.mean()
        rel += w * (p[m].mean() - y[m].mean()) ** 2
        res += w * (y[m].mean() - base) ** 2
    unc = base * (1 - base)
    brier = float(np.mean((p - y) ** 2))
    return {"brier": brier, "reliability": float(rel), "resolution": float(res),
            "uncertainty": float(unc), "binned_residual": float(brier - (rel - res + unc))}


def confusion_at(y, p, threshold: float) -> dict[str, int]:
    y, p = _arrays(y, p)
    tn, fp, fn, tp = confusion_matrix(y, (p >= threshold).astype(int), labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def wilson_interval(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion k/n."""
    if n <= 0:
        return (np.nan, np.nan)
    phat = k / n
    denom = 1 + z**2 / n
    centre = (phat + z**2 / (2 * n)) / denom
    half = z * np.sqrt(phat * (1 - phat) / n + z**2 / (4 * n**2)) / denom
    return (float(centre - half), float(centre + half))
