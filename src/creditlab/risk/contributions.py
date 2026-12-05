"""Risk contributions and variance decomposition for the simulated portfolio (HYPOTHETICAL money).

Segment contributions to Expected Shortfall (Euler allocation)
-------------------------------------------------------------
For a portfolio loss L = sum_j G_j split into segments G_j (for example PD bands), the
Expected Shortfall at level a is a weighted average of tail paths. With n equally likely paths,
the tie-correct weights are

    w_i = 1 / (n (1 - a))                          if L_i > VaR_a
    w_i = (#{L <= VaR_a} - n a) / (n (1 - a) m)    if L_i = VaR_a   (m paths tied at VaR_a)
    w_i = 0                                         otherwise,

so ES_a = sum_i w_i L_i (this is the Acerbi-Tasche estimator in ``var_es.py``). Because L_i is the
sum of its segment losses, ES_a = sum_j sum_i w_i G_ij: each segment's contribution
C_j = sum_i w_i G_ij is its expected loss in the tail scenarios, and the contributions add up to
ES_a exactly. This is the Euler (gradient) allocation of ES, which is the coherent allocation
for a positively homogeneous risk measure. VaR contributions are not reported: estimating
E[G_j | L = VaR] from a finite sample is far noisier and is not needed for the questions asked.

Systematic versus idiosyncratic loss variance (one-factor model)
---------------------------------------------------------------
Conditional on the common factor F, defaults are independent with PD_i(F). The law of total
variance gives

    Var L = Var_F( E[L | F] )  +  E_F( Var[L | F] )
          = systematic part     +  idiosyncratic part,

with E[L | F] = sum_i w_i PD_i(F) and Var[L | F] = sum_i w_i^2 PD_i(F) (1 - PD_i(F)).
Both terms are computed by quadrature over F, with no simulation.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from creditlab.risk.var_es import value_at_risk


def tail_weights(losses, alpha: float) -> np.ndarray:
    """Per-path weights whose dot product with the losses equals ES_alpha (tie-correct)."""
    L = np.asarray(losses, dtype=float)
    n = L.size
    v = value_at_risk(L, alpha)
    w = np.zeros(n)
    above = v < L
    at = v == L
    w[above] = 1.0 / (n * (1 - alpha))
    mass_at = (np.count_nonzero(v >= L) - n * alpha) / (n * (1 - alpha))
    if at.any():
        w[at] = mass_at / at.sum()
    return w


def es_contributions(segment_losses, alpha: float) -> dict[str, np.ndarray | float]:
    """Euler ES contributions of segments.

    segment_losses: array (n_sims, k) of per-path segment losses. Returns the contributions
    (k,), their total, the directly computed ES of the total loss and each segment's mean loss.
    """
    G = np.asarray(segment_losses, dtype=float)
    if G.ndim != 2:
        raise ValueError("segment_losses must be (n_sims, k)")
    L = G.sum(axis=1)
    w = tail_weights(L, alpha)
    contrib = w @ G
    v = value_at_risk(L, alpha)
    es_direct = v + np.maximum(L - v, 0.0).sum() / (L.size * (1 - alpha))
    return {"contributions": contrib, "total": float(contrib.sum()), "es_direct": float(es_direct),
            "segment_mean": G.mean(axis=0)}


def segment_weight_matrix(loss_given_default, segments, segment_order=None):
    """Build an (n_accounts, k) matrix W with W[i, j] = w_i if account i is in segment j."""
    w = np.asarray(loss_given_default, dtype=float)
    seg = np.asarray(segments)
    labels = list(segment_order) if segment_order is not None else sorted(set(seg.tolist()))
    W = np.zeros((w.size, len(labels)))
    for j, lab in enumerate(labels):
        W[seg == lab, j] = w[seg == lab]
    return W, labels


def variance_decomposition_one_factor(pd_, loss_given_default, rho: float,
                                      n_grid: int = 2001) -> dict[str, float]:
    """Split Var(L) into systematic and idiosyncratic parts by quadrature over the factor."""
    p = np.asarray(pd_, dtype=float)
    w = np.asarray(loss_given_default, dtype=float)
    if rho == 0:
        idio = float(np.sum(w**2 * p * (1 - p)))
        return {"total_variance": idio, "systematic_variance": 0.0, "idiosyncratic_variance": idio,
                "systematic_share": 0.0, "mean": float(np.sum(w * p))}
    F = np.linspace(-8.0, 8.0, n_grid)
    wF = norm.pdf(F)
    wF /= wF.sum()
    pf = norm.cdf((norm.ppf(p)[None, :] - np.sqrt(rho) * F[:, None]) / np.sqrt(1 - rho))
    m = pf @ w
    v = (pf * (1 - pf)) @ (w**2)
    mean = float(wF @ m)
    systematic = float(wF @ (m - mean) ** 2)
    idio = float(wF @ v)
    total = systematic + idio
    return {"total_variance": total, "systematic_variance": systematic,
            "idiosyncratic_variance": idio, "systematic_share": systematic / total,
            "mean": mean}
