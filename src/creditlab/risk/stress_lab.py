"""Stress Testing Lab engine and the `stresslab` stage (all money HYPOTHETICAL).

One function, ``run_lab``, turns a bounded set of scenario inputs into portfolio risk measures for
the 6,000-account test portfolio (out-of-sample PDs of the primary model). The site and the API
both call it; neither re-implements any formula.

Scenario inputs (validated in ``StressInputs``):
  odds_multiplier       m: PD' = m PD / (1 - PD + m PD)  (logit shift by log m; keeps PD in [0, 1])
  lgd                   loss given default (HYPOTHETICAL; not observed in the data)
  ccf                   credit conversion factor: share of the undrawn limit drawn by default
  drawn_increase        utilization stress: drawn' = drawn + u * undrawn before default
  cure_rate             share of missed-payment events assumed to cure with no loss; the
                        effective loss per event is LGD * (1 - cure) * EAD (a labelled,
                        deterministic roll-to-loss assumption; docs/INDEPENDENT_REVIEW.md weakness 1)
  rho                   one-factor asset correlation (unestimated; Basel QRRE uses 0.04)
  confidence            VaR/ES level
  n_sims, seed          Monte Carlo size and seed; bounded so a request cannot exhaust memory
  factor_sampling       "stratified" (default) or "plain" draws of the common factor

Outputs: analytical EL, Monte Carlo mean, SD, VaR, ES, unexpected loss (VaR - EL), Monte Carlo
standard errors, a semi-analytic one-factor reference for VaR/ES (no simulation noise), and
Euler ES contributions by PD band. Baseline and scenario use common random numbers, so their
difference reflects the assumptions rather than sampling noise.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from creditlab.risk.contributions import (
    es_contributions,
    segment_weight_matrix,
    variance_decomposition_one_factor,
)
from creditlab.risk.simulation import one_factor_loss_quantiles, simulate_portfolio
from creditlab.risk.stress import load_portfolio, stress_pd
from creditlab.risk.var_es import batch_standard_error, expected_shortfall, value_at_risk
from creditlab.utils.config import Config, update_manifest, write_json
from creditlab.utils.logging import get_logger

log = get_logger(__name__)

BOUNDS = {
    "odds_multiplier": (0.25, 5.0), "lgd": (0.0, 1.0), "ccf": (0.0, 1.0),
    "drawn_increase": (0.0, 1.0), "cure_rate": (0.0, 0.95), "rho": (0.0, 0.5),
    "n_sims": (1_000, 50_000), "seed": (0, 2**32 - 1),
}
CONFIDENCE_LEVELS = (0.95, 0.975, 0.99, 0.995)
STATUS = "HYPOTHETICAL: LGD, EAD, CCF, cure and correlation are assumptions, not estimates"


@dataclass(frozen=True)
class StressInputs:
    odds_multiplier: float = 1.0
    lgd: float = 0.60
    ccf: float = 0.50
    drawn_increase: float = 0.0
    cure_rate: float = 0.0
    rho: float = 0.04
    confidence: float = 0.99
    n_sims: int = 20_000
    seed: int = 20051001
    factor_sampling: str = "stratified"

    def __post_init__(self) -> None:
        for name, (lo, hi) in BOUNDS.items():
            v = getattr(self, name)
            if not np.isfinite(v) or not lo <= v <= hi:
                raise ValueError(f"{name}={v} outside [{lo}, {hi}]")
        if self.confidence not in CONFIDENCE_LEVELS:
            raise ValueError(f"confidence must be one of {CONFIDENCE_LEVELS}")
        if self.factor_sampling not in ("plain", "stratified"):
            raise ValueError("factor_sampling must be 'plain' or 'stratified'")
        if int(self.n_sims) != self.n_sims or int(self.seed) != self.seed:
            raise ValueError("n_sims and seed must be integers")


def stressed_exposure(limit, balance, ccf: float, drawn_increase: float) -> np.ndarray:
    """EAD = drawn' + CCF * undrawn', with drawn' = drawn + u * undrawn (utilization stress)."""
    limit = np.asarray(limit, float)
    drawn = np.maximum(np.asarray(balance, float), 0.0)
    undrawn = np.maximum(limit - drawn, 0.0)
    drawn2 = drawn + drawn_increase * undrawn
    undrawn2 = np.maximum(limit - drawn2, 0.0)
    return drawn2 + ccf * undrawn2


def band_labels(pd_, bands) -> np.ndarray:
    idx = np.clip(np.searchsorted(bands, pd_, side="right"), 1, len(bands) - 1)
    return idx.astype(int)


def run_lab(port: pd.DataFrame, x: StressInputs, bands=None, keep_losses: bool = False) -> dict:
    """Risk measures for one scenario. ``port`` comes from ``creditlab.risk.stress.load_portfolio``."""
    t0 = time.perf_counter()
    p = stress_pd(port["pd"].to_numpy(), x.odds_multiplier)
    ead = stressed_exposure(port["LIMIT_BAL"], port["BILL_AMT1"], x.ccf, x.drawn_increase)
    w = x.lgd * (1.0 - x.cure_rate) * ead
    W = labels = seg = None
    if bands is not None:
        seg = band_labels(port["pd"].to_numpy(), bands)
        W, labels = segment_weight_matrix(w, seg, range(1, len(bands)))
    res = simulate_portfolio(p, w, n_sims=int(x.n_sims), rho=x.rho, seed=int(x.seed),
                             chunk_size=1000, factor_sampling=x.factor_sampling,
                             segment_weights=W)
    L = res.losses
    a = x.confidence
    el = float(np.sum(p * w))
    var = value_at_risk(L, a)
    es = expected_shortfall(L, a)
    ref = one_factor_loss_quantiles(p, w, x.rho, levels=(a,), n_grid=1601)
    key = f"{round(a * 100)}"  # same key convention as one_factor_loss_quantiles
    out = {
        "inputs": asdict(x), "status": STATUS,
        "n_accounts": int(p.size), "mean_pd": float(p.mean()), "total_ead": float(ead.sum()),
        "expected_loss": el, "mc_mean": float(L.mean()), "mc_se_mean": float(L.std(ddof=1) / np.sqrt(L.size)),
        "loss_sd": float(L.std(ddof=1)), "var": var, "es": es, "unexpected_loss": var - el,
        "var_mc_se": batch_standard_error(L, lambda b: value_at_risk(b, a)),
        "es_mc_se": batch_standard_error(L, lambda b: expected_shortfall(b, a)),
        "var_semi_analytic": ref.get(f"var_{key}", np.nan),
        "es_semi_analytic": ref.get(f"es_{key}", np.nan),
        "loss_sd_semi_analytic": ref["std"],
        "el_rate_of_ead": el / float(ead.sum()),
        "seconds": None,
    }
    if bands is not None:
        c = es_contributions(res.segment_losses, a)
        out["segments"] = [{"risk_band_id": int(b), "n_accounts": int((seg == b).sum()),
                            "ead": float(ead[seg == b].sum()), "expected_loss": float((p * w)[seg == b].sum()),
                            "es_contribution": float(c["contributions"][j])}
                           for j, b in enumerate(labels)]
        out["es_contribution_check"] = c["total"] - es
    if keep_losses:
        out["losses"] = L
    out["seconds"] = round(time.perf_counter() - t0, 3)
    return out


def compare(port: pd.DataFrame, base: StressInputs, scen: StressInputs) -> dict:
    """Baseline and scenario with common random numbers (same seed, size and factor sampling)."""
    if (base.seed, base.n_sims, base.factor_sampling) != (scen.seed, scen.n_sims, scen.factor_sampling):
        raise ValueError("baseline and scenario must share seed, n_sims and factor_sampling")
    b, s = run_lab(port, base), run_lab(port, scen)
    delta = {k: s[k] - b[k] for k in ("expected_loss", "var", "es", "unexpected_loss", "loss_sd")}
    pct = {k: (s[k] / b[k] - 1.0) if b[k] else np.nan for k in delta}
    return {"baseline": b, "scenario": s, "change": delta, "pct_change": pct}


# ----------------------------------------------------------------------------- noise-free curves
def semi_analytic_point(port, x: StressInputs, n_grid: int = 801) -> dict:
    p = stress_pd(port["pd"].to_numpy(), x.odds_multiplier)
    ead = stressed_exposure(port["LIMIT_BAL"], port["BILL_AMT1"], x.ccf, x.drawn_increase)
    w = x.lgd * (1.0 - x.cure_rate) * ead
    r = one_factor_loss_quantiles(p, w, x.rho, levels=(0.95, 0.99), n_grid=n_grid)
    r["expected_loss"] = float(np.sum(p * w))
    return r


def sensitivity_curves(port, base: StressInputs) -> pd.DataFrame:
    grids = {
        "odds_multiplier": [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0],
        "lgd": [0.2, 0.4, 0.6, 0.8, 1.0],
        "rho": [0.0, 0.02, 0.04, 0.08, 0.12, 0.2, 0.3],
        "ccf": [0.0, 0.25, 0.5, 0.75, 1.0],
        "cure_rate": [0.0, 0.25, 0.5, 0.75],
        "drawn_increase": [0.0, 0.1, 0.25, 0.5],
    }
    rows = []
    for param, values in grids.items():
        for v in values:
            x = StressInputs(**{**asdict(base), param: v})
            r = semi_analytic_point(port, x)
            rows.append({"parameter": param, "value": v, "expected_loss": r["expected_loss"],
                         "var_99": r["var_99"], "es_99": r["es_99"], "var_95": r["var_95"],
                         "loss_sd": r["std"], "method": "semi-analytic one-factor (no MC noise)"})
    return pd.DataFrame(rows)


def heatmap(port, base: StressInputs, rhos, multipliers) -> pd.DataFrame:
    rows = []
    for rho in rhos:
        for m in multipliers:
            r = semi_analytic_point(port, StressInputs(**{**asdict(base), "rho": rho, "odds_multiplier": m}))
            rows.append({"rho": rho, "odds_multiplier": m, "var_99": r["var_99"], "es_99": r["es_99"],
                         "expected_loss": r["expected_loss"]})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- stage
LAB_SCENARIOS = {
    "baseline": dict(description="Frozen PDs, LGD 0.60, CCF 0.50, rho 0.04", odds_multiplier=1.0, lgd=0.60, rho=0.04),
    "independent_defaults": dict(description="As baseline with independent defaults (rho 0)", rho=0.0),
    "mild_adverse": dict(description="Default odds x1.5", odds_multiplier=1.5),
    "severe_adverse": dict(description="Default odds x2.5 and LGD 0.75", odds_multiplier=2.5, lgd=0.75),
    "higher_dependence": dict(description="Asset correlation 0.12", rho=0.12),
    "higher_lgd": dict(description="LGD 0.80", lgd=0.80),
    "higher_utilization": dict(description="25% of undrawn limit drawn before default", drawn_increase=0.25),
    "partial_cure": dict(description="Half of missed-payment events cure with no loss", cure_rate=0.5),
}


def lab_inputs(name: str, n_sims: int, seed: int) -> tuple[str, StressInputs]:
    spec = dict(LAB_SCENARIOS[name])
    desc = spec.pop("description")
    return desc, StressInputs(**{**asdict(StressInputs(n_sims=n_sims, seed=seed)), **spec})


def factor_sampling_study(port, cfg: Config, n_seeds: int, n_sims: int) -> pd.DataFrame:
    """Spread of correlated VaR/ES across seeds: plain vs stratified factor draws."""
    rows = []
    for rho, m in ((0.04, 1.0), (0.12, 1.5)):
        base = StressInputs(rho=rho, odds_multiplier=m, lgd=0.60 if m == 1.0 else 0.75, n_sims=n_sims)
        ref = semi_analytic_point(port, base, n_grid=4001)
        for method in ("plain", "stratified"):
            for k in range(n_seeds):
                x = StressInputs(**{**asdict(base), "factor_sampling": method,
                                    "seed": cfg.sub_seed(f"factor_study_{k}")})
                r = run_lab(port, x)
                rows.append({"rho": rho, "odds_multiplier": m, "method": method, "seed_index": k,
                             "var_99": r["var"], "es_99": r["es"], "mc_mean": r["mc_mean"],
                             "ref_var_99": ref["var_99"], "ref_es_99": ref["es_99"],
                             "expected_loss": ref["expected_loss"]})
    return pd.DataFrame(rows)


def run_stresslab(cfg: Config) -> dict:
    out = cfg.artifact_dir("metrics") / "stresslab"
    out.mkdir(parents=True, exist_ok=True)
    port = load_portfolio(cfg)
    lab = cfg.raw.get("stresslab", {})
    n_sims, seed = int(lab.get("n_sims", 20_000)), cfg.sub_seed("stresslab")
    bands = cfg["risk"]["risk_bands"]
    rows, seg_rows, losses = [], [], {}
    for name in LAB_SCENARIOS:
        desc, x = lab_inputs(name, n_sims, seed)
        r = run_lab(port, x, bands=bands, keep_losses=True)
        losses[name] = r.pop("losses")
        for s in r.pop("segments"):
            seg_rows.append({"scenario_id": name, **s})
        rows.append({"scenario_id": name, "description": desc, **r.pop("inputs"),
                     **{k: v for k, v in r.items() if not isinstance(v, dict | list)}})
        log.info("lab %-20s EL %.1fM | VaR99 %.1fM (semi-analytic %.1fM) | ES99 %.1fM", name,
                 r["expected_loss"] / 1e6, r["var"] / 1e6, r["var_semi_analytic"] / 1e6, r["es"] / 1e6)
    table = pd.DataFrame(rows)
    base_row = table.set_index("scenario_id").loc["baseline"]
    for k in ("expected_loss", "var", "es", "unexpected_loss"):
        table[f"{k}_change_vs_baseline"] = table[k] - base_row[k]
        table[f"{k}_pct_change_vs_baseline"] = table[k] / base_row[k] - 1
    table.to_csv(out / "lab_scenarios.csv", index=False)
    np.savez_compressed(out / "lab_losses.npz", **losses)
    seg = pd.DataFrame(seg_rows).rename(columns={"ead": "ead_ntd", "expected_loss": "expected_loss_ntd",
                                                 "es_contribution": "es_99_contribution_ntd"})
    seg.to_csv(out / "lab_segments.csv", index=False)

    base = StressInputs(n_sims=n_sims, seed=seed)
    sensitivity_curves(port, base).to_csv(out / "sensitivity_curves.csv", index=False)
    heatmap(port, base, [0.0, 0.02, 0.04, 0.08, 0.12, 0.2],
            [0.75, 1.0, 1.25, 1.5, 2.0, 2.5]).to_csv(out / "heatmap_rho_odds.csv", index=False)
    vd = [{"rho": r, **variance_decomposition_one_factor(port["pd"].to_numpy(),
           0.6 * stressed_exposure(port["LIMIT_BAL"], port["BILL_AMT1"], 0.5, 0.0), r)}
          for r in (0.0, 0.02, 0.04, 0.08, 0.12)]
    pd.DataFrame(vd).to_csv(out / "variance_decomposition.csv", index=False)
    study = factor_sampling_study(port, cfg, int(lab.get("factor_study_seeds", 12)),
                                  int(lab.get("factor_study_sims", 10_000)))
    study.to_csv(out / "factor_sampling_study.csv", index=False)
    summ = (study.assign(var_err=study["var_99"] - study["ref_var_99"],
                         es_err=study["es_99"] - study["ref_es_99"])
            .groupby(["rho", "method"])
            .agg(var_bias=("var_err", "mean"), var_sd=("var_99", "std"),
                 var_rmse=("var_err", lambda e: float(np.sqrt(np.mean(e**2)))),
                 es_bias=("es_err", "mean"), es_sd=("es_99", "std"),
                 es_rmse=("es_err", lambda e: float(np.sqrt(np.mean(e**2))))).reset_index())
    summ.to_csv(out / "factor_sampling_summary.csv", index=False)
    write_uncertainty_sources(cfg, port, out)
    write_json(out / "index.json", {"status": STATUS, "portfolio": "test split, primary model PDs",
               "n_sims": n_sims, "seed": seed, "factor_sampling": "stratified",
               "scenarios": list(LAB_SCENARIOS), "precomputed": True,
               "note": "Precomputed by `creditlab stresslab`; the site labels these as precomputed."})
    update_manifest(cfg, "stresslab", {"n_sims": n_sims, "seed": seed, "scenarios": list(LAB_SCENARIOS)})
    return {"scenarios": table, "segments": seg}


# ----------------------------------------------------------------------------- uncertainty sources
def uncertainty_sources(cfg: Config, port: pd.DataFrame) -> pd.DataFrame | None:
    """Put every source of uncertainty in the 99% VaR on one scale (NTD, baseline rho = 0.04).

    Estimation sources come from the PD-uncertainty extension (bootstrap, seed and re-tuning
    refits); simulation error from the frozen Monte Carlo run and the factor-sampling study;
    assumption sources are noise-free semi-analytic ranges over plausible alternative values.
    Ranges answer different questions (how precisely is the number estimated vs how much does
    it depend on a choice), so they are compared for scale, not added.
    """
    art = cfg.artifacts / "metrics"
    summ_file = art / "uncertainty" / "summary.json"
    if not summ_file.exists():
        return None
    from creditlab.utils.config import read_json

    summ = read_json(summ_file)
    fam = read_json(art / "selection.json")["primary_family"]
    across = summ["families"][fam]["risk"]["rho_0.04"]["across_models"]["var_99"]
    sets = pd.read_csv(art / "uncertainty" / "sensitivity_model_sets.csv")
    scen = pd.read_csv(art / "risk" / "scenario_summary.csv").set_index("scenario")
    study = pd.read_csv(art / "stresslab" / "factor_sampling_summary.csv")
    base = StressInputs(rho=0.04, lgd=0.60)
    ref = semi_analytic_point(port, base, n_grid=4001)["var_99"]

    def sa(**kw):
        return semi_analytic_point(port, StressInputs(**{**asdict(base), **kw}), n_grid=2001)["var_99"]

    rows = []
    se_plain = float(scen.loc["base_correlated", "var_99_mc_se"])
    v_plain = float(scen.loc["base_correlated", "var_99"])
    rows.append(("Monte Carlo error, plain sampling (20,000 paths, v1)", "simulation",
                 v_plain - 1.96 * se_plain, v_plain + 1.96 * se_plain))
    sd_strat = float(study[(study["rho"] == 0.04) & (study["method"] == "stratified")]["var_sd"].iloc[0])
    rows.append(("Monte Carlo error, stratified factor (10,000 paths)", "simulation",
                 ref - 1.96 * sd_strat, ref + 1.96 * sd_strat))
    for set_name, label in ((f"{fam}_seed", "Model refit, random seed only (20 refits)"),
                            (f"{fam}_retuned", "Model refit with re-tuned hyperparameters (20 refits)")):
        s = sets[(sets["set"] == set_name) & (sets["rho"] == 0.04)]
        if not s.empty:
            rows.append((label, "estimation", float(s["sa_var_99_p2_5"].iloc[0]), float(s["sa_var_99_p97_5"].iloc[0])))
    rows.append(("PD estimation, bootstrap refits (200, 95% range)", "estimation",
                 float(across["p2_5"]), float(across["p97_5"])))
    rows.append(("PD level shift, default odds x0.8 to x1.25", "assumption", sa(odds_multiplier=0.8), sa(odds_multiplier=1.25)))
    rows.append(("Asset correlation 0.02 to 0.08", "assumption", sa(rho=0.02), sa(rho=0.08)))
    rows.append(("LGD 0.45 to 0.75", "assumption", sa(lgd=0.45), sa(lgd=0.75)))
    t = pd.DataFrame(rows, columns=["source", "category", "var_99_low", "var_99_high"])
    t["width"] = t["var_99_high"] - t["var_99_low"]
    t["reference_var_99"] = ref
    t["width_share_of_reference"] = t["width"] / ref
    return t


def write_uncertainty_sources(cfg: Config, port: pd.DataFrame, out) -> None:
    t = uncertainty_sources(cfg, port)
    if t is None:
        log.warning("uncertainty extension artifacts missing; skipping uncertainty_sources")
        return
    t.to_csv(out / "uncertainty_sources.csv", index=False)
    vd = pd.read_csv(out / "variance_decomposition.csv").set_index("rho").loc[0.04]
    from creditlab.utils.config import read_json

    summ = read_json(cfg.artifacts / "metrics" / "uncertainty" / "summary.json")
    fam = read_json(cfg.artifacts / "metrics" / "selection.json")["primary_family"]
    share_pd = summ["families"][fam]["risk"]["rho_0.04"]["decomposition"]["share_between"]
    write_json(out / "uncertainty_sources.json", {
        "baseline": "rho 0.04, LGD 0.60, CCF 0.50, frozen primary-model PDs",
        "loss_variance_shares": {
            "systematic_factor": float(vd["systematic_share"]),
            "idiosyncratic_defaults": float(1 - vd["systematic_share"]),
            "pd_estimation_share_of_mixture_variance": float(share_pd),
        },
        "note": "Loss-variance shares describe the loss distribution itself; the ranges in "
                "uncertainty_sources.csv describe how precisely or robustly the 99% VaR is known.",
    })
