"""Run the warehouse SQL (read-only) and reconcile key figures with independent Python code.

Each reconciliation recomputes a number from the source artifacts (processed parquet,
prediction files, risk outputs) with pandas/NumPy, without going through the warehouse, and
compares it with the SQL result. A failed check makes the stage fail.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from creditlab.data.preprocess import TARGET, load_processed
from creditlab.data.sql_analysis import parse_sql_file
from creditlab.data.warehouse import connect_read_only
from creditlab.utils.config import PROJECT_ROOT, Config, read_json, update_manifest, write_json
from creditlab.utils.logging import get_logger

log = get_logger(__name__)
SQL_FILE = PROJECT_ROOT / "sql" / "warehouse_analysis.sql"


def run_warehouse_sql(cfg: Config) -> dict[str, pd.DataFrame]:
    queries = parse_sql_file(SQL_FILE)
    con = connect_read_only(cfg)
    try:
        results = {q.name: con.execute(q.sql).df() for q in queries}
    finally:
        con.close()
    out = cfg.artifact_dir("metrics") / "warehouse_sql"
    out.mkdir(parents=True, exist_ok=True)
    for q in queries:
        results[q.name].to_csv(out / f"{q.name}.csv", index=False)
    write_json(out / "index.json", [{"name": q.name, "description": q.description,
                                     "rows": len(results[q.name])} for q in queries])
    return results


def _ntile_desc(pd_: pd.Series, ids: pd.Series, k: int = 10) -> np.ndarray:
    """SQL ``ntile(k) OVER (ORDER BY pd DESC, account_id)`` reproduced in NumPy."""
    order = np.lexsort((ids.to_numpy(), -pd_.to_numpy()))
    n = len(order)
    base, extra = divmod(n, k)
    sizes = np.array([base + (1 if g < extra else 0) for g in range(k)])
    groups = np.repeat(np.arange(1, k + 1), sizes)
    out = np.empty(n, dtype=int)
    out[order] = groups
    return out


def reconcile(cfg: Config, sql: dict[str, pd.DataFrame]) -> list[dict]:
    art = cfg.artifacts / "metrics"
    sel = read_json(art / "selection.json")
    primary = sel["primary_model"]
    df = load_processed(cfg)
    el = read_json(art / "risk" / "expected_loss_summary.json")
    acc = pd.read_parquet(art / "risk" / "account_expected_loss.parquet")
    test_pred = pd.read_parquet(cfg.artifacts / "predictions" / "test_predictions.parquet")
    checks: list[dict] = []

    def add(name, sql_value, py_value, tol):
        diff = abs(float(sql_value) - float(py_value))
        checks.append({"check": name, "sql": float(sql_value), "python": float(py_value),
                       "abs_diff": diff, "tolerance": tol, "pass": bool(diff <= tol)})

    # 1. split sizes and default rates
    q = sql["q01_split_overview"].set_index("split")
    for s in ("train", "validation", "test"):
        m = df["split"] == s
        add(f"accounts[{s}]", q.loc[s, "accounts"], m.sum(), 0)
        add(f"default_rate[{s}]", q.loc[s, "observed_default_rate"], df.loc[m, TARGET].mean(), 5e-5)

    # 2. decile observed rate and capture (NTILE replicated exactly)
    t = test_pred[["ID", "y", f"p_{primary}"]].rename(columns={f"p_{primary}": "pd"})
    t["decile"] = _ntile_desc(t["pd"], t["ID"])
    g = t.groupby("decile")["y"].agg(["sum", "mean"])
    qd = sql["q05_risk_deciles_primary"].set_index("decile")
    for d in (1, 5, 10):
        add(f"decile_{d}_observed_rate", qd.loc[d, "observed_default_rate"], g.loc[d, "mean"], 5e-5)
    add("decile_3_cumulative_capture", qd.loc[3, "cumulative_capture"],
        g["sum"].cumsum().loc[3] / g["sum"].sum(), 5e-5)

    # 3. expected loss totals and formula
    q13 = sql["q13_data_quality_reconciliation"].set_index("check_name")["value"]
    add("total_expected_loss", q13["total expected loss (NTD)"], el["total_el"], 1e-3)
    add("total_el_from_accounts", q13["total expected loss (NTD)"], acc["el"].sum(), 1e-3)
    add("el_formula_max_error", q13["max |EL - PD x LGD x EAD|"], 0.0, 1e-6)
    add("accounts_missing_performance", q13["accounts missing performance"], 0, 0)

    # 4. risk-band EL shares vs the simulate-stage risk band table
    rb = pd.read_csv(art / "risk" / "risk_bands.csv")
    qb = sql["q07_risk_band_concentration"]
    qb = qb[qb["accounts"] > 0].sort_values("risk_band_id").reset_index(drop=True)
    rb = rb.sort_values("mean_pd").reset_index(drop=True)
    add("risk_band_count", len(qb), len(rb), 0)
    for i in range(min(len(qb), len(rb))):
        add(f"risk_band_{i + 1}_el_share", qb.loc[i, "share_of_expected_loss"], rb.loc[i, "share_of_el"], 5e-5)

    # 5. concentration
    q8 = sql["q08_exposure_concentration"].iloc[0]
    add("ead_herfindahl", q8["ead_herfindahl"], el["ead_herfindahl"], 1e-12)
    ead = np.sort(acc["ead"].to_numpy())[::-1]
    add("share_ead_top_10pct", q8["share_ead_top_10pct"], ead[: int(np.ceil(0.1 * ead.size))].sum() / ead.sum(), 5e-5)

    # 6. exposure-weighted PD
    q10 = sql["q10_exposure_weighted_pd"].set_index("model_id")
    add("ead_weighted_pd_primary", q10.loc[primary, "ead_weighted_pd"], el["ead_weighted_pd"], 5e-5)

    # 7. model metrics
    tm = pd.read_csv(art / "test_metrics.csv").set_index("model")
    q9 = sql["q09_model_comparison"].set_index("model_id")
    for model in q9.index:
        add(f"test_roc_auc[{model}]", q9.loc[model, "test_roc_auc"], tm.loc[model, "roc_auc"], 1e-12)
        add(f"test_log_loss[{model}]", q9.loc[model, "test_log_loss"], tm.loc[model, "log_loss"], 1e-12)

    # 8. scenario VaR
    sc = pd.read_csv(art / "risk" / "scenario_summary.csv").set_index("scenario")
    q11 = sql["q11_scenario_comparison"].set_index("scenario_id")
    for s in sc.index:
        add(f"var_99[{s}]_m", q11.loc[s, "var_99_m_ntd"], sc.loc[s, "var_99"] / 1e6, 0.005)

    # 9. Euler ES contributions add up to the lab ES
    lab = pd.read_csv(art / "stresslab" / "lab_scenarios.csv").set_index("scenario_id")
    seg = pd.read_csv(art / "stresslab" / "lab_segments.csv")
    for s in ("baseline", "severe_adverse"):
        add(f"es_contributions_sum[{s}]", seg.loc[seg["scenario_id"] == s, "es_99_contribution_ntd"].sum(),
            lab.loc[s, "es"], 1e-3)
    return checks


def run_reconcile(cfg: Config) -> dict:
    sql = run_warehouse_sql(cfg)
    checks = reconcile(cfg, sql)
    failed = [c for c in checks if not c["pass"]]
    result = {"n_checks": len(checks), "n_failed": len(failed), "checks": checks}
    write_json(cfg.artifact_dir("metrics") / "reconciliation.json", result)
    update_manifest(cfg, "reconcile", {"n_checks": len(checks), "n_failed": len(failed)})
    if failed:
        raise RuntimeError(f"{len(failed)} reconciliation checks failed: {[c['check'] for c in failed]}")
    log.info("Reconciliation: %d checks passed", len(checks))
    return result
