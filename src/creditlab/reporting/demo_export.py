"""`demo-export` stage: copy a small, redistributable snapshot of aggregate results.

The snapshot lets a fresh clone open the site and the API without downloading the dataset or
running the pipeline. It contains:

* aggregate artifacts only (metrics, risk tables, study outputs, figures data), copied from
  ``artifacts/`` by an explicit allow-list;
* ``portfolio/test_portfolio_vectors.npz``: for the 6,000 test accounts, the primary model's PD,
  the credit limit and the latest statement balance, shuffled and without IDs or any other
  attribute. These are the minimum inputs the Stress Testing Lab needs to run new simulations.
  They derive from the UCI dataset (CC BY 4.0, attribution in ``manifest.json``); decision D29;
* ``manifest.json``: source commit, dirty flag, config fingerprint, SHA-256 of every file and the
  dataset attribution.

No account identifiers, demographic fields, repayment histories or row-level predictions for
other splits are exported.
"""

from __future__ import annotations

import shutil
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from creditlab.app_data import DEMO_ROOT
from creditlab.data.fetch import CITATION, DOI, LICENSE
from creditlab.data.warehouse import git_state
from creditlab.risk.stress import load_portfolio
from creditlab.utils.config import Config, sha256_file, update_manifest, write_json
from creditlab.utils.logging import get_logger

log = get_logger(__name__)

ALLOW = [
    "metrics/data_validation.json", "metrics/split_summary.json", "metrics/selection.json",
    "metrics/test_evaluation.json", "metrics/test_metrics.csv", "metrics/validation_metrics.csv",
    "metrics/test_bootstrap_ci.csv", "metrics/reliability_tables.csv",
    "metrics/logistic_coefficients.csv", "metrics/xgboost_gain_importance.csv",
    "metrics/permutation_importance_validation.csv", "metrics/audit_test_primary_model.csv",
    "metrics/sql/*.csv", "metrics/sql/index.json",
    "metrics/risk/expected_loss_summary.json", "metrics/risk/risk_bands.csv",
    "metrics/risk/el_sensitivity_grid.csv", "metrics/risk/scenario_summary.csv",
    "metrics/risk/sensitivity_rho.csv", "metrics/risk/sensitivity_lgd.csv",
    "metrics/risk/convergence_base.csv", "metrics/risk/observed_vs_simulated_defaults.json",
    "metrics/risk/mc_unbiasedness_check.json", "metrics/risk/vasicek_reference.json",
    "metrics/policy/policy_comparison.csv", "metrics/policy/policy_threshold_selection.json",
    "metrics/policy/policy_revenue_sensitivity.csv", "metrics/policy/break_even_revenue_rate.json",
    "metrics/studies/*.csv", "metrics/studies/*.json",
    "metrics/stresslab/*.csv", "metrics/stresslab/index.json",
    "metrics/uncertainty/*.json", "metrics/uncertainty/*.csv",
    "metrics/warehouse_sql/*.csv", "metrics/warehouse_sql/index.json",
    "metrics/reconciliation.json",
]
DENY_SUBSTRINGS = ("per_account", "account_expected_loss", "predictions")


def _histograms(src: Path, dst: Path, bins: int = 80) -> None:
    """Loss-distribution histograms of the precomputed lab scenarios (not the raw paths)."""
    f = src / "metrics" / "stresslab" / "lab_losses.npz"
    if not f.exists():
        return
    with np.load(f) as z:
        hi = max(float(np.quantile(z[k], 0.9995)) for k in z.files)
        edges = np.linspace(0.0, hi, bins + 1)
        out = {"edges": edges}
        for k in z.files:
            out[k] = np.histogram(np.clip(z[k], 0, hi), edges)[0]
            out[f"{k}__quantiles"] = np.quantile(z[k], [0.5, 0.9, 0.95, 0.975, 0.99, 0.995])
    (dst / "metrics" / "stresslab").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst / "metrics" / "stresslab" / "lab_loss_histograms.npz", **out)


def export_demo(cfg: Config, dest: Path | None = None, allow_dirty: bool = False) -> dict:
    src = cfg.artifacts
    dst = Path(dest) if dest else DEMO_ROOT
    gs = git_state()
    if gs["git_dirty"] and not allow_dirty:
        raise RuntimeError("Working tree has uncommitted changes; commit first or pass "
                           "--allow-dirty (the manifest records the dirty flag either way).")
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    copied = []
    for pattern in ALLOW:
        for f in sorted(src.glob(pattern)):
            rel = f.relative_to(src).as_posix()
            if any(s in rel for s in DENY_SUBSTRINGS):
                continue
            (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, tmp / rel)
            copied.append(rel)
    _histograms(src, tmp)
    port = load_portfolio(cfg)
    rng = np.random.default_rng(cfg.sub_seed("demo_shuffle"))
    order = rng.permutation(len(port))
    (tmp / "portfolio").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(tmp / "portfolio" / "test_portfolio_vectors.npz",
                        pd=port["pd"].to_numpy()[order].astype("float64"),
                        limit_bal=port["LIMIT_BAL"].to_numpy()[order].astype("int64"),
                        bill_amt1=port["BILL_AMT1"].to_numpy()[order].astype("int64"))
    files = sorted(p for p in tmp.rglob("*") if p.is_file())
    manifest = {
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        **gs, "config_fingerprint": cfg.fingerprint(), "seed": cfg.seed,
        "contents": "aggregate research artifacts + anonymised test-portfolio vectors (PD, limit, "
                    "statement balance; shuffled; no IDs)",
        "dataset": {"citation": CITATION, "doi": DOI, "license": LICENSE},
        "status": "Demo snapshot of research outputs. Money figures are HYPOTHETICAL.",
        "sha256": {p.relative_to(tmp).as_posix(): sha256_file(p) for p in files},
    }
    write_json(tmp / "manifest.json", manifest)
    shutil.rmtree(dst, ignore_errors=True)
    tmp.rename(dst)
    size = sum(p.stat().st_size for p in dst.rglob("*") if p.is_file())
    log.info("Demo snapshot: %d files, %.2f MB -> %s", len(files) + 1, size / 1e6, dst)
    update_manifest(cfg, "demo_export", {"files": len(files) + 1, "bytes": size})
    return manifest
