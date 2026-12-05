"""`warehouse` stage: a DuckDB star schema, Parquet exports and a run manifest.

Tables (grain in brackets; keys documented in docs/DATA.md):

  dim_run                  [one row per warehouse build]           run_id
  dim_account              [one row per account]                   account_id
  dim_model                [one row per frozen model]              model_id
  dim_risk_band            [one row per PD band]                   risk_band_id
  dim_scenario             [one row per configured stress scenario] scenario_id
  fact_account_performance [account x observation window]          account_id
  fact_model_predictions   [account x model x split]               (account_id, model_id)
  fact_account_exposure    [test account, base assumptions]        account_id
  fact_model_metrics       [model x split x metric]                (model_id, split, metric)
  fact_scenario_results    [scenario x metric]                     (scenario_id, metric)
  fact_segment_risk        [scenario x risk band]                  (scenario_id, risk_band_id)

Safe refresh: the database is built in a temporary file in the same directory and moved over the
previous file with ``os.replace`` only after every table, check and export succeeded, so a failed
build leaves the last good warehouse untouched. Readers (site, API) open it with
``read_only=True``. Only frozen models (and the base-rate dummy) are loaded: candidates that were
not selected never enter the warehouse.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import uuid
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from creditlab.data.preprocess import (
    BILL_COLS,
    ENGINEERED,
    PAY_COLS,
    PAYAMT_COLS,
    TARGET,
    load_processed,
)
from creditlab.models.audit import group_labels
from creditlab.utils.config import (
    PROJECT_ROOT,
    Config,
    environment_info,
    read_json,
    sha256_file,
    update_manifest,
    write_json,
)
from creditlab.utils.logging import get_logger

log = get_logger(__name__)

WAREHOUSE_FILE = "creditlab_warehouse.duckdb"
TABLE_ORDER = [
    "dim_run", "dim_account", "dim_model", "dim_risk_band", "dim_scenario",
    "fact_account_performance", "fact_model_predictions", "fact_account_exposure",
    "fact_model_metrics", "fact_scenario_results", "fact_segment_risk",
]


def warehouse_path(cfg: Config) -> Path:
    return cfg.processed_dir / WAREHOUSE_FILE


def connect_read_only(cfg: Config) -> duckdb.DuckDBPyConnection:
    path = warehouse_path(cfg)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `creditlab warehouse`.")
    return duckdb.connect(str(path), read_only=True)


def git_state() -> dict:
    def run(*args):
        try:
            return subprocess.run(["git", "-C", str(PROJECT_ROOT), *args], capture_output=True,
                                  text=True, check=True).stdout.strip()
        except Exception:
            return None
    status = run("status", "--porcelain")
    return {"git_commit": run("rev-parse", "HEAD"),
            "git_dirty": None if status is None else bool(status)}


# ----------------------------------------------------------------------------- frames
def _frames(cfg: Config) -> dict[str, pd.DataFrame]:
    art = cfg.artifacts / "metrics"
    sel = read_json(art / "selection.json")
    frozen = {f: d["model"] for f, d in sel["families"].items()}
    meta = read_json(cfg.artifacts / "models" / "training_metadata.json")
    df = load_processed(cfg)
    labels = group_labels(df)

    run_id = uuid.uuid4().hex[:12]
    env = environment_info()
    gs = git_state()
    dim_run = pd.DataFrame([{
        "run_id": run_id, "built_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": gs["git_commit"], "git_dirty": gs["git_dirty"],
        "config_fingerprint": cfg.fingerprint(), "seed": cfg.seed,
        "python": env["python"], "packages": json.dumps(env["packages"], sort_keys=True),
    }])

    dim_account = pd.DataFrame({
        "account_id": df["ID"].astype("int64"), "split": df["split"],
        "limit_bal_ntd": df["LIMIT_BAL"].astype("int64"),
        # Sensitive attributes: research audit only; never model inputs or policy rules.
        "sex_code": df["SEX"].astype("int16"), "education_code": df["EDUCATION"].astype("int16"),
        "marriage_code": df["MARRIAGE"].astype("int16"), "age_years": df["AGE"].astype("int16"),
        "age_band": labels["AGE_BAND"].astype(str),
    })

    perf_cols = {c: c.lower() for c in [*PAY_COLS, *BILL_COLS, *PAYAMT_COLS, *ENGINEERED]}
    fact_perf = df[["ID", *perf_cols]].rename(columns={"ID": "account_id", **perf_cols})
    fact_perf.insert(1, "observation_window", "2005-04..2005-09")
    fact_perf.insert(2, "outcome_month", "2005-10")
    fact_perf["observed_default"] = df[TARGET].astype("int8")

    rows = []
    for fam, model in [*frozen.items(), ("dummy", "dummy_raw")]:
        params = meta["models"].get(model.replace("_sigmoid", "_raw").replace("_isotonic", "_raw"), {})
        rows.append({"model_id": model, "family": fam, "calibration": model.split("_")[-1],
                     "is_primary": model == sel["primary_model"], "selected_on": "validation split",
                     "hyperparameters": json.dumps(params.get("params", {}), sort_keys=True, default=str)})
    dim_model = pd.DataFrame(rows)

    bands = cfg["risk"]["risk_bands"]
    dim_band = pd.DataFrame({"risk_band_id": np.arange(1, len(bands)),
                             "pd_low": bands[:-1], "pd_high": bands[1:]})
    dim_band["label"] = [f"[{lo:.2f}, {hi:.2f})" for lo, hi in zip(bands[:-1], bands[1:], strict=True)]

    preds = []
    for split in ("validation", "test"):
        p = pd.read_parquet(cfg.artifacts / "predictions" / f"{split}_predictions.parquet")
        for model in dim_model["model_id"]:
            if f"p_{model}" not in p:
                continue
            preds.append(pd.DataFrame({"account_id": p["ID"].astype("int64"), "model_id": model,
                                       "split": split, "pd": p[f"p_{model}"].astype(float)}))
    fact_pred = pd.concat(preds, ignore_index=True)
    band_idx = np.clip(np.searchsorted(bands, fact_pred["pd"].to_numpy(), side="right"), 1, len(bands) - 1)
    fact_pred["risk_band_id"] = band_idx.astype("int16")

    acc = pd.read_parquet(art / "risk" / "account_expected_loss.parquet")
    fact_exp = acc.rename(columns={"ID": "account_id", "pd": "pd_primary", "ead": "ead_ntd",
                                   "lgd": "lgd_assumed", "el": "expected_loss_ntd"})
    fact_exp["assumption_set"] = "base (HYPOTHETICAL LGD 0.60, EAD = drawn + 0.5 x undrawn)"
    fact_exp["risk_band_id"] = np.clip(np.searchsorted(bands, fact_exp["pd_primary"].to_numpy(),
                                                       side="right"), 1, len(bands) - 1).astype("int16")

    mrows = []
    for split, fname in (("validation", "validation_metrics.csv"), ("test", "test_metrics.csv")):
        t = pd.read_csv(art / fname).set_index("model")
        for model in dim_model["model_id"]:
            if model not in t.index:
                continue
            for metric, v in t.loc[model].items():
                mrows.append({"model_id": model, "split": split, "metric": metric, "value": float(v),
                              "ci_low": np.nan, "ci_high": np.nan, "source": fname})
    boot = pd.read_csv(art / "test_bootstrap_ci.csv")
    for _, r in boot.iterrows():
        if r["model"] in set(dim_model["model_id"]):
            for row in mrows:
                if row["model_id"] == r["model"] and row["split"] == "test" and row["metric"] == r["metric"]:
                    row["ci_low"], row["ci_high"] = float(r["ci_low"]), float(r["ci_high"])
    fact_metrics = pd.DataFrame(mrows)

    # Scenarios from two sources: the configured v1 scenarios (plain Monte Carlo, frozen) and the
    # v2 Stress Testing Lab scenarios (stratified factor sampling).
    dims, facts = [], []
    scen = pd.read_csv(art / "risk" / "scenario_summary.csv").rename(columns={"scenario": "scenario_id"})
    d = scen[["scenario_id", "description", "odds_multiplier", "lgd", "rho"]].copy()
    d["ccf"], d["drawn_increase"], d["cure_rate"] = cfg["risk"]["ead"]["ccf"], 0.0, 0.0
    d["source"] = "configured v1 scenario (plain Monte Carlo)"
    dims.append(d)
    facts.append(scen.melt(id_vars=["scenario_id"], var_name="metric", value_name="value"))
    lab_file = art / "stresslab" / "lab_scenarios.csv"
    if lab_file.exists():
        lab = pd.read_csv(lab_file)
        d = lab[["scenario_id", "description", "odds_multiplier", "lgd", "rho", "ccf",
                 "drawn_increase", "cure_rate"]].copy()
        d["source"] = "stress lab v2 scenario (stratified factor sampling)"
        dims.append(d)
        facts.append(lab.drop(columns=["description", "factor_sampling", "status"], errors="ignore")
                     .melt(id_vars=["scenario_id"], var_name="metric", value_name="value"))
    dim_scen = pd.concat(dims, ignore_index=True)
    dim_scen["status"] = "HYPOTHETICAL assumption set"
    fact_scen = pd.concat(facts, ignore_index=True)
    fact_scen["value"] = pd.to_numeric(fact_scen["value"], errors="coerce")
    fact_scen = fact_scen.dropna(subset=["value"]).reset_index(drop=True)

    seg_file = art / "stresslab" / "lab_segments.csv"
    fact_seg = pd.read_csv(seg_file) if seg_file.exists() else pd.DataFrame(
        columns=["scenario_id", "risk_band_id", "n_accounts", "ead_ntd", "expected_loss_ntd",
                 "es_99_contribution_ntd"])
    return {
        "dim_run": dim_run, "dim_account": dim_account, "dim_model": dim_model,
        "dim_risk_band": dim_band, "dim_scenario": dim_scen,
        "fact_account_performance": fact_perf, "fact_model_predictions": fact_pred,
        "fact_account_exposure": fact_exp, "fact_model_metrics": fact_metrics,
        "fact_scenario_results": fact_scen, "fact_segment_risk": fact_seg,
    }


DDL_KEYS = {
    "dim_run": "PRIMARY KEY (run_id)",
    "dim_account": "PRIMARY KEY (account_id)",
    "dim_model": "PRIMARY KEY (model_id)",
    "dim_risk_band": "PRIMARY KEY (risk_band_id)",
    "dim_scenario": "PRIMARY KEY (scenario_id)",
    "fact_account_performance": "PRIMARY KEY (account_id)",
    "fact_model_predictions": "PRIMARY KEY (account_id, model_id)",
    "fact_account_exposure": "PRIMARY KEY (account_id)",
    "fact_model_metrics": "PRIMARY KEY (model_id, split, metric)",
    "fact_scenario_results": "PRIMARY KEY (scenario_id, metric)",
    "fact_segment_risk": "PRIMARY KEY (scenario_id, risk_band_id)",
}


def _create(con: duckdb.DuckDBPyConnection, name: str, frame: pd.DataFrame) -> None:
    con.register("_frame", frame)
    con.execute(f"CREATE TABLE {name}_staging AS SELECT * FROM _frame")
    cols = con.execute(f"DESCRIBE {name}_staging").fetchall()
    col_sql = ", ".join(f'"{c[0]}" {c[1]}' for c in cols)
    con.execute(f"CREATE TABLE {name} ({col_sql}, {DDL_KEYS[name]})")
    con.execute(f"INSERT INTO {name} SELECT * FROM {name}_staging")
    con.execute(f"DROP TABLE {name}_staging")
    con.unregister("_frame")


INTEGRITY_SQL = {
    "predictions_without_account": """SELECT count(*) FROM fact_model_predictions p
        LEFT JOIN dim_account a USING (account_id) WHERE a.account_id IS NULL""",
    "predictions_without_model": """SELECT count(*) FROM fact_model_predictions p
        LEFT JOIN dim_model m USING (model_id) WHERE m.model_id IS NULL""",
    "exposure_not_in_test": """SELECT count(*) FROM fact_account_exposure e
        JOIN dim_account a USING (account_id) WHERE a.split <> 'test'""",
    "pd_out_of_range": "SELECT count(*) FROM fact_model_predictions WHERE pd < 0 OR pd > 1 OR pd IS NULL",
    "negative_exposure": "SELECT count(*) FROM fact_account_exposure WHERE ead_ntd < 0",
    "split_mismatch": """SELECT count(*) FROM fact_model_predictions p JOIN dim_account a
        USING (account_id) WHERE p.split <> a.split""",
    "scenario_results_without_scenario": """SELECT count(*) FROM fact_scenario_results r
        LEFT JOIN dim_scenario s USING (scenario_id) WHERE s.scenario_id IS NULL""",
    "segments_without_scenario_or_band": """SELECT count(*) FROM fact_segment_risk g
        LEFT JOIN dim_scenario s USING (scenario_id) LEFT JOIN dim_risk_band b USING (risk_band_id)
        WHERE s.scenario_id IS NULL OR b.risk_band_id IS NULL""",
}


def build_warehouse(cfg: Config) -> dict:
    frames = _frames(cfg)
    final = warehouse_path(cfg)
    tmp = final.with_name(f".{final.name}.{uuid.uuid4().hex[:8]}.tmp")
    export_dir = cfg.artifacts / "warehouse"
    tmp_export = export_dir.with_name(f".warehouse_tmp_{uuid.uuid4().hex[:8]}")
    tmp_export.mkdir(parents=True)
    try:
        con = duckdb.connect(str(tmp))
        try:
            for name in TABLE_ORDER:
                _create(con, name, frames[name])
            violations = {k: con.execute(q).fetchone()[0] for k, q in INTEGRITY_SQL.items()}
            if any(violations.values()):
                raise RuntimeError(f"warehouse integrity check failed: {violations}")
            counts = {t: con.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in TABLE_ORDER}
            for t in TABLE_ORDER:
                path = (tmp_export / f"{t}.parquet").as_posix().replace("'", "''")
                con.execute(f"COPY {t} TO '{path}' (FORMAT PARQUET)")
        finally:
            con.close()
        manifest = {
            "run_id": frames["dim_run"]["run_id"].iloc[0],
            "built_utc": frames["dim_run"]["built_utc"].iloc[0],
            **git_state(), "config_fingerprint": cfg.fingerprint(),
            "row_counts": counts, "integrity_checks": violations,
            "parquet_sha256": {f.name: sha256_file(f) for f in sorted(tmp_export.glob("*.parquet"))},
            "note": "Account-level tables stay local (git-ignored). Money columns are HYPOTHETICAL.",
        }
        write_json(tmp_export / "manifest.json", manifest)
        # Publish: database first, then the export directory.
        os.replace(tmp, final)
        if export_dir.exists():
            old = export_dir.with_name(f".warehouse_old_{uuid.uuid4().hex[:8]}")
            os.replace(export_dir, old)
            os.replace(tmp_export, export_dir)
            shutil.rmtree(old, ignore_errors=True)
        else:
            os.replace(tmp_export, export_dir)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        shutil.rmtree(tmp_export, ignore_errors=True)
        raise
    log.info("Warehouse %s built: %s", final.name, counts)
    update_manifest(cfg, "warehouse", {"run_id": manifest["run_id"], "row_counts": counts})
    return manifest
