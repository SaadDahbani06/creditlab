"""Warehouse: schema, keys, read-only access, SQL reconciliation and safe refresh."""

from __future__ import annotations

import copy
import shutil

import duckdb
import pandas as pd
import pytest

from creditlab.data import warehouse as wh
from creditlab.utils.config import Config, read_json, sha256_file


@pytest.fixture(scope="module")
def con(cfg):
    if not wh.warehouse_path(cfg).exists():
        pytest.skip("warehouse missing: run `creditlab warehouse`")
    c = wh.connect_read_only(cfg)
    yield c
    c.close()


@pytest.mark.needs_artifacts
def test_tables_and_grains(con):
    tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
    assert set(wh.TABLE_ORDER) <= tables
    n = lambda q: con.execute(q).fetchone()[0]  # noqa: E731
    assert n("SELECT count(*) FROM dim_account") == 30000
    assert n("SELECT count(DISTINCT account_id) FROM fact_account_performance") == 30000
    assert n("SELECT count(*) FROM fact_account_exposure") == 6000
    # Only frozen models (and the dummy) are in the warehouse.
    models = {r[0] for r in con.execute("SELECT model_id FROM dim_model").fetchall()}
    assert models == {"xgboost_raw", "logistic_raw", "dummy_raw"}


@pytest.mark.needs_artifacts
def test_primary_keys_enforced(con):
    pk = con.execute("SELECT count(*) FROM duckdb_constraints() WHERE constraint_type = 'PRIMARY KEY'").fetchone()[0]
    assert pk >= len(wh.TABLE_ORDER)
    dup = con.execute("""SELECT count(*) FROM (SELECT account_id, model_id, count(*) c
                         FROM fact_model_predictions GROUP BY 1, 2 HAVING c > 1)""").fetchone()[0]
    assert dup == 0


@pytest.mark.needs_artifacts
def test_read_only_connection_rejects_writes(con):
    with pytest.raises(duckdb.Error):
        con.execute("DELETE FROM dim_model")


@pytest.mark.needs_artifacts
def test_integrity_checks_are_zero(con):
    for name, q in wh.INTEGRITY_SQL.items():
        assert con.execute(q).fetchone()[0] == 0, name


@pytest.mark.needs_artifacts
def test_reconciliation_passed(cfg):
    f = cfg.artifacts / "metrics" / "reconciliation.json"
    if not f.exists():
        pytest.skip("run `creditlab reconcile`")
    r = read_json(f)
    assert r["n_failed"] == 0 and r["n_checks"] >= 30


@pytest.mark.needs_artifacts
def test_failed_build_keeps_last_good_warehouse(cfg, tmp_path, monkeypatch):
    """Copy inputs to a scratch project, build once, then make a rebuild fail mid-way."""
    for need in ("metrics/selection.json", "metrics/stresslab/lab_scenarios.csv"):
        if not (cfg.artifacts / need).exists():
            pytest.skip("artifacts missing")
    art, proc = tmp_path / "artifacts", tmp_path / "processed"
    shutil.copytree(cfg.artifacts / "metrics", art / "metrics")
    shutil.copytree(cfg.artifacts / "predictions", art / "predictions")
    (art / "models").mkdir(parents=True)
    shutil.copy(cfg.artifacts / "models" / "training_metadata.json", art / "models")
    proc.mkdir()
    shutil.copy(cfg.processed_dir / "accounts.parquet", proc)
    raw = copy.deepcopy(cfg.raw)
    raw["paths"].update({"artifacts_dir": str(art), "processed_dir": str(proc)})
    scratch = Config(raw=raw, source=cfg.source)

    wh.build_warehouse(scratch)
    before = sha256_file(wh.warehouse_path(scratch))
    exports_before = sorted(p.name for p in (art / "warehouse").iterdir())

    real_create = wh._create

    def failing(con, name, frame):
        if name == "fact_model_predictions":
            raise RuntimeError("simulated failure")
        return real_create(con, name, frame)

    monkeypatch.setattr(wh, "_create", failing)
    with pytest.raises(RuntimeError, match="simulated failure"):
        wh.build_warehouse(scratch)
    assert sha256_file(wh.warehouse_path(scratch)) == before
    assert sorted(p.name for p in (art / "warehouse").iterdir()) == exports_before
    assert not list(proc.glob(".*.tmp")) and not list(tmp_path.glob(".warehouse_tmp_*"))
    m = read_json(art / "warehouse" / "manifest.json")
    assert set(m["row_counts"]) == set(wh.TABLE_ORDER)
    assert pd.read_parquet(art / "warehouse" / "dim_model.parquet").shape[0] == 3
