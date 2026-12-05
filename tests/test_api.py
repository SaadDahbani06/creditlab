"""Read-only API: status codes, schemas, bounded simulation, no account-level endpoints."""

from __future__ import annotations

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from creditlab.api.app import API_MAX_SIMS, app  # noqa: E402
from creditlab.app_data import get_source  # noqa: E402

pytestmark = pytest.mark.skipif(get_source() is None, reason="no research artifacts or demo snapshot")
client = TestClient(app)


def test_health_and_metadata():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"
    m = client.get("/metadata").json()
    assert "Not an underwriting system" in m["disclaimer"]
    assert m["dataset"]["license"] == "CC BY 4.0"


def test_read_endpoints():
    s = client.get("/portfolio/summary").json()
    assert s["n_accounts"] == 6000 and s["total_el"] > 0
    assert client.get("/portfolio/segments?by=risk_band").json()["rows"]
    assert client.get("/portfolio/segments?by=decile").json()["rows"]
    assert client.get("/models").json()["primary_model"]
    t = client.get("/models/metrics?split=test").json()
    assert {r["model"] for r in t["models"]} >= {"xgboost_raw", "logistic_raw"}
    assert "not an independent validation" in t["note"]
    assert client.get("/scenarios").json()["scenarios"]


def test_invalid_query_values_are_rejected():
    assert client.get("/portfolio/segments?by=account").status_code == 422
    assert client.get("/models/metrics?split=train").status_code == 422


def test_simulation_is_bounded_and_consistent():
    r = client.post("/risk/simulate", json={"n_sims": 2000, "rho": 0.04, "lgd": 0.6})
    assert r.status_code == 200
    body = r.json()
    assert body["es"] >= body["var"] >= 0
    assert body["unexpected_loss"] == pytest.approx(body["var"] - body["expected_loss"])
    # Linearity in LGD under common random numbers (same seed and path count).
    half = client.post("/risk/simulate", json={"n_sims": 2000, "rho": 0.04, "lgd": 0.3}).json()
    assert half["var"] == pytest.approx(0.5 * body["var"], rel=1e-9)


@pytest.mark.parametrize("bad", [
    {"n_sims": API_MAX_SIMS + 1}, {"n_sims": 10}, {"lgd": 1.5}, {"rho": 0.9}, {"confidence": 0.9},
    {"odds_multiplier": 0}, {"unexpected_field": 1}, {"seed": -5},
])
def test_simulation_rejects_out_of_bounds_inputs(bad):
    assert client.post("/risk/simulate", json=bad).status_code == 422


def test_no_account_level_routes():
    paths = set(client.get("/openapi.json").json()["paths"])
    assert not any("account" in p or "{" in p for p in paths), paths
    assert paths == {"/health", "/metadata", "/portfolio/summary", "/portfolio/segments", "/models",
                     "/models/metrics", "/scenarios", "/risk/simulate"}
