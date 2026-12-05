"""FastAPI application: aggregate, read-only research endpoints plus one bounded simulation.

Run:  uvicorn creditlab.api.app:app --port 8000      (OpenAPI docs at /docs)

Design rules:
* Every endpoint returns aggregates. There is no account-level endpoint and no endpoint that
  scores a person or recommends a decision.
* Data come from ``creditlab.app_data`` (research artifacts or the committed demo snapshot). The
  API never trains, never loads model pickles and never writes files.
* ``POST /risk/simulate`` reuses ``creditlab.risk.stress_lab.run_lab``. Inputs are validated by
  Pydantic and by ``StressInputs``; path count is capped at 20,000 for the API; at most two
  simulations run at once; each request times out after 30 seconds.
"""

from __future__ import annotations

import asyncio
import math
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field

from creditlab import __version__
from creditlab.app_data import Source, get_source
from creditlab.risk.stress_lab import CONFIDENCE_LEVELS, StressInputs, run_lab

DISCLAIMER = ("Independent educational research on public 2005 data. Not an underwriting system, "
              "lending recommendation or regulatory product. Money figures are HYPOTHETICAL "
              "(assumed LGD, EAD and correlation); only PD is estimated from data.")
API_MAX_SIMS = 20_000
SIM_TIMEOUT_S = 30.0
_sim_slots = asyncio.Semaphore(2)

app = FastAPI(
    title="CreditLab API",
    version=__version__,
    description="Read-only aggregate endpoints for the CreditLab credit-risk research project. "
                + DISCLAIMER,
)


# ----------------------------------------------------------------------------- schemas
class Health(BaseModel):
    status: Literal["ok"]
    data_mode: str
    version: str


class SimulateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    odds_multiplier: float = Field(1.0, ge=0.25, le=5.0, description="PD odds multiplier m")
    lgd: float = Field(0.60, ge=0.0, le=1.0, description="HYPOTHETICAL loss given default")
    ccf: float = Field(0.50, ge=0.0, le=1.0, description="Credit conversion factor on undrawn limit")
    drawn_increase: float = Field(0.0, ge=0.0, le=1.0, description="Share of undrawn limit drawn before default")
    cure_rate: float = Field(0.0, ge=0.0, le=0.95, description="Share of missed payments assumed to cure")
    rho: float = Field(0.04, ge=0.0, le=0.5, description="One-factor asset correlation (assumed)")
    confidence: float = Field(0.99, description=f"One of {CONFIDENCE_LEVELS}")
    n_sims: int = Field(10_000, ge=1_000, le=API_MAX_SIMS)
    seed: int = Field(20051001, ge=0, le=2**32 - 1)


class SimulateResponse(BaseModel):
    status: str
    inputs: dict
    expected_loss: float
    mc_mean: float
    loss_sd: float
    var: float
    es: float
    unexpected_loss: float
    var_mc_se: float
    es_mc_se: float
    var_semi_analytic: float | None
    es_semi_analytic: float | None
    seconds: float
    disclaimer: str


# ----------------------------------------------------------------------------- helpers
def _src() -> Source:
    src = get_source()
    if src is None:
        raise HTTPException(503, "No research artifacts or demo snapshot available. "
                                 "Run `creditlab all` or restore demo/snapshot/.")
    return src


def _clean(obj):
    """Make values JSON-safe (NaN/inf -> None)."""
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean(v) for v in obj]
    if isinstance(obj, float | np.floating):
        return None if not math.isfinite(float(obj)) else float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def _records(df) -> list[dict]:
    return _clean(df.to_dict(orient="records"))


# ----------------------------------------------------------------------------- endpoints
@app.get("/health", response_model=Health)
def health() -> Health:
    src = get_source()
    return Health(status="ok", data_mode=src.mode if src else "none", version=__version__)


@app.get("/metadata")
def metadata() -> dict:
    src = _src()
    meta = {"data_mode": src.mode, "disclaimer": DISCLAIMER,
            "dataset": {"name": "Default of Credit Card Clients (UCI 350)", "doi": "10.24432/C55S3H",
                        "license": "CC BY 4.0", "population": "30,000 Taiwanese cardholders, 2005"}}
    if src.exists("manifest.json"):
        m = src.json("manifest.json")
        meta["provenance"] = {k: m.get(k) for k in ("created_utc", "git_commit", "git_dirty",
                                                    "config_fingerprint", "seed")}
    if src.exists("metrics/selection.json"):
        meta["primary_model"] = src.json("metrics/selection.json")["primary_model"]
    return _clean(meta)


@app.get("/portfolio/summary")
def portfolio_summary() -> dict:
    src = _src()
    el = src.json("metrics/risk/expected_loss_summary.json")
    keep = ("n_accounts", "total_ead", "total_el", "el_rate_of_ead", "mean_pd", "ead_weighted_pd",
            "expected_defaults", "observed_defaults_in_portfolio", "ead_herfindahl",
            "share_el_top_pd_decile")
    return _clean({"portfolio": "test split (6,000 accounts), out-of-sample PDs",
                   **{k: el.get(k) for k in keep}, "assumptions": el.get("assumptions"),
                   "status": "HYPOTHETICAL money; PDs estimated"})


@app.get("/portfolio/segments")
def portfolio_segments(by: Literal["risk_band", "decile"] = Query("risk_band")) -> dict:
    src = _src()
    if by == "risk_band":
        return {"by": by, "rows": _records(src.csv("metrics/risk/risk_bands.csv"))}
    d = src.csv("metrics/studies/deciles.csv")
    sel = src.json("metrics/selection.json")
    d = d[(d["split"] == "test") & (d["model"] == sel["primary_model"])]
    return {"by": by, "model": sel["primary_model"], "split": "test", "rows": _records(d)}


@app.get("/models")
def models() -> dict:
    src = _src()
    sel = src.json("metrics/selection.json")
    return {"selected_using": sel["selected_using"], "primary_model": sel["primary_model"],
            "rules": {k: sel[k] for k in ("rule_calibration", "rule_primary", "rule_threshold")},
            "families": _clean({f: {k: v for k, v in d.items() if k != "qualifying_calibrations"}
                                for f, d in sel["families"].items()})}


@app.get("/models/metrics")
def model_metrics(split: Literal["validation", "test"] = Query("test")) -> dict:
    src = _src()
    sel = src.json("metrics/selection.json")
    frozen = [d["model"] for d in sel["families"].values()] + ["dummy_raw"]
    t = src.csv(f"metrics/{split}_metrics.csv").set_index("model")
    rows = [{"model": m, **t.loc[m].to_dict()} for m in frozen if m in t.index]
    out = {"split": split, "models": _clean(rows)}
    if split == "test":
        out["note"] = ("Historical test split, inspected once before decision D9; not an "
                       "independent validation.")
        out["bootstrap_ci"] = _records(src.csv("metrics/test_bootstrap_ci.csv"))
    return out


@app.get("/scenarios")
def scenarios() -> dict:
    src = _src()
    if not src.exists("metrics/stresslab/lab_scenarios.csv"):
        raise HTTPException(404, "Precomputed scenarios not available.")
    t = src.csv("metrics/stresslab/lab_scenarios.csv")
    return {"status": "precomputed by `creditlab stresslab`; HYPOTHETICAL assumptions",
            "scenarios": _records(t)}


@app.post("/risk/simulate", response_model=SimulateResponse)
async def simulate(req: SimulateRequest) -> SimulateResponse:
    if req.confidence not in CONFIDENCE_LEVELS:
        raise HTTPException(422, f"confidence must be one of {CONFIDENCE_LEVELS}")
    src = _src()
    if not src.has_portfolio():
        raise HTTPException(503, "Portfolio vectors are not available in this data source.")
    try:
        x = StressInputs(**req.model_dump())
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    port = src.portfolio()
    async with _sim_slots:
        try:
            r = await asyncio.wait_for(asyncio.to_thread(run_lab, port, x), SIM_TIMEOUT_S)
        except TimeoutError as exc:
            raise HTTPException(504, "Simulation exceeded the time limit; use fewer paths.") from exc
    keys = ("expected_loss", "mc_mean", "loss_sd", "var", "es", "unexpected_loss", "var_mc_se",
            "es_mc_se", "var_semi_analytic", "es_semi_analytic", "seconds")
    return SimulateResponse(status=r["status"], inputs=r["inputs"], disclaimer=DISCLAIMER,
                            **_clean({k: r[k] for k in keys}))
