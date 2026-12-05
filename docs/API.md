# CreditLab API

A read-only FastAPI service over the same data source as the dashboard: the research artifacts
when they exist, otherwise the committed demo snapshot (`CREDITLAB_DATA=research|demo|auto`). It
returns aggregates only; no endpoint returns account-level rows or identifiers.

```bash
make api                     # http://127.0.0.1:8000, interactive docs at /docs (OpenAPI at /openapi.json)
```

Every response that contains money carries the hypothetical-assumption status. Only PD is
estimated from data; LGD, EAD, CCF, cure and correlation are assumptions.

## Endpoints

| Method | Path | Returns |
|---|---|---|
| GET | `/health` | `{"status": "ok", "data_mode": "research" \| "demo", "version": ...}` |
| GET | `/metadata` | dataset citation (UCI 350, DOI 10.24432/C55S3H, CC BY 4.0), primary model, disclaimer |
| GET | `/portfolio/summary` | test-portfolio totals: accounts, EAD, EL, mean and EAD-weighted PD, concentration, assumptions |
| GET | `/portfolio/segments?by=risk_band\|decile` | the same measures by PD band or PD decile |
| GET | `/models` | validation-only selection rules and the chosen variant per family |
| GET | `/models/metrics?split=validation\|test` | metrics of the frozen models on that split |
| GET | `/scenarios` | the eight precomputed stress-lab scenarios (20,000 paths each) |
| POST | `/risk/simulate` | one live stress-lab run with the inputs in the body |

### `POST /risk/simulate`

Body fields (all optional; unknown fields are rejected):

| Field | Default | Allowed |
|---|---|---|
| `odds_multiplier` | 1.0 | 0.25–5.0 (PD′ = mP / (1 − P + mP)) |
| `lgd` | 0.60 | 0–1 |
| `ccf` | 0.50 | 0–1 |
| `drawn_increase` | 0.0 | 0–1 (share of undrawn limit drawn before default) |
| `cure_rate` | 0.0 | 0–0.95 |
| `rho` | 0.04 | 0–0.5 |
| `confidence` | 0.99 | one of 0.95, 0.975, 0.99, 0.995 |
| `n_sims` | 10,000 | 1,000–20,000 |
| `seed` | 20051001 | 0 – 2³² − 1 |

Example (research data source, recorded 2026-12-05):

```bash
curl -s -X POST http://127.0.0.1:8000/risk/simulate \
     -H 'content-type: application/json' \
     -d '{"odds_multiplier": 1.5, "rho": 0.08, "n_sims": 5000, "seed": 7}'
```

```json
{
  "status": "HYPOTHETICAL: LGD, EAD, CCF, cure and correlation are assumptions, not estimates",
  "inputs": {"odds_multiplier": 1.5, "lgd": 0.6, "ccf": 0.5, "drawn_increase": 0.0, "cure_rate": 0.0,
             "rho": 0.08, "confidence": 0.99, "n_sims": 5000, "seed": 7, "factor_sampling": "stratified"},
  "expected_loss": 90357348.48,
  "var": 164835182.40,
  "es": 178145852.13,
  "var_mc_se": 2142198.48,
  "var_semi_analytic": 165616590.39,
  "es_semi_analytic": 178706832.55,
  "seconds": 0.48,
  "...": "..."
}
```

`var_semi_analytic` is the noise-free one-factor value for the same inputs; the gap to `var`
should be within a few `var_mc_se`.

## Errors

| Status | When |
|---|---|
| 422 | out-of-range or unknown field (`n_sims: 50000` → "Input should be less than or equal to 20000"; `{"foo": 1}` → "Extra inputs are not permitted"; `by=account` → "Input should be 'risk_band' or 'decile'") |
| 503 | no data source, or the source has no portfolio vectors (live simulation unavailable) |
| 504 | a simulation exceeded 30 s |
| 404 | precomputed scenarios missing |

## Limits and behaviour

* At most two simulations run at once (an `asyncio.Semaphore`); further requests wait.
* `n_sims` ≤ 20,000 bounds the work per request (about 0.5–1 s on a laptop).
* A request that times out returns 504, but its worker thread finishes in the background (Python
  threads cannot be cancelled); the `n_sims` cap keeps that bounded.
* No authentication, rate limiting or CORS configuration: the service is meant for local use or
  behind a gateway that provides them. See `docs/SECURITY.md`.

## Tests

`tests/test_api.py` calls every endpoint on the available data source (research artifacts, or the
demo snapshot in CI), checks input validation with eight out-of-range bodies, checks that VaR
scales exactly with LGD under common random numbers, and asserts that the route list contains no
account-level or parameterised paths.
