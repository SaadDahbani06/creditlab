# Security review

**Date:** 2026-12-05. **Scope:** the `upgrade/v2` branch of this repository: Python package,
dashboard, API, Dockerfile, CI workflows and the pinned dependency files. **Out of scope:** the
hosting platform, GitHub account settings and any deployment (none exists).

## Dependency audit

`pip-audit` (2.10.1, PyPI/OSV advisory data as of the date above):

| File | Result |
|---|---|
| `requirements-lock.txt` (research + dashboard) | No known vulnerabilities |
| `requirements-api.txt` (FastAPI, openpyxl) | No known vulnerabilities |
| `requirements-dev-extra.txt` (test and audit tools) | No known vulnerabilities |

One finding during the upgrade: `pycel` 1.0b30, briefly added to evaluate Excel formulas in
tests, has CVE-2024-53924 (code execution when evaluating an untrusted spreadsheet; no fixed
release). It was removed and replaced by `tests/xlsx_formula.py`, which never calls `eval`.

CI runs `pip-audit` on all three requirement files on every push, and Dependabot (`.github/dependabot.yml`)
proposes weekly updates for pip, GitHub Actions and the Docker base image. Neither has run yet:
both need the branch on GitHub.

## Threat model (summary)

The project publishes research on a public dataset. It holds no credentials, personal data
beyond the public dataset, or write paths reachable from the network.

| Surface | Risk | Control |
|---|---|---|
| API input | resource exhaustion through large simulations | `n_sims` ≤ 20,000, two concurrent runs, 30 s timeout, Pydantic validation with `extra="forbid"` |
| API output | leaking account-level data | aggregates only; a test asserts the route list has no account-level paths |
| Dashboard | same | live simulation uses anonymised PD/limit/balance vectors; no identifiers |
| Demo snapshot | publishing non-aggregate data | allow-list of files, deny-list of substrings, SHA-256 manifest, refuses a dirty tree |
| Warehouse | partial or corrupted refresh | build to a temp file, integrity SQL, `os.replace`; readers open read-only |
| SQL | injection | queries are static files; the only parameters are internal enums |
| Container | privilege | non-root user (uid 10001), slim base, no build tools at runtime |
| Supply chain | compromised or vulnerable packages | exact pins, `pip-audit`, Dependabot |
| Secrets | committed credentials | none needed; `.gitignore` covers `.env`; a pattern scan of tracked files (key/token/password assignments, AWS, GitHub and API-key prefixes) found none |

## Known residual risks

* The API has no authentication, rate limiting or CORS policy. It should not be exposed to the
  internet without a gateway that adds them.
* A timed-out simulation thread keeps running until it finishes (bounded by the `n_sims` cap).
* The Docker image has not been built or scanned locally (Docker is not installed on the
  development machine); the CI job builds it but has not run.
* The dataset is public (CC BY 4.0) and contains no names. It does contain sex, education,
  marital status and age, which the model does not use; they appear only in the aggregate
  subgroup audit.

## Reporting

Please open a GitHub issue for security concerns; do not include exploit details in public until
the maintainer has responded.
