# Running and deploying

Nothing is deployed. This page describes how to run CreditLab locally and how it could be hosted.
No hosting account was created and no URL exists.

## Local

```bash
make setup        # .venv with pinned dependencies (Python 3.11–3.13)
make demo         # dashboard on the committed demo snapshot: no download, no pipeline
make test         # test suite (tests needing the dataset or artifacts skip if absent)
make reproduce    # full pipeline: downloads the public dataset, then creditlab all
make app          # dashboard on research artifacts if present, else the demo snapshot
make api          # read-only API on http://127.0.0.1:8000 (docs at /docs)
make reports      # Excel workbook and Power BI build package
make validate     # warehouse, SQL reconciliation, v1 checksums, artifact tests
make lint         # ruff
make audit        # pip-audit
```

The data source is chosen by `CREDITLAB_DATA` (`auto` by default: research artifacts if present,
else the demo snapshot). Every page shows which source it is reading.

## Docker

```bash
docker build -t creditlab .
docker run --rm -p 8501:8501 creditlab              # dashboard on the demo snapshot
docker run --rm -p 8000:8000 creditlab api          # API on the demo snapshot
docker compose up                                   # both
```

The image uses `python:3.11.15-slim-bookworm`, runs as a non-root user (uid 10001) and defaults
to demo mode. **Not yet verified:** Docker is not installed on the development machine, so the
image has not been built locally. The CI `docker` job builds it and smoke-tests the API container
once the branch is pushed.

## Streamlit Community Cloud (option, not set up)

1. Push the repository to GitHub.
2. New app → repository, branch, main file `app/streamlit_app.py`, Python 3.11.
3. The platform installs the root `requirements.txt` (the pinned runtime dependencies). The
   package itself is not installed there, so the entry point adds `src/` to the import path when
   `creditlab` is not importable.
4. Set the environment variable (secret) `CREDITLAB_DATA=demo`. The app then runs entirely on
   `demo/snapshot/`, including live stress runs, and never downloads the dataset.

Verified locally on 2026-12-05 in a clean virtual environment with only `requirements.txt`
installed: all eight pages rendered and a live Stress Lab run completed. Not verified on the
hosted platform itself.

## Static product tour (option, not set up)

`docs/tour/` is a static page with real screenshots and the guided walkthrough. GitHub Pages can
serve it from the `docs/` folder of the default branch (Settings → Pages). It needs no server.

## API hosting

The API is designed for local use. Before exposing it, put it behind a gateway that adds
authentication, rate limiting and TLS (`docs/SECURITY.md`).

## Refresh cycle

```
creditlab all                      # research artifacts (stages fetch … report)
creditlab demo-export              # on a clean tree; snapshot records the commit
creditlab reports --source auto    # Excel + Power BI package
```
