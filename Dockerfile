# CreditLab dashboard + API image (demo snapshot by default; no dataset, no secrets).
# Build:  docker build -t creditlab .
# Run:    docker run --rm -p 8501:8501 creditlab                         # dashboard
#         docker run --rm -p 8000:8000 creditlab api                     # API (docs at /docs)
# Status: written and reviewed, not built in the development environment (Docker unavailable
# there; see docs/DEPLOY.md). CI builds it on every push (.github/workflows/ci.yml).

FROM python:3.11.15-slim-bookworm AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    CREDITLAB_DATA=demo

# libgomp is required by the XGBoost wheel at import time.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/* \
 && useradd --create-home --uid 10001 creditlab

WORKDIR /app
COPY requirements-lock.txt requirements-api.txt ./
RUN pip install -r requirements-lock.txt -r requirements-api.txt

COPY --chown=creditlab:creditlab pyproject.toml README.md ./
COPY --chown=creditlab:creditlab src ./src
COPY --chown=creditlab:creditlab app ./app
COPY --chown=creditlab:creditlab configs ./configs
COPY --chown=creditlab:creditlab sql ./sql
COPY --chown=creditlab:creditlab .streamlit ./.streamlit
COPY --chown=creditlab:creditlab demo ./demo
COPY --chown=creditlab:creditlab docs ./docs
RUN pip install --no-deps -e . \
 && chmod -R a-w /app/demo

USER creditlab
EXPOSE 8501 8000
COPY --chown=creditlab:creditlab docker/entrypoint.sh /usr/local/bin/entrypoint.sh
COPY --chown=creditlab:creditlab docker/healthcheck.py /usr/local/bin/healthcheck.py
HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
  CMD ["python", "/usr/local/bin/healthcheck.py"]
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["dashboard"]
