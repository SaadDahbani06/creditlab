#!/bin/sh
# Entrypoint for the CreditLab image: `dashboard` (default) or `api`.
set -eu
case "${1:-dashboard}" in
  dashboard)
    exec streamlit run app/streamlit_app.py --server.address=0.0.0.0 --server.port=8501 --server.headless=true ;;
  api)
    exec uvicorn creditlab.api.app:app --host 0.0.0.0 --port 8000 --workers 1 ;;
  *)
    exec "$@" ;;
esac
