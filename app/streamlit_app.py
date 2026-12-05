"""CreditLab research site (entry point and navigation).

Run from the project root:  streamlit run app/streamlit_app.py   (or `make app` / `make demo`)

Eight pages. Every number is read from saved artifacts (research mode) or from the committed demo
snapshot (demo mode); the Stress Testing Lab can also run new, bounded simulations. The v1
interactive tools are preserved in app/legacy/ (see app/legacy/README.md).
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

try:  # installed with `pip install -e .`; hosted platforms may only install requirements.txt
    import creditlab  # noqa: F401
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from creditlab.reporting.dashboard import ICON, apply_theme

st.set_page_config(page_title="CreditLab", layout="wide",
                   page_icon=str(ICON) if ICON.exists() else None)
PAGES = [
    st.Page("site/overview.py", title="Overview", default=True),
    st.Page("site/portfolio.py", title="Portfolio", url_path="portfolio"),
    st.Page("site/modeling.py", title="Models", url_path="models"),
    st.Page("site/risk.py", title="Risk", url_path="risk"),
    st.Page("site/stress_lab.py", title="Stress Lab", url_path="stress-lab"),
    st.Page("site/uncertainty.py", title="Uncertainty", url_path="uncertainty"),
    st.Page("site/policy.py", title="Policy", url_path="policy"),
    st.Page("site/methodology.py", title="Data & Method", url_path="method"),
]
page = st.navigation(PAGES, position="top")
apply_theme(page.title)
page.run()
