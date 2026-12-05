"""The research site renders without exceptions (headless AppTest), in research and demo mode.

Eight pages behind the router. Only the Stress Lab runs simulations; the other pages read saved
artifacts. Legacy v1 pages (app/legacy/) are kept working in research mode.
"""

from __future__ import annotations

import pytest

from creditlab.app_data import DEMO_ROOT, REQUIRED
from creditlab.utils.config import PROJECT_ROOT, load_config

SITE = ["app/site/overview.py", "app/site/portfolio.py", "app/site/modeling.py", "app/site/risk.py",
        "app/site/stress_lab.py", "app/site/uncertainty.py", "app/site/policy.py",
        "app/site/methodology.py"]
LEGACY = ["app/legacy/0_Overview_v1.py", "app/legacy/1_Data_Explorer.py",
          "app/legacy/2_Model_Comparison.py", "app/legacy/3_Calibration.py",
          "app/legacy/4_Portfolio_Risk.py", "app/legacy/5_Stress_Testing.py",
          "app/legacy/6_Policy_Lab.py", "app/legacy/7_Methodology.py"]

pytestmark = [pytest.mark.slow]


def _have_research() -> bool:
    art = load_config().artifacts
    return all((art / r).exists() for r in REQUIRED) and (art / "metrics" / "stresslab").exists()


def _have_demo() -> bool:
    return all((DEMO_ROOT / r).exists() for r in REQUIRED)


MODES = [pytest.param("research", marks=[pytest.mark.needs_artifacts,
                                         pytest.mark.skipif(not _have_research(), reason="run `creditlab all`")]),
         pytest.param("demo", marks=pytest.mark.skipif(not _have_demo(), reason="demo snapshot missing"))]


def _run(page: str, timeout: int = 180):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PROJECT_ROOT / page), default_timeout=timeout)
    at.run()
    return at


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("page", ["app/streamlit_app.py", *SITE])
def test_site_page_renders(page, mode, monkeypatch):
    monkeypatch.setenv("CREDITLAB_DATA", mode)
    at = _run(page)
    assert not at.exception, [e.value for e in at.exception]
    assert at.title, "page should render a title"
    assert not at.error, [e.value for e in at.error]


@pytest.mark.parametrize("mode", MODES)
def test_only_the_stress_lab_has_simulation_controls(mode, monkeypatch):
    monkeypatch.setenv("CREDITLAB_DATA", mode)
    for page in SITE:
        at = _run(page)
        has_sim_controls = bool(at.slider) or bool(at.number_input)
        assert has_sim_controls == page.endswith("stress_lab.py"), page


@pytest.mark.parametrize("mode", MODES)
def test_stress_lab_live_run(mode, monkeypatch):
    monkeypatch.setenv("CREDITLAB_DATA", mode)
    at = _run("app/site/stress_lab.py")
    at.slider[0].set_value(2.0)        # default odds multiplier
    at.slider[1].set_value(0.08)       # correlation
    at.selectbox[1].set_value(5_000)   # simulated months
    at.button[0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    captions = " ".join(c.value for c in at.caption)
    assert "Live run" in captions and "5,000 months" in captions


@pytest.mark.parametrize("mode", MODES)
def test_portfolio_filters_react(mode, monkeypatch):
    monkeypatch.setenv("CREDITLAB_DATA", mode)
    at = _run("app/site/portfolio.py")
    ms = at.multiselect[1]                 # September status
    ms.set_value(ms.value[:1]).run()
    assert not at.exception


def test_no_data_source_shows_setup_message(monkeypatch):
    import creditlab.app_data as app_data

    monkeypatch.setattr(app_data, "get_source", lambda mode=None: None)
    for page in SITE:
        at = _run(page, timeout=60)
        assert not at.exception, page
        assert any("No data source found" in e.value for e in at.error), page


@pytest.mark.needs_artifacts
@pytest.mark.skipif(not _have_research(), reason="run `creditlab all`")
@pytest.mark.parametrize("page", LEGACY)
def test_legacy_page_still_renders(page):
    at = _run(page)
    assert not at.exception, [e.value for e in at.exception]
