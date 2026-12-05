"""Browser tests: every page in a real browser at desktop and phone widths (demo snapshot).

Run with `make browser-test` (or `pytest -m browser tests/browser`). Uses the installed Google
Chrome through Playwright by default; set CREDITLAB_BROWSER_CHANNEL=chromium to use Playwright's
own Chromium (as CI does). Screenshots go to artifacts/browser/.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
import urllib.request

import pytest

from creditlab.utils.config import PROJECT_ROOT

pytestmark = pytest.mark.browser
playwright = pytest.importorskip("playwright.sync_api")

PAGES = {"overview": "/", "portfolio": "/portfolio", "models": "/models", "risk": "/risk",
         "stress-lab": "/stress-lab", "uncertainty": "/uncertainty", "policy": "/policy", "method": "/method"}
CHART_PAGES = {"overview", "portfolio", "models", "risk", "stress-lab", "uncertainty", "policy"}
SHOTS = PROJECT_ROOT / "artifacts" / "browser"
BENIGN = ("favicon", "fonts.googleapis", "fonts.gstatic", "Failed to load resource")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def server():
    port = _free_port()
    env = {**os.environ, "CREDITLAB_DATA": os.environ.get("CREDITLAB_DATA", "demo")}
    proc = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", "app/streamlit_app.py", "--server.port", str(port),
         "--server.headless", "true", "--browser.gatherUsageStats", "false"],
        cwd=PROJECT_ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{port}"
    for _ in range(60):
        try:
            urllib.request.urlopen(f"{url}/_stcore/health", timeout=2)
            break
        except Exception:
            time.sleep(0.5)
    else:
        proc.kill()
        pytest.fail("streamlit did not start")
    yield url
    proc.terminate()
    proc.wait(timeout=10)


@pytest.fixture(scope="module")
def browser():
    from playwright.sync_api import sync_playwright

    channel = os.environ.get("CREDITLAB_BROWSER_CHANNEL", "chrome")
    with sync_playwright() as p:
        try:
            b = p.chromium.launch(channel=None if channel == "chromium" else channel)
        except Exception as exc:  # pragma: no cover - environment without a browser
            pytest.skip(f"no browser available: {exc}")
        yield b
        b.close()


def _full_shot(page, path, width: int) -> None:
    """Streamlit scrolls inside its main container, so grow the viewport to the content height."""
    h = page.evaluate("""() => { const m = document.querySelector('[data-testid="stMain"]');
        return Math.max(m ? m.scrollHeight : 0, document.documentElement.scrollHeight); }""")
    page.set_viewport_size({"width": width, "height": int(min(max(h, 600), 16000))})
    page.wait_for_timeout(1200)
    page.screenshot(path=str(path), full_page=True)


def _open(browser, url: str, width: int, height: int):
    ctx = browser.new_context(viewport={"width": width, "height": height}, accept_downloads=True,
                              device_scale_factor=1)
    page = ctx.new_page()
    errors: list[str] = []
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(url, wait_until="networkidle")
    page.wait_for_selector('[data-testid="stMainBlockContainer"] h1', timeout=60_000)
    page.wait_for_timeout(1500)
    return ctx, page, errors


@pytest.mark.parametrize("name", list(PAGES))
@pytest.mark.parametrize("viewport", [("desktop", 1440, 1000), ("phone", 390, 844)])
def test_page_renders_cleanly(server, browser, name, viewport):
    label, w, h = viewport
    ctx, page, errors = _open(browser, server + PAGES[name], w, h)
    try:
        assert page.locator('[data-testid="stException"]').count() == 0
        if name in CHART_PAGES:
            page.wait_for_selector(".js-plotly-plot", timeout=30_000)
            assert page.locator(".js-plotly-plot").count() >= 1
        overflow = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
        assert overflow <= 1, f"horizontal overflow of {overflow}px"
        real = [e for e in errors if not any(b in e for b in BENIGN)]
        assert not real, real
        SHOTS.mkdir(parents=True, exist_ok=True)
        _full_shot(page, SHOTS / f"{name}-{label}.png", w)
    finally:
        ctx.close()


def test_navigation_links(server, browser):
    ctx, page, _ = _open(browser, server, 1440, 1000)
    try:
        for name, path in list(PAGES.items())[1:]:
            page.goto(server + path, wait_until="networkidle")
            page.wait_for_selector('[data-testid="stMainBlockContainer"] h1', timeout=60_000)
            assert page.locator('[data-testid="stException"]').count() == 0, name
    finally:
        ctx.close()


def test_stress_lab_live_simulation(server, browser):
    ctx, page, errors = _open(browser, server + "/stress-lab", 1440, 1000)
    try:
        page.get_by_role("button", name="Run simulation").click()
        page.get_by_text("Live run:", exact=False).first.wait_for(timeout=90_000)
        page.wait_for_timeout(1000)
        assert page.locator('[data-testid="stException"]').count() == 0
        _full_shot(page, SHOTS / "stress-lab-live-desktop.png", 1440)
    finally:
        ctx.close()


def test_csv_download(server, browser):
    ctx, page, _ = _open(browser, server + "/portfolio", 1440, 1000)
    try:
        with page.expect_download(timeout=30_000) as dl:
            page.get_by_role("button", name="Download CSV").first.click()
        path = dl.value.path()
        text = open(path).read()
        assert text.splitlines()[0].startswith("pd_band") and len(text.splitlines()) > 2
    finally:
        ctx.close()
