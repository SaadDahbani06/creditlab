"""Build the README and product-tour assets in docs/assets/ from real outputs.

Inputs: the browser-test screenshots (artifacts/browser/, written by `make browser-test`) and the
data source used by the dashboard (research artifacts or the demo snapshot). Outputs:

* docs/assets/screenshots/*.png      page screenshots, cropped and colour-quantised
* docs/assets/banner.svg             banner; the curves are noise-free one-factor loss densities
* docs/assets/icon.svg               project icon (copy of app/assets/icon.svg)
* docs/assets/finding-*.svg          two result charts
* docs/assets/creditlab-tour.gif     56-second captioned screenshot slideshow (not a screen recording)

Run from the project root:  python tools/build_readme_assets.py
"""

from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.stats import norm

from creditlab.app_data import get_source
from creditlab.risk.stress_lab import stressed_exposure

ROOT = Path(__file__).resolve().parents[1]
SHOTS = ROOT / "artifacts" / "browser"
OUT = ROOT / "docs" / "assets"
RED, BLUE, GREEN, INK, INK2, INK3, RULE = "#C8102E", "#2C6FB0", "#00875A", "#161616", "#585858", "#8A8A8A", "#E7E7E7"

# (page screenshot, top, bottom) in 1440-px-wide screenshot coordinates
CROPS = {
    "overview": ("overview-desktop.png", 0, 1110),
    "portfolio": ("portfolio-desktop.png", 1250, 2380),
    "models": ("models-desktop.png", 0, 1560),
    "risk": ("risk-desktop.png", 0, 1600),
    "stress-lab": ("stress-lab-live-desktop.png", 1130, 2240),
    "uncertainty": ("uncertainty-desktop.png", 0, 1120),
    "policy": ("policy-desktop.png", 0, 1200),
    "method": ("method-desktop.png", 2480, 3000),
    "stress-lab-phone": ("stress-lab-phone.png", 0, 1700),
}


# ----------------------------------------------------------------------------- screenshots
def screenshots() -> dict[str, Image.Image]:
    d = OUT / "screenshots"
    d.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, (file, top, bottom) in CROPS.items():
        im = Image.open(SHOTS / file).convert("RGB")
        im = im.crop((0, top, im.width, min(bottom, im.height)))
        out[name] = im
        im.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).save(
            d / f"{name}.png", optimize=True)
    return out


# ----------------------------------------------------------------------------- densities
def loss_density(pd_, w, rho: float, x: np.ndarray, n_grid: int = 801) -> np.ndarray:
    """Density of portfolio loss under the one-factor model (conditional normal mixture)."""
    F = np.linspace(-7, 7, n_grid)
    wF = norm.pdf(F)
    wF /= wF.sum()
    pf = norm.cdf((norm.ppf(pd_)[None, :] - np.sqrt(rho) * F[:, None]) / np.sqrt(1 - rho)) if rho else pd_[None, :]
    if not rho:
        wF = np.array([1.0])
    m = pf @ w
    s = np.sqrt((pf * (1 - pf)) @ (w ** 2))
    return (wF[:, None] * norm.pdf((x[None, :] - m[:, None]) / s[:, None]) / s[:, None]).sum(axis=0)


def portfolio_weights(src):
    port = src.portfolio()
    ead = stressed_exposure(port["LIMIT_BAL"], port["BILL_AMT1"], 0.5, 0.0)
    return port["pd"].to_numpy(float), 0.6 * ead


# ----------------------------------------------------------------------------- banner and icon
def banner(src) -> None:
    pd_, w = portfolio_weights(src)
    x = np.linspace(0, 240e6, 480)
    curves = {rho: loss_density(pd_, w, rho, x) for rho in (0.04, 0.12)}
    lab = src.csv("metrics/stresslab/lab_scenarios.csv").set_index("scenario_id")
    var = {0.04: lab.loc["baseline", "var_semi_analytic"], 0.12: lab.loc["higher_dependence", "var_semi_analytic"]}
    X0, X1, Y0, Y1 = 700, 1230, 250, 70
    peak = max(c.max() for c in curves.values())

    def px(v):
        return X0 + (v - x[0]) / (x[-1] - x[0]) * (X1 - X0)

    def py(dv):
        return Y0 - dv / peak * (Y0 - Y1)

    def path(c, close=False):
        pts = " ".join(f"{px(a):.1f},{py(b):.1f}" for a, b in zip(x, c, strict=True))
        return f"M{px(x[0]):.1f},{Y0} L{pts} L{px(x[-1]):.1f},{Y0} Z" if close else f"M{pts}"

    c04, c12 = curves[0.04], curves[0.12]
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="320" viewBox="0 0 1280 320" role="img"
     aria-label="CreditLab: Credit Risk Intelligence and Portfolio Stress Testing">
  <rect width="1280" height="320" fill="#FFFFFF"/>
  <rect x="0" y="0" width="1280" height="6" fill="{RED}"/>
  <rect x="64" y="78" width="44" height="44" rx="5" fill="{RED}"/>
  <path d="M74 110 L84 97 L91 103 L99 90" fill="none" stroke="#FFFFFF" stroke-width="3.6" stroke-linecap="round" stroke-linejoin="round"/>
  <text x="124" y="116" font-family="Georgia, 'Times New Roman', serif" font-size="54" font-weight="700" fill="{INK}">CreditLab</text>
  <text x="66" y="168" font-family="-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif" font-size="25" fill="{INK}">Credit Risk Intelligence &amp; Portfolio Stress Testing</text>
  <text x="66" y="212" font-family="-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif" font-size="16" fill="{INK2}">Default models · calibration · Monte Carlo tail risk · stress testing</text>
  <text x="66" y="236" font-family="-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif" font-size="16" fill="{INK2}">SQL warehouse · dashboard · API · Excel and Power BI reporting</text>
  <text x="66" y="282" font-family="-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif" font-size="13" fill="{INK3}">Independent research on public 2005 data (UCI 350, 30,000 accounts). Not a lending system.</text>
  <line x1="{X0}" y1="{Y0}" x2="{X1}" y2="{Y0}" stroke="{RULE}" stroke-width="1.5"/>
  <path d="{path(c04, True)}" fill="{RED}" fill-opacity="0.12"/>
  <path d="{path(c04)}" fill="none" stroke="{RED}" stroke-width="2.5"/>
  <path d="{path(c12)}" fill="none" stroke="{INK}" stroke-width="2" stroke-dasharray="6 5"/>
  <line x1="{px(var[0.04]):.1f}" y1="{Y0}" x2="{px(var[0.04]):.1f}" y2="{Y1 + 20}" stroke="{RED}" stroke-width="1.5"/>
  <line x1="{px(var[0.12]):.1f}" y1="{Y0}" x2="{px(var[0.12]):.1f}" y2="{Y1 + 70}" stroke="{INK}" stroke-width="1.5"/>
  <text x="{px(var[0.04]) + 6:.1f}" y="{Y1 + 32}" font-family="-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif" font-size="13" fill="{INK}">99% VaR {var[0.04] / 1e6:.0f}M · correlation 0.04</text>
  <text x="{px(var[0.12]) + 6:.1f}" y="{Y1 + 82}" font-family="-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif" font-size="13" fill="{INK}">99% VaR {var[0.12] / 1e6:.0f}M · correlation 0.12</text>
  <text x="{X0}" y="{Y0 + 24}" font-family="-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif" font-size="12" fill="{INK3}">Hypothetical one-month loss, test portfolio: same PDs, two correlation assumptions</text>
</svg>
"""
    (OUT / "banner.svg").write_text(svg)
    shutil.copy(ROOT / "app" / "assets" / "icon.svg", OUT / "icon.svg")


# ----------------------------------------------------------------------------- result charts
def _style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(RULE)
    ax.tick_params(colors=INK2, labelsize=10, length=0)
    ax.grid(axis="x", color="#EFEFEF", linewidth=0.8)
    ax.set_axisbelow(True)


def finding_uncertainty(src) -> None:
    us = src.csv("metrics/stresslab/uncertainty_sources.csv")
    order = {"simulation": 0, "estimation": 1, "assumption": 2}
    us = us.assign(o=us.category.map(order)).sort_values(["o", "width"])
    colors = {"simulation": GREEN, "estimation": BLUE, "assumption": RED}
    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=100)
    y = np.arange(len(us))
    ax.barh(y, us.width / 1e6, color=[colors[c] for c in us.category], height=0.62)
    for yi, (wv, lab) in enumerate(zip(us.width / 1e6, us.source, strict=True)):
        ax.text(wv + 0.6, yi, f"{wv:.1f}M", va="center", fontsize=10, color=INK)
        ax.text(-0.8, yi, lab, va="center", ha="right", fontsize=10, color=INK)
    for cat, c in colors.items():
        ys = y[us.category.to_numpy() == cat]
        ax.text(-0.8, ys.max() + 0.48, cat.upper(), ha="right", va="center", fontsize=8.5, color=c, fontweight="bold")
    ax.set_yticks([])
    ax.set_xlabel("Width of the range of 99% VaR (NTD millions); baseline 99% VaR 114.8M", color=INK2, fontsize=10)
    ax.set_xlim(0, us.width.max() / 1e6 * 1.12)
    _style(ax)
    ax.set_title("What moves the tail: assumptions, not estimation or simulation", loc="left", fontsize=13,
                 color=INK, fontweight="bold", x=-0.70)
    fig.subplots_adjust(left=0.43, right=0.96, top=0.89, bottom=0.13)
    fig.savefig(OUT / "finding-uncertainty-sources.svg", facecolor="white")
    plt.close(fig)


def finding_dependence(src) -> None:
    pd_, w = portfolio_weights(src)
    x = np.linspace(20e6, 150e6, 700)
    lab = src.csv("metrics/stresslab/lab_scenarios.csv").set_index("scenario_id")
    fig, ax = plt.subplots(figsize=(9.2, 4.0), dpi=100)
    for rho, sid, col, nm in ((0.0, "independent_defaults", BLUE, "Independent defaults"),
                              (0.04, "baseline", RED, "Correlated defaults, ρ = 0.04")):
        dens = loss_density(pd_, w, rho, x)
        dens = dens / dens.max()
        ax.plot(x / 1e6, dens, color=col, linewidth=2)
        ax.fill_between(x / 1e6, dens, color=col, alpha=0.10, linewidth=0)
        v = lab.loc[sid, "var_semi_analytic"] / 1e6
        ax.axvline(v, color=col, linewidth=1.2, linestyle="--")
        ax.text(v + 0.8, 0.92 if rho else 0.15, f"{nm}\n99% VaR {v:.1f}M", color=INK, fontsize=10, va="top")
    el = lab.loc["baseline", "expected_loss"] / 1e6
    ax.axvline(el, color=INK, linewidth=1, linestyle=":")
    ax.text(el - 0.8, 1.03, f"Expected loss {el:.1f}M (same in both)", ha="right", fontsize=10, color=INK)
    ax.set_yticks([])
    ax.set_ylim(0, 1.1)
    ax.set_xlabel("Hypothetical one-month loss, test portfolio (NTD millions); each curve scaled to its own peak",
                  color=INK2, fontsize=10)
    _style(ax)
    ax.grid(False)
    ax.set_title("Same PDs, same expected loss, very different tails", loc="left", fontsize=13, color=INK,
                 fontweight="bold")
    fig.subplots_adjust(left=0.03, right=0.98, top=0.88, bottom=0.15)
    fig.savefig(OUT / "finding-dependence.svg", facecolor="white")
    plt.close(fig)


# ----------------------------------------------------------------------------- captioned slideshow
def _font(size: int, bold: bool = False):
    for path in (["/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/Library/Fonts/Arial Bold.ttf"] if bold else
                 ["/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf"]) + [
                     "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else
                     "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


# Slide name -> (screenshot, top of the region shown) in 1440-px screenshot coordinates
GIF_REGIONS = {
    "overview": ("overview-desktop.png", 440), "portfolio": ("portfolio-desktop.png", 1440),
    "models": ("models-desktop.png", 1000), "policy": ("policy-desktop.png", 560),
    "risk": ("risk-desktop.png", 760), "stress-lab": ("stress-lab-live-desktop.png", 1590),
    "uncertainty": ("uncertainty-desktop.png", 470), "method": ("method-desktop.png", 2440),
}

SLIDES = [
    ("overview", "1 · The question",
     "How well does six months of repayment history predict next-month default, and how far can the tail-risk numbers be trusted?"),
    ("portfolio", "2 · The data",
     "30,000 Taiwanese cardholders, April to September 2005. 22.1% missed the next payment. Explore cohorts by PD, status, utilization and limit."),
    ("models", "3 · What the models predict",
     "A probability of default per account. XGBoost reaches test AUC 0.790 against 0.780 for logistic regression (difference +0.010, CI +0.004 to +0.016)."),
    ("policy", "4 · Validation against simple rules",
     "Keeping 57.9% of accounts, the model's bad rate is 2.4 points below a repayment-history rule, and no better than logistic regression."),
    ("risk", "5 · Correlated defaults",
     "Same PDs, same expected loss (69.9M NTD, hypothetical). A small correlation, 0.04, raises the 99% VaR from 74.8M to 114.6M."),
    ("stress-lab", "6 · Stress testing lab",
     "Change any assumption; baseline and scenario share random numbers. Default odds x1.5: 99% VaR 140.9M against 114.2M (+23%), 10,000 paths."),
    ("uncertainty", "7 · What moves the tail",
     "Correlation 0.02-0.08 moves the 99% VaR by 36.1M; re-estimating the model by 5.8M; Monte Carlo error by 2.3M. Assumptions dominate."),
    ("method", "8 · Limits",
     "The target is a missed payment, not a charge-off; one period; random splits. Money figures are hypothetical. Not a lending system."),
]


def _wrap(draw, text, font, width):
    words, lines, cur = text.split(), [], ""
    for wd in words:
        t = f"{cur} {wd}".strip()
        if draw.textlength(t, font=font) <= width:
            cur = t
        else:
            lines.append(cur)
            cur = wd
    return lines + [cur]


def tour_gif() -> None:
    W, H, CAP = 1100, 720, 150
    title_f, body_f, foot_f = _font(28, True), _font(19), _font(14)
    frames = []
    for name, title, body in SLIDES:
        fr = Image.new("RGB", (W, H), "white")
        d = ImageDraw.Draw(fr)
        d.rectangle([0, 0, W, 5], fill=RED)
        d.text((32, 22), title, font=title_f, fill=INK)
        for i, line in enumerate(_wrap(d, body, body_f, W - 64)[:3]):
            d.text((32, 64 + i * 26), line, font=body_f, fill=INK2)
        file, top = GIF_REGIONS[name]
        im = Image.open(SHOTS / file).convert("RGB")
        im = im.crop((150, top, 1290, min(im.height, top + int(1140 * (H - CAP - 36) / (W - 40)))))
        im = im.resize((W - 40, int(im.height * (W - 40) / im.width)), Image.Resampling.LANCZOS)
        fr.paste(im.crop((0, 0, im.width, H - CAP - 36)), (20, CAP))
        d.line([(0, CAP - 1), (W, CAP - 1)], fill=RULE, width=1)
        d.text((32, H - 26), "CreditLab · captioned screenshots of the dashboard (demo snapshot), not a screen recording",
               font=foot_f, fill=INK3)
        frames.append(fr.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
    frames[0].save(OUT / "creditlab-tour.gif", save_all=True, append_images=frames[1:], duration=7000, loop=0,
                   optimize=True)


def main() -> None:
    src = get_source("demo")
    OUT.mkdir(parents=True, exist_ok=True)
    banner(src)
    finding_uncertainty(src)
    finding_dependence(src)
    screenshots()
    tour_gif()
    for p in sorted(OUT.rglob("*")):
        if p.is_file():
            print(f"{p.relative_to(ROOT)}  {p.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
