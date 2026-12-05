"""Excel report: a formula-driven workbook built from aggregate artifacts (research or demo source).

Sheets: Summary, Assumptions, Portfolio, Segmentation, Models, Scenarios, Sensitivity, Methodology.

* Input assumptions (LGD, CCF, cure rate) live on the Assumptions sheet as named ranges, styled as
  inputs (blue text on a pale yellow fill). Changing them recalculates every expected-loss cell.
* Expected loss is computed in Excel from exposure components, EL = LGD x (1 - cure) x
  (sum PD x drawn + CCF x sum PD x undrawn), which is exact because EL is linear in these inputs.
  Stress multipliers and correlation are not linear, so scenario figures come from the Python
  engine and are labelled as values.
* Formula cells are verified in tests with an independent evaluator (pycel) against Python and SQL.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from openpyxl import Workbook
from openpyxl.chart import BarChart, LineChart, Reference
from openpyxl.formatting.rule import CellIsRule, ColorScaleRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.workbook.defined_name import DefinedName

from creditlab.app_data import Source

INK, MUTED, RED, BLUE = "161616", "6B6B6B", "C8102E", "2C6FB0"
INPUT_FILL = PatternFill("solid", fgColor="FFF6D5")
HEAD_FILL = PatternFill("solid", fgColor="F3F3F3")
THIN = Side(style="thin", color="D9D9D9")
NTD = '#,##0;[Red]-#,##0'
NTD_M = '#,##0.0,,"M";[Red]-#,##0.0,,"M"'
PCT = '0.0%'
DISCLAIMER = ("Independent research on public 2005 data (UCI Default of Credit Card Clients). Not an "
              "underwriting, lending or regulatory tool. Only PD is estimated from data; LGD, EAD, cure, "
              "correlation and stress inputs are HYPOTHETICAL. Money figures treat a missed payment as a "
              "charge-off at the assumed LGD and are not observed losses.")


def _title(ws, text: str, sub: str | None = None) -> None:
    ws["A1"] = text
    ws["A1"].font = Font(name="Calibri", size=16, bold=True, color=INK)
    if sub:
        ws["A2"] = sub
        ws["A2"].font = Font(size=10, italic=True, color=MUTED)
        ws["A2"].alignment = Alignment(wrap_text=True, vertical="top")
        ws.row_dimensions[2].height = 45


def _header(ws, row: int, labels: list[str], col: int = 1) -> None:
    for j, lab in enumerate(labels):
        c = ws.cell(row=row, column=col + j, value=lab)
        c.font = Font(bold=True, color=INK)
        c.fill = HEAD_FILL
        c.border = Border(bottom=Side(style="thin", color=INK))
        c.alignment = Alignment(wrap_text=True, vertical="bottom", horizontal="center")


def _widths(ws, widths: dict[str, float]) -> None:
    for col, w in widths.items():
        ws.column_dimensions[col].width = w


def _name(wb: Workbook, name: str, ref: str) -> None:
    wb.defined_names[name] = DefinedName(name, attr_text=ref)


def build_workbook(src: Source, path: Path) -> dict:
    """Write the workbook to ``path``; return the expected (Python) values used by the tests."""
    sel = src.json("metrics/selection.json")
    cube = src.csv("metrics/studies/portfolio_cube.csv")
    lab = src.csv("metrics/stresslab/lab_scenarios.csv")
    sens = src.csv("metrics/stresslab/sensitivity_curves.csv")
    diag = src.csv("metrics/studies/diagnostics_summary.csv")
    boot = src.csv("metrics/test_bootstrap_ci.csv")
    wb = Workbook()

    # ------------------------------------------------------------------ Assumptions
    wa = wb.active
    wa.title = "Assumptions"
    _title(wa, "Assumptions (HYPOTHETICAL inputs)",
           "Blue cells on a yellow fill are inputs; change them and every expected-loss formula updates. "
           "None of these values is observed in the dataset.")
    _header(wa, 4, ["Input", "Value", "Meaning"])
    inputs = [("LGD", 0.60, "Loss given default: share of exposure lost when an account defaults"),
              ("CCF", 0.50, "Credit conversion factor: share of the undrawn limit drawn by default"),
              ("CURE", 0.00, "Cure rate: share of missed payments assumed to cure with no loss")]
    for i, (nm, v, meaning) in enumerate(inputs):
        r = 5 + i
        wa.cell(r, 1, nm).font = Font(bold=True)
        c = wa.cell(r, 2, v)
        c.font, c.fill, c.number_format = Font(color=BLUE, bold=True), INPUT_FILL, "0.00"
        wa.cell(r, 3, meaning)
        _name(wb, nm, f"Assumptions!$B${r}")
    wa.cell(9, 1, "Not in this workbook").font = Font(bold=True)
    wa.cell(9, 3, "Default-odds stress and asset correlation change PDs and loss dependence non-linearly; "
                  "their effects come from the Python simulation engine (Scenarios sheet, values).")
    _widths(wa, {"A": 18, "B": 10, "C": 95})

    # ------------------------------------------------------------------ Portfolio (formulas)
    wp = wb.create_sheet("Portfolio")
    _title(wp, "Test portfolio by PD band",
           "6,000 test accounts scored out of sample by the primary model. Observed counts and PDs are "
           "values; EAD, EL and shares are Excel formulas on the Assumptions inputs.")
    cols = ["PD band", "Accounts", "Observed defaults", "Sum of PD", "Sum PD × drawn", "Sum PD × undrawn",
            "Drawn (NTD)", "Undrawn (NTD)", "Observed default rate", "Mean PD", "EAD (NTD)",
            "Expected loss (NTD)", "Share of EL", "EAD-weighted PD"]
    _header(wp, 4, cols)
    g = cube.groupby("pd_band").agg(accounts=("accounts", "sum"), defaults=("observed_defaults", "sum"),
                                    pd_sum=("pd_sum", "sum"), pdd=("pd_drawn_sum", "sum"),
                                    pdu=("pd_undrawn_sum", "sum"), drawn=("drawn_ntd", "sum"),
                                    undrawn=("undrawn_ntd", "sum")).reset_index()
    g = g.iloc[g["pd_band"].map(lambda s: float(s.strip("[(").split(",")[0])).argsort()].reset_index(drop=True)
    first, last = 5, 5 + len(g) - 1
    for i, row in g.iterrows():
        r = first + i
        for j, v in enumerate([row.pd_band, int(row.accounts), int(row.defaults), row.pd_sum, row.pdd, row.pdu,
                               row.drawn, row.undrawn], start=1):
            wp.cell(r, j, v)
        wp.cell(r, 9, f"=C{r}/B{r}")
        wp.cell(r, 10, f"=D{r}/B{r}")
        wp.cell(r, 11, f"=G{r}+CCF*H{r}")
        wp.cell(r, 12, f"=LGD*(1-CURE)*(E{r}+CCF*F{r})")
        wp.cell(r, 13, f"=L{r}/L{last + 1}")
        wp.cell(r, 14, f"=(E{r}+CCF*F{r})/K{r}")
    t = last + 1
    wp.cell(t, 1, "Total").font = Font(bold=True)
    for col in "BCDEFGHKL":
        wp[f"{col}{t}"] = f"=SUM({col}{first}:{col}{last})"
    wp[f"I{t}"], wp[f"J{t}"] = f"=C{t}/B{t}", f"=D{t}/B{t}"
    wp[f"M{t}"], wp[f"N{t}"] = f"=SUM(M{first}:M{last})", f"=(E{t}+CCF*F{t})/K{t}"
    for r in range(first, t + 1):
        for col in "GHKL":
            wp[f"{col}{r}"].number_format = NTD
        for col in "DEF":
            wp[f"{col}{r}"].number_format = "#,##0.0"
        for col in "IJMN":
            wp[f"{col}{r}"].number_format = PCT
        if r == t:
            for c in wp[r]:
                c.font = Font(bold=True)
                c.border = Border(top=Side(style="thin", color=INK))
    wp.conditional_formatting.add(f"I{first}:I{last}", ColorScaleRule(start_type="min", start_color="FFFFFF",
                                                                      end_type="max", end_color="F2B8C1"))
    _name(wb, "TotalAccounts", f"Portfolio!$B${t}")
    _name(wb, "TotalEAD", f"Portfolio!$K${t}")
    _name(wb, "TotalEL", f"Portfolio!$L${t}")
    _widths(wp, {get_column_letter(i): w for i, w in enumerate([14, 10, 11, 11, 15, 15, 15, 15, 12, 10, 15, 16, 10, 12], 1)})
    ch = BarChart()
    ch.type, ch.title, ch.y_axis.title = "col", "Share of expected loss by PD band", "Share"
    ch.add_data(Reference(wp, min_col=13, min_row=4, max_row=last), titles_from_data=True)
    ch.set_categories(Reference(wp, min_col=1, min_row=first, max_row=last))
    ch.height, ch.width, ch.legend = 7.5, 16, None
    wp.add_chart(ch, f"B{t + 3}")

    # ------------------------------------------------------------------ Segmentation
    wg = wb.create_sheet("Segmentation")
    _title(wg, "Segmentation: September repayment status × utilization",
           "Observed default rate per cell (formulas on counts). Conditional colouring from low (white) to high (red).")
    piv_a = cube.pivot_table(index="sep_status", columns="utilization_band", values="accounts", aggfunc="sum", fill_value=0)
    piv_d = cube.pivot_table(index="sep_status", columns="utilization_band", values="observed_defaults", aggfunc="sum", fill_value=0)
    order = [c for c in ["< 0", "0-10%", "10-50%", "50-90%", "90-100%", "> 100%"] if c in piv_a.columns]
    piv_a, piv_d = piv_a[order], piv_d[order]
    _header(wg, 4, ["Accounts", *order])
    _header(wg, 4, ["Defaults", *order], col=len(order) + 3)
    _header(wg, 4, ["Default rate", *order], col=2 * len(order) + 5)
    for i, status in enumerate(piv_a.index):
        r = 5 + i
        wg.cell(r, 1, status)
        wg.cell(r, len(order) + 3, status)
        wg.cell(r, 2 * len(order) + 5, status)
        for j, uband in enumerate(order):
            ca = wg.cell(r, 2 + j, int(piv_a.loc[status, uband]))
            cd = wg.cell(r, len(order) + 4 + j, int(piv_d.loc[status, uband]))
            rate = wg.cell(r, 2 * len(order) + 6 + j,
                           f'=IF({ca.coordinate}=0,"",{cd.coordinate}/{ca.coordinate})')
            rate.number_format = PCT
    lo = get_column_letter(2 * len(order) + 6)
    hi = get_column_letter(2 * len(order) + 5 + len(order))
    wg.conditional_formatting.add(f"{lo}5:{hi}{4 + len(piv_a)}",
                                  ColorScaleRule(start_type="num", start_value=0, start_color="FFFFFF",
                                                 end_type="num", end_value=0.8, end_color="E46A7E"))
    wg.column_dimensions["A"].width = 26

    # ------------------------------------------------------------------ Models
    wm = wb.create_sheet("Models")
    _title(wm, "Model comparison (frozen models)",
           "Training rows are in-sample (optimistic). Test = historical split, viewed once before decision D9; "
           "not an independent validation.")
    _header(wm, 4, ["Split", "Model", "ROC-AUC", "PR-AUC", "KS", "Brier", "Log loss", "Calibration slope",
                    "Calibration intercept (slope 1)"])
    for i, x in enumerate(diag.sort_values(["split", "model"]).itertuples()):
        r = 5 + i
        vals = [x.split, x.model, x.roc_auc, x.average_precision, x.ks, x.brier, x.log_loss,
                x.calibration_slope, x.calibration_intercept_slope_fixed]
        for j, v in enumerate(vals, 1):
            c = wm.cell(r, j, v)
            if j >= 3:
                c.number_format = "0.0000"
    n_models = len(diag)
    wm.conditional_formatting.add(f"C5:C{4 + n_models}", ColorScaleRule(start_type="min", start_color="FFFFFF",
                                                                        end_type="max", end_color="9CC0E6"))
    pair = boot[boot.model.str.contains(" - ")].set_index("metric")
    r0 = 6 + n_models
    wm.cell(r0, 1, "XGBoost − logistic (test, paired bootstrap 95% CI)").font = Font(bold=True)
    for k, m in enumerate(("roc_auc", "log_loss", "brier")):
        wm.cell(r0 + 1 + k, 1, m)
        wm.cell(r0 + 1 + k, 2, float(pair.loc[m, "boot_mean"])).number_format = "+0.0000;-0.0000"
        wm.cell(r0 + 1 + k, 3, f"[{pair.loc[m, 'ci_low']:+.4f}, {pair.loc[m, 'ci_high']:+.4f}]")
    _widths(wm, {"A": 12, "B": 16, "C": 10, "D": 10, "E": 10, "F": 10, "G": 10, "H": 12, "I": 16})

    # ------------------------------------------------------------------ Scenarios
    wsn = wb.create_sheet("Scenarios")
    _title(wsn, "Stress scenarios (values from the Python engine; changes are formulas)",
           "20,000 simulated months, stratified factor sampling, common random numbers. HYPOTHETICAL assumptions.")
    _header(wsn, 4, ["Scenario", "Description", "Expected loss", "VaR 99%", "ES 99%", "Unexpected loss",
                     "VaR change vs baseline", "VaR % change", "ES change vs baseline"])
    lab = lab.set_index("scenario_id")
    order_s = ["baseline", *[s for s in lab.index if s != "baseline"]]
    for i, sname in enumerate(order_s):
        r = 5 + i
        x = lab.loc[sname]
        for j, v in enumerate([sname, x.description, x.expected_loss, x["var"], x.es, x.unexpected_loss], 1):
            c = wsn.cell(r, j, v)
            if j >= 3:
                c.number_format = NTD_M
        wsn.cell(r, 7, f"=D{r}-D$5").number_format = NTD_M
        wsn.cell(r, 8, f"=D{r}/D$5-1").number_format = "+0%;-0%"
        wsn.cell(r, 9, f"=E{r}-E$5").number_format = NTD_M
    last_s = 4 + len(order_s)
    wsn.conditional_formatting.add(f"H6:H{last_s}", CellIsRule(operator="greaterThan", formula=["0.25"],
                                                                font=Font(color=RED, bold=True)))
    ch = BarChart()
    ch.type, ch.title, ch.y_axis.title = "bar", "VaR 99% by scenario (NTD)", "NTD"
    ch.add_data(Reference(wsn, min_col=4, min_row=4, max_row=last_s), titles_from_data=True)
    ch.set_categories(Reference(wsn, min_col=1, min_row=5, max_row=last_s))
    ch.height, ch.width, ch.legend = 8, 16, None
    wsn.add_chart(ch, f"B{last_s + 3}")
    _widths(wsn, {"A": 22, "B": 52, "C": 14, "D": 14, "E": 14, "F": 15, "G": 15, "H": 12, "I": 15})

    # ------------------------------------------------------------------ Sensitivity
    wv = wb.create_sheet("Sensitivity")
    _title(wv, "One assumption at a time (semi-analytic, no simulation noise)",
           "Baseline: LGD 0.60, CCF 0.50, correlation 0.04. Values from the Python engine.")
    _header(wv, 4, ["Parameter", "Value", "Expected loss", "VaR 99%", "ES 99%"])
    for i, x in enumerate(sens.itertuples()):
        r = 5 + i
        for j, v in enumerate([x.parameter, x.value, x.expected_loss, x.var_99, x.es_99], 1):
            c = wv.cell(r, j, v)
            if j >= 3:
                c.number_format = NTD_M
    rho_rows = [5 + i for i, x in enumerate(sens.itertuples()) if x.parameter == "rho"]
    if rho_rows:
        ch = LineChart()
        ch.title, ch.y_axis.title, ch.x_axis.title = "VaR 99% versus asset correlation", "NTD", "rho"
        ch.add_data(Reference(wv, min_col=4, min_row=rho_rows[0] - 1, max_row=rho_rows[-1]), titles_from_data=False)
        ch.set_categories(Reference(wv, min_col=2, min_row=rho_rows[0], max_row=rho_rows[-1]))
        ch.height, ch.width, ch.legend = 7.5, 15, None
        wv.add_chart(ch, "G4")
    _widths(wv, {"A": 18, "B": 9, "C": 14, "D": 14, "E": 14})

    # ------------------------------------------------------------------ Summary
    ws = wb.create_sheet("Summary", 0)
    _title(ws, "CreditLab: credit risk summary", DISCLAIMER)
    _header(ws, 4, ["Measure", "Value", "Type", "Source"])
    base = lab.loc["baseline"]
    test_primary = diag[(diag.split == "test") & (diag.model == sel["primary_model"])].iloc[0]
    rows = [
        ("Accounts in test portfolio", "=TotalAccounts", "formula", "Portfolio", "#,##0"),
        ("Observed default rate", f"=Portfolio!C{t}/TotalAccounts", "formula", "Portfolio", PCT),
        ("Mean predicted PD", f"=Portfolio!D{t}/TotalAccounts", "formula", "Portfolio", PCT),
        ("EAD (hypothetical)", "=TotalEAD", "formula on inputs", "Portfolio", NTD),
        ("Expected one-month loss (hypothetical)", "=TotalEL", "formula on inputs", "Portfolio", NTD),
        ("EL as share of EAD", "=TotalEL/TotalEAD", "formula on inputs", "Portfolio", PCT),
        ("Primary model", sel["primary_model"], "value", "Model selection on validation", None),
        ("Test ROC-AUC, primary model", float(test_primary.roc_auc), "value", "Models", "0.000"),
        ("99% VaR, baseline scenario", float(base["var"]), "value (simulation)", "Scenarios", NTD),
        ("99% ES, baseline scenario", float(base.es), "value (simulation)", "Scenarios", NTD),
        ("Unexpected loss at 99%", "=B13-Scenarios!C5", "formula", "Scenarios", NTD),
    ]
    for i, (lab_, v, kind, srcname, fmt) in enumerate(rows):
        r = 5 + i
        ws.cell(r, 1, lab_)
        c = ws.cell(r, 2, v)
        if fmt:
            c.number_format = fmt
        ws.cell(r, 3, kind).font = Font(color=MUTED, size=9)
        ws.cell(r, 4, srcname).font = Font(color=MUTED, size=9)
    ws.cell(18, 1, "Generated").font = Font(color=MUTED, size=9)
    ws.cell(18, 2, datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")).font = Font(color=MUTED, size=9)
    ws.cell(19, 1, "Data source").font = Font(color=MUTED, size=9)
    ws.cell(19, 2, src.mode).font = Font(color=MUTED, size=9)
    _widths(ws, {"A": 40, "B": 18, "C": 18, "D": 26})

    # ------------------------------------------------------------------ Methodology
    wn = wb.create_sheet("Methodology")
    _title(wn, "Methodology and sources")
    notes = [
        "Data: Yeh, I. (2009). Default of Credit Card Clients. UCI Machine Learning Repository. "
        "https://doi.org/10.24432/C55S3H (CC BY 4.0). 30,000 cardholders, Taiwan, April–September 2005.",
        "Target: default on the October 2005 payment (a missed payment, not a charge-off).",
        "PD: XGBoost and logistic regression tuned by 5-fold CV on the 60% training split; every choice frozen "
        "on the 20% validation split; only frozen models scored on the 20% test split.",
        "EAD = drawn balance + CCF × undrawn limit; drawn = max(latest statement, 0).",
        "EL = PD × LGD × (1 − cure) × EAD, summed over accounts; computed here from exposure components.",
        "VaR and ES: 20,000 simulated months of a one-factor Gaussian default model (Python engine).",
        "Limitations: one outcome month (correlation not estimable), random splits from one period, a 22% "
        "default rate far above typical card portfolios, post-hoc analyses on an already inspected test split.",
        "Code and full documentation: https://github.com/SaadDahbani06/creditlab",
    ]
    for i, n in enumerate(notes):
        c = wn.cell(3 + i, 1, f"• {n}")
        c.alignment = Alignment(wrap_text=True, vertical="top")
        wn.row_dimensions[3 + i].height = 32
    wn.column_dimensions["A"].width = 120
    for sheet in wb.worksheets:
        sheet.sheet_view.showGridLines = False
        sheet.freeze_panes = "A5" if sheet.title not in ("Methodology",) else None

    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    return {
        "portfolio_total_row": t,
        "expected": {
            "accounts": int(cube["accounts"].sum()),
            "observed_default_rate": float(cube["observed_defaults"].sum() / cube["accounts"].sum()),
            "mean_pd": float(cube["pd_sum"].sum() / cube["accounts"].sum()),
            "total_ead": float(cube["ead_ntd"].sum()),
            "total_el": float(cube["expected_loss_ntd"].sum()),
            "ead_weighted_pd": float(cube["pd_ead_sum"].sum() / cube["ead_ntd"].sum()),
            "var_change_severe": float(lab.loc["severe_adverse", "var"] - lab.loc["baseline", "var"]),
            "unexpected_loss_baseline": float(base["var"] - base.expected_loss),
        },
    }


def run_excel(src: Source, out: Path) -> dict:
    return build_workbook(src, out)
