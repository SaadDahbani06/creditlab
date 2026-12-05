"""Excel and Power BI reports reconcile with the Python results.

The Excel formulas are evaluated by tests/xlsx_formula.py, a small evaluator that parses the formula
text openpyxl wrote (the workbook has no cached values), so the test checks the formulas themselves. The Power BI expected measures are recomputed with
DuckDB SQL over the exported CSVs, independently of the pandas code that wrote them.
"""

from __future__ import annotations

import re
from pathlib import Path

import duckdb
import pandas as pd
import pytest
from xlsx_formula import FormulaWorkbook

from creditlab.app_data import get_source
from creditlab.reporting.excel_report import build_workbook
from creditlab.reporting.powerbi import TABLES, build_powerbi

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module", params=["research", "demo"])
def src(request):
    s = get_source(request.param)
    if s is None or not s.exists("metrics/studies/portfolio_cube.csv"):
        pytest.skip(f"{request.param} data source not available")
    cube = s.csv("metrics/studies/portfolio_cube.csv")
    if "pd_drawn_sum" not in cube.columns:
        pytest.skip("data source predates the exposure-component columns")
    return s


@pytest.fixture(scope="module")
def workbook(src, tmp_path_factory):
    path = tmp_path_factory.mktemp("xlsx") / "report.xlsx"
    info = build_workbook(src, path)
    return path, info


@pytest.fixture()
def xl(workbook):
    return FormulaWorkbook(workbook[0])


def test_every_formula_cell_evaluates(xl):
    cells = xl.formula_cells()
    assert len(cells) >= 100
    for c in cells:
        v = xl.evaluate(c)
        assert v == "" or isinstance(v, float | int), (c, v)


def test_summary_formulas_match_python(xl, workbook):
    exp = workbook[1]["expected"]
    assert xl.evaluate("Summary!B5") == exp["accounts"]
    assert xl.evaluate("Summary!B6") == pytest.approx(exp["observed_default_rate"], rel=1e-12)
    assert xl.evaluate("Summary!B7") == pytest.approx(exp["mean_pd"], rel=1e-9)
    assert xl.evaluate("Summary!B8") == pytest.approx(exp["total_ead"], rel=1e-9)
    assert xl.evaluate("Summary!B9") == pytest.approx(exp["total_el"], rel=1e-9)
    assert xl.evaluate("Summary!B10") == pytest.approx(exp["total_el"] / exp["total_ead"], rel=1e-9)
    assert xl.evaluate("Summary!B15") == pytest.approx(exp["unexpected_loss_baseline"], rel=1e-9)


def test_excel_el_matches_simulation_engine_el(xl, src):
    """The workbook rebuilds EL from exposure components; the engine computes it account by account."""
    lab = src.csv("metrics/stresslab/lab_scenarios.csv").set_index("scenario_id")
    assert xl.evaluate("Summary!B9") == pytest.approx(lab.loc["baseline", "expected_loss"], rel=1e-9)


def test_portfolio_band_rows_sum_to_total(xl, workbook):
    t = workbook[1]["portfolio_total_row"]
    bands = range(5, t)
    assert len(bands) == 6, "one row per PD band, no account-level rows"
    assert sum(xl.evaluate(f"Portfolio!L{r}") for r in bands) == pytest.approx(xl.evaluate(f"Portfolio!L{t}"))
    assert sum(xl.evaluate(f"Portfolio!M{r}") for r in bands) == pytest.approx(1.0)
    assert xl.evaluate(f"Portfolio!N{t}") == pytest.approx(workbook[1]["expected"]["ead_weighted_pd"], rel=1e-9)


def test_assumption_inputs_drive_expected_loss(xl):
    base = xl.evaluate("Summary!B9")
    xl.set_value("Assumptions!B5", 0.30)  # LGD 0.60 -> 0.30
    assert xl.evaluate("Summary!B9") == pytest.approx(base / 2, rel=1e-12)
    xl.set_value("Assumptions!B5", 0.60)
    xl.set_value("Assumptions!B7", 0.25)  # cure 0 -> 0.25
    assert xl.evaluate("Summary!B9") == pytest.approx(base * 0.75, rel=1e-12)
    xl.set_value("Assumptions!B7", 0.0)
    assert xl.evaluate("Summary!B9") == pytest.approx(base, rel=1e-12)


def test_ccf_input_is_linear_in_undrawn_component(xl, src):
    cube = src.csv("metrics/studies/portfolio_cube.csv")
    for ccf in (0.0, 1.0):
        xl.set_value("Assumptions!B6", ccf)
        want = 0.6 * (cube["pd_drawn_sum"].sum() + ccf * cube["pd_undrawn_sum"].sum())
        assert xl.evaluate("Summary!B9") == pytest.approx(want, rel=1e-9)
        assert xl.evaluate("Summary!B8") == pytest.approx(cube["drawn_ntd"].sum() + ccf * cube["undrawn_ntd"].sum())


def test_scenario_change_formulas(xl, workbook):
    exp = workbook[1]["expected"]
    names = [xl.evaluate(f"Scenarios!A{r}") for r in range(5, 13)]
    r = 5 + names.index("severe_adverse")
    assert xl.evaluate(f"Scenarios!G{r}") == pytest.approx(exp["var_change_severe"], rel=1e-9)
    assert xl.evaluate("Scenarios!G5") == 0


# ----------------------------------------------------------------------------- Power BI
@pytest.fixture(scope="module")
def pbi(src, tmp_path_factory):
    root = tmp_path_factory.mktemp("powerbi")
    build_powerbi(src, root)
    con = duckdb.connect()
    for t in TABLES:
        con.execute(f"CREATE TABLE {t} AS SELECT * FROM read_csv_auto('{root / 'data' / (t + '.csv')}', header=true)")
    exp = pd.read_csv(root / "expected_measures.csv")
    return con, exp


def _exp(exp: pd.DataFrame, measure: str, ctx: str) -> float:
    row = exp[(exp.measure == measure) & (exp.filter_context == ctx)]
    assert len(row) == 1, (measure, ctx)
    return float(row.expected_value.iloc[0])


def test_star_schema_keys(pbi):
    con, _ = pbi
    for dim, key in (("DimRiskBand", "risk_band_id"), ("DimScenario", "scenario_id"), ("DimModel", "model_id")):
        n, d = con.execute(f"SELECT COUNT(*), COUNT(DISTINCT {key}) FROM {dim}").fetchone()
        assert n == d
    for fact, key, dim in (("FactPortfolioCell", "risk_band_id", "DimRiskBand"),
                           ("FactSegmentRisk", "risk_band_id", "DimRiskBand"),
                           ("FactSegmentRisk", "scenario_id", "DimScenario"),
                           ("FactScenarioResult", "scenario_id", "DimScenario"),
                           ("FactModelMetric", "model_id", "DimModel"),
                           ("FactDecile", "model_id", "DimModel")):
        orphans = con.execute(f"SELECT COUNT(*) FROM {fact} f LEFT JOIN {dim} d USING ({key}) "
                              f"WHERE d.{key} IS NULL").fetchone()[0]
        assert orphans == 0, (fact, key)
    assert con.execute("SELECT SUM(accounts) FROM FactPortfolioCell").fetchone()[0] == 6000


def test_portfolio_measures_reconcile_with_sql(pbi):
    con, exp = pbi
    q = """SELECT risk_band_id, SUM(accounts) n, SUM(observed_defaults)/SUM(accounts) odr,
                  SUM(pd_sum)/SUM(accounts) apd, SUM(ead_ntd) ead, SUM(pd_ead_sum)/SUM(ead_ntd) ewpd,
                  SUM(expected_loss_ntd) el
           FROM FactPortfolioCell GROUP BY ROLLUP (risk_band_id)"""
    total_el = con.execute("SELECT SUM(expected_loss_ntd) FROM FactPortfolioCell").fetchone()[0]
    for band, n, odr, apd, ead, ewpd, el in con.execute(q).fetchall():
        ctx = "all" if band is None else f"DimRiskBand[risk_band_id]={band}"
        assert _exp(exp, "Account Count", ctx) == n
        assert _exp(exp, "Observed Default Rate", ctx) == pytest.approx(odr, rel=1e-9)
        assert _exp(exp, "Average PD", ctx) == pytest.approx(apd, rel=1e-9)
        assert _exp(exp, "Total EAD (Hypothetical)", ctx) == pytest.approx(ead, rel=1e-9)
        assert _exp(exp, "Exposure-Weighted PD", ctx) == pytest.approx(ewpd, rel=1e-9)
        assert _exp(exp, "Expected Loss (Hypothetical)", ctx) == pytest.approx(el, rel=1e-9)
        assert _exp(exp, "EL Share of Portfolio", ctx) == pytest.approx(el / total_el, rel=1e-9)
    lgd = con.execute("SELECT 0.45 * (SUM(pd_drawn_sum) + 0.5 * SUM(pd_undrawn_sum)) FROM FactPortfolioCell").fetchone()[0]
    assert _exp(exp, "Expected Loss at Selected LGD", "LGD=0.45, CCF=0.50") == pytest.approx(lgd, rel=1e-9)
    assert _exp(exp, "Expected Loss at Selected LGD", "LGD=0.45, CCF=0.50") == pytest.approx(
        0.45 / 0.60 * _exp(exp, "Expected Loss (Hypothetical)", "all"), rel=1e-6)


def test_scenario_and_model_measures_reconcile_with_sql(pbi):
    con, exp = pbi
    rows = con.execute("""SELECT s.scenario_id, s.var_99, s.var_99 - b.var_99, s.var_99 / b.var_99 - 1
                          FROM FactScenarioResult s, FactScenarioResult b WHERE b.scenario_id = 'baseline'""").fetchall()
    assert len(rows) == 8
    for sid, var, dv, pv in rows:
        ctx = f"DimScenario[scenario_id]={sid}"
        assert _exp(exp, "Scenario VaR 99", ctx) == pytest.approx(var, rel=1e-9)
        assert _exp(exp, "VaR Change vs Baseline", ctx) == pytest.approx(dv, rel=1e-9, abs=1e-6)
        assert _exp(exp, "VaR % Change vs Baseline", ctx) == pytest.approx(pv, rel=1e-9, abs=1e-12)
    share = con.execute("""SELECT SUM(CASE WHEN risk_band_id = 1 THEN es_99_contribution_ntd END)
                                  / SUM(es_99_contribution_ntd)
                           FROM FactSegmentRisk WHERE scenario_id = 'baseline'""").fetchone()[0]
    assert _exp(exp, "ES Contribution Share",
                "DimScenario[scenario_id]=baseline, DimRiskBand[risk_band_id]=1") == pytest.approx(share, rel=1e-9)
    for model, err in con.execute("""SELECT model_id, SUM(n * ABS(observed_default_rate - mean_pd)) / SUM(n)
                                     FROM FactDecile WHERE split = 'test' GROUP BY model_id""").fetchall():
        assert _exp(exp, "Decile Calibration Error", f"DimModel[model_id]={model}, split=test") == pytest.approx(err, rel=1e-9)


def test_every_expected_measure_is_defined_in_dax(pbi):
    _, exp = pbi
    dax = (ROOT / "powerbi" / "dax" / "measures.dax").read_text()
    defined = set(re.findall(r"^([A-Z][^=\n]*?) =\s*$", dax, flags=re.M))
    missing = set(exp.measure) - defined
    assert not missing, missing


def test_power_query_scripts_cover_every_table():
    pq = {p.stem for p in (ROOT / "powerbi" / "powerquery").glob("*.pq")}
    assert pq == set(TABLES)
    for t in TABLES:
        text = (ROOT / "powerbi" / "powerquery" / f"{t}.pq").read_text()
        assert "DataFolder" in text and f"{t}.csv" in text


def test_formula_evaluator_on_known_cases(tmp_path):
    """The evaluator itself: precedence, unary minus, blanks, names, cross-sheet refs, SUM and lazy IF."""
    from openpyxl import Workbook
    from openpyxl.workbook.defined_name import DefinedName

    wb = Workbook()
    a = wb.active
    a.title = "A"
    b = wb.create_sheet("B")
    b["A1"], b["A2"] = 4, 0
    wb.defined_names["RATE"] = DefinedName("RATE", attr_text="B!$A$1")
    cases = {"A1": ("=1+2*3", 7), "A2": ("=-(2)-3", -5), "A3": ("=(1+2)*3/4", 2.25), "A4": ("=RATE*B!A1", 16),
             "A5": ("=SUM(B!A1:A3)", 4), "A6": ('=IF(B!A2=0,"",1/B!A2)', ""), "A7": ("=IF(RATE>3,1,0)", 1),
             "A8": ("=A1-A$2", 12), "A9": ("=B!A3+1", 1)}
    for cell, (f, _) in cases.items():
        a[cell] = f
    path = tmp_path / "known.xlsx"
    wb.save(path)
    xl = FormulaWorkbook(path)
    for cell, (_, want) in cases.items():
        assert xl.evaluate(f"A!{cell}") == want, cell
    xl.set_value("B!A1", 5)
    assert xl.evaluate("A!A4") == 25
    a["A10"] = "=ROUND(1.5,0)"
    wb.save(path)
    with pytest.raises(NotImplementedError):
        FormulaWorkbook(path).evaluate("A!A10")
