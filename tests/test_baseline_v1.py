"""The v1 research results are unchanged by the v2 upgrade.

`results/baseline_v1/` holds the frozen v1 outputs and their SHA-256 sums. Six files are expected
to differ byte for byte after v2, and this test checks each one at the value level:

* D25 removed the non-selected calibrated variants from the test outputs (test_metrics.csv,
  test_evaluation.json, reliability_tables.csv, test_predictions.parquet). Every remaining value
  must equal the v1 value.
* selection.json and test_evaluation.json carry run timestamps; run_manifest.json records the
  environment and commit of the run (provenance only, not compared).

All other checksummed files must match exactly (`make validate` checks them with shasum).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
V1 = ROOT / "results" / "baseline_v1"
NOW = ROOT / "artifacts"
CHANGED = {"metrics/run_manifest.json", "metrics/selection.json", "metrics/test_evaluation.json",
           "metrics/reliability_tables.csv", "metrics/test_metrics.csv", "predictions/test_predictions.parquet"}

pytestmark = [pytest.mark.needs_artifacts,
              pytest.mark.skipif(not (NOW / "metrics" / "selection.json").exists(), reason="no research artifacts")]


def _strip(d, keys):
    return {k: v for k, v in d.items() if k not in keys}


def _same(a, b):
    """Deep equality treating NaN as equal to NaN."""
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b):
        return True
    return a == b


def test_changed_file_list_matches_checksums():
    sums = (V1 / "SHA256SUMS_original_artifacts.txt").read_text().split("\n")
    listed = {line.split(maxsplit=1)[1].lstrip("*") for line in sums if line.strip()}
    assert listed >= CHANGED


def test_selection_identical_except_timestamp():
    a = json.loads((NOW / "metrics/selection.json").read_text())
    b = json.loads((V1 / "metrics/selection.json").read_text())
    assert _same(_strip(a, {"selected_utc"}), _strip(b, {"selected_utc"}))


def test_frozen_test_metrics_identical():
    a = pd.read_csv(NOW / "metrics/test_metrics.csv", index_col=0)
    b = pd.read_csv(V1 / "metrics/test_metrics.csv", index_col=0)
    assert set(a.index) == {"dummy_raw", "logistic_raw", "xgboost_raw"} and set(a.index) < set(b.index)
    pd.testing.assert_frame_equal(a, b.loc[a.index, a.columns], check_exact=True)


def test_frozen_test_predictions_identical():
    a = pd.read_parquet(NOW / "predictions/test_predictions.parquet")
    b = pd.read_parquet(V1 / "predictions/test_predictions.parquet")
    pd.testing.assert_frame_equal(a, b[a.columns], check_exact=True)


def test_frozen_reliability_tables_identical():
    a = pd.read_csv(NOW / "metrics/reliability_tables.csv")
    b = pd.read_csv(V1 / "metrics/reliability_tables.csv")
    b = b.merge(a[["split", "model"]].drop_duplicates(), on=["split", "model"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b, check_exact=True)


def test_test_evaluation_identical_for_frozen_models():
    a = json.loads((NOW / "metrics/test_evaluation.json").read_text())
    b = json.loads((V1 / "metrics/test_evaluation.json").read_text())
    for key in ("leakage_checks", "n_test", "n_test_defaults", "primary_model", "split_label",
                "test_threshold_metrics"):
        assert _same(a[key], b[key]), key
    for model, metrics in a["test_metrics"].items():
        assert _same(metrics, b["test_metrics"][model]), model
