"""The committed demo snapshot: integrity, contents and privacy constraints."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from creditlab.app_data import DEMO_ROOT, REQUIRED, get_source
from creditlab.utils.config import sha256_file

pytestmark = pytest.mark.skipif(not (DEMO_ROOT / "manifest.json").exists(), reason="demo snapshot missing")


@pytest.fixture(scope="module")
def manifest():
    return json.loads((DEMO_ROOT / "manifest.json").read_text())


def test_checksums_match(manifest):
    for rel, digest in manifest["sha256"].items():
        assert sha256_file(DEMO_ROOT / rel) == digest, rel
    files = {p.relative_to(DEMO_ROOT).as_posix() for p in DEMO_ROOT.rglob("*") if p.is_file()}
    assert files == set(manifest["sha256"]) | {"manifest.json"}


def test_required_files_and_source(manifest):
    assert not [r for r in REQUIRED if not (DEMO_ROOT / r).exists()]
    src = get_source("demo")
    assert src is not None and src.mode == "demo"
    assert manifest["dataset"]["license"].startswith("CC BY 4.0")


def test_no_account_identifiers_or_rows(manifest):
    for rel in manifest["sha256"]:
        assert not any(s in rel for s in ("predictions/", "per_account", "account_expected_loss")), rel
        if rel.endswith(".csv"):
            cols = {c.lower() for c in pd.read_csv(DEMO_ROOT / rel, nrows=0).columns}
            assert not cols & {"id", "account_id", "sex", "age", "education", "marriage"}, rel


def test_portfolio_vectors_are_minimal(manifest):
    with np.load(DEMO_ROOT / "portfolio" / "test_portfolio_vectors.npz") as z:
        assert set(z.files) == {"pd", "limit_bal", "bill_amt1"}
        assert z["pd"].size == 6000 and np.all((z["pd"] >= 0) & (z["pd"] <= 1))


def test_snapshot_is_small():
    size = sum(p.stat().st_size for p in DEMO_ROOT.rglob("*") if p.is_file())
    assert size < 8e6, size
