"""Read-only data access shared by the research site and the API.

Two sources share one file layout (paths relative to the source root, e.g. ``metrics/...``):

* research mode: ``artifacts/`` written by ``creditlab all`` (needs the dataset download and
  about 15 minutes of computation);
* demo mode: ``demo/snapshot/``, a small committed copy of aggregate artifacts produced by
  ``creditlab demo-export``, so a fresh clone can open the site without running the pipeline.

``CREDITLAB_DATA`` selects the source (``research``, ``demo`` or ``auto``; default ``auto`` uses
research artifacts when they are complete and falls back to the snapshot). Nothing here writes
files, trains models or loads model pickles.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from creditlab.utils.config import PROJECT_ROOT, load_config

DEMO_ROOT = PROJECT_ROOT / "demo" / "snapshot"
REQUIRED = [
    "metrics/selection.json", "metrics/test_evaluation.json", "metrics/test_bootstrap_ci.csv",
    "metrics/risk/scenario_summary.csv", "metrics/risk/expected_loss_summary.json",
]


@dataclass(frozen=True)
class Source:
    root: Path
    mode: str            # "research" or "demo"

    def exists(self, rel: str) -> bool:
        return (self.root / rel).exists()

    def missing(self, rels: list[str]) -> list[str]:
        return [r for r in rels if not self.exists(r)]

    def json(self, rel: str):
        with open(self.root / rel) as fh:
            return json.load(fh)

    def csv(self, rel: str, **kw) -> pd.DataFrame:
        return _read_csv(str(self.root / rel), tuple(sorted(kw.items())))

    def npz(self, rel: str) -> dict[str, np.ndarray]:
        with np.load(self.root / rel) as z:
            return {k: z[k] for k in z.files}

    def portfolio(self) -> pd.DataFrame:
        """Test portfolio vectors (PD, credit limit, drawn balance) for the stress lab.

        Research mode reads the processed split and predictions; demo mode reads anonymised,
        shuffled vectors (no IDs, no other attributes) from the snapshot.
        """
        if self.mode == "research":
            from creditlab.risk.stress import load_portfolio

            cfg = load_config(os.environ.get("CREDITLAB_CONFIG"))
            return load_portfolio(cfg)[["pd", "LIMIT_BAL", "BILL_AMT1"]]
        z = self.npz("portfolio/test_portfolio_vectors.npz")
        return pd.DataFrame({"pd": z["pd"], "LIMIT_BAL": z["limit_bal"], "BILL_AMT1": z["bill_amt1"]})

    def has_portfolio(self) -> bool:
        if self.mode == "research":
            return self.exists("predictions/test_predictions.parquet")
        return self.exists("portfolio/test_portfolio_vectors.npz")


@lru_cache(maxsize=256)
def _read_csv(path: str, kw: tuple) -> pd.DataFrame:
    return pd.read_csv(path, **dict(kw))


def research_root() -> Path:
    cfg = load_config(os.environ.get("CREDITLAB_CONFIG"))
    return cfg.artifacts


def get_source(mode: str | None = None) -> Source | None:
    """Return the data source, or None if neither research artifacts nor the snapshot exist."""
    mode = (mode or os.environ.get("CREDITLAB_DATA", "auto")).lower()
    research = Source(research_root(), "research")
    demo = Source(DEMO_ROOT, "demo")
    if mode == "research":
        return research if not research.missing(REQUIRED) else None
    if mode == "demo":
        return demo if not demo.missing(REQUIRED) else None
    if not research.missing(REQUIRED):
        return research
    if not demo.missing(REQUIRED):
        return demo
    return None
