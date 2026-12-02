"""Experiment runner: resolve config -> generate (or load) data -> run -> persist outputs.

Every run writes ``runs/<timestamp>_<name>/`` containing ``config.yaml`` (fully resolved),
``metrics.json``, ``tables/*.csv`` and ``environment.json`` (package versions), which makes
results reproducible and comparable across runs.
"""

from __future__ import annotations

import json
import platform
from datetime import datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import Field

from specialty_claims_lab.core.config import StrictModel, SyntheticConfig, dump_config
from specialty_claims_lab.core.logging import get_logger
from specialty_claims_lab.experiments.registry import EXPERIMENTS
from specialty_claims_lab.synthetic.generator import SyntheticPortfolio, generate_portfolio

log = get_logger(__name__)


class ExperimentConfig(StrictModel):
    name: str
    experiment: str
    description: str = ""
    synthetic: SyntheticConfig = SyntheticConfig()
    params: dict[str, Any] = Field(default_factory=dict)
    runs_dir: Path = Path("runs")


def _jsonable(x: Any) -> Any:
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, float) and not np.isfinite(x):
        return str(x)
    return x


def _versions() -> dict[str, str]:
    pk = ["numpy", "pandas", "polars", "scipy", "scikit-learn", "statsmodels", "duckdb", "pydantic"]
    out = {"python": platform.python_version()}
    for p in pk:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = "n/a"
    return out


def run_experiment(
    cfg: ExperimentConfig, portfolio: SyntheticPortfolio | None = None, write: bool = True
) -> tuple[dict[str, Any], dict[str, pd.DataFrame]]:
    if cfg.experiment not in EXPERIMENTS:
        raise KeyError(f"Unknown experiment {cfg.experiment!r}; available: {sorted(EXPERIMENTS)}")
    p = portfolio or generate_portfolio(cfg.synthetic)
    log.info("Running experiment %s (%s)", cfg.name, cfg.experiment)
    metrics, tables = EXPERIMENTS[cfg.experiment](p, cfg.params)
    metrics = {k: _jsonable(v) for k, v in metrics.items()}
    if write:
        out = cfg.runs_dir / f"{datetime.now():%Y%m%d_%H%M%S}_{cfg.name}"
        (out / "tables").mkdir(parents=True, exist_ok=True)
        dump_config(cfg, out / "config.yaml")
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
        (out / "environment.json").write_text(json.dumps(_versions(), indent=2))
        for k, df in tables.items():
            df.to_csv(out / "tables" / f"{k}.csv", index=False)
        log.info("Wrote outputs to %s", out)
    return metrics, tables
