"""Typed configuration loaded from YAML with optional dotted-key overrides.

Configs are pydantic models so that experiments fail fast on typos and are fully
serialisable (the resolved config is written next to every experiment's outputs).
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any, TypeVar

import yaml
from pydantic import BaseModel, ConfigDict, Field

T = TypeVar("T", bound=BaseModel)


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=False)


class SyntheticConfig(StrictModel):
    """Controls the synthetic portfolio generator."""

    seed: int = 20240101
    n_policies: int = 40_000
    first_uw_year: int = 2015
    last_uw_year: int = 2024
    valuation_date: date = date(2025, 12, 31)
    lines: list[str] | None = Field(
        default=None, description="Subset of line codes; None = all lines in the catalogue."
    )
    n_coverholders: int = 25
    n_handlers: int = 40
    delegated_authority_share: float = Field(0.30, ge=0, le=1)
    excess_layer_share: float = Field(0.25, ge=0, le=1)
    early_counsel_true_effect: float = Field(
        -0.12, description="True log-effect of early specialist counsel on litigated ultimate."
    )
    severity_scale: float = Field(1.0, gt=0, description="Multiplier on all severities.")
    generate_notes: bool = True


class ReinsuranceLayer(StrictModel):
    name: str
    retention: float
    limit: float
    rate_on_line: float = Field(..., description="Premium / limit")
    reinstatements: int = 1


class PathsConfig(StrictModel):
    data_dir: Path = Path("data")
    runs_dir: Path = Path("runs")


class LabConfig(StrictModel):
    """Top-level configuration."""

    synthetic: SyntheticConfig = SyntheticConfig()
    paths: PathsConfig = PathsConfig()
    large_loss_threshold: float = 1_000_000.0
    reinsurance: list[ReinsuranceLayer] = Field(default_factory=list)


def _set_dotted(d: dict[str, Any], key: str, value: Any) -> None:
    parts = key.split(".")
    cur = d
    for p in parts[:-1]:
        cur = cur.setdefault(p, {})
    cur[parts[-1]] = value


def load_config(
    path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
    model: type[T] = LabConfig,  # type: ignore[assignment]
) -> T:
    """Load a YAML config into ``model``; ``overrides`` uses dotted keys e.g. ``synthetic.seed``."""
    raw: dict[str, Any] = {}
    if path is not None:
        with open(path, encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
    for k, v in (overrides or {}).items():
        _set_dotted(raw, k, v)
    return model.model_validate(raw)


def dump_config(cfg: BaseModel, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg.model_dump(mode="json"), fh, sort_keys=False)
