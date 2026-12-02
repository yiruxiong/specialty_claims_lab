"""Lightweight data contracts for the lab's canonical tables.

Each table has a :class:`TableSchema` describing columns, dtypes, nullability, ranges and
allowed values. :func:`validate` returns a list of violations (or raises), so every module
can assert its inputs at the boundary without a heavy dependency such as pandera.

Canonical tables (produced by :mod:`specialty_claims_lab.synthetic`):

* ``policies``      - one row per (policy, our participation) incl. layer & share terms
* ``claims``        - one row per claim *as known at the valuation date*
* ``transactions``  - claim development snapshots (cumulative paid / incurred by month)
* ``notes``         - unstructured adjuster notes
* ``claims_truth``  - simulation ground truth (ultimate, settlement date, causal effects).
  Never used as a model feature; only for validation.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd

DType = Literal["str", "int", "float", "bool", "date", "category"]


class ContractViolation(ValueError):
    """Raised when a frame breaks its contract."""


@dataclass(frozen=True)
class Column:
    name: str
    dtype: DType
    nullable: bool = False
    min: float | None = None
    max: float | None = None
    allowed: tuple[Any, ...] | None = None
    unique: bool = False
    description: str = ""


@dataclass(frozen=True)
class TableSchema:
    name: str
    columns: tuple[Column, ...]
    primary_key: tuple[str, ...] = ()
    description: str = ""
    extra_columns_allowed: bool = True

    @property
    def column_names(self) -> list[str]:
        return [c.name for c in self.columns]

    def to_markdown(self) -> str:
        rows = [
            f"### `{self.name}`\n\n{self.description}\n",
            "| column | type | nullable | notes |",
            "|---|---|---|---|",
        ]
        for c in self.columns:
            notes = c.description
            if c.allowed:
                notes += f" Allowed: {', '.join(map(str, c.allowed))}."
            rows.append(f"| `{c.name}` | {c.dtype} | {'yes' if c.nullable else 'no'} | {notes} |")
        return "\n".join(rows)


_DTYPE_CHECKS = {
    "str": lambda s: pd.api.types.is_string_dtype(s) or pd.api.types.is_object_dtype(s),
    "int": pd.api.types.is_integer_dtype,
    "float": lambda s: pd.api.types.is_float_dtype(s) or pd.api.types.is_integer_dtype(s),
    "bool": pd.api.types.is_bool_dtype,
    "date": pd.api.types.is_datetime64_any_dtype,
    "category": lambda s: (
        isinstance(s.dtype, pd.CategoricalDtype)
        or pd.api.types.is_string_dtype(s)
        or pd.api.types.is_object_dtype(s)
    ),
}


@dataclass
class ValidationReport:
    table: str
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def raise_if_failed(self) -> None:
        if self.errors:
            raise ContractViolation(f"{self.table}: " + "; ".join(self.errors))


def validate(df: pd.DataFrame, schema: TableSchema, raise_on_error: bool = True) -> ValidationReport:
    """Validate ``df`` against ``schema``."""
    rep = ValidationReport(schema.name)
    missing = [c for c in schema.column_names if c not in df.columns]
    if missing:
        rep.errors.append(f"missing columns {missing}")
    if not schema.extra_columns_allowed:
        extra = [c for c in df.columns if c not in schema.column_names]
        if extra:
            rep.errors.append(f"unexpected columns {extra}")
    for col in schema.columns:
        if col.name not in df.columns:
            continue
        s = df[col.name]
        nn = s.dropna()
        if not col.nullable and s.isna().any():
            rep.errors.append(f"{col.name}: {int(s.isna().sum())} nulls")
        if len(nn) and not _DTYPE_CHECKS[col.dtype](nn if col.dtype != "date" else s):
            rep.errors.append(f"{col.name}: dtype {s.dtype} is not {col.dtype}")
            continue
        if col.min is not None and len(nn) and (nn < col.min).any():
            rep.errors.append(f"{col.name}: values below {col.min}")
        if col.max is not None and len(nn) and (nn > col.max).any():
            rep.errors.append(f"{col.name}: values above {col.max}")
        if col.allowed is not None:
            bad = set(nn.unique()) - set(col.allowed)
            if bad:
                rep.errors.append(f"{col.name}: disallowed values {sorted(map(str, bad))[:5]}")
        if col.unique and s.duplicated().any():
            rep.errors.append(f"{col.name}: duplicates")
    if (
        schema.primary_key
        and all(k in df.columns for k in schema.primary_key)
        and df.duplicated(list(schema.primary_key)).any()
    ):
        rep.errors.append(f"primary key {schema.primary_key} not unique")
    if raise_on_error:
        rep.raise_if_failed()
    return rep


def require_columns(df: pd.DataFrame, cols: Iterable[str], context: str = "") -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ContractViolation(f"{context}: missing required columns {missing}")


def finite(x: np.ndarray | pd.Series) -> bool:
    return bool(np.isfinite(np.asarray(x, dtype=float)).all())
