"""Parquet persistence and a DuckDB-backed analytical warehouse.

DuckDB queries the Parquet files in place (no load step), which mirrors how a claims analytics
team might query a lakehouse extract. Polars is used for the heavier reshaping elsewhere.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from specialty_claims_lab.core.logging import get_logger

log = get_logger(__name__)


def save_tables(tables: dict[str, pd.DataFrame], directory: str | Path) -> list[Path]:
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    out = []
    for name, df in tables.items():
        p = d / f"{name}.parquet"
        df.to_parquet(p, index=False)
        out.append(p)
    log.info("Saved %d tables to %s", len(out), d)
    return out


def load_tables(directory: str | Path, names: list[str] | None = None) -> dict[str, pd.DataFrame]:
    d = Path(directory)
    files = sorted(d.glob("*.parquet"))
    return {f.stem: pd.read_parquet(f) for f in files if names is None or f.stem in names}


class ClaimsWarehouse:
    """Thin DuckDB wrapper exposing every Parquet file in ``directory`` as a view.

    Can also be built from in-memory frames via :meth:`from_frames` (useful in tests/notebooks).
    """

    def __init__(self, directory: str | Path | None = None):
        self.con = duckdb.connect(database=":memory:")
        if directory is not None:
            for f in sorted(Path(directory).glob("*.parquet")):
                path = str(f).replace("'", "''")
                self.con.execute(f"CREATE VIEW {f.stem} AS SELECT * FROM read_parquet('{path}')")

    @classmethod
    def from_frames(cls, tables: dict[str, pd.DataFrame]) -> ClaimsWarehouse:
        wh = cls()
        for name, df in tables.items():
            wh.con.register(name, df)
        return wh

    def sql(self, query: str, params: list[object] | None = None) -> pd.DataFrame:
        return self.con.execute(query, params or []).df()

    def tables(self) -> list[str]:
        return sorted(self.con.execute("SELECT table_name FROM information_schema.tables").df()["table_name"])

    def close(self) -> None:
        self.con.close()
