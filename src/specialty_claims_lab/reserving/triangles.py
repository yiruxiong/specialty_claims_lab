"""Claims development triangles built with Polars.

``claim_values_at`` performs an as-of join of each claim's quarterly development history onto a
grid of evaluation dates (carrying the last known value forward, including after closure). The
triangle is then an aggregation by origin period and development age.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl


def claim_values_at(
    transactions: pd.DataFrame, claims: pd.DataFrame, eval_dates: list[pd.Timestamp]
) -> pl.DataFrame:
    """Value of every claim (paid, incurred, status) at each evaluation date (as-of join).

    Returns columns: claim_id, eval_date, paid_cum, incurred_cum, status, plus claim attributes
    accident_year, uw_year, line.
    """
    tx = (
        pl.from_pandas(transactions[["claim_id", "valuation_date", "paid_cum", "incurred_cum", "status"]])
        .with_columns(pl.col("valuation_date").cast(pl.Datetime("us")))
        .sort("valuation_date")
    )
    attrs = pl.from_pandas(
        claims[["claim_id", "accident_year", "uw_year", "line", "report_date"]]
    ).with_columns(pl.col("report_date").cast(pl.Datetime("us")))
    grid = (
        attrs.join(
            pl.DataFrame({"eval_date": [pd.Timestamp(d) for d in eval_dates]}).with_columns(
                pl.col("eval_date").cast(pl.Datetime("us"))
            ),
            how="cross",
        )
        .filter(pl.col("report_date") <= pl.col("eval_date"))
        .sort("eval_date")
    )
    out = grid.join_asof(
        tx,
        left_on="eval_date",
        right_on="valuation_date",
        by="claim_id",
        strategy="backward",
        check_sortedness=False,
    )
    return out.with_columns(
        pl.col("paid_cum").fill_null(0.0),
        pl.col("incurred_cum").fill_null(0.0),
        pl.col("status").fill_null("open"),
    ).drop("valuation_date")


def build_triangle(
    transactions: pd.DataFrame,
    claims: pd.DataFrame,
    valuation_date: pd.Timestamp,
    value: str = "incurred",
    origin: str = "accident_year",
    first_origin: int | None = None,
    line: str | list[str] | None = None,
) -> pd.DataFrame:
    """Annual cumulative triangle (origin x development year 1..n) at year-end evaluations.

    ``value``: "paid", "incurred" or "count" (reported claim count).
    """
    c = claims if line is None else claims[claims["line"].isin([line] if isinstance(line, str) else line)]
    vy = pd.Timestamp(valuation_date).year
    o0 = first_origin or int(c[origin].min())
    evals = [pd.Timestamp(f"{y}-12-31") for y in range(o0, vy + 1)]
    vals = claim_values_at(transactions[transactions["claim_id"].isin(c["claim_id"])], c, evals)
    vals = vals.with_columns((pl.col("eval_date").dt.year() - pl.col(origin) + 1).alias("dev"))
    vals = vals.filter((pl.col("dev") >= 1) & (pl.col(origin) >= o0))
    if value not in ("paid", "incurred", "count"):
        raise ValueError(f"value must be paid, incurred or count, not {value!r}")
    col = {"paid": "paid_cum", "incurred": "incurred_cum"}.get(value, "")
    agg = pl.len().alias("v") if value == "count" else pl.col(col).sum().alias("v")
    long = vals.group_by([origin, "dev"]).agg(agg).to_pandas()
    tri = long.pivot(index=origin, columns="dev", values="v").sort_index()
    tri = tri.reindex(index=range(o0, vy + 1), columns=range(1, vy - o0 + 2))
    # mask the future (lower-right) and fill missing observed cells with 0
    for o in tri.index:
        max_dev = vy - o + 1
        tri.loc[o, [d for d in tri.columns if d > max_dev]] = np.nan
        tri.loc[o, [d for d in tri.columns if d <= max_dev]] = tri.loc[
            o, [d for d in tri.columns if d <= max_dev]
        ].fillna(0.0)
    tri.index.name, tri.columns.name = origin, "dev"
    return tri.astype(float)


def earned_premium_by_year(policies: pd.DataFrame, years: range | list[int] | None = None) -> pd.Series:
    """Earned premium by calendar (accident) year, assuming uniform earning over the policy period."""
    inc = policies["inception_date"].to_numpy(dtype="datetime64[D]")
    exp_ = policies["expiry_date"].to_numpy(dtype="datetime64[D]")
    span = (exp_ - inc).astype(float)
    prem = policies["gross_premium"].to_numpy(float)
    ys = years or range(
        int(policies["inception_date"].dt.year.min()), int(policies["expiry_date"].dt.year.max()) + 1
    )
    out = {}
    for y in ys:
        a = np.datetime64(f"{y}-01-01")
        b = np.datetime64(f"{y + 1}-01-01")
        overlap = (np.minimum(exp_, b) - np.maximum(inc, a)).astype(float).clip(min=0)
        out[y] = float((prem * overlap / span).sum())
    return pd.Series(out, name="earned_premium")
