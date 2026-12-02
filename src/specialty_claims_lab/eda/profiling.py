r"""Exploratory data analysis for specialty claims.

Heavy-tail diagnostics
----------------------
* **Mean excess function** :math:`e(u) = E[X - u \mid X > u]`; linear increasing in ``u`` for
  Pareto-type tails (slope :math:`1/(\alpha-1)`), flat for exponential, decreasing for light tails.
* **Hill estimator** for the tail index using the top :math:`k` order statistics
  :math:`\hat\alpha_k^{-1} = \frac1k\sum_{i=1}^k \log X_{(n-i+1)} - \log X_{(n-k)}`.
* **Concentration**: share of total loss from the largest 1% / 5% of claims.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import stats


def portfolio_summary(policies: pd.DataFrame, claims: pd.DataFrame, by: str = "line") -> pd.DataFrame:
    """Premium, counts, frequency, severity and incurred loss ratio by ``by``."""
    p = policies.groupby(by).agg(
        policies=("policy_id", "size"),
        gwp=("gross_premium", "sum"),
        avg_share=("line_share", "mean"),
        pct_excess=("is_excess", "mean"),
    )
    nonnil = claims[claims["incurred_to_date"] > 0]
    c = claims.groupby(by).agg(
        claims=("claim_id", "size"),
        incurred=("incurred_to_date", "sum"),
        paid=("paid_to_date", "sum"),
        pct_open=("status", lambda s: (s == "open").mean()),
        pct_litigated=("litigated", "mean"),
    )
    c["nonnil_claims"] = nonnil.groupby(by).size()
    c["avg_severity"] = nonnil.groupby(by)["incurred_to_date"].mean()
    out = p.join(c, how="left").fillna({"claims": 0, "incurred": 0.0})
    out["freq_per_100"] = 100 * out["claims"] / out["policies"]
    out["incurred_lr"] = out["incurred"] / out["gwp"]
    out["paid_to_incurred"] = out["paid"] / out["incurred"]
    return out.reset_index()


def hill_estimator(x: npt.ArrayLike, k: int | npt.ArrayLike) -> np.ndarray:
    """Hill tail-index estimate(s) :math:`\\hat\\alpha` for top-``k`` order statistics."""
    xs = np.sort(np.asarray(x, float)[np.asarray(x, float) > 0])[::-1]
    ks = np.atleast_1d(np.asarray(k, int))
    logs = np.log(xs)
    out = []
    for kk in ks:
        if kk < 2 or kk >= len(xs):
            out.append(np.nan)
            continue
        out.append(1.0 / (logs[:kk].mean() - logs[kk]))
    return np.asarray(out)


def mean_excess(
    x: npt.ArrayLike, thresholds: npt.ArrayLike | None = None, min_exceed: int = 10
) -> pd.DataFrame:
    x = np.asarray(x, float)
    if thresholds is None:
        thresholds = np.quantile(x, np.linspace(0.5, 0.98, 25))
    rows = []
    for u in np.asarray(thresholds, float):
        ex = x[x > u] - u
        if len(ex) >= min_exceed:
            rows.append({"threshold": u, "mean_excess": ex.mean(), "n_exceed": len(ex)})
    return pd.DataFrame(rows)


def heavy_tail_summary(x: npt.ArrayLike) -> dict[str, float]:
    x = np.asarray(x, float)
    x = x[x > 0]
    xs = np.sort(x)[::-1]
    n = len(x)
    k = max(10, int(0.05 * n))
    return {
        "n": float(n),
        "mean": float(x.mean()),
        "median": float(np.median(x)),
        "cv": float(x.std() / x.mean()),
        "skew": float(stats.skew(x)),
        "top1pct_share": float(xs[: max(1, n // 100)].sum()) / float(x.sum()),
        "top5pct_share": float(xs[: max(1, n // 20)].sum()) / float(x.sum()),
        "hill_alpha_top5pct": float(hill_estimator(x, k)[0]),
        "max_to_sum": float(xs[0] / x.sum()),
    }


def reporting_lag_summary(claims: pd.DataFrame, by: str = "line") -> pd.DataFrame:
    lag = (claims["report_date"] - claims["loss_date"]).dt.days
    return (
        claims.assign(report_lag_days=lag)
        .groupby(by)["report_lag_days"]
        .describe(percentiles=[0.5, 0.9])
        .rename(columns={"50%": "median", "90%": "p90"})
        .reset_index()
    )


def data_quality_report(df: pd.DataFrame) -> pd.DataFrame:
    """Column-level completeness, cardinality and simple anomaly counts."""
    rows = []
    for c in df.columns:
        s = df[c]
        rows.append(
            {
                "column": c,
                "dtype": str(s.dtype),
                "null_pct": float(s.isna().mean()),
                "n_unique": int(s.nunique(dropna=True)),
                "negative_count": int((s < 0).sum())
                if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
                else 0,
                "unknown_token_pct": float(
                    s.astype(str).str.lower().isin(["unknown", "n/a", "", "none"]).mean()
                )
                if s.dtype == object
                else 0.0,
            }
        )
    return pd.DataFrame(rows)
