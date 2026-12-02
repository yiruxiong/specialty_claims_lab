"""Metrics used across pricing, triage and reserving modules.

Insurance-specific emphasis: rank-ordering (Gini / lift) and calibration matter more than
point accuracy for heavy-tailed losses, where RMSE is dominated by a handful of claims.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pandas as pd

Arr = npt.ArrayLike


def rmse(y: Arr, yhat: Arr) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float(np.sqrt(np.mean((y - yhat) ** 2)))


def poisson_deviance(y: Arr, mu: Arr) -> float:
    y, mu = np.asarray(y, float), np.clip(np.asarray(mu, float), 1e-12, None)
    term = np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0.0)
    return float(2 * np.mean(term - (y - mu)))


def gini(y: Arr, score: Arr, weight: Arr | None = None, normalize: bool = True) -> float:
    """(Normalised) Gini from the ordered Lorenz curve, as used for rating-factor lift.

    Sort by ``score`` descending; compare the cumulative share of actual loss captured with
    the cumulative share of exposure. Normalised by the Gini of a perfect model.
    """
    y = np.asarray(y, float)
    s = np.asarray(score, float)
    w = np.ones_like(y) if weight is None else np.asarray(weight, float)

    def _g(order_by: np.ndarray) -> float:
        o = np.lexsort((np.arange(len(order_by)), -order_by))
        cw = np.cumsum(w[o]) / w.sum()
        cl = np.cumsum(y[o]) / max(y.sum(), 1e-12)
        return float(np.sum(cl - cw) / len(y))

    g = _g(s)
    return g / _g(y) if normalize and _g(y) != 0 else g


def lift_table(y: Arr, score: Arr, n_bins: int = 10, weight: Arr | None = None) -> pd.DataFrame:
    df = pd.DataFrame({"y": np.asarray(y, float), "s": np.asarray(score, float)})
    df["w"] = 1.0 if weight is None else np.asarray(weight, float)
    df["bin"] = pd.qcut(df["s"].rank(method="first"), n_bins, labels=False) + 1
    t = df.groupby("bin").agg(weight=("w", "sum"), actual=("y", "sum"), predicted=("s", "sum"))
    t["actual_rate"] = t["actual"] / t["weight"]
    t["predicted_rate"] = t["predicted"] / t["weight"]
    t["lift"] = t["actual_rate"] / (df["y"].sum() / df["w"].sum())
    return t.reset_index()


def calibration_table(y: Arr, p: Arr, n_bins: int = 10) -> pd.DataFrame:
    df = pd.DataFrame({"y": np.asarray(y, float), "p": np.asarray(p, float)})
    df["bin"] = pd.qcut(df["p"].rank(method="first"), n_bins, labels=False) + 1
    return (
        df.groupby("bin").agg(n=("y", "size"), mean_pred=("p", "mean"), obs_rate=("y", "mean")).reset_index()
    )


def precision_at_k(y: Arr, score: Arr, k: int | float) -> float:
    """Precision among the top-k scored (k int count, or float fraction)."""
    y, s = np.asarray(y), np.asarray(score, float)
    kk = round(k * len(y)) if isinstance(k, float) else int(k)
    kk = max(1, min(kk, len(y)))
    top = np.argsort(-s, kind="stable")[:kk]
    return float(np.mean(y[top]))


def ae_ratio(actual: Arr, expected: Arr) -> float:
    return float(np.sum(np.asarray(actual, float)) / np.sum(np.asarray(expected, float)))
