r"""Aggregate reserving on cumulative triangles :math:`C_{i,j}` (origin *i*, development *j*).

* **Chain ladder** - volume-weighted link ratios :math:`\hat f_j = \sum_i C_{i,j+1}/\sum_i C_{i,j}`,
  ultimate :math:`\hat U_i = C_{i,n-i+1}\prod_{j\ge n-i+1}\hat f_j` (optionally with a tail factor).
* **Mack (1993)** - distribution-free standard error of the chain-ladder reserve.
* **Bornhuetter-Ferguson** - :math:`\hat U_i = C_{i,k} + (1-1/F_{k})\,P_i\,ELR_i`; stabilises
  immature years, crucial for long-tailed specialty classes where the latest diagonals are sparse.
* **Cape Cod** - BF with the ELR estimated from the data: :math:`ELR=\sum C_{i,k}/\sum P_i/F_k`.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import pandas as pd


def _latest(tri: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    latest_dev = tri.notna().sum(axis=1).astype(int)
    latest = pd.Series([tri.loc[o, latest_dev[o]] for o in tri.index], index=tri.index)
    return latest, latest_dev


def link_ratios(tri: pd.DataFrame, n_periods: int | None = None) -> pd.Series:
    """Volume-weighted development factors (optionally using only the latest ``n_periods`` diagonals)."""
    f = {}
    cols = list(tri.columns)
    for j, j1 in pairwise(cols):
        pair = tri[[j, j1]].dropna()
        if n_periods is not None:
            pair = pair.iloc[-n_periods:]
        den = pair[j].sum()
        f[j] = pair[j1].sum() / den if den > 0 else 1.0
    return pd.Series(f, name="ldf")


@dataclass
class ReserveResult:
    table: pd.DataFrame  # per origin: latest, ultimate, reserve (+ extras)
    ldf: pd.Series | None = None

    @property
    def total_reserve(self) -> float:
        return float(self.table["reserve"].sum())

    @property
    def total_ultimate(self) -> float:
        return float(self.table["ultimate"].sum())


def cdf_to_ultimate(ldf: pd.Series, tail: float = 1.0) -> pd.Series:
    """Cumulative development factor from each age to ultimate."""
    f = ldf.to_numpy()
    cdf = np.append(np.cumprod(f[::-1])[::-1] * tail, tail)
    return pd.Series(cdf, index=[*list(ldf.index), ldf.index[-1] + 1])


def chain_ladder(tri: pd.DataFrame, tail: float = 1.0, n_periods: int | None = None) -> ReserveResult:
    ldf = link_ratios(tri, n_periods)
    cdf = cdf_to_ultimate(ldf, tail)
    latest, dev = _latest(tri)
    ult = latest * dev.map(cdf)
    tab = pd.DataFrame(
        {"latest": latest, "dev": dev, "cdf": dev.map(cdf), "ultimate": ult, "reserve": ult - latest}
    )
    return ReserveResult(tab, ldf)


def mack_chain_ladder(tri: pd.DataFrame) -> ReserveResult:
    """Chain ladder with Mack standard errors (process + parameter) per origin and in total."""
    cl = chain_ladder(tri)
    ldf = cl.ldf
    assert ldf is not None
    cols = list(tri.columns)
    n = len(cols)
    sigma2 = {}
    for k, j in enumerate(cols[:-1]):
        pair = tri[[j, cols[k + 1]]].dropna()
        m = len(pair)
        if m > 1:
            sigma2[j] = (
                float((pair[j] * (pair[cols[k + 1]] / pair[j] - ldf[j]) ** 2).sum() / (m - 1))
                if (pair[j] > 0).all()
                else 0.0
            )
        else:
            sigma2[j] = np.nan
    s2 = pd.Series(sigma2)
    # Mack's extrapolation for the last sigma
    if n >= 3 and np.isnan(s2.iloc[-1]):
        a, b = s2.iloc[-3], s2.iloc[-2]
        s2.iloc[-1] = min(b**2 / a if a > 0 else 0.0, min(a, b))
    s2 = s2.fillna(0.0)

    sums = {j: tri[j].dropna().iloc[:-1].sum() if j != cols[-1] else np.nan for j in cols}
    tab = cl.table.copy()
    mse = []
    for o in tri.index:
        k = int(tab.loc[o, "dev"])
        u = tab.loc[o, "ultimate"]
        acc = 0.0
        c_proj = tab.loc[o, "latest"]
        for j in cols[k - 1 : -1]:
            if c_proj <= 0 or sums[j] <= 0:
                c_proj *= ldf[j]
                continue
            acc += s2[j] / ldf[j] ** 2 * (1 / c_proj + 1 / sums[j])
            c_proj *= ldf[j]
        mse.append(u**2 * acc)
    tab["mack_se"] = np.sqrt(mse)
    tab["cv"] = tab["mack_se"] / tab["reserve"].replace(0, np.nan)
    # total MSE incl. covariance of parameter error across origins
    total_mse = float(np.sum(mse))
    origins = list(tri.index)
    for a_i, oa in enumerate(origins):
        for ob in origins[a_i + 1 :]:
            ka = int(tab.loc[oa, "dev"])
            kb = int(tab.loc[ob, "dev"])
            k = max(ka, kb)
            cov = sum(2 * s2[j] / ldf[j] ** 2 / sums[j] for j in cols[k - 1 : -1] if sums[j] > 0)
            total_mse += tab.loc[oa, "ultimate"] * tab.loc[ob, "ultimate"] * cov
    tab.attrs["total_se"] = float(np.sqrt(total_mse))
    return ReserveResult(tab, ldf)


def bornhuetter_ferguson(
    tri: pd.DataFrame, premium: pd.Series, elr: float | pd.Series, tail: float = 1.0
) -> ReserveResult:
    cl = chain_ladder(tri, tail)
    tab = cl.table.copy()
    prem = premium.reindex(tab.index).astype(float)
    elr_s = elr if isinstance(elr, pd.Series) else pd.Series(elr, index=tab.index)
    pct_unrep = 1 - 1 / tab["cdf"]
    tab["prior_ultimate"] = prem * elr_s
    tab["reserve"] = pct_unrep * tab["prior_ultimate"]
    tab["ultimate"] = tab["latest"] + tab["reserve"]
    return ReserveResult(tab, cl.ldf)


def cape_cod(tri: pd.DataFrame, premium: pd.Series, tail: float = 1.0) -> ReserveResult:
    cl = chain_ladder(tri, tail)
    tab = cl.table
    prem = premium.reindex(tab.index).astype(float)
    used = prem / tab["cdf"]
    elr = float(tab["latest"].sum() / used.sum())
    res = bornhuetter_ferguson(tri, premium, elr, tail)
    res.table.attrs["cape_cod_elr"] = elr
    return res
