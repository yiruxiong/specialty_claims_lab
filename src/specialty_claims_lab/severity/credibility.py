r"""Bühlmann-Straub credibility - the classical baseline for blending sparse segment experience
(e.g. a coverholder, an insured, a niche line) with the collective.

For segment :math:`i` with periods :math:`j`, observations :math:`X_{ij}` and weights
:math:`w_{ij}` (exposure or claim counts):

.. math:: \hat\mu_i = Z_i \bar X_i + (1-Z_i)\hat\mu,\qquad Z_i = \frac{w_i}{w_i + \hat\sigma^2/\hat\tau^2}

with the standard unbiased non-parametric estimators of the expected process variance
:math:`\sigma^2` and the variance of hypothetical means :math:`\tau^2`.
The Bayesian analogue (hierarchical model with partial pooling) is in :mod:`specialty_claims_lab.bayes`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def buhlmann_straub(
    df: pd.DataFrame, group: str, value: str, weight: str, period: str | None = None
) -> pd.DataFrame:
    """Return per-group credibility factor Z and credibility-weighted estimate.

    ``value`` is a per-unit quantity (e.g. loss ratio, frequency) observed with ``weight``.
    If ``period`` is None, each row is treated as one period observation.
    """
    d = df[[group, value, weight] + ([period] if period else [])].dropna()
    d = d[d[weight] > 0]
    g = d.groupby(group)
    w_i = g[weight].sum()
    xbar_i = g.apply(lambda s: np.average(s[value], weights=s[weight]), include_groups=False)
    n_i = g.size()
    w = w_i.sum()
    xbar = float((w_i * xbar_i).sum() / w)
    # expected process variance
    dev = d.assign(_xb=d[group].map(xbar_i))
    s2_num = (dev[weight] * (dev[value] - dev["_xb"]) ** 2).sum()
    dof = float((n_i - 1).sum())
    sigma2 = float(s2_num / dof) if dof > 0 else 0.0
    # variance of hypothetical means
    r = len(w_i)
    c = w - (w_i**2).sum() / w
    tau2 = float(((w_i * (xbar_i - xbar) ** 2).sum() - (r - 1) * sigma2) / c) if c > 0 else 0.0
    tau2 = max(tau2, 0.0)
    k = np.inf if tau2 == 0 else sigma2 / tau2
    z = w_i / (w_i + k) if np.isfinite(k) else w_i * 0.0
    mu_z = float((z * xbar_i).sum() / z.sum()) if z.sum() > 0 else xbar  # credibility-weighted collective
    est = z * xbar_i + (1 - z) * mu_z
    return (
        pd.DataFrame(
            {
                "weight": w_i,
                "n_periods": n_i,
                "observed": xbar_i,
                "Z": z,
                "credibility_estimate": est,
                "collective": mu_z,
            }
        )
        .assign(sigma2=sigma2, tau2=tau2, k=k)
        .reset_index()
    )
