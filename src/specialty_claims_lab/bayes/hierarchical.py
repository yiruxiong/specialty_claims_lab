r"""Hierarchical severity by segment (e.g. coverholder, line, territory) with partial pooling.

Model: :math:`\log Y_{gi} \sim N(\mu_g, \sigma^2)`, :math:`\mu_g \sim N(\mu_0, \tau^2)`.

* **Baseline (empirical Bayes, closed form)**: :math:`\hat\mu_g = Z_g \bar y_g + (1-Z_g)\hat\mu_0`
  with :math:`Z_g = n_g/(n_g + \hat\sigma^2/\hat\tau^2)` - the normal-normal analogue of
  Bühlmann credibility, with method-of-moments variance components.
* **Full Bayes (PyMC, optional extra ``[bayes]``)**: priors on :math:`\mu_0, \tau, \sigma`,
  posterior uncertainty for every segment, natural extension to a Student-t likelihood or
  line-level hyper-priors.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def empirical_bayes_lognormal(df: pd.DataFrame, group: str, value: str) -> pd.DataFrame:
    d = df[df[value] > 0].assign(_ly=lambda x: np.log(x[value]))
    g = d.groupby(group)["_ly"]
    n, ybar, var = g.size(), g.mean(), g.var(ddof=1)
    sigma2 = float(((n - 1) * var.fillna(0)).sum() / max((n - 1).sum(), 1))
    mu0 = float(d["_ly"].mean())
    tau2 = max(float(ybar.var(ddof=1) - (sigma2 / n).mean()), 1e-6)
    z = n / (n + sigma2 / tau2)
    post = z * ybar + (1 - z) * mu0
    return (
        pd.DataFrame(
            {
                "n": n,
                "raw_mean_log": ybar,
                "Z": z,
                "eb_mean_log": post,
                "eb_post_sd": np.sqrt(1 / (n / sigma2 + 1 / tau2)),
            }
        )
        .assign(mu0=mu0, sigma2=sigma2, tau2=tau2)
        .reset_index()
    )


def fit_pymc_hierarchical_severity(
    df: pd.DataFrame,
    group: str,
    value: str,
    draws: int = 1000,
    tune: int = 1000,
    chains: int = 2,
    seed: int = 0,
) -> Any:  # pragma: no cover - optional extra
    """Fit the hierarchical lognormal model with PyMC; returns an ArviZ InferenceData."""
    try:
        import pymc as pm
    except ImportError as e:
        raise ImportError("Install the optional extra: pip install 'specialty-claims-lab[bayes]'") from e
    d = df[df[value] > 0]
    codes, groups = pd.factorize(d[group])
    y = np.log(d[value].to_numpy())
    with pm.Model(coords={"group": groups}):
        mu0 = pm.Normal("mu0", mu=y.mean(), sigma=2.0)
        tau = pm.HalfNormal("tau", sigma=1.0)
        sigma = pm.HalfNormal("sigma", sigma=2.0)
        z = pm.Normal("z", 0.0, 1.0, dims="group")
        mu_g = pm.Deterministic("mu_g", mu0 + tau * z, dims="group")  # non-centred parameterisation
        pm.Normal("obs", mu=mu_g[codes], sigma=sigma, observed=y)
        return pm.sample(draws=draws, tune=tune, chains=chains, random_seed=seed, progressbar=False)
