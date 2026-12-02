r"""Selecting a per-risk excess-of-loss retention.

Business problem: choose retention :math:`R` (and limit) to trade off expected reinsurance cost
against volatility / capital of the retained book.

Formulation: simulate annual years :math:`s=1..S` of individual losses; for each candidate
layer compute net retained result :math:`N_s(R)` and the objective

.. math:: J(R) = E[N(R)] + \text{CoC}\cdot\big(\text{TVaR}_{p}(N(R)) - E[N(R)]\big)

i.e. expected net cost plus a cost-of-capital charge on tail risk. Reinsurance is priced as
:math:`\text{premium} = (1+\theta)\,E[\text{recoveries}] + \lambda\,\text{sd}[\text{recoveries}]`
- an illustrative market-pricing assumption (real pricing reflects market cycle, reinsurer
appetite and cedant relationship).

Baseline: no reinsurance and a fixed "rule of thumb" retention; optimisation: grid search over
retentions with the cost-of-capital objective, plus the efficient frontier.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from specialty_claims_lab.domain.layers import layer_loss


def simulate_annual_losses(
    freq: float,
    sev_sampler: Callable[[int, np.random.Generator], np.ndarray],
    n_years: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Compound Poisson simulation of individual losses: rows (year, loss)."""
    counts = rng.poisson(freq, n_years)
    losses = sev_sampler(int(counts.sum()), rng)
    return pd.DataFrame({"year": np.repeat(np.arange(n_years), counts), "loss": losses})


def tvar(x: np.ndarray, p: float) -> float:
    q = np.quantile(x, p)
    return float(x[x >= q].mean())


def evaluate_retentions(
    sims: pd.DataFrame,
    n_years: int,
    retentions: list[float],
    limit: float | None = None,
    loading: float = 0.3,
    vol_load: float = 0.1,
    coc: float = 0.10,
    p: float = 0.99,
) -> pd.DataFrame:
    """Evaluate candidate retentions (unlimited cover if ``limit`` is None)."""
    gross = sims.groupby("year")["loss"].sum().reindex(range(n_years), fill_value=0.0).to_numpy()
    rows = [
        {
            "retention": np.inf,
            "ri_premium": 0.0,
            "exp_recovery": 0.0,
            "exp_net": gross.mean(),
            "sd_net": gross.std(),
            "tvar_net": tvar(gross, p),
        }
    ]
    for r in retentions:
        lim = np.inf if limit is None else limit
        rec_occ = layer_loss(sims["loss"].to_numpy(), r, lim)
        rec = (
            pd.Series(rec_occ)
            .groupby(sims["year"].to_numpy())
            .sum()
            .reindex(range(n_years), fill_value=0.0)
            .to_numpy()
        )
        prem = (1 + loading) * rec.mean() + vol_load * rec.std()
        net = gross - rec + prem
        rows.append(
            {
                "retention": r,
                "ri_premium": prem,
                "exp_recovery": rec.mean(),
                "exp_net": net.mean(),
                "sd_net": net.std(),
                "tvar_net": tvar(net, p),
            }
        )
    out = pd.DataFrame(rows)
    out["capital"] = out["tvar_net"] - out["exp_net"]
    out["objective"] = out["exp_net"] + coc * out["capital"]
    out["optimal"] = out["objective"] == out["objective"].min()
    return out
