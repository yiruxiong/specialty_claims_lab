r"""Severity distribution fitting for large-loss-driven specialty lines.

Baseline: maximum-likelihood fits of standard two-parameter families (lognormal, gamma,
Weibull, Lomax/Pareto II) compared by AIC/BIC and KS distance.

Advanced: **peaks-over-threshold** with a Generalised Pareto Distribution (GPD) above a
threshold :math:`u` (Pickands-Balkema-de Haan), spliced to an empirical or lognormal body:

.. math:: F(x) = \begin{cases} F_b(x) & x \le u \\ F_b(u) + (1-F_b(u))\,G_{\xi,\beta}(x-u) & x>u \end{cases}

The spliced model gives tail quantiles, TVaR and layer expected losses (via numerical LEV),
which feed excess-layer pricing and reinsurance analysis.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import integrate, stats

CANDIDATES: dict[str, stats.rv_continuous] = {
    "lognorm": stats.lognorm,
    "gamma": stats.gamma,
    "weibull_min": stats.weibull_min,
    "lomax": stats.lomax,
}


def fit_candidates(x: npt.ArrayLike, families: list[str] | None = None) -> pd.DataFrame:
    """MLE fit of each family (location fixed at 0); returns a ranked comparison table."""
    x = np.asarray(x, float)
    x = x[x > 0]
    rows = []
    for name in families or list(CANDIDATES):
        dist = CANDIDATES[name]
        with np.errstate(all="ignore"):
            params = dist.fit(x, floc=0)
        ll = float(np.sum(dist.logpdf(x, *params)))
        k = len(params) - 1  # loc fixed
        ks = stats.kstest(x, dist.cdf, args=params).statistic
        rows.append(
            {
                "family": name,
                "params": tuple(round(float(p), 6) for p in params),
                "loglik": ll,
                "aic": 2 * k - 2 * ll,
                "bic": k * np.log(len(x)) - 2 * ll,
                "ks": float(ks),
                "mean": float(dist.mean(*params)) if np.isfinite(dist.mean(*params)) else np.inf,
            }
        )
    return pd.DataFrame(rows).sort_values("aic").reset_index(drop=True)


@dataclass(frozen=True)
class GPDFit:
    threshold: float
    xi: float
    beta: float
    n_exceed: int
    exceed_prob: float

    def tail_quantile(self, p: float) -> float:
        """VaR_p for p > 1 - exceed_prob."""
        q = (1 - p) / self.exceed_prob
        if abs(self.xi) < 1e-9:
            return self.threshold - self.beta * np.log(q)
        return self.threshold + self.beta / self.xi * (q ** (-self.xi) - 1)

    def tvar(self, p: float) -> float:
        if self.xi >= 1:
            return float("inf")
        v = self.tail_quantile(p)
        return (v + self.beta - self.xi * self.threshold) / (1 - self.xi)


def fit_gpd_tail(x: npt.ArrayLike, threshold: float | None = None, quantile: float = 0.9) -> GPDFit:
    """Peaks-over-threshold GPD fit. ``xi`` > 0 indicates a Pareto-type (heavy) tail with alpha ~ 1/xi."""
    x = np.asarray(x, float)
    u = float(np.quantile(x, quantile)) if threshold is None else float(threshold)
    ex = x[x > u] - u
    if len(ex) < 10:
        raise ValueError(f"Only {len(ex)} exceedances above {u:,.0f}; lower the threshold.")
    xi, _, beta = stats.genpareto.fit(ex, floc=0)
    return GPDFit(u, float(xi), float(beta), len(ex), len(ex) / len(x))


class SplicedSeverity:
    """Empirical (or lognormal) body below ``u`` + GPD tail above, with LEV & layer pricing."""

    def __init__(self, x: npt.ArrayLike, threshold_quantile: float = 0.9, body: str = "empirical"):
        x = np.sort(np.asarray(x, float)[np.asarray(x, float) > 0])
        self.gpd = fit_gpd_tail(x, quantile=threshold_quantile)
        self.u = self.gpd.threshold
        self.p_u = 1 - self.gpd.exceed_prob
        self._body_x = x[x <= self.u]
        self.body = body
        if body == "lognormal":
            s, _, scale = stats.lognorm.fit(self._body_x, floc=0)
            self._ln = stats.lognorm(s, 0, scale)

    def cdf(self, t: npt.ArrayLike) -> np.ndarray:
        t = np.asarray(t, float)
        if self.body == "empirical":
            fb = np.searchsorted(self._body_x, t, side="right") / max(len(self._body_x), 1)
        else:
            fb = self._ln.cdf(t) / self._ln.cdf(self.u)
        fb = np.clip(fb, 0, 1) * self.p_u
        tail = self.p_u + (1 - self.p_u) * stats.genpareto.cdf(t - self.u, self.gpd.xi, 0, self.gpd.beta)
        return np.where(t <= self.u, fb, tail)

    def rvs(self, n: int, rng: np.random.Generator) -> np.ndarray:
        u01 = rng.random(n)
        out = np.empty(n)
        body = u01 <= self.p_u
        if self.body == "empirical":
            out[body] = rng.choice(self._body_x, int(body.sum()))
        else:
            out[body] = self._ln.ppf(rng.random(int(body.sum())) * self._ln.cdf(self.u))
        out[~body] = self.u + stats.genpareto.rvs(
            self.gpd.xi, 0, self.gpd.beta, size=int((~body).sum()), random_state=rng
        )
        return out

    def _gpd_lev(self, s: float) -> float:
        """E[min(Y, s)] for Y ~ GPD(xi, beta)."""
        xi, b = self.gpd.xi, self.gpd.beta
        if abs(xi) < 1e-9:
            return b * (1 - np.exp(-s / b))
        if abs(xi - 1) < 1e-9:
            return b * np.log1p(s / b)
        return b / (1 - xi) * (1 - (1 + xi * s / b) ** (1 - 1 / xi))

    def lev(self, t: float) -> float:
        """Limited expected value E[min(X, t)] = integral_0^t S(x) dx (closed form)."""
        t = float(t)
        if self.body == "empirical":

            def body_lev(s: float) -> float:  # s - p_u * E_emp[(s - X_b)^+]
                return s - self.p_u * float(np.mean(np.maximum(s - self._body_x, 0.0)))
        else:

            def body_lev(s: float) -> float:
                val, _ = integrate.quad(lambda z: 1 - float(self.cdf(z)), 0, s, limit=200)
                return float(val)

        if t <= self.u:
            return body_lev(t)
        return body_lev(self.u) + (1 - self.p_u) * self._gpd_lev(t - self.u)

    def layer_expected(self, attachment: float, limit: float) -> float:
        return self.lev(attachment + limit) - self.lev(attachment)
