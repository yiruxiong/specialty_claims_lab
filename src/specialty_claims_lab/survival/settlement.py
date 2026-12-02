r"""Claim settlement duration with right-censoring.

Business problem: how long will open claims take to settle? This drives payment-pattern
assumptions, handler capacity planning, expense reserves (ULAE) and the timing of reinsurance
recoveries.

Formulation: duration :math:`T_i` from notification to settlement; at the valuation date open
claims are right-censored at :math:`C_i`. Observed :math:`(\min(T_i,C_i), \delta_i)`.

* **Naive baseline (biased)**: median duration of *closed* claims - systematically too short
  because long claims are still open (demonstrated against the truth).
* **Kaplan-Meier**: :math:`\hat S(t)=\prod_{t_j\le t}(1-d_j/n_j)` with Greenwood variance.
* **Cox proportional hazards**: :math:`h(t\mid x)=h_0(t)\exp(x^\top\beta)` via statsmodels PHReg.
  Optional: ``lifelines`` (extras ``[survival]``) for AFT / parametric models.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pandas as pd
import statsmodels.api as sm


def build_settlement_frame(claims: pd.DataFrame, valuation_date: pd.Timestamp) -> pd.DataFrame:
    df = claims.copy()
    end = df["close_date"].where(df["status"] == "closed", valuation_date)
    df["duration_days"] = (end - df["report_date"]).dt.days.clip(lower=1)
    df["event"] = (df["status"] == "closed").astype(int)
    df["log_initial"] = np.log1p(df["initial_reserve"])
    return df


def kaplan_meier(durations: npt.ArrayLike, events: npt.ArrayLike) -> pd.DataFrame:
    """Product-limit estimator with Greenwood standard errors and log-log 95% CI."""
    t = np.asarray(durations, float)
    e = np.asarray(events, int)
    times = np.unique(t[e == 1])
    n_at_risk = np.array([(t >= s).sum() for s in times])
    d = np.array([((t == s) & (e == 1)).sum() for s in times])
    surv = np.cumprod(1 - d / n_at_risk)
    with np.errstate(divide="ignore", invalid="ignore"):
        gw = np.cumsum(d / (n_at_risk * (n_at_risk - d)))
        se = surv * np.sqrt(gw)
        logm = np.log(-np.log(surv))
        se_ll = np.sqrt(gw) / np.abs(np.log(surv))
        lo = np.exp(-np.exp(logm + 1.96 * se_ll))
        hi = np.exp(-np.exp(logm - 1.96 * se_ll))
    return pd.DataFrame(
        {
            "time": times,
            "n_at_risk": n_at_risk,
            "events": d,
            "survival": surv,
            "se": se,
            "ci_lower": lo,
            "ci_upper": hi,
        }
    )


def km_median(km: pd.DataFrame) -> float:
    below = km[km["survival"] <= 0.5]
    return float(below["time"].iloc[0]) if len(below) else float("nan")


def naive_closed_median(df: pd.DataFrame) -> float:
    return float(df.loc[df["event"] == 1, "duration_days"].median())


def fit_cox(df: pd.DataFrame, covariates: list[str]) -> sm.duration.hazard_regression.PHRegResults:  # type: ignore[name-defined]
    """Cox PH on numeric/boolean covariates (one-hot encode categoricals beforehand)."""
    X = df[covariates].astype(float)
    return sm.PHReg(df["duration_days"].to_numpy(), X, status=df["event"].to_numpy(), ties="efron").fit()
