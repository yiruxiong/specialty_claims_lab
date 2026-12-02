r"""Estimating the effect of a claims-handling intervention from observational data.

Business question (illustrative): *does appointing specialist counsel early on litigated claims
reduce the ultimate cost?* Counsel is appointed more often on claims that look severe, so a naive
comparison is confounded: treated claims are worse claims.

Potential outcomes :math:`Y_i(1), Y_i(0)` (log ultimate); treatment :math:`D_i`; confounders
:math:`X_i` available at the decision time (initial reserve, line, handler experience, ...).
Target: :math:`ATE = E[Y(1)-Y(0)]` among litigated claims.

Identification assumptions: (i) no unmeasured confounding :math:`Y(d)\perp D\mid X`,
(ii) overlap :math:`0<e(X)<1`, (iii) SUTVA / consistency. The synthetic generator satisfies
these by construction *only for the variables it uses*; real data will not be so kind.

Estimators (baseline -> robust):

* Naive difference in means (biased).
* Regression adjustment (OLS of Y on D and X).
* Inverse propensity weighting (Hajek, with clipping).
* Augmented IPW / doubly robust with K-fold cross-fitting:
  :math:`\hat\psi = \frac1n\sum \hat\mu_1(X)-\hat\mu_0(X) + \frac{D(Y-\hat\mu_1)}{\hat e} - \frac{(1-D)(Y-\hat\mu_0)}{1-\hat e}`
  with influence-function standard errors.

Because the data are synthetic we know the true ATE and can show each estimator's bias.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import KFold


@dataclass(frozen=True)
class CausalEstimate:
    method: str
    ate: float
    se: float
    n: int

    @property
    def ci95(self) -> tuple[float, float]:
        return (self.ate - 1.96 * self.se, self.ate + 1.96 * self.se)


def build_counsel_frame(
    claims: pd.DataFrame, handlers: pd.DataFrame, truth: pd.DataFrame | None = None, outcome: str = "truth"
) -> pd.DataFrame:
    """Litigated, non-nil claims with confounders X, treatment D and outcome Y (log ultimate).

    ``outcome='truth'`` uses the simulated developed ultimate (an idealisation of fully developed
    data); ``outcome='incurred'`` uses incurred to date on *closed* claims only (realistic, but
    subject to selection on settlement timing).
    """
    df = claims[claims["litigated"]].merge(
        handlers[["handler_id", "experience_years"]], on="handler_id", how="left"
    )
    if outcome == "truth":
        assert truth is not None
        df = df.merge(truth[["claim_id", "ultimate_our", "y0_our", "y1_our", "tau_true"]], on="claim_id")
        df = df[df["ultimate_our"] > 0]
        df["Y"] = np.log(df["ultimate_our"])
    else:
        df = df[(df["status"] == "closed") & (df["incurred_to_date"] > 0)]
        if truth is not None:
            df = df.merge(truth[["claim_id", "y0_our", "y1_our", "tau_true"]], on="claim_id")
        df["Y"] = np.log(df["incurred_to_date"])
    df["D"] = df["early_counsel"].astype(int)
    df["log_initial"] = np.log(df["initial_reserve"])
    df["log_limit_share"] = np.log(df["limit"] * df["line_share"])
    lines = pd.get_dummies(df["line"], prefix="ln", drop_first=True, dtype=float)
    return pd.concat([df.reset_index(drop=True), lines.reset_index(drop=True)], axis=1)


def confounders(df: pd.DataFrame) -> list[str]:
    return ["log_initial", "experience_years", "coverage_issue", "is_excess", "log_limit_share"] + [
        c for c in df.columns if c.startswith("ln_")
    ]


def true_ate(df: pd.DataFrame) -> float:
    """Sample ATE on the log-ultimate scale from the simulated potential outcomes."""
    m = (df["y0_our"] > 0) & (df["y1_our"] > 0)
    return float(np.mean(np.log(df.loc[m, "y1_our"]) - np.log(df.loc[m, "y0_our"])))


def naive_difference(df: pd.DataFrame) -> CausalEstimate:
    y1, y0 = df.loc[df.D == 1, "Y"], df.loc[df.D == 0, "Y"]
    se = float(np.sqrt(y1.var() / len(y1) + y0.var() / len(y0)))
    return CausalEstimate("naive", float(y1.mean() - y0.mean()), se, len(df))


def regression_adjustment(df: pd.DataFrame, X: list[str] | None = None) -> CausalEstimate:
    X = X or confounders(df)
    m = sm.OLS(df["Y"], sm.add_constant(df[["D", *X]].astype(float))).fit(cov_type="HC1")
    return CausalEstimate("regression", float(m.params["D"]), float(m.bse["D"]), len(df))


def propensity(df: pd.DataFrame, X: list[str] | None = None) -> np.ndarray:
    X = X or confounders(df)
    lr = LogisticRegression(max_iter=2000, C=1.0).fit(df[X].astype(float), df["D"])
    return lr.predict_proba(df[X].astype(float))[:, 1]


def ipw(df: pd.DataFrame, X: list[str] | None = None, clip: float = 0.02) -> CausalEstimate:
    e = np.clip(propensity(df, X), clip, 1 - clip)
    d, y = df["D"].to_numpy(), df["Y"].to_numpy()
    w1, w0 = d / e, (1 - d) / (1 - e)
    mu1, mu0 = np.sum(w1 * y) / w1.sum(), np.sum(w0 * y) / w0.sum()
    psi = w1 / w1.mean() * (y - mu1) - w0 / w0.mean() * (y - mu0)
    return CausalEstimate("ipw", float(mu1 - mu0), float(psi.std(ddof=1) / np.sqrt(len(y))), len(y))


def aipw(
    df: pd.DataFrame,
    X: list[str] | None = None,
    learner: str = "linear",
    n_folds: int = 5,
    clip: float = 0.02,
    seed: int = 0,
) -> CausalEstimate:
    """Cross-fitted doubly robust estimator. ``learner``: "linear" or "gbm"."""
    X = X or confounders(df)
    Xm = df[X].astype(float).to_numpy()
    d, y = df["D"].to_numpy(), df["Y"].to_numpy()
    mu1, mu0, e = np.zeros(len(y)), np.zeros(len(y)), np.zeros(len(y))
    for tr, te in KFold(n_folds, shuffle=True, random_state=seed).split(Xm):
        if learner == "gbm":
            clf = HistGradientBoostingClassifier(
                max_iter=150, learning_rate=0.05, min_samples_leaf=20, random_state=seed
            )
            reg1 = HistGradientBoostingRegressor(
                max_iter=150, learning_rate=0.05, min_samples_leaf=20, random_state=seed
            )
            reg0 = HistGradientBoostingRegressor(
                max_iter=150, learning_rate=0.05, min_samples_leaf=20, random_state=seed
            )
        else:
            clf = LogisticRegression(max_iter=2000)
            reg1, reg0 = LinearRegression(), LinearRegression()
        clf.fit(Xm[tr], d[tr])
        e[te] = clf.predict_proba(Xm[te])[:, 1]
        t1, t0 = tr[d[tr] == 1], tr[d[tr] == 0]
        mu1[te] = reg1.fit(Xm[t1], y[t1]).predict(Xm[te])
        mu0[te] = reg0.fit(Xm[t0], y[t0]).predict(Xm[te])
    e = np.clip(e, clip, 1 - clip)
    psi = mu1 - mu0 + d * (y - mu1) / e - (1 - d) * (y - mu0) / (1 - e)
    return CausalEstimate(
        f"aipw_{learner}", float(psi.mean()), float(psi.std(ddof=1) / np.sqrt(len(y))), len(y)
    )


def balance_table(
    df: pd.DataFrame, X: list[str] | None = None, weights: np.ndarray | None = None
) -> pd.DataFrame:
    """Standardised mean differences (|SMD| < 0.1 is a common balance rule of thumb)."""
    X = X or confounders(df)
    d = df["D"].to_numpy().astype(bool)
    w = np.ones(len(df)) if weights is None else weights
    rows = []
    for c in X:
        x = df[c].astype(float).to_numpy()
        m1, m0 = np.average(x[d], weights=w[d]), np.average(x[~d], weights=w[~d])
        sd = np.sqrt((x[d].var() + x[~d].var()) / 2) or 1.0
        rows.append({"covariate": c, "mean_treated": m1, "mean_control": m0, "smd": (m1 - m0) / sd})
    return pd.DataFrame(rows)
