r"""Frequency-severity modelling of claims experience.

Business problem: which observable risk characteristics explain claim frequency and severity,
so that technical prices, underwriting referrals and portfolio steering reflect risk?

Formulation (GLM):

* Frequency :math:`N_i \sim \text{Poisson}(\lambda_i e_i)`,
  :math:`\log\lambda_i = x_i^\top\beta` with exposure offset :math:`\log e_i`.
* Severity :math:`Y_{ik} \sim \text{Gamma}(\mu_i, \phi)`, :math:`\log\mu_i = x_i^\top\gamma`.
* Pure premium :math:`\lambda_i\mu_i`.

Baseline: one-way relativities. Alternative: gradient boosting with Poisson loss, compared on
an out-of-time holdout using deviance and normalised Gini.

Specialty caveats: claim counts are tiny per cell, losses are layer- and share-dependent, and
severities are heavy-tailed - so severity models are fit on *ground-up-equivalent 100%*
amounts with large losses capped, and the excess is loaded back separately.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.ensemble import HistGradientBoostingRegressor

FEATURES_CAT = ["line", "region", "placement_type", "risk_grade_c", "industry_sector"]
FEATURES_NUM = ["log_revenue", "prior_claims_3y", "is_excess_i", "log_limit"]


def build_policy_frame(
    policies: pd.DataFrame, claims: pd.DataFrame, large_cap: float | None = None
) -> pd.DataFrame:
    """Policy-level modelling frame: non-nil claim counts and 100% incurred, plus features."""
    c = claims[claims["incurred_to_date"] > 0].copy()
    c["incurred_100"] = c["incurred_to_date"] / c["line_share"]
    if large_cap is not None:
        c["incurred_100_capped"] = c["incurred_100"].clip(upper=large_cap)
    else:
        c["incurred_100_capped"] = c["incurred_100"]
    agg = c.groupby("policy_id").agg(
        n_claims=("claim_id", "size"),
        incurred_100=("incurred_100", "sum"),
        incurred_100_capped=("incurred_100_capped", "sum"),
    )
    df = policies.merge(agg, on="policy_id", how="left").fillna(
        {"n_claims": 0, "incurred_100": 0.0, "incurred_100_capped": 0.0}
    )
    df["exposure"] = 1.0  # policy-years; all policies in the synthetic data are annual
    df["log_revenue"] = np.log(df["insured_revenue_m"].clip(lower=0.01))
    df["log_limit"] = np.log(df["limit"])
    df["is_excess_i"] = df["is_excess"].astype(int)
    df["risk_grade_c"] = df["risk_grade"].astype(str)
    df["n_claims"] = df["n_claims"].astype(int)
    return df


def one_way_relativities(
    df: pd.DataFrame, factor: str, response: str = "n_claims", exposure: str = "exposure"
) -> pd.DataFrame:
    g = df.groupby(factor).agg(exposure=(exposure, "sum"), response=(response, "sum"))
    g["rate"] = g["response"] / g["exposure"]
    g["relativity"] = g["rate"] / (g["response"].sum() / g["exposure"].sum())
    return g.reset_index()


def _formula(response: str) -> str:
    return f"{response} ~ " + " + ".join([f"C({c})" for c in FEATURES_CAT] + FEATURES_NUM)


@dataclass
class GLMResult:
    model: object
    formula: str

    def predict(self, df: pd.DataFrame, exposure: pd.Series | None = None) -> np.ndarray:
        kw = {"offset": np.log(exposure)} if exposure is not None else {}
        return np.asarray(self.model.predict(df, **kw))  # type: ignore[attr-defined]


def fit_frequency_glm(df: pd.DataFrame) -> GLMResult:
    f = _formula("n_claims")
    m = smf.glm(f, data=df, family=sm.families.Poisson(), offset=np.log(df["exposure"])).fit()
    return GLMResult(m, f)


def fit_severity_glm(df: pd.DataFrame, response: str = "incurred_100_capped") -> GLMResult:
    """Gamma log-link GLM on average severity per policy, weighted by claim count."""
    d = df[df["n_claims"] > 0].copy()
    d["avg_sev"] = d[response] / d["n_claims"]
    f = _formula("avg_sev")
    m = smf.glm(f, data=d, family=sm.families.Gamma(sm.families.links.Log()), var_weights=d["n_claims"]).fit()
    return GLMResult(m, f)


def _design(df: pd.DataFrame, cats: list[str] | None = None) -> pd.DataFrame:
    X = df[FEATURES_CAT + FEATURES_NUM].copy()
    for c in FEATURES_CAT:
        X[c] = X[c].astype("category") if cats is None else pd.Categorical(X[c], categories=cats)  # type: ignore[arg-type]
    return X


class GBMFrequency:
    """HistGradientBoosting with Poisson loss; exposure handled via rate target & sample weights."""

    def __init__(self, **kw: object):
        params = {
            "loss": "poisson",
            "max_iter": 300,
            "learning_rate": 0.05,
            "max_leaf_nodes": 15,
            "min_samples_leaf": 100,
            "l2_regularization": 1.0,
            "categorical_features": "from_dtype",
            "random_state": 0,
        }
        params.update(kw)
        self.model = HistGradientBoostingRegressor(**params)  # type: ignore[arg-type]
        self._cats: dict[str, list[str]] = {}

    def fit(self, df: pd.DataFrame) -> GBMFrequency:
        X = _design(df)
        self._cats = {c: list(X[c].cat.categories) for c in FEATURES_CAT}
        self.model.fit(X, df["n_claims"] / df["exposure"], sample_weight=df["exposure"])
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = df[FEATURES_CAT + FEATURES_NUM].copy()
        for c in FEATURES_CAT:
            X[c] = pd.Categorical(X[c], categories=self._cats[c])
        return self.model.predict(X) * df["exposure"].to_numpy()


def fit_gbm_frequency(df: pd.DataFrame, **kw: object) -> GBMFrequency:
    return GBMFrequency(**kw).fit(df)
