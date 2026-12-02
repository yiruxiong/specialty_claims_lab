r"""Individual claims reserving (ICR) for reported claims (IBNER).

Business problem: aggregate triangles blur together heterogeneous specialty claims (a litigated
D&O class action and a small cargo theft). Claim-level models use claim characteristics and
case-reserve history to predict development, giving granular reserves, early warnings on
specific claims and a natural link to claims handling.

Set-up (*h-year-ahead development*): for a snapshot date :math:`t` and an open claim *i* with
incurred :math:`I_i(t)`, predict :math:`R_i = \log\{(I_i(t+h)+c)/(I_i(t)+c)\}`. Train on
snapshots at :math:`t = V - h` with outcomes observed at the valuation :math:`V` (no look-ahead),
then apply at :math:`t=V` to project to :math:`V+h`.

* **Baseline**: incurred development factor by line x age-since-report bucket (claim-level
  analogue of chain ladder).
* **ML**: gradient boosting with Poisson deviance on the development ratio
  :math:`(I(t+h)+c)/(I(t)+c)`, weighted by :math:`I(t)+c`. The Poisson score equations give the
  *balance property* on the training data (weighted predicted = actual development), avoiding
  the aggregate bias of log-target models with smearing under heavy tails.

Training stacks several historical snapshots (``V-h``, ``V-h-1``, ...) to enlarge the sample;
claims then appear more than once, so validation must group by claim or use out-of-time splits.

IBNR (unreported claims) is out of scope here and handled by aggregate methods (counts x
severity). Development beyond ``h`` years is assumed to be captured by an aggregate tail factor.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from specialty_claims_lab.reserving.triangles import claim_values_at

_C = 1_000.0  # stabilising constant for log ratios


def snapshot_frame(
    claims: pd.DataFrame,
    transactions: pd.DataFrame,
    snap: pd.Timestamp,
    outcome_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Open claims at ``snap`` with features; adds target if ``outcome_date`` is given."""
    dates = [snap] if outcome_date is None else [snap, outcome_date]
    vals = claim_values_at(transactions, claims, dates).to_pandas()
    at = vals[vals["eval_date"] == snap].set_index("claim_id")
    at = at[at["status"] == "open"]
    base = claims.set_index("claim_id").loc[at.index]
    df = pd.DataFrame(index=at.index)
    df["line"] = base["line"]
    df["incurred_t"] = at["incurred_cum"]
    df["paid_t"] = at["paid_cum"]
    df["age_q"] = ((snap - base["report_date"]).dt.days / 91.3).clip(lower=0)
    df["age_bucket"] = pd.cut(
        df["age_q"], [-0.1, 4, 8, 12, 20, 1e9], labels=["0-1y", "1-2y", "2-3y", "3-5y", "5y+"]
    )
    df["paid_ratio"] = df["paid_t"] / df["incurred_t"].replace(0, np.nan)
    df["log_incurred"] = np.log(df["incurred_t"] + _C)
    df["log_initial"] = np.log(base["initial_reserve"] + _C)
    df["reserve_change"] = df["log_incurred"] - df["log_initial"]
    df["litigated"] = base["litigated"].astype(int)
    df["early_counsel"] = base["early_counsel"].astype(int)
    df["coverage_issue"] = base["coverage_issue"].astype(int)
    df["is_excess"] = base["is_excess"].astype(int)
    df["log_limit_share"] = np.log(base["limit"] * base["line_share"])
    df["report_lag_q"] = (base["report_date"] - base["loss_date"]).dt.days / 91.3
    df["paid_ratio"] = df["paid_ratio"].fillna(0.0)
    if outcome_date is not None:
        out = vals[vals["eval_date"] == outcome_date].set_index("claim_id")["incurred_cum"]
        df["incurred_h"] = out.reindex(df.index).fillna(df["incurred_t"])
        df["target"] = np.log((df["incurred_h"] + _C) / (df["incurred_t"] + _C))
    return df.reset_index()


FEATURES = [
    "log_incurred",
    "log_initial",
    "reserve_change",
    "paid_ratio",
    "age_q",
    "litigated",
    "early_counsel",
    "coverage_issue",
    "is_excess",
    "log_limit_share",
    "report_lag_q",
    "line_code",
]


def factor_baseline(train: pd.DataFrame, apply: pd.DataFrame) -> np.ndarray:
    """Volume-weighted incurred development factor per line x age bucket (fallback: by age bucket)."""
    g = train.groupby(["line", "age_bucket"], observed=True)[["incurred_h", "incurred_t"]].sum()
    f = (g["incurred_h"] / g["incurred_t"]).rename("f")
    fa = train.groupby("age_bucket", observed=True)[["incurred_h", "incurred_t"]].sum()
    fa = (fa["incurred_h"] / fa["incurred_t"]).rename("fa")
    key = pd.MultiIndex.from_frame(apply[["line", "age_bucket"]])
    fac = pd.Series(f.reindex(key).to_numpy(), index=apply.index)
    fac = fac.fillna(apply["age_bucket"].map(fa).astype(float)).fillna(1.0)
    return (apply["incurred_t"] * fac).to_numpy()


def training_frame(
    claims: pd.DataFrame,
    transactions: pd.DataFrame,
    valuation_date: pd.Timestamp,
    horizon_years: int = 2,
    n_snapshots: int = 3,
) -> pd.DataFrame:
    """Stack snapshots at V-h-k (k=0..n-1), each with its outcome observed h years later."""
    frames = []
    for k in range(n_snapshots):
        snap = pd.Timestamp(valuation_date) - pd.DateOffset(years=horizon_years + k)
        out = snap + pd.DateOffset(years=horizon_years)
        f = snapshot_frame(claims, transactions, snap, out)
        f["snapshot"] = snap
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


@dataclass
class IndividualReserver:
    random_state: int = 0
    model: HistGradientBoostingRegressor = field(init=False)
    _lines: list[str] = field(init=False, default_factory=list)

    def _X(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df.copy()
        X["line_code"] = pd.Categorical(X["line"], categories=self._lines).codes
        return X[FEATURES]

    def fit(self, train: pd.DataFrame) -> IndividualReserver:
        self._lines = sorted(train["line"].unique())
        self.model = HistGradientBoostingRegressor(
            loss="poisson",
            max_iter=250,
            learning_rate=0.05,
            max_leaf_nodes=15,
            min_samples_leaf=40,
            l2_regularization=1.0,
            categorical_features=[FEATURES.index("line_code")],
            random_state=self.random_state,
        )
        base = train["incurred_t"] + _C
        ratio = (train["incurred_h"] + _C) / base
        self.model.fit(self._X(train), ratio, sample_weight=base)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        ratio = self.model.predict(self._X(df))
        return np.maximum((df["incurred_t"].to_numpy() + _C) * ratio - _C, 0.0)
