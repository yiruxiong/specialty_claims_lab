r"""Early identification of large / complex claims at first notification (FNOL).

Business problem: a small fraction of specialty claims drives most of the cost. Routing them
early to senior handlers, setting adequate initial reserves and notifying reinsurers promptly
reduces leakage and reserve surprises.

Formulation: binary classification :math:`P(U_i \ge T \mid \mathcal F_i^{FNOL})` where
:math:`U_i` is the developed 100% claim amount and :math:`\mathcal F^{FNOL}` contains only
information available at notification (policy terms, line, initial reserve, FNOL text).

Labels come from *mature* claims (reported at least ``maturity_years`` before valuation), using
the latest incurred as the developed amount - a common practical proxy that slightly
understates late-developing claims. Validation against the simulation truth quantifies this.

Baseline: rule (initial reserve above a threshold). Models: penalised logistic regression and
gradient boosting, with TF-IDF features from the FNOL note.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from specialty_claims_lab.evaluation.metrics import precision_at_k

CAT = ["line", "region", "placement_type", "is_excess", "coverage_issue", "litigated_at_fnol", "cat_event"]
NUM = ["log_initial_100", "log_limit", "log_attachment", "log_revenue", "report_lag_days", "risk_grade"]


def build_triage_frame(
    claims: pd.DataFrame,
    notes: pd.DataFrame | None,
    valuation_date: pd.Timestamp,
    threshold_100: float = 1_000_000.0,
    maturity_years: float = 3.0,
) -> pd.DataFrame:
    """Claim-level FNOL feature frame with label ``is_large`` and a ``mature`` flag."""
    df = claims.copy()
    df["initial_100"] = df["initial_reserve"] / df["line_share"]
    df["incurred_100"] = df["incurred_to_date"] / df["line_share"]
    df["log_initial_100"] = np.log1p(df["initial_100"])
    df["log_limit"] = np.log1p(df["limit"])
    df["log_attachment"] = np.log1p(df["attachment"])
    df["log_revenue"] = np.log(df["insured_revenue_m"].clip(lower=0.01))
    df["report_lag_days"] = (df["report_date"] - df["loss_date"]).dt.days
    df["cat_event"] = df["event_id"].notna()
    # Assumption: litigation status at FNOL is approximated by the litigated flag (in reality
    # litigation often emerges later - see docs/modules/large_loss.md limitations).
    df["litigated_at_fnol"] = df["litigated"]
    df["is_large"] = (df["incurred_100"] >= threshold_100).astype(int)
    df["mature"] = df["report_date"] <= valuation_date - pd.DateOffset(years=int(maturity_years))
    if notes is not None and len(notes):
        fnol = notes[notes["note_type"] == "fnol"].groupby("claim_id")["text"].first()
        df["fnol_text"] = df["claim_id"].map(fnol).fillna("")
    else:
        df["fnol_text"] = ""
    for c in ["is_excess", "coverage_issue", "litigated_at_fnol", "cat_event"]:
        df[c] = df[c].astype(str)
    return df


def rule_baseline(df: pd.DataFrame, reserve_threshold_100: float) -> np.ndarray:
    """Score = initial reserve (100%) relative to a referral threshold (a common manual rule)."""
    return (df["initial_100"] >= reserve_threshold_100).astype(float).to_numpy()


def _text_col(x: pd.DataFrame) -> pd.Series:
    return x["fnol_text"]


@dataclass
class LargeLossTriage:
    model_type: str = "gbm"  # "logistic" or "gbm"
    use_text: bool = True
    random_state: int = 0
    pipeline: Pipeline | None = field(default=None, init=False)

    def _build(self) -> Pipeline:
        if self.model_type == "logistic":
            transformers = [
                ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
                ("num", StandardScaler(), NUM),
            ]
            if self.use_text:
                transformers.append(
                    (
                        "txt",
                        Pipeline(
                            [
                                ("sel", FunctionTransformer(_text_col)),
                                ("tfidf", TfidfVectorizer(min_df=3, ngram_range=(1, 2))),
                            ]
                        ),
                        ["fnol_text"],
                    )
                )
            pre = ColumnTransformer(transformers)
            clf = LogisticRegression(C=0.5, max_iter=2000, class_weight="balanced")
        else:
            transformers = [
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT),
                ("num", "passthrough", NUM),
            ]
            if self.use_text:
                from sklearn.decomposition import TruncatedSVD

                transformers.append(
                    (
                        "txt",
                        Pipeline(
                            [
                                ("sel", FunctionTransformer(_text_col)),
                                ("tfidf", TfidfVectorizer(min_df=3)),
                                ("svd", TruncatedSVD(20, random_state=self.random_state)),
                            ]
                        ),
                        ["fnol_text"],
                    )
                )
            pre = ColumnTransformer(transformers, sparse_threshold=0)
            clf = HistGradientBoostingClassifier(
                max_iter=250,
                learning_rate=0.05,
                max_leaf_nodes=15,
                min_samples_leaf=30,
                l2_regularization=1.0,
                random_state=self.random_state,
            )
        return Pipeline([("pre", pre), ("clf", clf)])

    def fit(self, df: pd.DataFrame) -> LargeLossTriage:
        self.pipeline = self._build()
        self.pipeline.fit(df[CAT + NUM + ["fnol_text"]], df["is_large"])
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        assert self.pipeline is not None, "fit first"
        return self.pipeline.predict_proba(df[CAT + NUM + ["fnol_text"]])[:, 1]


def evaluate_scores(y: np.ndarray, score: np.ndarray, top_frac: float = 0.05) -> dict[str, float]:
    out = {
        "auc": float(roc_auc_score(y, score)),
        "pr_auc": float(average_precision_score(y, score)),
        "precision_at_top": precision_at_k(y, score, top_frac),
        "base_rate": float(np.mean(y)),
    }
    if np.all((score >= 0) & (score <= 1)):
        out["brier"] = float(brier_score_loss(y, score))
    return out
