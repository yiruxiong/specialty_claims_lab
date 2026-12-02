r"""Cause-of-loss classification from FNOL text.

Business problem: structured cause codes are often missing ("unknown") or wrong, which degrades
peril-level MI, accumulation monitoring, reinsurance recoveries and pricing feedback.

* **Baseline**: keyword rules derived from the cause label tokens (no training data needed).
* **Model**: TF-IDF (word + character n-grams) and multinomial logistic regression, trained on
  claims with a known structured code. The labels are *noisy* (miscoded rows), so evaluation
  uses the simulation truth.

Operational use: back-fill unknown codes with a confidence score, and flag high-confidence
disagreements with the structured code for data-quality review.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline


def keyword_baseline(
    texts: pd.Series, lines: pd.Series, causes_for_line: dict[str, tuple[str, ...]]
) -> np.ndarray:
    """Pick the cause (within the line's list) whose label tokens appear most often in the text."""
    preds = []
    for t, ln in zip(texts.str.lower(), lines, strict=True):
        best, score = "unknown", 0
        for c in causes_for_line[ln]:
            s = sum(tok in t for tok in c.split("_") if len(tok) > 2)
            if s > score:
                best, score = c, s
        preds.append(best)
    return np.asarray(preds)


@dataclass
class CauseClassifier:
    C: float = 5.0
    pipeline: Pipeline = field(init=False)

    def fit(self, texts: pd.Series, labels: pd.Series) -> CauseClassifier:
        feats = FeatureUnion(
            [
                ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
                (
                    "char",
                    TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True),
                ),
            ]
        )
        self.pipeline = Pipeline([("tfidf", feats), ("clf", LogisticRegression(C=self.C, max_iter=3000))])
        self.pipeline.fit(texts, labels)
        return self

    def predict(self, texts: pd.Series) -> np.ndarray:
        return self.pipeline.predict(texts)

    def predict_with_confidence(self, texts: pd.Series) -> pd.DataFrame:
        p = self.pipeline.predict_proba(texts)
        classes = self.pipeline.classes_
        return pd.DataFrame({"predicted": classes[p.argmax(1)], "confidence": p.max(1)}, index=texts.index)
