r"""Retrieval of relevant policy wording clauses for a claim.

Business problem: on bespoke specialty wordings, a handler must quickly find the clauses that
bear on a notified loss (exclusions, sublimits, conditions). Retrieval is also the grounding
step for LLM decision support: the model may only cite clauses that were retrieved.

Baseline: TF-IDF cosine similarity over clause title + text, restricted to clauses attached to
the policy (or the line). Dense embeddings or rerankers are natural upgrades behind the same
interface.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class ClauseRetriever:
    def __init__(self, clauses: pd.DataFrame):
        self.clauses = clauses.reset_index(drop=True)
        corpus = (
            self.clauses["title"]
            + ". "
            + self.clauses["text"]
            + " "
            + self.clauses["related_causes"].str.replace("_", " ").str.replace(",", " ")
        ).tolist()
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        self.mat = self.vec.fit_transform(corpus)

    def search(self, query: str, k: int = 3, allowed_ids: list[str] | None = None) -> pd.DataFrame:
        sims = cosine_similarity(self.vec.transform([query]), self.mat).ravel()
        df = self.clauses.assign(score=sims)
        if allowed_ids is not None:
            df = df[df["clause_id"].isin(allowed_ids)]
        return df.sort_values("score", ascending=False).head(k)[["clause_id", "title", "text", "score"]]

    def hit_rate(
        self, queries: list[str], targets: list[str], allowed: list[list[str]] | None = None, k: int = 3
    ) -> float:
        hits = []
        for i, (q, t) in enumerate(zip(queries, targets, strict=True)):
            res = self.search(q, k, None if allowed is None else allowed[i])
            hits.append(t in set(res["clause_id"]))
        return float(np.mean(hits))
