import numpy as np

from specialty_claims_lab.evaluation import gini, lift_table, poisson_deviance, precision_at_k
from specialty_claims_lab.large_loss import LargeLossTriage, build_triage_frame
from specialty_claims_lab.pricing import build_policy_frame, fit_frequency_glm, fit_gbm_frequency


def test_gini_perfect_and_random():
    y = np.random.default_rng(0).poisson(0.3, 5000)
    assert np.isclose(gini(y, y), 1.0)
    assert abs(gini(y, np.random.default_rng(1).random(5000))) < 0.1
    assert precision_at_k(np.array([1, 0, 0, 1]), np.array([0.9, 0.1, 0.2, 0.8]), 2) == 1.0
    assert len(lift_table(y, y + 0.1, 5)) == 5


def test_glm_beats_flat_out_of_sample(portfolio):
    df = build_policy_frame(portfolio.policies, portfolio.claims)
    tr, te = df[df["uw_year"] < 2022], df[df["uw_year"] >= 2022]
    flat = np.full(len(te), tr["n_claims"].mean())
    glm = fit_frequency_glm(tr).predict(te, te["exposure"])
    gbm = fit_gbm_frequency(tr, max_iter=100).predict(te)
    assert poisson_deviance(te["n_claims"], glm) < poisson_deviance(te["n_claims"], flat)
    assert gini(te["n_claims"], glm) > 0.3 and gini(te["n_claims"], gbm) > 0.3


def test_triage_has_signal(portfolio, valuation):
    df = build_triage_frame(portfolio.claims, portfolio.notes, valuation, threshold_100=5e5)
    m = df[df["mature"]]
    assert m["is_large"].between(0, 1).all() and 0 < m["is_large"].mean() < 0.5
    model = LargeLossTriage("logistic", use_text=True).fit(m)
    p = model.predict_proba(m)
    assert p[m["is_large"].to_numpy() == 1].mean() > p[m["is_large"].to_numpy() == 0].mean()
