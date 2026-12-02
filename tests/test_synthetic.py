import numpy as np
import pandas as pd

from specialty_claims_lab.core.config import SyntheticConfig
from specialty_claims_lab.data import validate_portfolio
from specialty_claims_lab.synthetic import generate_portfolio


def test_contracts_hold(portfolio):
    reps = validate_portfolio(portfolio.tables(), raise_on_error=False)
    assert all(r.ok for r in reps.values()), {k: r.errors for k, r in reps.items()}


def test_reproducible():
    cfg = SyntheticConfig(seed=11, n_policies=1500)
    a, b = generate_portfolio(cfg), generate_portfolio(cfg)
    pd.testing.assert_frame_equal(a.claims, b.claims)
    pd.testing.assert_frame_equal(a.transactions, b.transactions)
    c = generate_portfolio(SyntheticConfig(seed=12, n_policies=1500))
    assert not a.claims["incurred_to_date"].equals(c.claims["incurred_to_date"])


def test_censoring_at_valuation(portfolio, valuation):
    assert (portfolio.claims["report_date"] <= valuation).all()
    assert (portfolio.transactions["valuation_date"] <= valuation).all()
    assert (portfolio.notes["note_date"] <= valuation).all()
    assert (~portfolio.claims_truth["reported"]).any(), "expected some IBNR claims"
    assert portfolio.claims["claim_id"].isin(portfolio.claims_truth["claim_id"]).all()


def test_closed_claims_settle_at_truth(portfolio):
    t = portfolio.claims_truth.set_index("claim_id")["ultimate_our"]
    closed = portfolio.claims[portfolio.claims["status"] == "closed"]
    assert np.allclose(closed["incurred_to_date"], closed["claim_id"].map(t), rtol=1e-6, atol=0.02)
    assert (portfolio.transactions["paid_cum"] <= portfolio.transactions["incurred_cum"] + 0.01).all()


def test_layer_and_share_bounds(portfolio):
    t = portfolio.claims_truth.merge(portfolio.policies[["policy_id", "limit", "line_share"]], on="policy_id")
    assert (t["ultimate_100"] <= t["limit"] * (1 + 1e-9)).all()
    assert (t["ultimate_our"] <= t["limit"] * t["line_share"] * (1 + 1e-9)).all()


def test_treatment_only_on_litigated(portfolio):
    c = portfolio.claims
    assert not (c["early_counsel"] & ~c["litigated"]).any()
    t = portfolio.claims_truth.merge(c[["claim_id", "litigated"]], on="claim_id")
    assert (t.loc[~t["litigated"], "tau_true"] == 0).all()
