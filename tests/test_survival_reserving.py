import numpy as np
import pandas as pd
import pytest

from specialty_claims_lab.reserving import (
    IndividualReserver,
    bornhuetter_ferguson,
    build_triangle,
    cape_cod,
    chain_ladder,
    earned_premium_by_year,
    factor_baseline,
    mack_chain_ladder,
    snapshot_frame,
    training_frame,
)
from specialty_claims_lab.survival import build_settlement_frame, kaplan_meier, naive_closed_median
from specialty_claims_lab.survival.settlement import km_median


def test_km_without_censoring_is_empirical():
    t = np.array([1, 2, 2, 3, 5])
    km = kaplan_meier(t, np.ones(5))
    assert np.allclose(km["survival"], [0.8, 0.4, 0.2, 0.0])


def test_km_handles_censoring():
    rng = np.random.default_rng(0)
    true = rng.exponential(100, 20_000)
    cens = rng.uniform(0, 250, 20_000)
    obs, ev = np.minimum(true, cens), (true <= cens).astype(int)
    med = km_median(kaplan_meier(np.round(obs), ev))
    assert abs(med - 100 * np.log(2)) < 4
    assert np.median(obs[ev == 1]) < med  # naive estimate is biased short


def test_settlement_frame(portfolio, valuation):
    sf = build_settlement_frame(portfolio.claims, valuation)
    assert (sf["duration_days"] >= 1).all() and set(sf["event"]) <= {0, 1}
    assert naive_closed_median(sf) > 0


def _toy_triangle():
    f = [2.0, 1.5, 1.2]
    base = [100.0, 120.0, 90.0, 110.0]
    rows = {}
    for i, b in enumerate(base):
        vals = [b]
        for k in range(3):
            vals.append(vals[-1] * f[k])
        n_obs = 4 - i
        rows[2020 + i] = vals[:n_obs] + [np.nan] * (4 - n_obs)
    return pd.DataFrame.from_dict(rows, orient="index", columns=[1, 2, 3, 4])


def test_chain_ladder_exact_on_deterministic_triangle():
    tri = _toy_triangle()
    cl = chain_ladder(tri)
    assert np.allclose(cl.ldf.to_numpy(), [2.0, 1.5, 1.2])
    assert np.allclose(cl.table["ultimate"], [100 * 3.6, 120 * 3.6, 90 * 3.6, 110 * 3.6])
    mk = mack_chain_ladder(tri)
    assert np.allclose(mk.table["mack_se"], 0, atol=1e-6)


def test_bf_and_cape_cod():
    tri = _toy_triangle()
    prem = pd.Series(400.0, index=tri.index)
    bf = bornhuetter_ferguson(tri, prem, 0.9)
    assert np.isclose(bf.table.loc[2020, "reserve"], 0)
    cc = cape_cod(tri, prem)
    assert cc.table.attrs["cape_cod_elr"] > 0


def test_triangle_latest_diagonal_matches_claims(portfolio, valuation):
    tri = build_triangle(portfolio.transactions, portfolio.claims, valuation, "incurred")
    vy = valuation.year
    for ay in [vy - 3, vy - 1]:
        latest = tri.loc[ay, vy - ay + 1]
        direct = portfolio.claims.loc[portfolio.claims["accident_year"] == ay, "incurred_to_date"].sum()
        assert np.isclose(latest, direct, rtol=1e-6)
    counts = build_triangle(portfolio.transactions, portfolio.claims, valuation, "count")
    assert (counts.diff(axis=1).iloc[:, 1:].fillna(0) >= 0).all().all()


def test_earned_premium_sums_to_written(portfolio):
    ep = earned_premium_by_year(portfolio.policies)
    assert np.isclose(ep.sum(), portfolio.policies["gross_premium"].sum(), rtol=1e-6)


@pytest.mark.slow
def test_individual_reserver_backtest(portfolio, valuation):
    back = valuation - pd.DateOffset(years=2)
    tr = training_frame(portfolio.claims, portfolio.transactions, back, 2, 2)
    te = snapshot_frame(portfolio.claims, portfolio.transactions, back, valuation)
    assert len(tr) > 50 and len(te) > 50
    ml = IndividualReserver().fit(tr).predict(te)
    fb = factor_baseline(tr, te)
    assert np.isfinite(ml).all() and (ml >= 0).all() and np.isfinite(fb).all()
    err = lambda p: np.sqrt(np.mean((np.log1p(p) - np.log1p(te["incurred_h"])) ** 2))  # noqa: E731
    assert err(ml) < err(te["incurred_t"].to_numpy())
