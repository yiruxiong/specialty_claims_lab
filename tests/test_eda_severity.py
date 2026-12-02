import numpy as np
import pandas as pd

from specialty_claims_lab.eda import (
    data_quality_report,
    hill_estimator,
    mean_excess,
    portfolio_summary,
)
from specialty_claims_lab.severity import (
    SplicedSeverity,
    buhlmann_straub,
    fit_candidates,
    fit_gpd_tail,
)


def test_hill_recovers_pareto_alpha():
    rng = np.random.default_rng(1)
    x = (1 - rng.random(50_000)) ** (-1 / 1.5)
    assert abs(hill_estimator(x, 2000)[0] - 1.5) < 0.1
    me = mean_excess(x)
    assert me["mean_excess"].is_monotonic_increasing or me["mean_excess"].iloc[-1] > me["mean_excess"].iloc[0]


def test_gpd_and_spliced():
    rng = np.random.default_rng(2)
    x = 1e5 * (1 - rng.random(40_000)) ** (-1 / 2.0)  # Pareto alpha=2 -> xi=0.5
    g = fit_gpd_tail(x, quantile=0.8)
    assert abs(g.xi - 0.5) < 0.08
    assert g.tvar(0.995) > g.tail_quantile(0.995)
    sp = SplicedSeverity(x, 0.8)
    emp = np.mean(np.minimum(np.maximum(x - 3e5, 0), 1e6))
    assert abs(sp.layer_expected(3e5, 1e6) / emp - 1) < 0.08
    assert np.isclose(sp.lev(1e5 * 1.1), np.mean(np.minimum(x, 1e5 * 1.1)), rtol=0.02)


def test_fit_candidates_ranks_lognormal():
    x = np.random.default_rng(3).lognormal(10, 1, 5000)
    assert fit_candidates(x)["family"].iloc[0] == "lognorm"


def test_buhlmann_straub_properties():
    rng = np.random.default_rng(4)
    rows = []
    for g, mu in enumerate(rng.normal(0.6, 0.1, 15)):
        for y in range(6):
            w = rng.uniform(50, 500)
            rows.append({"g": g, "y": y, "w": w, "x": rng.normal(mu, 0.5 / np.sqrt(w / 100))})
    out = buhlmann_straub(pd.DataFrame(rows), "g", "x", "w", "y")
    assert out["Z"].between(0, 1).all() and out["tau2"].iloc[0] > 0
    big = out["weight"].idxmax()
    assert out.loc[big, "Z"] >= out["Z"].min()


def test_portfolio_summary(portfolio):
    s = portfolio_summary(portfolio.policies, portfolio.claims)
    assert set(s["line"]) == set(portfolio.policies["line"])
    assert (s["gwp"] > 0).all()
    assert len(data_quality_report(portfolio.claims)) == portfolio.claims.shape[1]
