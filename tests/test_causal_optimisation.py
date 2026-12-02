import numpy as np
import pandas as pd

from specialty_claims_lab.causal import (
    aipw,
    build_counsel_frame,
    ipw,
    naive_difference,
    regression_adjustment,
    true_ate,
)
from specialty_claims_lab.optimisation import (
    allocate_greedy,
    allocate_milp,
    evaluate_retentions,
    simulate_annual_losses,
)
from specialty_claims_lab.optimisation.allocation import assignment_cost


def _confounded(n=4000, effect=-0.3, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1, n)
    d = (rng.random(n) < 1 / (1 + np.exp(-1.2 * x))).astype(int)
    y = 2 * x + effect * d + rng.normal(0, 1, n)
    return pd.DataFrame({"x": x, "D": d, "Y": y})


def test_estimators_on_known_effect():
    df = _confounded()
    assert naive_difference(df).ate > 0.5  # badly biased
    for est in (regression_adjustment(df, ["x"]), ipw(df, ["x"]), aipw(df, ["x"])):
        assert abs(est.ate - (-0.3)) < 4 * est.se + 0.05, est


def test_counsel_frame_and_truth(portfolio):
    df = build_counsel_frame(portfolio.claims, portfolio.handlers, portfolio.claims_truth)
    assert set(df["D"]) == {0, 1} and df["Y"].notna().all()
    assert true_ate(df) < 0  # simulated effect is cost-reducing


def test_milp_not_worse_than_greedy():
    rng = np.random.default_rng(0)
    cost = rng.random((30, 6))
    w, spare = np.ones(30), np.full(6, 6.0)
    m = allocate_milp(cost, w, spare)
    g = allocate_greedy(cost, w, spare, rng.random(30))
    assert assignment_cost(cost, m) <= assignment_cost(cost, g) + 1e-9
    assert (np.bincount(m, minlength=6) <= spare).all()


def test_retention_frontier():
    rng = np.random.default_rng(0)
    sims = simulate_annual_losses(20, lambda n, r: r.lognormal(12, 1.5, n), 3000, rng)
    out = evaluate_retentions(sims, 3000, [1e5, 5e5, 2e6])
    assert out["optimal"].sum() == 1
    assert out["tvar_net"].iloc[1] < out["tvar_net"].iloc[0]  # reinsurance reduces tail
    assert (out["exp_net"].iloc[1:] >= out["exp_net"].iloc[0]).all()  # but costs money on average
