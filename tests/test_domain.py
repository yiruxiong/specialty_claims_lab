import numpy as np
import pandas as pd

from specialty_claims_lab.domain.layers import (
    EmpiricalLEV,
    apply_policy_terms,
    increased_limit_factors,
    layer_loss,
)
from specialty_claims_lab.domain.reinsurance import XoLLayer, apply_xol


def test_layer_loss_basic():
    x = np.array([0, 50, 150, 1000])
    assert np.allclose(layer_loss(x, 100, 200), [0, 0, 50, 200])
    assert np.allclose(layer_loss(x, 0, np.inf), x)


def test_policy_terms_primary_and_excess():
    l100, our = apply_policy_terms(
        [1000, 5000], deductible=[500, 0], attachment=[0, 2000], limit=[10_000, 1000], share=[1.0, 0.1]
    )
    assert np.allclose(l100, [500, 1000]) and np.allclose(our, [500, 100])


def test_empirical_lev_matches_brute_force():
    rng = np.random.default_rng(0)
    x = rng.lognormal(10, 1.5, 20_000)
    lev = EmpiricalLEV(x)
    for t in [1e3, 5e4, 1e6]:
        assert np.isclose(lev(t), np.mean(np.minimum(x, t)))
    c = 3.0
    direct = np.mean(layer_loss(c * x, 1e5, 4e5))
    assert np.isclose(lev.layer_expected(1e5, 4e5, scale=c), direct, rtol=1e-9)
    ilf = increased_limit_factors(x, [1e5, 1e6, 1e7], 1e5)
    assert ilf[0] == 1 and np.all(np.diff(ilf) >= 0)


def test_xol_aggregate_limit_and_reinstatements():
    losses = pd.DataFrame({"year": [0, 0, 0, 1], "loss": [3e6, 3e6, 3e6, 0.5e6]})
    layer = XoLLayer(retention=1e6, limit=2e6, rate_on_line=0.1, reinstatements=1)
    out = apply_xol(losses, layer).set_index("year")
    assert out.loc[0, "recovered"] == 4e6  # 3 x 2m capped by aggregate 4m
    assert out.loc[1, "recovered"] == 0
    assert np.isclose(out.loc[0, "reinstatement_premium"], 0.2e6)  # one full reinstatement
