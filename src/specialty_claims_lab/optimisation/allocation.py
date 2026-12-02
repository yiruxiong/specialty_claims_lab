r"""Assigning newly notified claims to handlers.

Business problem: complex specialty claims handled by under-experienced or overloaded handlers
are associated with leakage (over-payment, missed recoveries, delayed reserving). Allocation must
respect team specialism and capacity.

Formulation (MILP): binary :math:`x_{ch}` assigns claim *c* to handler *h*.

.. math::
   \min \sum_{c,h} \kappa_{ch} x_{ch} \quad \text{s.t.}\quad \sum_h x_{ch}=1\;\forall c,\qquad
   \sum_c w_c x_{ch} \le \text{spare}_h\;\forall h,\qquad x_{ch}\in\{0,1\}

where :math:`\kappa_{ch}` is an *expected leakage cost*: claim complexity times a skill gap
penalty, plus a large penalty when the handler is not in the line's team; :math:`w_c` is workload.

The cost model is an illustrative assumption, not an empirically estimated leakage function.
Baseline: greedy assignment (most complex claims first to the cheapest handler with capacity).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

OFF_TEAM_PENALTY = 10.0


def allocation_cost_matrix(
    new_claims: pd.DataFrame, handlers: pd.DataFrame, team_for_line: dict[str, str]
) -> np.ndarray:
    """kappa[c, h] = complexity_c * exp(-experience_h / 10) (+ off-team penalty)."""
    complexity = new_claims["complexity"].to_numpy(float)[:, None]
    exp_ = handlers["experience_years"].to_numpy(float)[None, :]
    cost = complexity * np.exp(-exp_ / 10.0)
    team_c = new_claims["line"].map(team_for_line).to_numpy()[:, None]
    off = team_c != handlers["team"].to_numpy()[None, :]
    return cost + OFF_TEAM_PENALTY * off * complexity


def allocate_milp(
    cost: np.ndarray, workload: np.ndarray, spare: np.ndarray, time_limit: float = 30.0
) -> np.ndarray:
    """Return handler index per claim from the MILP (scipy HiGHS)."""
    n_c, n_h = cost.shape
    c = cost.ravel()
    a_assign = np.kron(np.eye(n_c), np.ones(n_h))  # each claim exactly once
    a_cap = np.kron(workload[None, :], np.eye(n_h)).reshape(n_h, n_c * n_h)  # capacity per handler
    a_cap = np.zeros((n_h, n_c * n_h))
    for h in range(n_h):
        a_cap[h, h::n_h] = workload
    cons = [LinearConstraint(a_assign, 1, 1), LinearConstraint(a_cap, -np.inf, spare)]
    res = milp(
        c,
        constraints=cons,
        integrality=np.ones_like(c),
        bounds=Bounds(0, 1),
        options={"time_limit": time_limit},
    )
    if res.x is None:
        raise RuntimeError(f"MILP failed: {res.message}")
    return res.x.reshape(n_c, n_h).argmax(axis=1)


def allocate_greedy(
    cost: np.ndarray, workload: np.ndarray, spare: np.ndarray, complexity: np.ndarray
) -> np.ndarray:
    spare = spare.astype(float).copy()
    out = np.full(cost.shape[0], -1)
    for c in np.argsort(-complexity):
        for h in np.argsort(cost[c]):
            if spare[h] >= workload[c]:
                out[c], spare[h] = h, spare[h] - workload[c]
                break
    if (out < 0).any():
        raise RuntimeError("Insufficient capacity for greedy allocation")
    return out


def assignment_cost(cost: np.ndarray, assign: np.ndarray) -> float:
    return float(cost[np.arange(len(assign)), assign].sum())
