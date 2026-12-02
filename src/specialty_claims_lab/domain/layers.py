r"""Policy and layer loss mathematics.

For a ground-up loss :math:`X`, a layer with attachment (or deductible) :math:`a` and limit
:math:`L` pays

.. math:: Y = \min\{(X - a)^+,\; L\} = \min(X, a+L) - \min(X, a).

Hence :math:`E[Y] = LEV(a+L) - LEV(a)` where :math:`LEV(t) = E[\min(X,t)]` is the limited
expected value. With a subscription (line) share :math:`s`, the insurer's loss is :math:`sY`.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

ArrayLike = npt.ArrayLike


def layer_loss(x: ArrayLike, attachment: ArrayLike, limit: ArrayLike) -> np.ndarray:
    """Loss to a layer ``limit xs attachment`` (vectorised; ``limit`` may be ``np.inf``)."""
    x = np.asarray(x, dtype=float)
    return np.minimum(np.maximum(x - np.asarray(attachment, float), 0.0), np.asarray(limit, float))


def apply_policy_terms(
    ground_up: ArrayLike,
    deductible: ArrayLike,
    attachment: ArrayLike,
    limit: ArrayLike,
    share: ArrayLike = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(loss_100, loss_our_share)``.

    Primary policies (``attachment == 0``) erode the deductible first; excess policies attach
    at ``attachment`` (underlying limits/deductibles are assumed to be inside the attachment).
    """
    att = np.where(np.asarray(attachment, float) > 0, attachment, deductible)
    loss_100 = layer_loss(ground_up, att, limit)
    return loss_100, loss_100 * np.asarray(share, float)


class EmpiricalLEV:
    r"""Fast limited-expected-value function from a reference sample.

    ``LEV(t) = mean(min(X, t))`` computed in O(log n) per query via sorted cumulative sums.
    Used to price layers for many policies whose severities are scale transforms of a common
    reference distribution: for :math:`X' = cX`, :math:`LEV_{X'}(t) = c\,LEV_X(t/c)`.
    """

    def __init__(self, sample: ArrayLike):
        xs = np.sort(np.asarray(sample, dtype=float))
        self._x = xs
        self._cum = np.concatenate([[0.0], np.cumsum(xs)])
        self._n = len(xs)

    def __call__(self, t: ArrayLike) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        k = np.searchsorted(self._x, t, side="left")  # number of sample points < t
        return (self._cum[k] + t * (self._n - k)) / self._n

    def layer_expected(self, attachment: ArrayLike, limit: ArrayLike, scale: ArrayLike = 1.0) -> np.ndarray:
        c = np.asarray(scale, float)
        a = np.asarray(attachment, float) / c
        top = a + np.asarray(limit, float) / c
        return c * (self(top) - self(a))


def limited_expected_value(sample: ArrayLike, t: ArrayLike) -> np.ndarray:
    """Convenience wrapper around :class:`EmpiricalLEV`."""
    return EmpiricalLEV(sample)(t)


def increased_limit_factors(sample: ArrayLike, limits: ArrayLike, basic_limit: float) -> np.ndarray:
    """ILF(L) = LEV(L) / LEV(basic_limit) - the classic baseline for pricing higher limits."""
    lev = EmpiricalLEV(sample)
    return lev(np.asarray(limits, float)) / lev(basic_limit)
