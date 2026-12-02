r"""Per-risk / per-occurrence excess-of-loss (XoL) reinsurance mechanics.

A layer ``L xs R`` recovers :math:`\min((X-R)^+, L)` per occurrence, subject to an annual
aggregate limit :math:`L(1+k)` for :math:`k` reinstatements. Reinstatement premium is charged
pro rata to the limit consumed (pro rata as to amount, 100% as to time - a simplification).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from specialty_claims_lab.domain.layers import layer_loss


@dataclass(frozen=True)
class XoLLayer:
    retention: float
    limit: float
    rate_on_line: float
    reinstatements: int = 1
    name: str = ""

    @property
    def aggregate_limit(self) -> float:
        return self.limit * (1 + self.reinstatements)

    @property
    def deposit_premium(self) -> float:
        return self.rate_on_line * self.limit


def apply_xol(
    losses: pd.DataFrame, layer: XoLLayer, year_col: str = "year", loss_col: str = "loss"
) -> pd.DataFrame:
    """Annual recoveries and costs for one layer.

    ``losses``: one row per occurrence with ``year_col`` (simulation year) and ``loss_col``.
    Returns one row per year: gross, recovered, reinstatement premium, net.
    """
    df = losses[[year_col, loss_col]].copy()
    df["_occ"] = layer_loss(df[loss_col].to_numpy(), layer.retention, layer.limit)
    agg = df.groupby(year_col).agg(gross=(loss_col, "sum"), occ_rec=("_occ", "sum"))
    agg["recovered"] = np.minimum(agg["occ_rec"], layer.aggregate_limit)
    reinstated = np.minimum(agg["recovered"], layer.limit * layer.reinstatements)
    agg["reinstatement_premium"] = layer.deposit_premium * reinstated / layer.limit
    agg["ri_cost"] = layer.deposit_premium + agg["reinstatement_premium"]
    agg["net"] = agg["gross"] - agg["recovered"] + agg["ri_cost"]
    return agg.drop(columns="occ_rec").reset_index()
