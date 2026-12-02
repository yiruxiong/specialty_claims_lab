# %% [markdown]
# # 03 · Reserving: triangles to individual claims
#
# We build incurred and paid triangles with Polars, apply chain ladder / Mack / BF / Cape Cod, compare
# with the simulated true ultimates, then backtest an individual-claims model out of time.

# %%
import pandas as pd
from _common import CFG

from specialty_claims_lab.experiments.registry import reserving_aggregate, reserving_individual
from specialty_claims_lab.reserving import build_triangle, mack_chain_ladder
from specialty_claims_lab.synthetic import generate_portfolio

p = generate_portfolio(CFG)
v = pd.Timestamp(CFG.valuation_date)
tri = build_triangle(p.transactions, p.claims[p.claims["accident_year"] <= CFG.last_uw_year], v, "incurred")
print((tri / 1e6).round(1))

# %%
mack = mack_chain_ladder(tri.iloc[:, : tri.shape[0]])
print(mack.ldf.round(3).to_dict())
print((mack.table[["latest", "ultimate", "reserve", "mack_se"]] / 1e6).round(2))

# %% [markdown]
# ## Methods vs truth
# Ultimates agree closely in total, but the *reserve* is overstated because recent case reserves are
# redundant (default reserves on claims that later close nil). Incurred-based methods inherit this.

# %%
m, t = reserving_aggregate(p, {})
print({k: round(v, 3) if isinstance(v, float) else v for k, v in m.items()})
print((t["by_origin"].set_index("accident_year") / 1e6).round(2))

# %% [markdown]
# ## Individual claims reserving: out-of-time backtest

# %%
m, t = reserving_individual(p, {"horizon_years": 2, "n_snapshots": 3})
print(t["backtest"].round(3).to_string(index=False))
