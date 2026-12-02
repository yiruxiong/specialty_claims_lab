# %% [markdown]
# # 04 · Pricing signal, FNOL triage and settlement survival

# %%
import matplotlib.pyplot as plt
import pandas as pd
from _common import CFG

from specialty_claims_lab.experiments.registry import large_loss_triage, pricing_frequency
from specialty_claims_lab.survival import build_settlement_frame, kaplan_meier
from specialty_claims_lab.synthetic import generate_portfolio

p = generate_portfolio(CFG)
print(pricing_frequency(p, {})[1]["holdout"].round(3))
print(large_loss_triage(p, {})[1]["comparison"].round(3).to_string(index=False))

# %% [markdown]
# ## Censoring matters: Kaplan–Meier vs closed-only
# For long-tailed lines many claims are still open; closed-claim durations are biased short.

# %%
sf = build_settlement_frame(p.claims, pd.Timestamp(CFG.valuation_date))
fig, ax = plt.subplots(figsize=(7, 4))
for ln in ["MCG", "CYB", "PI", "DO"]:
    g = sf[sf["line"] == ln]
    km = kaplan_meier(g["duration_days"], g["event"])
    ax.step(km["time"], km["survival"], where="post", label=f"{ln} (open {1 - g['event'].mean():.0%})")
ax.set(xlabel="days since notification", ylabel="P(still open)", title="Kaplan–Meier settlement curves")
ax.legend()
plt.show()
