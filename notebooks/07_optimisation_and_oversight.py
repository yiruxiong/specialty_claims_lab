# %% [markdown]
# # 07 · Decisions and oversight: handler allocation, reinsurance retention, DA monitoring

# %%
import matplotlib.pyplot as plt
from _common import CFG, FAST

from specialty_claims_lab.experiments.registry import da_oversight, handler_allocation, reinsurance_retention
from specialty_claims_lab.synthetic import generate_portfolio

p = generate_portfolio(CFG)
print(handler_allocation(p, {})[1]["allocation"].round(2))

# %%
m, t = reinsurance_retention(p, {"n_sim_years": 3000 if FAST else 20000})
f = t["frontier"].iloc[1:]
plt.plot(f["capital"] / 1e6, f["exp_net"] / 1e6, "o-")
for _, r in f.iterrows():
    plt.annotate(f"{r['retention'] / 1e6:g}m", (r["capital"] / 1e6, r["exp_net"] / 1e6))
plt.xlabel("TVaR99 - mean (GBP m)")
plt.ylabel("expected net cost (GBP m)")
plt.title("Retention frontier")
plt.show()
print(m)

# %% [markdown]
# ## Delegated authority: funnel limits vs raw loss ratios
# A/E frequency with Poisson limits tracks hidden coverholder quality better than raw loss ratios.

# %%
m, t = da_oversight(p, {})
print(m)
cm = t["coverholders"]
plt.scatter(cm["expected_claims"], cm["claims"], c=cm["true_quality"], cmap="coolwarm")
plt.plot(cm["expected_claims"].sort_values(), cm.sort_values("expected_claims")["hi"], "k--", lw=1)
plt.plot(cm["expected_claims"].sort_values(), cm.sort_values("expected_claims")["lo"], "k--", lw=1)
plt.xlabel("expected claims")
plt.ylabel("observed claims")
plt.colorbar(label="true quality (hidden)")
plt.show()
