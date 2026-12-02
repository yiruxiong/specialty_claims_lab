# %% [markdown]
# # 02 · Severity tails, excess layers and credibility
#
# Baseline: standard parametric fits. Advanced: a peaks-over-threshold GPD tail spliced to the
# empirical body, used to price excess layers; plus Bühlmann–Straub credibility for sparse segments.

# %%
import matplotlib.pyplot as plt
import numpy as np
from _common import CFG

from specialty_claims_lab.eda import hill_estimator
from specialty_claims_lab.severity import SplicedSeverity, buhlmann_straub, fit_candidates
from specialty_claims_lab.synthetic import generate_portfolio

p = generate_portfolio(CFG)
c = p.claims[(p.claims["status"] == "closed") & (p.claims["incurred_to_date"] > 0)]
x = (c["incurred_to_date"] / c["line_share"]).to_numpy()
print(fit_candidates(x)[["family", "aic", "ks", "mean"]])

# %% [markdown]
# ## Hill plot: threshold sensitivity of the tail index

# %%
ks = np.arange(20, min(600, len(x) // 2), 10)
plt.plot(ks, hill_estimator(x, ks))
plt.xlabel("k (top order statistics)")
plt.ylabel("Hill alpha")
plt.title("Hill plot")
plt.show()

# %% [markdown]
# ## Layer pricing: empirical vs spliced GPD
# The empirical estimate of high layers is zero or erratic when few claims reach them; the GPD tail
# extrapolates smoothly.

# %%
sp = SplicedSeverity(x, threshold_quantile=0.9)
print(f"threshold={sp.u:,.0f}  xi={sp.gpd.xi:.3f}  VaR99.5={sp.gpd.tail_quantile(0.995):,.0f}")
for att, lim in [(1e6, 4e6), (5e6, 5e6), (10e6, 15e6), (25e6, 25e6)]:
    emp = np.mean(np.minimum(np.maximum(x - att, 0), lim))
    print(f"{lim / 1e6:>4.0f}m xs {att / 1e6:>4.0f}m  empirical={emp:>10,.0f}  spliced={sp.layer_expected(att, lim):>10,.0f}"
          f"  claims>att={(x > att).sum()}")

# %% [markdown]
# ## Credibility: coverholder loss ratios

# %%
pol = p.policies[p.policies["placement_type"] == "delegated_authority"]
inc = p.claims.groupby("policy_id")["incurred_to_date"].sum()
df = (pol.assign(incurred=pol["policy_id"].map(inc).fillna(0))
      .groupby(["coverholder_id", "uw_year"]).agg(gwp=("gross_premium", "sum"), inc=("incurred", "sum")).reset_index())
df["lr"] = df["inc"] / df["gwp"]
bs = buhlmann_straub(df, "coverholder_id", "lr", "gwp", "uw_year")
print(bs[["coverholder_id", "observed", "Z", "credibility_estimate"]].round(3).head(10).to_string(index=False))
