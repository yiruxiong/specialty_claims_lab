# %% [markdown]
# # 01 · Synthetic specialty portfolio & exploratory analysis
#
# **Synthetic data only.** We generate a multi-line specialty/commercial book, check its data contracts,
# and look at the features that make specialty claims analytics distinctive: mix, layering and shares,
# heavy tails, slow reporting.

# %%
import matplotlib.pyplot as plt
import numpy as np
from _common import CFG

from specialty_claims_lab.data import ClaimsWarehouse, validate_portfolio
from specialty_claims_lab.eda import heavy_tail_summary, mean_excess, portfolio_summary, reporting_lag_summary
from specialty_claims_lab.synthetic import generate_portfolio

p = generate_portfolio(CFG)
reports = validate_portfolio(p.tables(), raise_on_error=False)
print({k: r.ok for k, r in reports.items()})

# %% [markdown]
# ## Portfolio by line
# Note the differences in average line share (subscription business), excess share, frequency,
# severity and the proportion still open (long tail).

# %%
summary = portfolio_summary(p.policies, p.claims)
print(summary[["line", "policies", "gwp", "avg_share", "pct_excess", "claims", "freq_per_100", "avg_severity",
               "incurred_lr", "pct_open", "pct_litigated"]].round(3).to_string(index=False))

# %% [markdown]
# ## Heavy tails
# A few claims dominate. The mean excess function rises with the threshold, which indicates a
# Pareto-type tail.

# %%
x = (p.claims["incurred_to_date"] / p.claims["line_share"]).to_numpy()
x = x[x > 0]
print(heavy_tail_summary(x))
me = mean_excess(x)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].loglog(np.sort(x)[::-1], np.arange(1, len(x) + 1) / len(x), ".", ms=2)
ax[0].set(title="Empirical survival (log-log)", xlabel="incurred 100% (GBP)", ylabel="P(X > x)")
ax[1].plot(me["threshold"], me["mean_excess"], "o-")
ax[1].set(title="Mean excess function", xlabel="threshold", ylabel="e(u)")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Reporting lags and an SQL view (DuckDB)

# %%
print(reporting_lag_summary(p.claims).round(0).to_string(index=False))
wh = ClaimsWarehouse.from_frames(p.tables())
print(wh.sql("""
    SELECT placement_type, count(*) AS claims, round(avg(incurred_to_date)) AS avg_incurred,
           round(100 * avg(CASE WHEN litigated THEN 1 ELSE 0 END), 1) AS pct_litigated
    FROM claims GROUP BY 1 ORDER BY 2 DESC
"""))
