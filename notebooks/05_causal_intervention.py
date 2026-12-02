# %% [markdown]
# # 05 · Did early specialist counsel reduce cost? (causal inference)
#
# The intervention and its true effect are **fictional** (see the assumptions register, S11). Because we
# know the truth, we can see how confounding misleads the naive comparison and how adjustment fixes it.

# %%
from _common import CFG

from specialty_claims_lab.causal import aipw, balance_table, build_counsel_frame, ipw, naive_difference, propensity
from specialty_claims_lab.causal import regression_adjustment, true_ate
from specialty_claims_lab.synthetic import generate_portfolio

p = generate_portfolio(CFG.model_copy(update={"n_policies": CFG.n_policies * 3}))
df = build_counsel_frame(p.claims, p.handlers, p.claims_truth)
print(f"n={len(df)}, treated={df['D'].mean():.0%}, true ATE={true_ate(df):.3f}")

# %%
for est in (naive_difference(df), regression_adjustment(df), ipw(df), aipw(df), aipw(df, learner="gbm")):
    lo, hi = est.ci95
    print(f"{est.method:<12} {est.ate:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")

# %% [markdown]
# ## Diagnostics: covariate balance and overlap

# %%
import numpy as np  # noqa: E402

e = propensity(df)
w = np.where(df["D"] == 1, 1 / e, 1 / (1 - e))
bal = balance_table(df).merge(balance_table(df, weights=w), on="covariate", suffixes=("_raw", "_ipw"))
print(bal[["covariate", "smd_raw", "smd_ipw"]].round(2).to_string(index=False))
print("propensity range treated/control:", np.round([e[df.D == 1].min(), e[df.D == 0].max()], 3))
