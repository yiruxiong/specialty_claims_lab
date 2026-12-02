# Decision optimisation (`optimisation`)

## Claim-to-handler allocation

**Business problem.** Route new claims to handlers with suitable expertise and capacity, to limit
leakage and delays.

**Formulation.** MILP: minimise *Σ κ_ch x_ch* subject to each claim being assigned once and
handler workload staying within spare capacity, with binary *x*. κ = complexity × e^{−experience/10}
plus an off-team penalty. Baselines: random within team (ignores capacity); greedy (most complex
claim first, cheapest feasible handler).

**Assumptions.** The leakage cost function is illustrative (register A3). On real data it should
be estimated, for example from causal analysis of handler experience on outcomes.

**Implementation / validation.** `allocation_cost_matrix`, `allocate_milp` (HiGHS),
`allocate_greedy`. Tests show the MILP is never worse than greedy and always respects capacity.
Snapshot: random 132 (with a capacity breach), greedy 62.4, MILP 60.3.

## Reinsurance retention

**Business problem.** Choose a per-risk XoL retention that balances expected reinsurance cost
against tail volatility and capital.

**Formulation.** Compound Poisson simulation using a spliced severity. Objective *J(R) = E[net] +
CoC × (TVaR₉₉(net) − E[net])*. Reinsurance priced as (1+θ)E[rec] + λ sd[rec] (register A2).

**Implementation / validation.** `simulate_annual_losses`, `evaluate_retentions`, plus
`domain.reinsurance.apply_xol` (aggregate limit, reinstatements). Tests confirm that reinsurance
lowers the tail and raises the mean cost. Snapshot (ENG/MHL/CON): optimum at £4m, with the
objective falling from about £35m gross to about £26m.

**Operational integration.** Allocation can run as a daily batch or on demand at FNOL alongside
triage scores. The retention analysis supports annual reinsurance purchasing discussions as one
input among many.

**Limitations.** Per-risk only, with no event or aggregate covers and no counterparty credit risk.
Real reinsurance pricing reflects market conditions, not this formula.

**Commercial value.** Consistent, auditable allocation decisions. A quantitative frame for the
reinsurance cost/volatility trade-off.
