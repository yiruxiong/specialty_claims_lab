# Synthetic portfolio generator (`synthetic`)

**Business problem.** Claims analytics research needs data with the awkward features of specialty
business: rare, very large losses; layered and shared participations; slow reporting; reserve
drift; litigation; free text. It also needs a known truth, so methods can be judged objectively.
Real data is confidential and provides no truth.

**Mathematical formulation.** For policy *i* (line ℓ, size *sᵢ*, latent quality *qᵢ*, coverholder
quality *cᵢ*): ground-up claim count *Nᵢ ~ Poisson(λℓ sᵢ^0.6 qᵢ r_region e^{cᵢ})*. Severity is
*X = sᵢ^0.25 · Z*, where *Z* is lognormal(μℓ, σℓ), and with probability *pℓ* is instead a Pareto(αℓ)
draw above the body's 99th percentile. Catastrophe events add correlated losses. Layer loss is
*min((X−a)⁺, L)*, our share is *s·min(...)*, and premium = priced EL / target LR × cycle ×
noise. Reporting delay, settlement delay and case-reserve error follow lognormal processes
(full specification in the module docstring and [assumptions register](../assumptions_register.md)).

**Modelling assumptions.** See register items S1–S17. In particular, every parameter is illustrative.

**Implementation.** `generate_portfolio(SyntheticConfig)` returns a `SyntheticPortfolio`
(policies, claims, transactions, notes, claims_truth, handlers, coverholders, clauses,
policy_clauses). Layer expected losses for pricing use `EmpiricalLEV`, which is exact on a
100k-draw reference sample and handles scale transforms. Generation takes about 4 seconds for
40k policies.

**Validation.** Tests check that contracts hold, that output is reproducible for a given seed,
that nothing after the valuation date leaks into observable tables, that closed claims settle at
the true ultimate, that layer and share bounds hold, and that treatment occurs only where it is
defined.

**Operational integration.** The schemas match what a claims data mart would provide: policy
participation, claim header, financial snapshots, notes and wording. To move to real data, map
extracts to the same contracts and drop the truth-based checks.

**Limitations.** No FX or inflation, no reopenings, no ALAE split. Claims-made is simplified.
Dependence between lines exists only through cat events. Notes are templated and much cleaner
than real adjuster prose.

**Commercial value.** A safe sandbox: methods can be developed, compared and demonstrated without
touching confidential data. The known truth makes method selection evidence-based.
