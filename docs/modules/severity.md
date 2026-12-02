# Severity, tails, layers & credibility (`severity`, `domain.layers`)

**Business problem.** Excess-layer pricing, large-loss loads, reinsurance and capital all depend on
the severity tail, where data is thinnest.

**Mathematical formulation.**
* Baseline: MLE fits (lognormal, gamma, Weibull, Lomax) ranked by AIC/BIC and KS.
* Peaks-over-threshold: exceedances over *u* are approximately GPD(ξ, β). Tail quantile
  *VaR_p = u + β/ξ[((1−p)/ζᵤ)^{−ξ} − 1]* and *TVaR_p = (VaR_p + β − ξu)/(1−ξ)*.
* Spliced model: empirical body plus GPD tail. Its LEV is in closed form, so layer expected loss
  is *E[Y] = LEV(a+L) − LEV(a)*.
* ILF(L) = LEV(L) / LEV(basic limit).
* Bühlmann–Straub: *Ẑᵢ = wᵢ/(wᵢ + σ²/τ²)*, giving estimate *Ẑᵢ X̄ᵢ + (1−Ẑᵢ) μ̂*.

**Modelling assumptions.** Exceedances are i.i.d. and the threshold sits in the asymptotic regime.
Severities are deflated to a common basis (no trend in the synthetic data). Credibility assumes
independence across groups and periods.

**Implementation.** `fit_candidates`, `fit_gpd_tail`, `SplicedSeverity` (`cdf`, `rvs`, `lev`,
`layer_expected`), `buhlmann_straub`, `EmpiricalLEV`, `increased_limit_factors`.

**Validation.** On simulated Pareto data the GPD fit recovers ξ within 0.08, and spliced layer
expected losses fall within 8% of the empirical values (tested). Snapshot: Lomax ranks best by
AIC, with ξ ≈ 0.76, which implies a very heavy tail.

**Operational integration.** Produces large-loss and excess-layer loads for technical pricing, and
severity samplers for reinsurance simulation (`optimisation.reinsurance`). Threshold choice
should be reviewed with mean-excess plots each cycle.

**Limitations.** GPD estimates are unstable for small exceedance counts. Censoring of open claims
and policy limits is not modelled in the likelihood. Fitting to one line ignores external or
market data, which in practice is often blended in.

**Commercial value.** Defensible pricing of high layers, and an understanding of how far the tail
uncertainty extends before it is mistaken for signal.
