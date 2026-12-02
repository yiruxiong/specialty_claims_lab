# Bayesian partial pooling (`bayes`)

**Business problem.** Segments such as coverholders, niche lines and territories have little data.
Their raw averages are too noisy, and ignoring them entirely discards signal.

**Mathematical formulation.** *log Yᵢⱼ ~ N(μⱼ, σ²)*, *μⱼ ~ N(μ₀, τ²)*.
* Empirical Bayes: *μ̂ⱼ = Zⱼ ȳⱼ + (1−Zⱼ) μ̂₀*, with *Zⱼ = nⱼ/(nⱼ + σ²/τ²)* and method-of-moments σ², τ².
* Full Bayes (PyMC): weakly-informative priors on μ₀, τ, σ, a non-centred parameterisation, and
  posterior draws for every segment.

**Modelling assumptions.** Lognormal within-segment severity and exchangeable segments.

**Implementation.** `empirical_bayes_lognormal` (core); `fit_pymc_hierarchical_severity` (extra
`[bayes]`, test skipped if PyMC is not installed).

**Validation.** Tests check that estimates shrink towards the collective and that Z lies in
[0, 1]. The PyMC model is smoke-tested when available. Extend with posterior predictive checks.

**Operational integration.** Credibility-weighted segment relativities and coverholder severity
benchmarks, with uncertainty intervals for referral decisions.

**Limitations.** Exchangeability may fail for structurally different segments. Add segment-level
covariates (hierarchical regression).

**Commercial value.** Stable, defensible segment estimates that are explicit about how little data
supports them.
