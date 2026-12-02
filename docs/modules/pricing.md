# Risk differentiation: frequency–severity (`pricing`)

**Business problem.** Identify which observable characteristics explain claim frequency and
severity, to inform technical pricing, underwriting referral rules and portfolio steering on
heterogeneous risks.

**Mathematical formulation.** *Nᵢ ~ Poisson(eᵢ exp(xᵢᵀβ))* with log-exposure offset. Average
severity *~ Gamma(μᵢ, φ)* with log link and claim-count weights. Pure premium = *λ̂ᵢ μ̂ᵢ*. The
alternative is gradient boosting with Poisson deviance. Comparison uses Poisson deviance,
normalised Gini (ordered Lorenz) and A/E on an **out-of-time** holdout (later underwriting years).

**Modelling assumptions.** Exposure is policy-years. Severity is modelled at 100% and capped
(default £5m), with the excess handled by `severity`. Claim counts for recent years are not
fully developed (IBNR). This affects all models equally but biases A/E.

**Implementation.** `build_policy_frame`, `one_way_relativities`, `fit_frequency_glm`,
`fit_severity_glm` (statsmodels formulas), `GBMFrequency` (scikit-learn HGB with native
categoricals).

**Validation.** Snapshot holdout: flat Gini ≈ 0, GLM ≈ 0.58, GBM ≈ 0.57. The GLM has the best
deviance. In this simulator the true structure is multiplicative, so the GLM is
well-specified. That is a useful reminder that ML does not automatically win.

**Operational integration.** GLM relativities can be reviewed factor by factor by underwriters and
pricing committees, and used as rating-tool inputs. The GBM serves as a challenger, as a detector
of interactions, and for monitoring.

**Limitations.** Specialty segments are tiny, so heavy regularisation or credibility is required.
Real data has selection effects (declined risks are unobserved), changing wordings and market
cycle effects on premium.

**Commercial value.** Better risk selection and price adequacy. A transparent link from claims
experience to underwriting decisions.
