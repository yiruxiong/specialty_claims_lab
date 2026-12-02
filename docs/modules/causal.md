# Causal inference for claims interventions (`causal`)

**Business problem.** Do interventions such as early specialist counsel, panel suppliers or
senior handler assignment actually reduce claim cost? Observational comparisons are confounded:
the hard claims get the intervention.

**Mathematical formulation.** Potential outcomes *Y(1), Y(0)* (log ultimate). ATE = *E[Y(1) −
Y(0)]*. Identification needs unconfoundedness, overlap and SUTVA. Estimators: naive difference;
OLS adjustment (HC1 SE); Hájek IPW with clipping; cross-fitted AIPW,
*ψ = μ̂₁ − μ̂₀ + D(Y−μ̂₁)/ê − (1−D)(Y−μ̂₀)/(1−ê)*, with influence-function SE. Balance is checked
via standardised mean differences.

**Modelling assumptions.** The simulated intervention is fictional (register S11). Confounders
observed at decision time: initial reserve, handler experience, coverage issue, excess flag,
limit × share, line. The outcome uses the simulated developed ultimate (`outcome="truth"`).
Using closed claims only (`outcome="incurred"`) introduces selection on settlement time.

**Implementation.** `build_counsel_frame`, `naive_difference`, `regression_adjustment`, `ipw`,
`aipw(learner="linear"|"gbm")`, `balance_table`, `true_ate`.

**Validation.** On simulated data with a known effect, the adjusted estimators recover it within
4 SE and the naive estimator is badly biased (tested). Snapshot (n ≈ 1,700 litigated claims,
true ATE −0.23): naive +0.90, regression −0.26, IPW −0.17 (SE 0.13), AIPW −0.25. All adjusted
estimators' 95% CIs cover the truth. IPW is the noisiest because overlap is weak: the initial
reserve SMD is above 1.

**Operational integration.** Evaluate interventions before scaling them. Design A/B or stepped
rollouts where possible. Report effect sizes with intervals, not point estimates.

**Limitations.** Unmeasured confounding (handler judgement, claimant behaviour) is likely in
practice. Sensitivity analysis (e.g. E-values) and instrumental or difference-in-differences
designs are on the roadmap. Effects are on the log scale and need converting for £ impact.

**Commercial value.** Prevents investment in interventions that only look effective because
of case mix, and quantifies those that work.
