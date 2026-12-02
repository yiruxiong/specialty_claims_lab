# Settlement duration (`survival`)

**Business problem.** Forecast how long open claims will take to settle, for payment patterns,
capacity planning, ULAE and recovery timing.

**Mathematical formulation.** Observed data *(min(T, C), δ)* with right-censoring at the
valuation date. Kaplan–Meier *Ŝ(t) = Π(1 − dⱼ/nⱼ)* with Greenwood variance and a log-log
confidence interval. Cox PH *h(t|x) = h₀(t) e^{xᵀβ}* with Efron ties.

**Modelling assumptions.** Censoring is independent of settlement time given covariates. Cox
assumes proportional hazards; check this with Schoenfeld residuals (lifelines extra).

**Implementation.** `build_settlement_frame`, `kaplan_meier`, `km_median`, `naive_closed_median`,
`fit_cox`.

**Validation.** On simulated exponential data with censoring, the KM median is within 4 days of
the truth and the naive median is biased short (tested). Snapshot: mean absolute error of
per-line medians is about 119 days for the naive estimate versus about 26 days for KM. For PI
(40% open) the naive median is 605 days against a true 888. Cox: litigated claims settle at
roughly a third of the hazard rate.

**Operational integration.** Per-line or per-segment survival curves give expected closure dates
for open inventory, feeding workforce plans and cash-flow models.

**Limitations.** No competing risks (nil closure versus payment). No time-varying covariates such
as litigation emerging later.

**Commercial value.** Avoids the systematic optimism of closed-claims-only analysis in long-tail
lines, so budgets and staffing plans rest on unbiased durations.
