# Exploratory analysis (`eda`)

**Business problem.** Before modelling a specialty book, an analyst must understand mix, data
quality, tail heaviness and reporting behaviour. In heavy-tailed portfolios a handful of claims
can dominate any statistic.

**Mathematical formulation.** Mean excess function *e(u) = E[X−u | X>u]*: increasing and linear
for Pareto-type tails (slope 1/(α−1)). Hill estimator *α̂ₖ = [k⁻¹ Σᵢ≤ₖ log X₍ₙ₋ᵢ₊₁₎ − log X₍ₙ₋ₖ₎]⁻¹*.
Concentration: share of total loss from the largest 1% and 5% of claims.

**Modelling assumptions.** The Hill estimator assumes i.i.d. regularly varying tails. Layer
capping and line mixing violate this, so treat its output as a diagnostic, not a parameter.

**Implementation.** `portfolio_summary`, `heavy_tail_summary`, `hill_estimator`, `mean_excess`,
`reporting_lag_summary`, `data_quality_report`.

**Validation.** On simulated Pareto data with α = 1.5, the Hill estimator recovers α within 0.1
(tested). In the snapshot, the top 1% of claims make up about 38% of incurred, and the 5% Hill α is
about 1.1, an infinite-variance regime that justifies the EVT methods in `severity`.

**Operational integration.** Run on each data refresh. The data-quality report feeds data
remediation, for example the share of "unknown" cause codes.

**Limitations.** These are univariate diagnostics. Incurred amounts on open claims are not
ultimate, so tail metrics on recent years are biased.

**Commercial value.** Prevents false conclusions from small or noisy segments, and shows where
the analysis should focus, such as tail-driven lines and data gaps.
