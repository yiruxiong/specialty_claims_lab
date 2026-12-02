# Operational analytics & delegated-authority oversight (`operations`)

**Business problem.** Monitor claims operations (inventory, cycle times, workload) and oversee
delegated authority coverholders, separating genuine outliers from noise.

**Mathematical formulation.** Funnel limits: a coverholder with expected count *E* (line-mix
adjusted) is flagged if the observed *O* falls outside the Poisson quantiles
*[q_{α/2}(E), q_{1−α/2}(E)]*. Little's law *L = λW* is used as a stationarity and consistency check.

**Modelling assumptions.** Expected counts use the portfolio delegated-authority frequency by line.
Exposure is policy counts; premium-based exposure is a simple extension.

**Implementation.** DuckDB SQL over the canonical tables: `inventory_over_time`,
`cycle_time_by_line`, `handler_workload`, `littles_law_check`, `coverholder_monitoring`.

**Validation.** The hidden coverholder quality gives a ground truth. Snapshot: rank correlation
with the truth is 0.78 for the A/E frequency, against 0.50 for the raw incurred loss ratio. All 4
"high" flags are among the 5 worst true-quality coverholders. Little's law shows λW > L when
closed-only durations are used in a growing book, illustrating bias in naive cycle-time KPIs.

**Operational integration.** Monthly MI packs; the coverholder flags feed audit planning and
binder renewal discussions; the SQL is portable to a warehouse.

**Limitations.** Frequency only. Severity and loss-ratio funnels need heavy-tail-aware limits.
No bordereau completeness or timeliness data quality checks beyond notification lag.

**Commercial value.** Focuses oversight effort on coverholders that are actually outliers, and
avoids penalising small binders for noise.
