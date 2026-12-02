# Reserving: aggregate and individual (`reserving`)

**Business problem.** Estimate outstanding liabilities by origin year, with uncertainty, and
understand claim-level development so reserving connects to claims handling.

**Mathematical formulation.**
* Chain ladder: *f̂ⱼ = ΣCᵢ,ⱼ₊₁ / ΣCᵢ,ⱼ*, *Ûᵢ = Cᵢ,ₖ Πf̂*.
* Mack standard error (process plus parameter, with cross-origin covariance in the total).
* BF: *Ûᵢ = Cᵢ,ₖ + (1 − 1/Fₖ) Pᵢ ELR*. Cape Cod estimates the ELR from the data.
* Individual: predict the *h*-year-ahead development ratio *(I(t+h)+c)/(I(t)+c)* with
  Poisson-deviance gradient boosting, weighted by *I(t)+c* (balance property). Train on stacked
  snapshots before *V−h*, and backtest out of time.

**Modelling assumptions.** Origin = accident year, and development is evaluated at year ends.
Accident years after the last underwriting year are run-off with partial exposure and are
excluded. Earned premium is computed pro rata by days. Individual reserving covers reported
claims only (IBNER). IBNR counts are left to the aggregate methods.

**Implementation.** `build_triangle` (Polars as-of join of claim histories onto evaluation
dates), `earned_premium_by_year`, `chain_ladder`, `mack_chain_ladder`, `bornhuetter_ferguson`,
`cape_cod`, `snapshot_frame`, `training_frame`, `factor_baseline`, `IndividualReserver`.

**Validation.** Chain ladder and Mack are exact on a deterministic triangle (zero SE), and the
latest diagonal reconciles to claim-level incurred (tested). Snapshot:
* Incurred chain ladder, BF and Cape Cod come within about 1.0–1.3% of the true total ultimate.
* The paid chain ladder comes in at −6%.
* The *reserve* itself is over-stated: true reserve about £4.4m versus about £10m for chain
  ladder. Case reserves on recent years are redundant (default reserves on claims that close
  nil), and incurred methods cannot see that. This is a realistic failure mode and a motivation
  for claim-level models.
* The out-of-time individual backtest cuts claim-level log-RMSE from about 3.7 (case reserves,
  factor method) to about 2.4, with aggregate error around +2%.

**Operational integration.** Aggregate methods for quarterly reserving with ranges. Individual
predictions to flag claims whose case reserves look inadequate or redundant (handler review
lists) and to explain movements.

**Limitations.** Single triangle mixing lines (per-line triangles are supported via `line=`). No
tail factor fitting, inflation adjustment or bootstrap ODP yet (roadmap). The individual model is
limited to the *h*-year horizon.

**Commercial value.** Earlier detection of reserve deterioration and redundancy. A credible bridge
between actuarial reserving and claims-handling actions.
