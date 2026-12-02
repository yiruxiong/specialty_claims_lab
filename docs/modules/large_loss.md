# FNOL large-loss triage (`large_loss`)

**Business problem.** Identify at first notification which claims will become large, so they can
be routed to senior handlers, reserved adequately, and notified early to reinsurers and
management.

**Mathematical formulation.** Estimate *P(U ≥ T | F^FNOL)* with *U* the developed 100% amount and
*T* = £1m. Labels come from claims reported at least 3 years before valuation (mature), using
the latest incurred as the label. Metrics: ROC-AUC, PR-AUC (the base rate is about 5%), precision
in the top 5%, and Brier score.

**Modelling assumptions.** Only FNOL-time information is used. The litigated flag stands in for
"litigation indicated at FNOL", which is optimistic. Mature incurred is an imperfect proxy for
ultimate.

**Implementation.** `build_triage_frame`, `rule_baseline`, and `LargeLossTriage` (logistic or GBM,
optional TF-IDF / SVD features from the FNOL note).

**Validation.** Snapshot: the reserve-threshold rule reaches AUC 0.87 and PR-AUC 0.52. The best
model (GBM, structured features) reaches AUC 0.91 and PR-AUC 0.56. Text adds little here because
the templated FNOL text carries little severity signal beyond the structured fields. This is
reported honestly rather than tuned away.

**Operational integration.** Score every FNOL. Above a threshold, refer to a senior handler or
large-loss unit. Monitor calibration and alert volumes monthly. Thresholds should be set from
handler capacity (see `optimisation`).

**Limitations.** Label leakage risk if features are updated after FNOL. Under-representation of
late-developing liability claims. The threshold depends on currency and layer.

**Commercial value.** Earlier intervention on the claims that drive results. Reserve stability.
Prompter reinsurance notifications.
