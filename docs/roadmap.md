# Roadmap

Phase 1 (this release) delivers the shared architecture and a working baseline, plus at least one
stronger alternative, for every module. Later phases deepen one module at a time, each reviewed
separately.

| Phase | Theme | Candidate work |
|---|---|---|
| 2 | Reserving depth | Per-line triangles; tail factors; bootstrap ODP and stochastic BF; inflation adjustment; IBNR count×severity; individual models with censoring-aware (survival) targets; reserve-range reporting |
| 3 | Bayesian & credibility | PyMC hierarchical frequency–severity by line × coverholder; Bayesian chain ladder; posterior predictive checks |
| 4 | Causal | Heterogeneous effects (EconML DR-learner, causal forests); sensitivity analysis (E-values, Rosenbaum bounds); difference-in-differences for process changes; uplift-based intervention targeting |
| 5 | Documents & LLM | PDF/OCR ingestion; dense retrieval + re-ranking; LLM extraction benchmarked against regex; human-rated faithfulness eval set; prompt/version registry; cost & latency tracking |
| 6 | Operations | Queueing simulation for capacity planning; handler-effect estimation feeding the allocation cost model; bordereau data-quality scoring; reopen modelling |
| 7 | Generator realism | FX & inflation, reopenings, ALAE, inter-line dependence beyond cat events, claims-made triggers, multi-currency |
| 8 | Productionisation | Model cards, drift monitoring, feature store contracts, scheduled pipelines (e.g. Dagster/Prefect), access controls for any non-synthetic data |
