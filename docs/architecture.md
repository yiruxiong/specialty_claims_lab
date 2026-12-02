# Architecture

## Design goals

1. **Every module runs and can be tested on its own.** Each module depends only on `core`, `domain`,
   `data` contracts and (optionally) `evaluation`. Analytical modules never import each other,
   except `llm`, which uses `documents` for grounding.
2. **One source of truth for data shape.** All modules consume the canonical tables defined in
   `data/schemas.py` (rendered in [data_dictionary.md](data_dictionary.md)). Contracts are checked
   at the boundaries.
3. **Validation against known truth.** The simulator writes ground truth (true ultimates,
   unreported claims, potential outcomes, coverholder quality) to separate tables. Models never
   see it, but experiments use it to score them. Real data offers no such check, which is why it
   is worth having here.
4. **Baselines first.** Every experiment reports a simple, explainable method alongside the
   sophisticated one. A complex model must beat the baseline out of sample to earn its place.
5. **Reproducibility.** Seeds are explicit and configs are pydantic models. Each experiment run
   saves its resolved config, metrics, tables and package versions.
6. **Optional heavy dependencies.** PyMC, lifelines, EconML and vendor LLM SDKs sit in extras and
   are imported lazily. Core install and CI need none of them.

## Layering

```
                       ┌──────────────────────── experiments / cli ─────────────────────────┐
                       │  registry: one function per study; runner: config → data → outputs   │
                       └──────────────────────────────────────────────────────────────────────┘
 analytical modules:  eda  severity  pricing  large_loss  survival  reserving  causal
                      optimisation  operations  documents  llm(→documents)  bayes
                       ─────────────────────────────────────────────────────────────────────
 shared services:     evaluation (metrics)      data (schemas, Parquet, DuckDB warehouse)
                       ─────────────────────────────────────────────────────────────────────
 domain:              lines catalogue · layer/LEV maths · XoL reinsurance
 core:                config (pydantic+YAML) · logging · RNG · data contracts
 synthetic:           portfolio generator (policies, claims, development, notes, wordings, truth)
```

## Data flow

```
SyntheticConfig ──► generate_portfolio() ──► SyntheticPortfolio
                                              ├─ policies, claims, transactions, notes      (observable)
                                              ├─ handlers, coverholders, clauses, policy_clauses
                                              └─ claims_truth                               (validation only)
          │                                      │
          ├─► save_tables() → Parquet ──► ClaimsWarehouse (DuckDB SQL over Parquet)
          └─► experiments.run_experiment(cfg) ──► runs/<ts>_<name>/{config.yaml, metrics.json, tables/*.csv}
```

## Technology choices

| Concern | Choice | Rationale |
|---|---|---|
| Frames | pandas (modelling), **Polars** (as-of joins, triangle building) | Polars `join_asof` is fast and expressive for claim-history snapshots. |
| SQL / MI | **DuckDB** over Parquet | Lakehouse-style querying with no load step. Operational KPIs are written as SQL so they translate easily to a warehouse. |
| Statistics | SciPy, **statsmodels** (GLM, PHReg, OLS with robust SE) | Transparent, inference-ready baselines. |
| ML | scikit-learn (HistGradientBoosting, logistic, TF-IDF) | Strong, dependency-light defaults. Gradient-boosting libraries can be swapped in behind the same interfaces. |
| Optimisation | `scipy.optimize.milp` (HiGHS) | Exact MILP with no commercial solver. |
| Bayesian | **PyMC** (optional) | Hierarchical partial pooling. A closed-form empirical-Bayes baseline is in core. |
| LLM | provider-agnostic `LLMClient` protocol; offline mock; optional Anthropic adapter | Vendor independence, deterministic CI, swappable gateway. |
| Config | pydantic v2 + YAML | Typed, validated, serialisable. |
| Quality | ruff, mypy, pytest, GitHub Actions | Standard Python toolchain. |

## Extending the lab

* **New study:** write a function `(portfolio, params) -> (metrics, tables)` in
  `experiments/registry.py`, decorate it with `@register("name")`, add
  `configs/experiments/name.yaml` and a module doc. The parametrised test in
  `tests/test_experiments_cli.py` picks it up automatically.
* **New data source:** map it to the canonical schemas, then run `validate_portfolio`. Real
  data has no `claims_truth`, so replace truth-based validation with backtests (as in
  `reserving_individual`) or holdouts.
* **New LLM provider:** implement `LLMClient.generate`. Nothing else changes.
