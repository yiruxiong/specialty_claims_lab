# Module documentation

Each page follows the same structure: **business problem · mathematical formulation · modelling
assumptions · implementation · validation · operational integration · limitations · commercial value**.
Headline numbers are in [../results_snapshot.md](../results_snapshot.md). They describe the
*synthetic* portfolio only.

| Module | Page | Baseline → advanced |
|---|---|---|
| Synthetic data | [synthetic.md](synthetic.md) | n/a: generative model with ground truth |
| Exploratory analysis | [eda.md](eda.md) | summaries → heavy-tail diagnostics |
| Severity & layers | [severity.md](severity.md) | standard families → spliced GPD, Bühlmann–Straub |
| Pricing / risk differentiation | [pricing.md](pricing.md) | flat / one-way → Poisson–Gamma GLM → GBM |
| Large-loss triage | [large_loss.md](large_loss.md) | reserve rule → logistic → GBM (+ text) |
| Settlement survival | [survival.md](survival.md) | naive closed-only → Kaplan–Meier → Cox PH |
| Reserving | [reserving.md](reserving.md) | chain ladder → BF / Cape Cod / Mack → individual GBM |
| Causal inference | [causal.md](causal.md) | naive → regression → IPW → cross-fitted AIPW |
| Decision optimisation | [optimisation.md](optimisation.md) | random/greedy → MILP; no RI → cost-of-capital retention |
| Operational analytics | [operations.md](operations.md) | raw KPIs/loss ratios → funnel-limit oversight |
| Document intelligence | [documents.md](documents.md) | regex/keywords → TF-IDF classifier; TF-IDF retrieval |
| LLM decision support | [llm.md](llm.md) | offline mock → any LLM via adapter, with guardrails |
| Bayesian pooling | [bayes.md](bayes.md) | empirical Bayes → PyMC hierarchical |
