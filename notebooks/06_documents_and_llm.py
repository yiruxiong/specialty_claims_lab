# %% [markdown]
# # 06 · Document intelligence and LLM claim briefs
#
# Runs fully offline with the deterministic `MockLLMClient`. To try a real model, install the `[llm]`
# extra, configure credentials, and swap in `AnthropicClient()` (any `LLMClient` works). Only send
# synthetic or approved data to external services.

# %%
from _common import CFG

from specialty_claims_lab.experiments.registry import document_intelligence
from specialty_claims_lab.llm import ClaimBriefPipeline, MockLLMClient
from specialty_claims_lab.synthetic import generate_portfolio

p = generate_portfolio(CFG)
m, t = document_intelligence(p, {"k": 3})
print(m)
print(t["extraction"].round(3), t["cause"].round(3), sep="\n")

# %% [markdown]
# ## A grounded, guard-railed claim brief

# %%
cid = p.claims.loc[p.claims["coverage_issue"] & p.claims["litigated"], "claim_id"].iloc[0]
pipe = ClaimBriefPipeline(MockLLMClient(), p.claims, p.notes, p.clauses, p.policy_clauses)
print(pipe.build_context(cid)["notes_text"])
brief, report = pipe.run(cid)
print(brief.model_dump_json(indent=2) if brief else None)
print(report)

# %% [markdown]
# ## Guardrails catch a faulty model

# %%
bad = ClaimBriefPipeline(MockLLMClient(inject_hallucination=True), p.claims, p.notes, p.clauses, p.policy_clauses)
print(bad.run(cid)[1].issues)
