# LLM-powered decision support (`llm`)

**Business problem.** Handlers spend significant time reading files to establish status, coverage
points and next steps. An LLM can draft a structured brief, but it must stay grounded, avoid
making decisions, and remain auditable.

**Formulation / design.** Retrieval-grounded generation into a strict JSON schema (`ClaimBrief`),
followed by deterministic guardrails:

1. Schema validity (pydantic, `extra="forbid"`).
2. Citation grounding: cited clause ids must have been retrieved.
3. Numeric grounding: every monetary amount must appear in the case file.
4. No determinations: blocks language such as "coverage is declined".
5. `requires_human_review` must be true.

PII is redacted before prompting. Prompts are versioned (`PROMPT_VERSION`).

**Modelling assumptions.** The brief is advisory. Coverage, liability and payment decisions remain
with authorised staff. The guardrails are a minimum, not a full control framework (register A4).

**Implementation.**
* `LLMClient` protocol (`generate(LLMRequest) -> LLMResponse`).
* `MockLLMClient`: deterministic and rule-based. **Not a language model.** It lets CI and tests
  run offline, and can inject faults to test the guardrails.
* `AnthropicClient` (extra `[llm]`): JSON-schema structured output, refusal handling, and
  server-side refusal fallback opted in by default (`fallbacks=None` disables it). The default
  model is configurable.
* `ClaimBriefPipeline` and `GuardrailReport`.

**Validation.** Tests check that the mock passes all guardrails, and that a mock with injected
faults (a fabricated clause, an invented amount, a coverage determination) fails each relevant
check. For a real model, run the `llm_briefs` experiment with `backend: anthropic` on synthetic
data, then extend it with human-rated faithfulness and usefulness samples.

**Operational integration.** Generate the brief on file open or on a material change, show the
guardrail status alongside it, log the prompt version, model, inputs hash and output, and collect
handler feedback.

**Limitations.** Mock results say nothing about real model quality. Numeric grounding checks
presence, not correctness of attribution. Retrieval quality caps citation quality.

**Data governance.** Send only synthetic, or approved and appropriately redacted, data to any
external provider. Follow your organisation's AI and data policies.

**Commercial value.** Faster file review and more consistent handovers, with control mechanisms
that make LLM use reviewable.
