"""Deterministic offline backend.

Produces a schema-valid :class:`ClaimBrief` from the structured context in ``request.metadata``
using simple rules. It is *not* a language model. It exists so the pipeline, guardrails,
evaluation harness and tests run reproducibly in CI with no network access or API key.
"""

from __future__ import annotations

import json

from specialty_claims_lab.llm.base import LLMRequest, LLMResponse


class MockLLMClient:
    name = "mock"

    def __init__(self, inject_hallucination: bool = False):
        self.inject_hallucination = inject_hallucination  # for testing guardrails

    def generate(self, request: LLMRequest) -> LLMResponse:
        ctx = request.metadata.get("context", {})
        facts = ctx.get("facts", {})
        clauses = ctx.get("clauses", [])
        s = ctx.get("structured", {})
        lit = (
            "active"
            if facts.get("txt_litigation")
            else ("unclear" if s.get("litigated") else "none_indicated")
        )
        cited = [c["clause_id"] for c in clauses[:2]] if facts.get("txt_coverage_reservation") else []
        if self.inject_hallucination:
            cited = [*cited, "XXX-999"]
        cover = [f"Review applicability of {c} to the notified circumstances." for c in cited]
        amount = s.get("incurred_to_date", 0.0)
        summary = (
            f"{s.get('line_name', 'Specialty')} claim notified {s.get('report_date', 'n/k')} "
            f"({s.get('region', 'n/k')}). Status {s.get('status', 'n/k')}; incurred to date GBP {amount:,.0f}."
        )
        if self.inject_hallucination:
            summary += " Coverage is declined. Settlement expected at GBP 9,999,999."
        complexity = "high" if (lit == "active" or amount > 1e6) else ("medium" if amount > 1e5 else "low")
        brief = {
            "claim_id": s.get("claim_id", "unknown"),
            "summary": summary,
            "key_facts": [
                {"fact": f"Line share {s.get('line_share', 0):.1%}", "source": "structured"},
                {
                    "fact": f"Litigation indicated in notes: {bool(facts.get('txt_litigation'))}",
                    "source": "notes",
                },
            ],
            "litigation_status": lit,
            "coverage_considerations": cover,
            "cited_clause_ids": cited,
            "reserve_commentary": f"Case reserve GBP {s.get('case_reserve', 0.0):,.0f}; review adequacy against developments.",
            "recommended_next_steps": ["Confirm coverage position with wording review."]
            if cited
            else ["Diary review in 30 days."],
            "complexity": complexity,
            "confidence": "medium",
            "requires_human_review": True,
        }
        return LLMResponse(text=json.dumps(brief), model="mock-rules-v1")
