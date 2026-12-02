r"""LLM-assisted claim briefs with retrieval grounding and guardrails.

Pipeline: (1) assemble the case file (structured fields, notes, clauses retrieved for the
policy); (2) redact PII; (3) generate JSON against the :class:`ClaimBrief` schema; (4) validate;
(5) apply guardrails:

* **schema** - output parses and validates;
* **citation grounding** - every cited clause id was in the retrieved extract;
* **numeric grounding** - every monetary amount in the output appears in the case file;
* **no determinations** - no language that makes a coverage/liability decision;
* **human in the loop** - ``requires_human_review`` must be true.

Failures are reported, not silently fixed: the brief is withheld, or shown with warnings,
according to operational policy.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

import pandas as pd
from pydantic import ValidationError

from specialty_claims_lab.documents.extraction import MONEY, extract_claim_facts
from specialty_claims_lab.documents.retrieval import ClauseRetriever
from specialty_claims_lab.domain.lines import get_line
from specialty_claims_lab.llm.base import LLMClient, LLMRequest
from specialty_claims_lab.llm.prompts import PROMPT_VERSION, SYSTEM_PROMPT, USER_TEMPLATE
from specialty_claims_lab.llm.schemas import ClaimBrief

PII_PATTERNS = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "[EMAIL]"),
    (re.compile(r"\+?\d[\d\s-]{8,}\d"), "[PHONE]"),
    (re.compile(r"\b[A-Z]{1,2}\d[A-Z\d]?\s*\d[A-Z]{2}\b"), "[POSTCODE]"),
]
DETERMINATION = re.compile(
    r"\b(coverage is (declined|denied|confirmed)|claim is (declined|denied|covered)|"
    r"we (will|shall) (pay|decline|deny)|not covered)\b",
    re.I,
)


def redact(text: str) -> str:
    for pat, repl in PII_PATTERNS:
        text = pat.sub(repl, text)
    return text


@dataclass
class GuardrailReport:
    claim_id: str
    schema_valid: bool
    citations_grounded: bool = True
    amounts_grounded: bool = True
    no_determinations: bool = True
    human_review_flag: bool = True
    refused: bool = False
    issues: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(
            [
                self.schema_valid,
                self.citations_grounded,
                self.amounts_grounded,
                self.no_determinations,
                self.human_review_flag,
                not self.refused,
            ]
        )


class ClaimBriefPipeline:
    def __init__(
        self,
        llm: LLMClient,
        claims: pd.DataFrame,
        notes: pd.DataFrame,
        clauses: pd.DataFrame,
        policy_clauses: pd.DataFrame,
        k_clauses: int = 3,
    ):
        self.llm = llm
        self.claims = claims.set_index("claim_id")
        self.notes = notes
        self.retriever = ClauseRetriever(clauses)
        self.policy_clauses = policy_clauses.groupby("policy_id")["clause_id"].apply(list)
        self.k = k_clauses

    def build_context(self, claim_id: str) -> dict[str, Any]:
        c = self.claims.loc[claim_id]
        n = self.notes[self.notes["claim_id"] == claim_id].sort_values("note_date")
        note_text = "\n".join(
            f"- {d.date()}: {redact(t)}" for d, t in zip(n["note_date"], n["text"], strict=True)
        )
        allowed = self.policy_clauses.get(c["policy_id"], None)
        query = " ".join(n["text"].tolist()) or str(c["line"])
        hits = self.retriever.search(query, self.k, allowed)
        facts = extract_claim_facts(n).iloc[0].to_dict() if len(n) else {}
        structured = {
            "claim_id": claim_id,
            "line": c["line"],
            "line_name": get_line(c["line"]).name,
            "region": c["region"],
            "placement_type": c["placement_type"],
            "report_date": str(c["report_date"].date()),
            "status": c["status"],
            "line_share": float(c["line_share"]),
            "limit": float(c["limit"]),
            "attachment": float(c["attachment"]),
            "deductible": float(c["deductible"]),
            "incurred_to_date": float(c["incurred_to_date"]),
            "paid_to_date": float(c["paid_to_date"]),
            "case_reserve": float(c["case_reserve"]),
            "litigated": bool(c["litigated"]),
        }
        return {
            "structured": structured,
            "notes_text": note_text,
            "clauses": hits[["clause_id", "title", "text"]].to_dict("records"),
            "facts": facts,
        }

    def _request(self, ctx: dict[str, Any]) -> LLMRequest:
        clauses_txt = "\n".join(f"[{c['clause_id']}] {c['title']}: {c['text']}" for c in ctx["clauses"])
        user = USER_TEMPLATE.format(
            claim_id=ctx["structured"]["claim_id"],
            structured=json.dumps(ctx["structured"], indent=1),
            notes=ctx["notes_text"],
            clauses=clauses_txt,
        )
        return LLMRequest(
            system=SYSTEM_PROMPT,
            user=user,
            json_schema=ClaimBrief.model_json_schema(),
            metadata={"context": ctx, "prompt_version": PROMPT_VERSION},
        )

    def run(self, claim_id: str) -> tuple[ClaimBrief | None, GuardrailReport]:
        ctx = self.build_context(claim_id)
        req = self._request(ctx)
        resp = self.llm.generate(req)
        if resp.refused:
            return None, GuardrailReport(claim_id, schema_valid=False, refused=True, issues=["model refused"])
        try:
            brief = ClaimBrief.model_validate_json(resp.text)
        except ValidationError as e:
            return None, GuardrailReport(
                claim_id, schema_valid=False, issues=[f"schema: {e.error_count()} errors"]
            )
        return brief, self.check(brief, ctx, req.user)

    @staticmethod
    def check(brief: ClaimBrief, ctx: dict[str, Any], source_text: str) -> GuardrailReport:
        rep = GuardrailReport(brief.claim_id, schema_valid=True)
        allowed = {c["clause_id"] for c in ctx["clauses"]}
        bad = [c for c in brief.cited_clause_ids if c not in allowed]
        if bad:
            rep.citations_grounded = False
            rep.issues.append(f"ungrounded citations {bad}")
        source_amounts = {round(float(a.replace(",", ""))) for a in MONEY.findall(source_text)}
        struct = ctx["structured"]
        source_amounts |= {round(float(v)) for v in struct.values() if isinstance(v, float)}
        out_text = " ".join(
            [
                brief.summary,
                brief.reserve_commentary,
                *brief.coverage_considerations,
                *brief.recommended_next_steps,
                *[f.fact for f in brief.key_facts],
            ]
        )
        out_amounts = {round(float(a.replace(",", ""))) for a in MONEY.findall(out_text)}
        ungrounded = out_amounts - source_amounts
        if ungrounded:
            rep.amounts_grounded = False
            rep.issues.append(f"ungrounded amounts {sorted(ungrounded)}")
        if DETERMINATION.search(out_text):
            rep.no_determinations = False
            rep.issues.append("contains a coverage/liability determination")
        if not brief.requires_human_review:
            rep.human_review_flag = False
            rep.issues.append("requires_human_review must be true")
        return rep
