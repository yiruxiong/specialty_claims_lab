"""Structured output contract for the claim brief. The LLM must return JSON matching this schema."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class KeyFact(BaseModel):
    model_config = ConfigDict(extra="forbid")
    fact: str
    source: Literal["structured", "notes", "wording"]


class ClaimBrief(BaseModel):
    """Decision-support brief for a claims handler. Advisory only - never a coverage decision."""

    model_config = ConfigDict(extra="forbid")
    claim_id: str
    summary: str = Field(..., description="2-4 sentence neutral summary of the claim.")
    key_facts: list[KeyFact]
    litigation_status: Literal["none_indicated", "threatened", "active", "unclear"]
    coverage_considerations: list[str] = Field(
        ..., description="Points to review; each must cite a clause id."
    )
    cited_clause_ids: list[str]
    reserve_commentary: str
    recommended_next_steps: list[str]
    complexity: Literal["low", "medium", "high"]
    confidence: Literal["low", "medium", "high"]
    requires_human_review: bool = True
