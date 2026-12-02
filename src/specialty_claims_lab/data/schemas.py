"""Canonical table contracts. Every analytical module consumes these columns only."""

from __future__ import annotations

import pandas as pd

from specialty_claims_lab.core.contracts import Column as C
from specialty_claims_lab.core.contracts import TableSchema, ValidationReport, validate
from specialty_claims_lab.domain.lines import LINE_CATALOGUE

LINES = tuple(LINE_CATALOGUE)
PLACEMENTS = ("open_market", "delegated_authority", "broker_direct")

POLICIES = TableSchema(
    "policies",
    (
        C("policy_id", "str", unique=True, description="Policy (participation) identifier."),
        C("line", "category", allowed=LINES, description="Line of business code."),
        C("segment", "category", allowed=("London Market", "Regional")),
        C("region", "category"),
        C("currency", "category", description="Original currency; amounts are GBP-equivalent."),
        C("placement_type", "category", allowed=PLACEMENTS),
        C("coverholder_id", "str", nullable=True, description="Set for delegated authority business."),
        C("uw_year", "int", min=1990, max=2100),
        C("inception_date", "date"),
        C("expiry_date", "date"),
        C("basis", "category", allowed=("occurrence", "claims_made")),
        C("insured_revenue_m", "float", min=0),
        C("risk_grade", "int", min=1, max=5, description="Underwriter risk grade (1 best)."),
        C("prior_claims_3y", "int", min=0),
        C("is_excess", "bool"),
        C("attachment", "float", min=0, description="Excess point for excess layers; 0 for primary."),
        C("deductible", "float", min=0),
        C("limit", "float", min=0),
        C("line_share", "float", min=0, max=1, description="Our subscription share of the 100% risk."),
        C("is_lead", "bool"),
        C("bespoke_wording", "bool"),
        C("gross_premium", "float", min=0, description="Our share of gross written premium."),
    ),
    primary_key=("policy_id",),
    description="One row per policy participation (our line on a risk, or a binder certificate).",
)

CLAIMS = TableSchema(
    "claims",
    (
        C("claim_id", "str", unique=True),
        C("policy_id", "str"),
        C("line", "category", allowed=LINES),
        C("placement_type", "category", allowed=PLACEMENTS),
        C("uw_year", "int"),
        C("accident_year", "int"),
        C("loss_date", "date"),
        C("report_date", "date"),
        C("close_date", "date", nullable=True),
        C("status", "category", allowed=("open", "closed")),
        C("event_id", "str", nullable=True, description="Catastrophe event code if part of an accumulation."),
        C("cause_coded", "category", description="Structured cause code; imperfect ('unknown' or miscoded)."),
        C("litigated", "bool"),
        C("early_counsel", "bool", description="Intervention: specialist counsel appointed early."),
        C("coverage_issue", "bool", description="Reservation of rights / coverage dispute."),
        C("handler_id", "str"),
        C("initial_reserve", "float", min=0, description="First case estimate (our share)."),
        C("paid_to_date", "float", min=0),
        C("incurred_to_date", "float", min=0),
        C("case_reserve", "float", min=0),
        C("line_share", "float", min=0, max=1),
    ),
    primary_key=("claim_id",),
    description="Reported claims as known at the valuation date. Amounts are our share, GBP-equivalent.",
)

TRANSACTIONS = TableSchema(
    "transactions",
    (
        C("claim_id", "str"),
        C("valuation_date", "date"),
        C("report_dev_q", "int", min=0, description="Quarters since the report quarter."),
        C("paid_cum", "float", min=0),
        C("incurred_cum", "float", min=0),
        C("case_reserve", "float", min=0),
        C("status", "category", allowed=("open", "closed")),
    ),
    primary_key=("claim_id", "valuation_date"),
    description="Quarter-end cumulative development snapshots per claim.",
)

NOTES = TableSchema(
    "notes",
    (
        C("note_id", "int"),
        C("claim_id", "str"),
        C("note_date", "date"),
        C("note_type", "category", allowed=("fnol", "coverage", "litigation", "counsel", "closure")),
        C("text", "str"),
    ),
    primary_key=("note_id",),
    description="Unstructured adjuster notes. note_type is generation metadata; models must not use it as a feature.",
)

CLAIMS_TRUTH = TableSchema(
    "claims_truth",
    (
        C("claim_id", "str", unique=True),
        C("reported", "bool"),
        C("cause_true", "category"),
        C("is_nil", "bool"),
        C("ultimate_our", "float", min=0),
        C("y0_our", "float", min=0),
        C("y1_our", "float", min=0),
        C("tau_true", "float"),
        C("settle_date", "date"),
    ),
    primary_key=("claim_id",),
    description="Simulation ground truth incl. unreported (IBNR) claims. Validation only - never a feature.",
)

SCHEMAS: dict[str, TableSchema] = {s.name: s for s in (POLICIES, CLAIMS, TRANSACTIONS, NOTES, CLAIMS_TRUTH)}


def validate_portfolio(tables: dict[str, pd.DataFrame], raise_on_error: bool = True) -> dict[str, ValidationReport]:
    return {name: validate(tables[name], schema, raise_on_error) for name, schema in SCHEMAS.items() if name in tables}
