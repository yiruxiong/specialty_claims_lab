r"""Rule-based information extraction from adjuster notes.

Business problem: key facts (litigation, counsel appointment, coverage reservations, reserve
figures, settlement amounts) are often only in free text, so they are missing from MI, triage
and reserving models.

Baseline approach: transparent regular expressions with a curated lexicon. They are fast,
auditable and easy to explain, and they make a strong benchmark for ML or LLM extractors.
Validation: precision and recall against the structured flags and the simulation truth.
"""

from __future__ import annotations

import re
from typing import Any

import pandas as pd

MONEY = re.compile(r"(?:GBP|USD|EUR|£|\$)\s?([0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.\d+)?", re.I)
CLAUSE_ID = re.compile(r"\b([A-Z]{2,3}-\d{3})\b")
PATTERNS: dict[str, re.Pattern[str]] = {
    "litigation": re.compile(
        r"\b(letter of claim|proceedings issued|claim form|filed suit|lawsuit|class action|tribunal)\b", re.I
    ),
    "counsel": re.compile(r"\b(counsel|solicitors?|law firm)\b.*\b(appointed|instructed|retained)\b", re.I),
    "coverage_reservation": re.compile(
        r"\b(reservation of rights|coverage position|declinature|policy exclusion)\b", re.I
    ),
    "nil_closure": re.compile(r"\b(closed nil|without payment|withdrawn|declined)\b", re.I),
    "settlement": re.compile(r"\b(final settlement|settled at|settlement agreed)\b", re.I),
    "reserve_mention": re.compile(r"\breserve\b", re.I),
}


def _amounts(text: str) -> list[float]:
    return [float(m.replace(",", "")) for m in MONEY.findall(text)]


def extract_note_facts(text: str) -> dict[str, Any]:
    out: dict[str, Any] = {k: bool(p.search(text)) for k, p in PATTERNS.items()}
    out["amounts"] = _amounts(text)
    out["clause_ids"] = CLAUSE_ID.findall(text)
    return out


def extract_claim_facts(notes: pd.DataFrame) -> pd.DataFrame:
    """Aggregate note-level facts to one row per claim (any-mention flags, last reserve, settlement)."""
    rows = []
    for cid, g in notes.sort_values("note_date").groupby("claim_id"):
        facts = [extract_note_facts(t) for t in g["text"]]
        rec: dict[str, Any] = {"claim_id": cid}
        for k in PATTERNS:
            rec[f"txt_{k}"] = any(bool(f[k]) for f in facts)
        reserve_amts = [a for f in facts if f["reserve_mention"] for a in f["amounts"]]
        settle_amts = [a for f in facts if f["settlement"] for a in f["amounts"]]
        rec["txt_last_reserve"] = reserve_amts[-1] if reserve_amts else None
        rec["txt_settlement"] = settle_amts[-1] if settle_amts else None
        rec["txt_clause_ids"] = sorted({c for f in facts for c in f["clause_ids"]})
        rec["n_notes"] = len(g)
        rows.append(rec)
    return pd.DataFrame(rows)
