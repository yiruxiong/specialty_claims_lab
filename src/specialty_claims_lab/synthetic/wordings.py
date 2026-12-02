"""Synthetic policy wording clause library.

Clause texts are *original, generic paraphrases* of themes that commonly appear in commercial
and specialty wordings (e.g. sanctions, war, pollution, insured-vs-insured). They are written
for this lab, are not reproductions of any market model clause (LMA, IUA, etc.) and must not be
relied on as legal wording.
"""

from __future__ import annotations

import pandas as pd

# (clause_id, scope, title, text, related_causes)
_CLAUSES: list[tuple[str, str, str, str, tuple[str, ...]]] = [
    (
        "GEN-001",
        "ALL",
        "Sanctions limitation",
        "No insurer shall provide cover or pay any claim to the extent that doing so would expose it to any sanction, "
        "prohibition or restriction under applicable trade or economic sanctions laws or regulations.",
        (),
    ),
    (
        "GEN-002",
        "ALL",
        "Notification condition",
        "The insured shall give written notice to insurers as soon as practicable, and in any event within the period "
        "stated in the schedule, of any occurrence or circumstance which may give rise to a claim.",
        (),
    ),
    (
        "GEN-003",
        "ALL",
        "Claims cooperation",
        "The insured shall not admit liability or settle any claim without the prior written consent of insurers and shall "
        "provide all information and assistance reasonably required in the investigation and defence of any claim.",
        (),
    ),
    (
        "GEN-004",
        "ALL",
        "Aggregation of losses",
        "All losses arising from one originating cause or series of related events shall be treated as a single loss and "
        "subject to one deductible and one limit of indemnity.",
        (),
    ),
    (
        "GEN-005",
        "ALL",
        "Other insurance",
        "Where any other insurance covers the same loss, this policy shall apply only in excess of, and shall not contribute "
        "with, such other insurance.",
        (),
    ),
    (
        "GEN-006",
        "ALL",
        "War and terrorism exclusion",
        "This policy excludes loss arising directly or indirectly from war, invasion, hostilities, civil war, rebellion or "
        "any act of terrorism, save to the extent expressly bought back by endorsement.",
        (),
    ),
    (
        "MAR-101",
        "MCG,MHL",
        "Inherent vice and wear and tear exclusion",
        "Insurers shall not be liable for loss caused by ordinary wear and tear, gradual deterioration, inherent vice or "
        "the nature of the subject-matter insured.",
        ("machinery_breakdown", "temperature_deviation"),
    ),
    (
        "MAR-102",
        "MCG",
        "Packing insufficiency",
        "Loss attributable to insufficient or unsuitable packing or preparation of the subject-matter insured is excluded.",
        ("handling_damage",),
    ),
    (
        "MAR-103",
        "MHL",
        "Collision liability (three-fourths)",
        "Insurers agree to indemnify three-fourths of sums the insured becomes legally liable to pay by reason of collision "
        "with another vessel, subject to the hull sum insured.",
        ("collision",),
    ),
    (
        "ENG-201",
        "ENG",
        "Seepage, pollution and contamination",
        "Cover for pollution is limited to sudden and accidental events first commencing during the period and discovered "
        "and reported within the time stated in the schedule; gradual pollution is excluded.",
        ("pollution",),
    ),
    (
        "ENG-202",
        "ENG",
        "Named windstorm sublimit",
        "Loss caused by a named windstorm is subject to the annual aggregate sublimit and windstorm deductible stated in "
        "the schedule.",
        ("windstorm",),
    ),
    (
        "CON-301",
        "CON",
        "Defective design exclusion (limited)",
        "Insurers shall not pay the cost of rectifying defective design, plan, specification or workmanship, but this "
        "exclusion shall not apply to resulting damage to other insured property.",
        ("design_defect",),
    ),
    (
        "CON-302",
        "CON",
        "Testing and commissioning period",
        "Cover during hot testing and commissioning is limited to the period stated in the schedule and excludes "
        "guarantee and performance shortfall.",
        ("collapse", "fire"),
    ),
    (
        "PI-401",
        "PI",
        "Contractual liability exclusion",
        "Liability assumed under contract is excluded except to the extent the insured would have been liable in the "
        "absence of such contract.",
        ("breach_of_duty", "missed_deadline"),
    ),
    (
        "PI-402",
        "PI",
        "Prior and pending litigation",
        "Claims arising from circumstances notified under any prior policy, or litigation pending prior to the "
        "continuity date, are excluded.",
        ("negligent_advice", "misrepresentation"),
    ),
    (
        "DO-501",
        "DO",
        "Insured versus insured exclusion",
        "Claims brought by or on behalf of the company or any insured person against an insured person are excluded, "
        "save for derivative actions and employment claims as specified.",
        ("derivative_suit", "employment_practices"),
    ),
    (
        "DO-502",
        "DO",
        "Conduct exclusion (final adjudication)",
        "Loss arising from deliberate fraud or dishonesty is excluded only once established by final non-appealable "
        "adjudication; defence costs are advanced until then.",
        ("securities_class_action", "regulatory_investigation"),
    ),
    (
        "CYB-601",
        "CYB",
        "Infrastructure failure exclusion",
        "Loss arising from failure of electricity, telecommunications or other external infrastructure not under the "
        "insured's operational control is excluded.",
        ("system_outage",),
    ),
    (
        "CYB-602",
        "CYB",
        "Extortion payment condition",
        "Any extortion payment requires insurers' prior written consent, and the insured must notify law enforcement and "
        "comply with applicable sanctions law.",
        ("ransomware",),
    ),
    (
        "CYB-603",
        "CYB",
        "Social engineering sublimit",
        "Loss from fraudulent instructions inducing a voluntary transfer of funds is subject to the social engineering "
        "sublimit and verification-callback condition.",
        ("social_engineering", "business_email_compromise"),
    ),
    (
        "FI-701",
        "FI",
        "Discovery and employee dishonesty",
        "Cover applies to loss first discovered during the period resulting directly from dishonest acts of an employee "
        "committed with intent to cause loss or obtain improper gain.",
        ("employee_dishonesty",),
    ),
    (
        "FI-702",
        "FI",
        "Trading loss exclusion",
        "Loss resulting from trading, whether authorised or unauthorised, is excluded unless caused by employee "
        "dishonesty as defined.",
        ("trading_loss",),
    ),
    (
        "PRP-801",
        "PRP",
        "Flood excess and sublimit",
        "Flood loss is subject to the flood excess and annual aggregate flood sublimit stated in the schedule.",
        ("flood",),
    ),
    (
        "PRP-802",
        "PRP",
        "Unoccupancy condition",
        "Cover for escape of water and theft is suspended for any building unoccupied for more than the stated period.",
        ("escape_of_water", "theft"),
    ),
    (
        "CAS-901",
        "CAS",
        "Products recall exclusion",
        "Costs of withdrawing, recalling, inspecting or replacing the insured's products are excluded.",
        ("product_liability",),
    ),
    (
        "CAS-902",
        "CAS",
        "Employers' liability compulsory cover",
        "Cover for bodily injury to employees is provided to the extent required by applicable compulsory insurance law.",
        ("employers_liability",),
    ),
]


def clause_library() -> pd.DataFrame:
    rows = []
    for cid, scope, title, text, causes in _CLAUSES:
        rows.append(
            {
                "clause_id": cid,
                "scope": scope,
                "title": title,
                "text": text,
                "related_causes": ",".join(causes),
            }
        )
    return pd.DataFrame(rows)


def clauses_for_line(lib: pd.DataFrame, line: str) -> pd.DataFrame:
    mask = lib["scope"].eq("ALL") | lib["scope"].str.split(",").apply(lambda s: line in s)
    return lib[mask]


def clause_for_cause(lib: pd.DataFrame, line: str, cause: str) -> str | None:
    """Return the most specific clause id relevant to a line & cause (or None)."""
    sub = clauses_for_line(lib, line)
    hit = sub[sub["related_causes"].str.split(",").apply(lambda s: cause in s)]
    return None if hit.empty else str(hit["clause_id"].iloc[0])
