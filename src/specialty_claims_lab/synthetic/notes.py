"""Template-based generator of unstructured adjuster notes.

The text deliberately contains synonyms, abbreviations, irrelevant content and occasional
misleading phrases so that information extraction is non-trivial. All firm names, places and
people are fictional.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CAUSE_PHRASES: dict[str, tuple[str, ...]] = {
    "theft": (
        "theft of goods from the warehouse",
        "cargo stolen in transit",
        "container broken into, goods missing",
    ),
    "water_damage": (
        "seawater ingress into containers",
        "goods wetted during voyage",
        "water damage to consignment",
    ),
    "temperature_deviation": (
        "reefer unit failure, temperature excursion",
        "cold chain breach on perishable cargo",
        "temperature deviation spoiled the cargo",
    ),
    "general_average": (
        "general average declared by owners",
        "GA declared following engine room incident",
        "vessel owners declared general average",
    ),
    "handling_damage": (
        "damage during discharge operations",
        "crane dropped the consignment",
        "goods crushed during loading",
    ),
    "collision": (
        "collision with another vessel in the approaches",
        "vessel struck a moored ship",
        "allision/collision in congested waters",
    ),
    "grounding": (
        "vessel grounded on a sandbank",
        "stranding near the channel entrance",
        "vessel ran aground in poor visibility",
    ),
    "machinery_breakdown": (
        "main engine breakdown",
        "crankshaft failure, vessel disabled",
        "machinery damage to the propulsion system",
    ),
    "fire": ("fire broke out", "a fire caused extensive damage", "blaze in the main building/engine room"),
    "heavy_weather": (
        "heavy weather damage to the hull",
        "vessel damaged in severe seas",
        "storm damage while at sea",
    ),
    "blowout": ("well blowout during drilling", "loss of well control", "uncontrolled release from the well"),
    "fire_explosion": (
        "explosion at the processing unit",
        "fire and explosion at the facility",
        "gas ignition caused an explosion",
    ),
    "windstorm": (
        "named windstorm damaged the platform",
        "hurricane damage to the installation",
        "storm damage to topsides",
    ),
    "equipment_failure": ("compressor failure", "critical equipment failure", "failure of a pressure vessel"),
    "pollution": (
        "oil spill and clean-up costs",
        "pollution release requiring remediation",
        "contamination of surrounding waters",
    ),
    "design_defect": (
        "defective design of the structure",
        "design error discovered in the foundations",
        "faulty specification of components",
    ),
    "collapse": (
        "partial collapse of the works",
        "formwork collapse on site",
        "structural collapse during construction",
    ),
    "flood": ("flooding of the site", "flood water entered the premises", "river flood damaged the works"),
    "third_party_damage": (
        "damage to adjoining property",
        "neighbouring building damaged by works",
        "third party property damaged",
    ),
    "negligent_advice": (
        "alleged negligent advice to the client",
        "client alleges advice was wrong",
        "complaint about professional advice given",
    ),
    "breach_of_duty": (
        "alleged breach of professional duty",
        "breach of duty of care alleged",
        "claimant alleges failure to exercise reasonable skill",
    ),
    "missed_deadline": (
        "filing deadline missed",
        "limitation date missed by the insured",
        "time bar missed on client matter",
    ),
    "design_error": ("architect's design error", "engineering calculation error", "error in design drawings"),
    "misrepresentation": (
        "alleged misrepresentation to the client",
        "misstatement in the report",
        "claimant relied on inaccurate statements",
    ),
    "securities_class_action": (
        "securities class action filed against directors",
        "shareholder class action following share price drop",
        "class action alleging misleading disclosures",
    ),
    "regulatory_investigation": (
        "regulatory investigation into the board",
        "regulator opened an inquiry",
        "formal investigation by the regulator",
    ),
    "insolvency": (
        "claims by liquidators against former directors",
        "administrator pursuing directors",
        "wrongful trading allegations post insolvency",
    ),
    "employment_practices": (
        "wrongful dismissal claim",
        "discrimination claim by a former employee",
        "employment tribunal claim",
    ),
    "derivative_suit": (
        "derivative action by shareholders",
        "shareholders suing on behalf of the company",
        "derivative claim against the board",
    ),
    "ransomware": (
        "ransomware attack encrypted systems",
        "threat actor deployed ransomware",
        "systems encrypted, ransom demanded",
    ),
    "data_breach": (
        "personal data exfiltrated",
        "data breach affecting customer records",
        "unauthorised access to personal data",
    ),
    "business_email_compromise": (
        "business email compromise, payment diverted",
        "compromised mailbox used to redirect funds",
        "BEC fraud on supplier payment",
    ),
    "system_outage": (
        "prolonged system outage",
        "IT outage interrupted operations",
        "network outage caused business interruption",
    ),
    "social_engineering": (
        "fraudulent instruction to transfer funds",
        "CEO fraud / impersonation",
        "staff tricked into making payment",
    ),
    "employee_dishonesty": (
        "employee embezzlement discovered",
        "dishonest employee misappropriated funds",
        "internal fraud by staff member",
    ),
    "computer_crime": (
        "unauthorised electronic funds transfer",
        "computer fraud on payment systems",
        "hacker initiated fraudulent transfers",
    ),
    "forgery": (
        "forged documents presented",
        "forged signatures on instruments",
        "counterfeit securities accepted",
    ),
    "professional_negligence": (
        "negligence in providing financial services",
        "client alleges negligent management of funds",
        "mis-selling allegation",
    ),
    "trading_loss": (
        "unauthorised trading losses",
        "rogue trading discovered",
        "losses from trading positions",
    ),
    "escape_of_water": (
        "burst pipe caused water damage",
        "escape of water from tank",
        "leak flooded the ground floor",
    ),
    "storm": ("storm damage to the roof", "high winds damaged the premises", "storm blew off cladding"),
    "slip_trip": (
        "member of the public slipped on wet floor",
        "tripping accident on premises",
        "visitor fell on stairs",
    ),
    "product_liability": (
        "injury allegedly caused by the insured's product",
        "defective product caused damage",
        "product failure injured user",
    ),
    "employers_liability": (
        "employee injured at work",
        "workplace accident injuring an employee",
        "employee injured operating machinery",
    ),
    "property_damage": (
        "damage to third party property",
        "contractor damaged client premises",
        "third party property damaged by insured",
    ),
    "motor_third_party": (
        "company vehicle collided with a third party",
        "motor accident involving insured vehicle",
        "third party injured in road accident",
    ),
}

FIRMS = (
    "Harbour & Vane LLP",
    "Castlemere Partners",
    "Northgate Legal",
    "Ashby Rowe Solicitors",
    "Kestrel Law",
)
COURTS = (
    "the Commercial Court",
    "the High Court",
    "the US District Court",
    "the Singapore International Commercial Court",
)
LITIGATION_PHRASES = (
    "Letter of claim received from claimant solicitors.",
    "Proceedings issued in {court}.",
    "Claim form served on the insured.",
    "Claimant has filed suit; defence due shortly.",
)
NOISE = (
    "Broker chasing for update.",
    "Awaiting loss adjuster report.",
    "Diary for 30 days.",
    "Spoke with insured; documents requested.",
    "No further information at this stage.",
    "Followers advised of position.",
    "Bordereau entry reconciled.",
)


def _fmt_money(x: float) -> str:
    return f"GBP {x:,.0f}"


def generate_notes(
    claims: pd.DataFrame, valuation_date: pd.Timestamp, rng: np.random.Generator
) -> pd.DataFrame:
    """Build notes for reported claims.

    Requires columns: claim_id, line, cause_true, report_date, settle_date, litigated, early_counsel,
    coverage_issue, coverage_clause_id, initial_reserve, ultimate_our, is_nil, placement_type, region.
    """
    rows: list[dict[str, object]] = []
    for r in claims.itertuples(index=False):
        rep = pd.Timestamp(r.report_date)
        source = "coverholder bordereau" if r.placement_type == "delegated_authority" else "placing broker"
        cause_text = rng.choice(CAUSE_PHRASES[r.cause_true])
        if rng.random() < 0.08:  # occasionally the first notification is vague
            cause_text = "incident under investigation, details to follow"
        txt = (
            f"FNOL received via {source}. Insured reports {cause_text} ({r.region}). "
            f"Initial reserve set at {_fmt_money(r.initial_reserve)}."
        )
        if rng.random() < 0.4:
            txt += " " + str(rng.choice(NOISE))
        rows.append({"claim_id": r.claim_id, "note_date": rep, "note_type": "fnol", "text": txt})

        t = rep + pd.Timedelta(days=int(rng.integers(20, 120)))
        if r.coverage_issue and t <= valuation_date:
            clause = r.coverage_clause_id or "the policy conditions"
            rows.append(
                {
                    "claim_id": r.claim_id,
                    "note_date": t,
                    "note_type": "coverage",
                    "text": f"Reservation of rights issued pending review of clause {clause}. Coverage position under consideration.",
                }
            )
        if r.litigated:
            t2 = rep + pd.Timedelta(days=int(rng.integers(30, 400)))
            if t2 <= valuation_date:
                phrase = str(rng.choice(LITIGATION_PHRASES)).format(court=rng.choice(COURTS))
                rows.append(
                    {"claim_id": r.claim_id, "note_date": t2, "note_type": "litigation", "text": phrase}
                )
        if r.early_counsel:
            t3 = rep + pd.Timedelta(days=int(rng.integers(5, 45)))
            if t3 <= valuation_date:
                rows.append(
                    {
                        "claim_id": r.claim_id,
                        "note_date": t3,
                        "note_type": "counsel",
                        "text": f"Specialist counsel {rng.choice(FIRMS)} appointed early to advise on liability and quantum.",
                    }
                )
        settle = pd.Timestamp(r.settle_date)
        if settle <= valuation_date:
            if r.is_nil:
                txt = str(
                    rng.choice(
                        [
                            "Claim declined; closed nil.",
                            "Claim withdrawn by insured. Closed without payment.",
                            "Loss within deductible - closed nil.",
                        ]
                    )
                )
            else:
                txt = f"Final settlement agreed at {_fmt_money(r.ultimate_our)} (our share). File closed."
            rows.append({"claim_id": r.claim_id, "note_date": settle, "note_type": "closure", "text": txt})
    notes = pd.DataFrame(rows)
    notes["note_id"] = np.arange(len(notes))
    return (
        notes[["note_id", "claim_id", "note_date", "note_type", "text"]]
        .sort_values(["claim_id", "note_date"])
        .reset_index(drop=True)
    )
