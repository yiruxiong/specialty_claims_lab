"""Line-of-business catalogue for the synthetic portfolio.

IMPORTANT - provenance of parameters
------------------------------------
Every number below is an *illustrative, industry-informed assumption* chosen so that the
synthetic data exhibits qualitatively realistic behaviour (e.g. liability lines report and
settle slowly; energy and D&O are heavy-tailed; cyber reports quickly). They are not
calibrated to market statistics, and they are not, and must not be presented as, the
experience or rating basis of Markel or any other insurer. See ``docs/assumptions_register.md``.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LineParams:
    code: str
    name: str
    segment: str  # "London Market" specialty or "Regional" commercial
    basis: str  # "occurrence" or "claims_made"
    base_frequency: float  # expected ground-up claims per policy-year at size factor 1
    sev_mu: float  # lognormal body: log-scale location (GBP)
    sev_sigma: float  # lognormal body: log-scale dispersion
    tail_prob: float  # probability a ground-up loss is drawn from the Pareto tail
    pareto_alpha: float  # Pareto tail index (lower = heavier)
    report_delay_months: float  # median accident -> notification lag
    settle_delay_months: float  # median notification -> settlement lag
    litigation_prob: float  # base probability a claim becomes litigated
    nil_prob: float  # probability claim closes without payment
    typical_limit: float
    typical_deductible: float
    cat_exposed: bool
    target_loss_ratio: float
    causes: tuple[str, ...]


LINE_CATALOGUE: dict[str, LineParams] = {
    p.code: p
    for p in [
        LineParams(
            "MCG",
            "Marine Cargo",
            "London Market",
            "occurrence",
            0.25,
            9.8,
            1.3,
            0.04,
            1.8,
            2,
            8,
            0.05,
            0.12,
            5e6,
            1e4,
            True,
            0.60,
            ("theft", "water_damage", "temperature_deviation", "general_average", "handling_damage"),
        ),
        LineParams(
            "MHL",
            "Marine Hull",
            "London Market",
            "occurrence",
            0.15,
            11.0,
            1.5,
            0.05,
            1.6,
            2,
            14,
            0.10,
            0.10,
            25e6,
            1e5,
            True,
            0.60,
            ("collision", "grounding", "machinery_breakdown", "fire", "heavy_weather"),
        ),
        LineParams(
            "ENG",
            "Energy (on/offshore)",
            "London Market",
            "occurrence",
            0.08,
            12.2,
            1.8,
            0.06,
            1.4,
            3,
            24,
            0.15,
            0.08,
            50e6,
            5e5,
            True,
            0.58,
            ("blowout", "fire_explosion", "windstorm", "equipment_failure", "pollution"),
        ),
        LineParams(
            "CON",
            "Construction (CAR/EAR)",
            "London Market",
            "occurrence",
            0.12,
            11.3,
            1.6,
            0.05,
            1.6,
            6,
            30,
            0.25,
            0.12,
            25e6,
            5e4,
            True,
            0.62,
            ("design_defect", "collapse", "flood", "fire", "third_party_damage"),
        ),
        LineParams(
            "PI",
            "Professional Indemnity",
            "London Market",
            "claims_made",
            0.06,
            11.5,
            1.5,
            0.05,
            1.7,
            14,
            36,
            0.40,
            0.25,
            10e6,
            2.5e4,
            False,
            0.62,
            ("negligent_advice", "breach_of_duty", "missed_deadline", "design_error", "misrepresentation"),
        ),
        LineParams(
            "DO",
            "Directors & Officers",
            "London Market",
            "claims_made",
            0.03,
            12.4,
            1.7,
            0.07,
            1.5,
            12,
            42,
            0.55,
            0.30,
            15e6,
            1e5,
            False,
            0.60,
            (
                "securities_class_action",
                "regulatory_investigation",
                "insolvency",
                "employment_practices",
                "derivative_suit",
            ),
        ),
        LineParams(
            "CYB",
            "Cyber",
            "London Market",
            "claims_made",
            0.10,
            10.8,
            1.6,
            0.06,
            1.5,
            1.5,
            10,
            0.10,
            0.15,
            5e6,
            2.5e4,
            True,
            0.58,
            ("ransomware", "data_breach", "business_email_compromise", "system_outage", "social_engineering"),
        ),
        LineParams(
            "FI",
            "Financial Institutions",
            "London Market",
            "claims_made",
            0.04,
            12.0,
            1.6,
            0.05,
            1.6,
            10,
            30,
            0.35,
            0.20,
            20e6,
            2.5e5,
            False,
            0.60,
            ("employee_dishonesty", "computer_crime", "forgery", "professional_negligence", "trading_loss"),
        ),
        LineParams(
            "PRP",
            "Commercial Property (regional)",
            "Regional",
            "occurrence",
            0.20,
            10.0,
            1.4,
            0.03,
            2.0,
            1,
            9,
            0.05,
            0.10,
            10e6,
            1e4,
            True,
            0.62,
            ("fire", "flood", "escape_of_water", "storm", "theft"),
        ),
        LineParams(
            "CAS",
            "Commercial Casualty (regional)",
            "Regional",
            "occurrence",
            0.15,
            9.6,
            1.4,
            0.03,
            2.0,
            6,
            24,
            0.30,
            0.15,
            5e6,
            5e3,
            False,
            0.65,
            ("slip_trip", "product_liability", "employers_liability", "property_damage", "motor_third_party"),
        ),
    ]
}

REGIONS: dict[str, tuple[str, ...]] = {
    "London Market": ("UK", "North America", "Europe", "Middle East", "Asia Pacific", "Latin America"),
    "Regional": ("UK", "Europe", "Asia Pacific"),
}


def get_line(code: str) -> LineParams:
    try:
        return LINE_CATALOGUE[code]
    except KeyError as e:  # pragma: no cover - defensive
        raise KeyError(f"Unknown line code {code!r}; known: {sorted(LINE_CATALOGUE)}") from e
