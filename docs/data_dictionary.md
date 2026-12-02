# Data dictionary

Generated from `specialty_claims_lab.data.schemas` by `scripts/build_data_dictionary.py`; do not edit by hand.
All tables are **synthetic**. Monetary amounts are GBP-equivalent; claim amounts are *our share*
unless the column name says `_100` (100% of the risk).

Columns listed are the *contracted* minimum: tables may carry additional columns (see the generator).

### `policies`

One row per policy participation (our line on a risk, or a binder certificate).

| column | type | nullable | notes |
|---|---|---|---|
| `policy_id` | str | no | Policy (participation) identifier. |
| `line` | category | no | Line of business code. Allowed: MCG, MHL, ENG, CON, PI, DO, CYB, FI, PRP, CAS. |
| `segment` | category | no |  Allowed: London Market, Regional. |
| `region` | category | no |  |
| `currency` | category | no | Original currency; amounts are GBP-equivalent. |
| `placement_type` | category | no |  Allowed: open_market, delegated_authority, broker_direct. |
| `coverholder_id` | str | yes | Set for delegated authority business. |
| `uw_year` | int | no |  |
| `inception_date` | date | no |  |
| `expiry_date` | date | no |  |
| `basis` | category | no |  Allowed: occurrence, claims_made. |
| `insured_revenue_m` | float | no |  |
| `risk_grade` | int | no | Underwriter risk grade (1 best). |
| `prior_claims_3y` | int | no |  |
| `is_excess` | bool | no |  |
| `attachment` | float | no | Excess point for excess layers; 0 for primary. |
| `deductible` | float | no |  |
| `limit` | float | no |  |
| `line_share` | float | no | Our subscription share of the 100% risk. |
| `is_lead` | bool | no |  |
| `bespoke_wording` | bool | no |  |
| `gross_premium` | float | no | Our share of gross written premium. |

### `claims`

Reported claims as known at the valuation date. Amounts are our share, GBP-equivalent.

| column | type | nullable | notes |
|---|---|---|---|
| `claim_id` | str | no |  |
| `policy_id` | str | no |  |
| `line` | category | no |  Allowed: MCG, MHL, ENG, CON, PI, DO, CYB, FI, PRP, CAS. |
| `placement_type` | category | no |  Allowed: open_market, delegated_authority, broker_direct. |
| `uw_year` | int | no |  |
| `accident_year` | int | no |  |
| `loss_date` | date | no |  |
| `report_date` | date | no |  |
| `close_date` | date | yes |  |
| `status` | category | no |  Allowed: open, closed. |
| `event_id` | str | yes | Catastrophe event code if part of an accumulation. |
| `cause_coded` | category | no | Structured cause code; imperfect ('unknown' or miscoded). |
| `litigated` | bool | no |  |
| `early_counsel` | bool | no | Intervention: specialist counsel appointed early. |
| `coverage_issue` | bool | no | Reservation of rights / coverage dispute. |
| `handler_id` | str | no |  |
| `initial_reserve` | float | no | First case estimate (our share). |
| `paid_to_date` | float | no |  |
| `incurred_to_date` | float | no |  |
| `case_reserve` | float | no |  |
| `line_share` | float | no |  |

### `transactions`

Quarter-end cumulative development snapshots per claim.

| column | type | nullable | notes |
|---|---|---|---|
| `claim_id` | str | no |  |
| `valuation_date` | date | no |  |
| `report_dev_q` | int | no | Quarters since the report quarter. |
| `paid_cum` | float | no |  |
| `incurred_cum` | float | no |  |
| `case_reserve` | float | no |  |
| `status` | category | no |  Allowed: open, closed. |

### `notes`

Unstructured adjuster notes. note_type is generation metadata; models must not use it as a feature.

| column | type | nullable | notes |
|---|---|---|---|
| `note_id` | int | no |  |
| `claim_id` | str | no |  |
| `note_date` | date | no |  |
| `note_type` | category | no |  Allowed: fnol, coverage, litigation, counsel, closure. |
| `text` | str | no |  |

### `claims_truth`

Simulation ground truth incl. unreported (IBNR) claims. Validation only - never a feature.

| column | type | nullable | notes |
|---|---|---|---|
| `claim_id` | str | no |  |
| `reported` | bool | no |  |
| `cause_true` | category | no |  |
| `is_nil` | bool | no |  |
| `ultimate_our` | float | no |  |
| `y0_our` | float | no |  |
| `y1_our` | float | no |  |
| `tau_true` | float | no |  |
| `settle_date` | date | no |  |
