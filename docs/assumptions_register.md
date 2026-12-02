# Assumptions & provenance register

This repository uses **synthetic data and publicly available, general information only**. It does
not contain, infer or describe the internal data, systems, processes, pricing, reserving or
capabilities of Markel or of any other insurer, broker or coverholder. "Markel International"
appears only in the README, as an example of the *kind* of organisation (an international
specialty and commercial insurer) whose problems the lab is designed around.

Every statement that shapes the lab falls into one of three categories:

| Tag | Meaning |
|---|---|
| **[VERIFIED-GENERAL]** | General, widely documented features of insurance markets or methods (textbooks, regulators, market bodies). They are not facts about any particular company. Check current details against primary sources before relying on them operationally. |
| **[ASSUMPTION]** | An illustrative modelling choice made for this lab: plausible in direction, not calibrated. |
| **[OUT OF SCOPE]** | Deliberately not modelled. |

## Market structure

| # | Statement | Tag |
|---|---|---|
| M1 | Specialty risks are often placed on a *subscription* basis: several insurers each take a percentage share ("line") of a risk, with a lead insurer setting terms. | VERIFIED-GENERAL |
| M2 | Under *delegated authority*, a coverholder or MGA binds risks on an insurer's behalf within agreed limits and reports via bordereaux. The insurer oversees this through audits and MI. | VERIFIED-GENERAL |
| M3 | Market claims arrangements allow a leader (and sometimes other agreement parties) to agree claims on behalf of followers. The details depend on the specific scheme and contract. | VERIFIED-GENERAL (details not modelled) |
| M4 | Liability classes (PI, D&O, casualty) are long-tailed. Property, marine cargo and cyber first-party losses report and settle faster. | VERIFIED-GENERAL |
| M5 | Claims-made lines (PI, D&O, cyber, FI) trigger on notification rather than occurrence. | VERIFIED-GENERAL; **simplified** - see S6 |

## Synthetic generator

| # | Assumption | Tag | Where |
|---|---|---|---|
| S1 | Line frequencies, lognormal body parameters, tail probabilities and Pareto indices in `LINE_CATALOGUE`. | ASSUMPTION | `domain/lines.py` |
| S2 | Severity is a mixture: lognormal body, with Pareto draws above the body's 99th percentile drawn with probability `tail_prob`. | ASSUMPTION | `synthetic/generator.py` |
| S3 | Latent risk quality (lognormal, mean 1) multiplies frequency. Underwriters see only a noisy 1–5 grade. | ASSUMPTION | `_policies` |
| S4 | Market-cycle adequacy index by underwriting year (soft mid-2010s, hardening from about 2019). Its direction is consistent with widely reported market commentary; its values are invented. | ASSUMPTION | `CYCLE_INDEX` |
| S5 | Coverholder quality raises frequency and is invisible to pricing. Bordereau lag adds to reporting delay. | ASSUMPTION | `_coverholders` |
| S6 | All lines are simulated on an accident-date basis. For claims-made lines, long notification lags stand in for discovery. | ASSUMPTION (simplification) | `_lifecycle` |
| S7 | Excess layers learn of losses above 80% of the attachment. Primary layers learn of losses above 30% of the deductible; losses inside the deductible close nil. | ASSUMPTION | `_lifecycle` |
| S8 | About 0.7 catastrophe events per year. Each hits 10% of cat-exposed in-force policies in the event region, with an intensity multiplier. | ASSUMPTION | `_cat_events` |
| S9 | Litigation probability rises with standardised severity (logistic, slope 0.6). | ASSUMPTION | `_lifecycle` |
| S10 | Initial case estimates are lognormal around the truth, biased −30% (log scale) on litigated claims. 45% of FNOL reserves are line-standard defaults. | ASSUMPTION | `_lifecycle` |
| S11 | *Early specialist counsel* is assigned only on litigated claims, with a propensity that rises with the initial reserve, handler experience and line. Its true log effect on ground-up cost is −0.12, scaled by 1.5 for D&O/PI/FI and modulated by severity. **This is a fictional intervention whose effect is invented for teaching causal inference.** | ASSUMPTION | `_lifecycle` |
| S12 | Settlement delay is lognormal, longer for litigated and severe claims and shorter for nil claims. | ASSUMPTION | `_lifecycle` |
| S13 | Payments follow a Beta(2.5, 1) CDF over claim life. Case-reserve error decays linearly to zero at settlement. | ASSUMPTION | `_transactions` |
| S14 | Structured cause codes: 15% "unknown", 5% miscoded. | ASSUMPTION | `generate_portfolio` |
| S15 | Notes are template-generated with synonyms, noise and occasional vague FNOL text. Firm names are fictional. | ASSUMPTION | `synthetic/notes.py` |
| S16 | Wording clauses are original generic paraphrases of common clause *themes*. They are not market model clauses and not legal wording. | ASSUMPTION | `synthetic/wordings.py` |
| S17 | Amounts are GBP-equivalent. Currency is recorded but FX is not simulated. | ASSUMPTION | |

## Methods

| # | Assumption | Tag |
|---|---|---|
| A1 | Chain ladder, Mack (1993), Bornhuetter–Ferguson and Cape Cod follow their standard textbook definitions. | VERIFIED-GENERAL |
| A2 | Reinsurance pricing = (1 + 0.3) × E[recoveries] + 0.1 × sd[recoveries]. Cost of capital is 10% on TVaR₉₉ − mean. | ASSUMPTION |
| A3 | Handler-allocation leakage cost = complexity × exp(−experience/10), plus an off-team penalty. | ASSUMPTION (needs empirical estimation on real data) |
| A4 | The LLM guardrail rules (citation grounding, numeric grounding, determination language, mandatory human review) are a reasonable minimum, not a complete control framework. | ASSUMPTION |

## Out of scope (phase 1)

FX and inflation indices; reinstatement timing; ALAE/ULAE split; salvage and subrogation;
reopened claims; multi-currency triangles; regulatory capital models (e.g. Solvency II SCR);
fraud; sanctions screening; real Lloyd's / LMA / IUA documents and data.
