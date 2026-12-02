"""Synthetic specialty & commercial insurance portfolio generator.

Generative story (see ``docs/modules/synthetic.md`` for the full specification):

1. **Counterparties** - coverholders (delegated authority) with latent underwriting quality and
   bordereau lags; claims handlers with experience and team.
2. **Policies** - line, region, size, latent risk quality (partially observed through a risk
   grade and prior claims), primary or excess layer, deductible/attachment/limit, subscription
   line share, lead/follow, bespoke wording, market-cycle-dependent premium.
3. **Losses** - Poisson ground-up frequency; lognormal body + Pareto tail severities; annual
   catastrophe events creating accumulations; layer and share terms applied.
4. **Claim lifecycle** - reporting delay, litigation, coverage disputes, nil closures,
   an *early specialist counsel* intervention assigned with confounding (known true effect),
   settlement delay, case-reserve development with systematic initial under-reserving on
   litigated claims (IBNER), payment pattern.
5. **Observation** - everything is censored at the valuation date; unreported (IBNR) claims and
   true ultimates live only in ``claims_truth``.

Monetary amounts are in GBP-equivalent; currency is recorded but no FX is simulated.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit, logit

from specialty_claims_lab.core.config import SyntheticConfig
from specialty_claims_lab.core.logging import get_logger
from specialty_claims_lab.core.random import make_rng
from specialty_claims_lab.domain.layers import EmpiricalLEV, apply_policy_terms
from specialty_claims_lab.domain.lines import LINE_CATALOGUE, REGIONS, LineParams
from specialty_claims_lab.synthetic.notes import generate_notes
from specialty_claims_lab.synthetic.wordings import (
    clause_for_cause,
    clause_library,
    clauses_for_line,
)

log = get_logger(__name__)

# Illustrative market-cycle adequacy index by underwriting year (1.0 = technically adequate).
# Qualitatively: softening mid-2010s, hardening from c.2019. Not a market statistic.
CYCLE_INDEX = {
    2013: 0.95,
    2014: 0.93,
    2015: 0.92,
    2016: 0.88,
    2017: 0.86,
    2018: 0.88,
    2019: 0.95,
    2020: 1.05,
    2021: 1.12,
    2022: 1.15,
    2023: 1.15,
    2024: 1.10,
    2025: 1.05,
}
LINE_WEIGHTS = {
    "MCG": 0.12,
    "MHL": 0.08,
    "ENG": 0.06,
    "CON": 0.08,
    "PI": 0.14,
    "DO": 0.08,
    "CYB": 0.10,
    "FI": 0.05,
    "PRP": 0.17,
    "CAS": 0.12,
}
DA_ELIGIBLE = {"MCG", "PRP", "CAS", "CYB", "PI"}
TEAM_FOR_LINE = {
    "MCG": "Marine & Energy",
    "MHL": "Marine & Energy",
    "ENG": "Marine & Energy",
    "CON": "Property & Construction",
    "PRP": "Property & Construction",
    "PI": "Professional Lines",
    "DO": "Professional Lines",
    "FI": "Cyber & FI",
    "CYB": "Cyber & FI",
    "CAS": "Casualty",
}
SECTORS = (
    "manufacturing",
    "financial_services",
    "technology",
    "energy",
    "construction",
    "logistics",
    "healthcare",
    "retail",
    "professional_services",
    "public_sector",
)
REGION_FREQ = {
    "UK": 1.0,
    "North America": 1.25,
    "Europe": 0.95,
    "Middle East": 0.9,
    "Asia Pacific": 0.9,
    "Latin America": 1.1,
}
CURRENCY = {"North America": "USD", "Europe": "EUR", "Latin America": "USD"}
SHARES = np.array([0.05, 0.075, 0.10, 0.15, 0.20, 0.25, 0.35, 0.50, 1.0])
SHARE_P = np.array([0.10, 0.10, 0.18, 0.15, 0.14, 0.12, 0.08, 0.06, 0.07])
ATTACHMENTS = np.array([1e6, 2.5e6, 5e6, 10e6])


@dataclass
class SyntheticPortfolio:
    """Container for all synthetic tables (pandas DataFrames)."""

    policies: pd.DataFrame
    claims: pd.DataFrame
    transactions: pd.DataFrame
    notes: pd.DataFrame
    claims_truth: pd.DataFrame
    handlers: pd.DataFrame
    coverholders: pd.DataFrame
    clauses: pd.DataFrame
    policy_clauses: pd.DataFrame
    config: SyntheticConfig
    meta: dict[str, object] = field(default_factory=dict)

    def tables(self) -> dict[str, pd.DataFrame]:
        return {k: v for k, v in self.__dict__.items() if isinstance(v, pd.DataFrame)}


# ----------------------------------------------------------------------------- severities
def sample_ground_up(line: LineParams, n: int, rng: np.random.Generator) -> np.ndarray:
    """Spliced-mixture severity at unit scale: lognormal body, Pareto tail above the 99th pct."""
    body = rng.lognormal(line.sev_mu, line.sev_sigma, n)
    u = float(np.exp(line.sev_mu + line.sev_sigma * stats.norm.ppf(0.99)))
    tail = u * (1.0 - rng.random(n)) ** (-1.0 / line.pareto_alpha)
    is_tail = rng.random(n) < line.tail_prob
    return np.where(is_tail, tail, body)


def _reference_levs(lines: list[str], rng: np.random.Generator, n: int = 100_000) -> dict[str, EmpiricalLEV]:
    return {c: EmpiricalLEV(sample_ground_up(LINE_CATALOGUE[c], n, rng)) for c in lines}


# ----------------------------------------------------------------------------- counterparties
def _coverholders(cfg: SyntheticConfig, rng: np.random.Generator) -> pd.DataFrame:
    n = cfg.n_coverholders
    return pd.DataFrame(
        {
            "coverholder_id": [f"CH{i:03d}" for i in range(1, n + 1)],
            "region": rng.choice(
                ["UK", "Europe", "North America", "Asia Pacific"], n, p=[0.4, 0.25, 0.25, 0.1]
            ),
            "years_with_us": rng.integers(1, 15, n),
            "true_quality": rng.normal(0.0, 0.25, n),  # +ve = worse selection/pricing (hidden)
            "bordereau_lag_mean_days": rng.uniform(15, 75, n).round(1),
        }
    )


def _handlers(cfg: SyntheticConfig, rng: np.random.Generator) -> pd.DataFrame:
    n = cfg.n_handlers
    teams = sorted(set(TEAM_FOR_LINE.values()))
    team = np.array([teams[i % len(teams)] for i in range(n)])
    return pd.DataFrame(
        {
            "handler_id": [f"H{i:03d}" for i in range(1, n + 1)],
            "team": team,
            "experience_years": rng.integers(1, 26, n),
            "capacity_open_claims": rng.integers(60, 121, n),
        }
    )


# ----------------------------------------------------------------------------- policies
def _policies(
    cfg: SyntheticConfig,
    lines: list[str],
    ch: pd.DataFrame,
    levs: dict[str, EmpiricalLEV],
    rng: np.random.Generator,
) -> pd.DataFrame:
    n = cfg.n_policies
    years = np.arange(cfg.first_uw_year, cfg.last_uw_year + 1)
    yw = np.linspace(1.0, 1.6, len(years))  # portfolio growth
    uw_year = rng.choice(years, n, p=yw / yw.sum())
    lw = np.array([LINE_WEIGHTS.get(c, 0.1) for c in lines])
    line = rng.choice(lines, n, p=lw / lw.sum())
    segment = np.array([LINE_CATALOGUE[c].segment for c in line])
    region = np.array([rng.choice(REGIONS[s]) for s in segment])

    inception = pd.to_datetime(uw_year.astype(str) + "-01-01") + pd.to_timedelta(rng.integers(0, 365, n), "D")
    expiry = inception + pd.Timedelta(days=365)

    size = rng.lognormal(0.0, 0.8, n)
    q = rng.lognormal(-(0.35**2) / 2, 0.35, n)  # latent risk quality (mean 1)
    grade = np.clip(np.digitize(np.log(q) + rng.normal(0, 0.2, n), [-0.4, -0.15, 0.15, 0.4]) + 1, 1, 5)

    is_da = np.array([c in DA_ELIGIBLE for c in line]) & (rng.random(n) < cfg.delegated_authority_share)
    coverholder = np.where(is_da, rng.choice(ch["coverholder_id"].to_numpy(), n), None)
    ch_quality = pd.Series(ch["true_quality"].to_numpy(), index=ch["coverholder_id"])
    da_quality = np.array([ch_quality[c] if c is not None else 0.0 for c in coverholder])
    placement = np.where(
        is_da, "delegated_authority", np.where(segment == "Regional", "broker_direct", "open_market")
    )

    p = [LINE_CATALOGUE[c] for c in line]
    typical_limit = np.array([x.typical_limit for x in p])
    typical_ded = np.array([x.typical_deductible for x in p])
    is_excess = (segment == "London Market") & ~is_da & (rng.random(n) < cfg.excess_layer_share)
    attachment = np.where(is_excess, rng.choice(ATTACHMENTS, n) * np.maximum(size, 0.5) ** 0.5, 0.0)
    attachment = np.round(attachment, -4)
    limit = typical_limit * rng.choice([0.2, 0.5, 1.0], n, p=[0.35, 0.4, 0.25])
    deductible = np.where(is_excess, 0.0, np.round(typical_ded * size**0.3, -3))
    share = np.where((segment == "London Market") & ~is_da, rng.choice(SHARES, n, p=SHARE_P), 1.0)
    is_lead = (share >= 1.0) | ((share >= 0.2) & (rng.random(n) < 0.6))
    bespoke = rng.random(n) < np.where(segment == "London Market", 0.35, 0.05)

    region_f = np.array([REGION_FREQ[r] for r in region])
    freq_gu = np.array([x.base_frequency for x in p]) * size**0.6 * q * region_f * np.exp(da_quality)
    sev_scale = size**0.25 * cfg.severity_scale
    el_per_claim = np.empty(n)
    for c in set(line):
        m = line == c
        el_per_claim[m] = levs[c].layer_expected(
            np.where(is_excess[m], attachment[m], deductible[m]), limit[m], sev_scale[m]
        )
    true_el_100 = freq_gu * el_per_claim

    # Underwriter's view: knows grade (not q), does not see coverholder quality; priced with cycle.
    q_hat = np.exp(np.array([-0.45, -0.2, 0.0, 0.2, 0.45])[grade - 1]) * np.exp(-(0.35**2) / 2)
    priced_el = true_el_100 / q / np.exp(da_quality) * q_hat
    tlr = np.array([x.target_loss_ratio for x in p])
    cycle = np.array([CYCLE_INDEX.get(int(y), 1.0) for y in uw_year])
    premium_100 = priced_el / tlr * cycle * rng.lognormal(0, 0.15, n)
    premium_100 = np.maximum(premium_100, 2_500)

    df = pd.DataFrame(
        {
            "policy_id": [f"P{i:06d}" for i in range(1, n + 1)],
            "line": line,
            "segment": segment,
            "region": region,
            "currency": [CURRENCY.get(r, "GBP") for r in region],
            "placement_type": placement,
            "coverholder_id": coverholder,
            "uw_year": uw_year.astype(int),
            "inception_date": inception,
            "expiry_date": expiry,
            "basis": [x.basis for x in p],
            "industry_sector": rng.choice(SECTORS, n),
            "insured_revenue_m": np.round(50 * size, 2),
            "risk_grade": grade.astype(int),
            "prior_claims_3y": rng.poisson(3 * freq_gu * 0.8),
            "is_excess": is_excess,
            "attachment": attachment,
            "deductible": deductible,
            "limit": limit,
            "line_share": share,
            "is_lead": is_lead,
            "bespoke_wording": bespoke,
            "gross_premium_100": np.round(premium_100, 0),
            "gross_premium": np.round(premium_100 * share, 0),
            # hidden generative quantities (prefixed _), stripped before publishing
            "_q": q,
            "_freq_gu": freq_gu,
            "_sev_scale": sev_scale,
            "_true_el": true_el_100 * share,
        }
    )
    return df


# ----------------------------------------------------------------------------- losses
def _cat_events(cfg: SyntheticConfig, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for y in range(cfg.first_uw_year, cfg.last_uw_year + 2):
        for k in range(rng.poisson(0.7)):
            rows.append(
                {
                    "event_id": f"CAT{y}-{k + 1:02d}",
                    "event_date": pd.Timestamp(f"{y}-06-01") + pd.Timedelta(days=int(rng.integers(0, 150))),
                    "event_region": rng.choice(
                        ["North America", "Asia Pacific", "Europe", "UK"], p=[0.5, 0.25, 0.15, 0.1]
                    ),
                    "intensity": float(rng.lognormal(0.8, 0.5)),
                }
            )
    return pd.DataFrame(rows, columns=["event_id", "event_date", "event_region", "intensity"])


def _ground_up_events(pol: pd.DataFrame, events: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    n_claims = rng.poisson(pol["_freq_gu"].to_numpy())
    idx = np.repeat(np.arange(len(pol)), n_claims)
    sub = pol.iloc[idx].reset_index(drop=True)
    offs = rng.integers(0, 365, len(sub))
    loss_date = sub["inception_date"] + pd.to_timedelta(offs, "D")
    gu = np.empty(len(sub))
    for c in sub["line"].unique():
        m = (sub["line"] == c).to_numpy()
        gu[m] = sample_ground_up(LINE_CATALOGUE[c], int(m.sum()), rng)
    gu *= sub["_sev_scale"].to_numpy()
    attr = pd.DataFrame(
        {"policy_id": sub["policy_id"], "loss_date": loss_date, "ground_up": gu, "event_id": None}
    )

    # Catastrophe accumulations: cat-exposed policies in force in the event region.
    cat_rows = []
    cat_lines = [c for c, lp in LINE_CATALOGUE.items() if lp.cat_exposed]
    for ev in events.itertuples(index=False):
        inforce = pol[
            (pol["inception_date"] <= ev.event_date)
            & (pol["expiry_date"] > ev.event_date)
            & pol["line"].isin(cat_lines)
            & (pol["region"] == ev.event_region)
        ]
        hit = inforce[rng.random(len(inforce)) < 0.10]
        for pid, ln, scale in zip(hit["policy_id"], hit["line"], hit["_sev_scale"], strict=True):
            x = sample_ground_up(LINE_CATALOGUE[ln], 1, rng)[0] * scale * ev.intensity * 2.0
            cat_rows.append(
                {"policy_id": pid, "loss_date": ev.event_date, "ground_up": x, "event_id": ev.event_id}
            )
    if cat_rows:
        attr = pd.concat([attr, pd.DataFrame(cat_rows)], ignore_index=True)
    return attr


def _lifecycle(
    cl: pd.DataFrame,
    pol: pd.DataFrame,
    handlers: pd.DataFrame,
    ch: pd.DataFrame,
    clauses: pd.DataFrame,
    cfg: SyntheticConfig,
    rng: np.random.Generator,
) -> pd.DataFrame:
    cl = cl.merge(pol, on="policy_id", how="left")
    n = len(cl)
    lp = [LINE_CATALOGUE[c] for c in cl["line"]]
    mu = np.array([x.sev_mu for x in lp])
    sig = np.array([x.sev_sigma for x in lp])
    z = (np.log(cl["ground_up"] / cl["_sev_scale"]) - mu) / sig  # standardised severity

    # Notification filter: excess layers only hear of losses that pierce (or nearly pierce) the attachment.
    notified = np.where(
        cl["is_excess"], cl["ground_up"] > 0.8 * cl["attachment"], cl["ground_up"] > 0.3 * cl["deductible"]
    )
    cl, z, lp = (
        cl[notified].reset_index(drop=True),
        z[notified],
        [x for x, k in zip(lp, notified, strict=True) if k],
    )
    n = len(cl)
    z, mu = np.asarray(z), mu[notified]

    cause = np.array([rng.choice(x.causes) for x in lp])
    cat = cl["event_id"].notna().to_numpy()
    for i in np.where(cat)[0]:  # cat losses have a weather-related cause where available
        opts = [
            c for c in lp[i].causes if c in ("windstorm", "heavy_weather", "storm", "flood", "water_damage")
        ]
        if opts:
            cause[i] = opts[0]
    cov_prob = np.where(cl["bespoke_wording"], 0.18, 0.07)
    coverage_issue = rng.random(n) < cov_prob
    cov_clause = [
        clause_for_cause(clauses, ln, cs) if ci else None
        for ln, cs, ci in zip(cl["line"], cause, coverage_issue, strict=True)
    ]
    nil_p = np.array([x.nil_prob for x in lp]) + 0.25 * coverage_issue
    is_nil = rng.random(n) < np.clip(nil_p, 0, 0.9)
    lit_p = expit(logit(np.array([x.litigation_prob for x in lp])) + 0.6 * z)
    litigated = (rng.random(n) < lit_p) & ~is_nil

    # handler: random member of the line's team
    team = cl["line"].map(TEAM_FOR_LINE)
    handler_id = np.empty(n, dtype=object)
    for t in team.unique():
        m = (team == t).to_numpy()
        handler_id[m] = rng.choice(handlers.loc[handlers["team"] == t, "handler_id"].to_numpy(), int(m.sum()))
    exp_years = (
        cl.assign(handler_id=handler_id)
        .merge(handlers, on="handler_id", how="left")["experience_years"]
        .to_numpy()
    )

    # potential outcomes (ground-up), our-share layer losses
    y0_gu = cl["ground_up"].to_numpy()
    _, y0_our = apply_policy_terms(y0_gu, cl["deductible"], cl["attachment"], cl["limit"], cl["line_share"])
    y0_our = np.where(is_nil, 0.0, y0_our)

    # initial case estimate (pre-treatment information) - litigated claims are under-reserved
    bias = np.where(litigated, -0.30, 0.05)
    err0 = rng.normal(bias, 0.7)
    fallback = np.exp(mu) * cl["_sev_scale"].to_numpy() * cl["line_share"].to_numpy() * 0.5
    initial = np.where(y0_our > 0, y0_our * np.exp(err0), fallback * rng.lognormal(0, 0.5, n))
    # Many FNOL reserves are line-standard default reserves carrying little severity signal.
    default_reserve = rng.random(n) < 0.45
    initial = np.where(default_reserve, fallback * 2.0, initial)
    initial = np.round(np.maximum(initial, 1_000.0), -2)

    # treatment: early specialist counsel (only for litigated claims), confounded by severity signal
    li = np.log(initial)
    li_std = (li - li.mean()) / (li.std() + 1e-9)
    heavy_line = cl["line"].isin(["DO", "PI", "FI"]).to_numpy()
    ps = expit(-0.4 + 0.9 * li_std + 0.04 * (exp_years - 12) + 0.5 * heavy_line)
    early_counsel = litigated & (rng.random(n) < ps)
    tau = np.where(
        litigated,
        cfg.early_counsel_true_effect * np.where(heavy_line, 1.5, 1.0) * (1 + 0.2 * np.tanh(z)),
        0.0,
    )
    y1_gu = y0_gu * np.exp(tau)
    _, y1_our = apply_policy_terms(y1_gu, cl["deductible"], cl["attachment"], cl["limit"], cl["line_share"])
    y1_our = np.where(is_nil, 0.0, y1_our)
    ultimate_our = np.where(early_counsel, y1_our, y0_our)
    is_nil = is_nil | (ultimate_our <= 0)  # e.g. loss within deductible / below attachment
    loss_100 = np.where(cl["line_share"] > 0, ultimate_our / cl["line_share"], 0.0)

    # reporting & settlement delays (days)
    rep_med = np.array([x.report_delay_months for x in lp]) * 30.4
    rep_days = rng.lognormal(np.log(rep_med), 0.8)
    da = (cl["placement_type"] == "delegated_authority").to_numpy()
    lag_map = dict(zip(ch["coverholder_id"], ch["bordereau_lag_mean_days"], strict=True))
    rep_days = rep_days + np.where(
        da, rng.exponential([lag_map.get(c, 0.0) or 1.0 for c in cl["coverholder_id"]]), 0
    )
    report_date = cl["loss_date"] + pd.to_timedelta(np.round(rep_days), "D")
    st_med = np.array([x.settle_delay_months for x in lp]) * 30.4
    st_med = (
        st_med
        * np.where(litigated, 1.6, 1.0)
        * np.exp(0.15 * z)
        * np.where(is_nil, 0.4, 1.0)
        * np.where(early_counsel, 0.9, 1.0)
    )
    settle_date = report_date + pd.to_timedelta(np.round(rng.lognormal(np.log(st_med), 0.6)) + 1, "D")

    out = pd.DataFrame(
        {
            "policy_id": cl["policy_id"],
            "loss_date": cl["loss_date"],
            "report_date": report_date,
            "settle_date": settle_date,
            "event_id": cl["event_id"],
            "cause_true": cause,
            "coverage_issue": coverage_issue,
            "coverage_clause_id": cov_clause,
            "is_nil": is_nil,
            "litigated": litigated,
            "early_counsel": early_counsel,
            "propensity_true": np.where(litigated, ps, 0.0),
            "handler_id": handler_id,
            "initial_reserve": initial,
            "ground_up": y0_gu,
            "y0_our": y0_our,
            "y1_our": y1_our,
            "tau_true": tau,
            "ultimate_our": ultimate_our,
            "ultimate_100": loss_100,
            "err0": err0,
            "sev_z": z,
        }
    )
    return out


# ----------------------------------------------------------------------------- development
def _quarter_ends(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    return pd.date_range(start=start, end=end, freq="QE")


def _transactions(cl: pd.DataFrame, valuation: pd.Timestamp, rng: np.random.Generator) -> pd.DataFrame:
    """Quarterly cumulative paid / incurred snapshots from report to settlement (or valuation)."""
    recs: list[tuple] = []
    beta = stats.beta(2.5, 1.0)
    for r in cl.itertuples(index=False):
        rep, st = pd.Timestamp(r.report_date), pd.Timestamp(r.settle_date)
        if rep > valuation:
            continue
        qe = _quarter_ends(rep, min(st, valuation) + pd.offsets.QuarterEnd(0))
        qe = qe[qe <= valuation]
        if len(qe) == 0:
            qe = pd.DatetimeIndex([min(rep + pd.offsets.QuarterEnd(0), valuation)])
        dur = max((st - rep).days, 1)
        for k, v in enumerate(qe):
            u = float(np.clip((v - rep).days / dur, 0, 1))
            closed = v >= st
            if r.is_nil:
                paid, inc = 0.0, (0.0 if closed else r.initial_reserve)
            elif closed:
                paid = inc = r.ultimate_our
            else:
                paid = r.ultimate_our * beta.cdf(u) * (0.85 if u < 1 else 1.0)
                err = r.err0 * (1 - u) + rng.normal(0, 0.08 * (1 - u))
                inc = max(paid, r.ultimate_our * np.exp(err)) if k > 0 else max(paid, r.initial_reserve)
            recs.append((r.claim_id, v, k, round(paid, 2), round(inc, 2), "closed" if closed else "open"))
            if closed:
                break
    tx = pd.DataFrame(
        recs, columns=["claim_id", "valuation_date", "report_dev_q", "paid_cum", "incurred_cum", "status"]
    )
    tx["case_reserve"] = (tx["incurred_cum"] - tx["paid_cum"]).clip(lower=0).round(2)
    return tx


# ----------------------------------------------------------------------------- orchestration
def generate_portfolio(cfg: SyntheticConfig | None = None) -> SyntheticPortfolio:
    """Generate a complete synthetic portfolio as at ``cfg.valuation_date``."""
    cfg = cfg or SyntheticConfig()
    rng = make_rng(cfg.seed)
    lines = cfg.lines or list(LINE_CATALOGUE)
    valuation = pd.Timestamp(cfg.valuation_date)
    log.info("Generating portfolio: %d policies, lines=%s, seed=%d", cfg.n_policies, lines, cfg.seed)

    clauses = clause_library()
    ch = _coverholders(cfg, rng)
    handlers = _handlers(cfg, rng)
    levs = _reference_levs(lines, rng)
    pol = _policies(cfg, lines, ch, levs, rng)
    events = _cat_events(cfg, rng)
    raw = _ground_up_events(pol, events, rng)
    life = _lifecycle(raw, pol, handlers, ch, clauses, cfg, rng)
    life.insert(0, "claim_id", [f"C{i:07d}" for i in range(1, len(life) + 1)])
    life = life.merge(
        pol.drop(columns=[c for c in pol.columns if c.startswith("_")]), on="policy_id", how="left"
    )
    life["accident_year"] = life["loss_date"].dt.year.astype(int)
    life["reported"] = life["report_date"] <= valuation

    tx = _transactions(life, valuation, rng)
    latest = tx.sort_values("valuation_date").groupby("claim_id").tail(1).set_index("claim_id")

    rep = life[life["reported"]].copy()
    rep["status"] = rep["claim_id"].map(latest["status"]).fillna("open")
    rep["paid_to_date"] = rep["claim_id"].map(latest["paid_cum"]).fillna(0.0)
    rep["incurred_to_date"] = rep["claim_id"].map(latest["incurred_cum"]).fillna(rep["initial_reserve"])
    rep["case_reserve"] = (rep["incurred_to_date"] - rep["paid_to_date"]).clip(lower=0)
    rep["close_date"] = rep["settle_date"].where(rep["settle_date"] <= valuation)
    # Structured cause coding is imperfect: some missing, some miscoded.
    coded = rep["cause_true"].to_numpy(dtype=object).copy()
    u = rng.random(len(rep))
    coded[u < 0.15] = "unknown"
    wrong = (u >= 0.15) & (u < 0.20)
    coded[wrong] = [rng.choice(LINE_CATALOGUE[ln].causes) for ln in rep.loc[wrong, "line"]]
    rep["cause_coded"] = coded

    claim_cols = [
        "claim_id",
        "policy_id",
        "line",
        "segment",
        "region",
        "currency",
        "placement_type",
        "coverholder_id",
        "uw_year",
        "accident_year",
        "loss_date",
        "report_date",
        "close_date",
        "status",
        "event_id",
        "cause_coded",
        "litigated",
        "early_counsel",
        "coverage_issue",
        "handler_id",
        "initial_reserve",
        "paid_to_date",
        "incurred_to_date",
        "case_reserve",
        "is_excess",
        "attachment",
        "deductible",
        "limit",
        "line_share",
        "is_lead",
        "bespoke_wording",
        "industry_sector",
        "insured_revenue_m",
        "risk_grade",
        "prior_claims_3y",
    ]
    claims = rep[claim_cols].reset_index(drop=True)
    truth_cols = [
        "claim_id",
        "policy_id",
        "line",
        "accident_year",
        "loss_date",
        "report_date",
        "settle_date",
        "reported",
        "cause_true",
        "is_nil",
        "coverage_clause_id",
        "ground_up",
        "ultimate_100",
        "ultimate_our",
        "y0_our",
        "y1_our",
        "tau_true",
        "propensity_true",
        "sev_z",
    ]
    truth = life[truth_cols].reset_index(drop=True)

    notes = (
        generate_notes(rep, valuation, rng)
        if cfg.generate_notes
        else pd.DataFrame(columns=["note_id", "claim_id", "note_date", "note_type", "text"])
    )

    # policy-clause mapping: all general + line clauses; bespoke wordings drop/alter some
    line_clause = pd.concat(
        [clauses_for_line(clauses, ln)[["clause_id"]].assign(line=ln) for ln in lines], ignore_index=True
    )
    policy_clauses = pol[["policy_id", "line", "bespoke_wording"]].merge(line_clause, on="line")
    amended = policy_clauses["bespoke_wording"].to_numpy() & (rng.random(len(policy_clauses)) < 0.2)
    policy_clauses["clause_status"] = np.where(amended, "amended", "standard")
    policy_clauses = policy_clauses[["policy_id", "clause_id", "clause_status"]]

    policies_pub = pol.drop(columns=[c for c in pol.columns if c.startswith("_")])
    policies_pub["true_expected_loss"] = pol["_true_el"].round(0)  # validation only
    meta = {"n_cat_events": len(events), "cat_events": events, "valuation_date": valuation}
    log.info(
        "Generated %d policies, %d claims (%d reported), %d transactions, %d notes",
        len(pol),
        len(truth),
        len(claims),
        len(tx),
        len(notes),
    )
    return SyntheticPortfolio(
        policies=policies_pub,
        claims=claims,
        transactions=tx,
        notes=notes,
        claims_truth=truth,
        handlers=handlers,
        coverholders=ch,
        clauses=clauses,
        policy_clauses=policy_clauses,
        config=cfg,
        meta=meta,
    )
