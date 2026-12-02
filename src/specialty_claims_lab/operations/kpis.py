r"""Operational claims KPIs, implemented as DuckDB SQL over the canonical tables.

Includes a **delegated authority (DA) oversight** view: coverholders are compared on claim
frequency and loss ratio against portfolio expectations using funnel-plot style control limits.
For a coverholder with expected claim count :math:`E` (portfolio frequency by line x its
policy count), observed count :math:`O` is flagged if it falls outside Poisson limits
:math:`[q_{\alpha/2}(E), q_{1-\alpha/2}(E)]`. This separates genuine outliers from small-sample
noise - the classic failure mode of ranking coverholders on raw loss ratios.

Little's law (:math:`L=\lambda W`) is a consistency check between inventory, arrival rate and
cycle time in a stationary system.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from specialty_claims_lab.data.warehouse import ClaimsWarehouse


def inventory_over_time(wh: ClaimsWarehouse, freq: str = "quarter") -> pd.DataFrame:
    """Open inventory, new notifications and closures by period."""
    q = f"""
    WITH periods AS (
        SELECT DISTINCT date_trunc('{freq}', report_date) AS p FROM claims
    ),
    flows AS (
        SELECT p,
            (SELECT count(*) FROM claims c WHERE date_trunc('{freq}', c.report_date) = p) AS notified,
            (SELECT count(*) FROM claims c WHERE c.close_date IS NOT NULL AND date_trunc('{freq}', c.close_date) = p) AS closed,
            (SELECT count(*) FROM claims c WHERE c.report_date <= p + INTERVAL 3 MONTH - INTERVAL 1 DAY
                 AND (c.close_date IS NULL OR c.close_date > p + INTERVAL 3 MONTH - INTERVAL 1 DAY)) AS open_end
        FROM periods
    )
    SELECT * FROM flows ORDER BY p
    """
    return wh.sql(q)


def cycle_time_by_line(wh: ClaimsWarehouse) -> pd.DataFrame:
    return wh.sql("""
        SELECT line, count(*) AS closed_claims,
               median(date_diff('day', report_date, close_date)) AS median_days,
               quantile_cont(date_diff('day', report_date, close_date), 0.9) AS p90_days,
               avg(CASE WHEN litigated THEN 1 ELSE 0 END) AS pct_litigated
        FROM claims WHERE status = 'closed' GROUP BY line ORDER BY median_days DESC
    """)


def handler_workload(wh: ClaimsWarehouse) -> pd.DataFrame:
    return wh.sql("""
        SELECT h.handler_id, h.team, h.experience_years, h.capacity_open_claims,
               count(c.claim_id) FILTER (WHERE c.status = 'open') AS open_claims,
               sum(c.case_reserve) FILTER (WHERE c.status = 'open') AS open_reserve,
               count(c.claim_id) FILTER (WHERE c.status = 'open') / h.capacity_open_claims AS utilisation
        FROM handlers h LEFT JOIN claims c USING (handler_id)
        GROUP BY 1, 2, 3, 4 ORDER BY utilisation DESC
    """)


def littles_law_check(wh: ClaimsWarehouse, start: str, end: str) -> dict[str, float]:
    """Compare average inventory L with lambda * W over a window [start, end)."""
    r = wh.sql(f"""
        SELECT
          count(*) FILTER (WHERE report_date >= DATE '{start}' AND report_date < DATE '{end}')
              / date_diff('day', DATE '{start}', DATE '{end}') AS lam_per_day,
          avg(date_diff('day', report_date, close_date)) FILTER (WHERE report_date >= DATE '{start}'
              AND report_date < DATE '{end}' AND close_date IS NOT NULL) AS w_days_closed
        FROM claims
    """).iloc[0]
    days = pd.date_range(start, end, freq="MS")
    inv = [
        wh.sql(
            f"SELECT count(*) n FROM claims WHERE report_date <= DATE '{d.date()}' AND (close_date IS NULL OR close_date > DATE '{d.date()}')"
        )["n"].iloc[0]
        for d in days
    ]
    return {
        "lambda_per_day": float(r["lam_per_day"]),
        "W_days_closed_only": float(r["w_days_closed"]),
        "lambda_x_W": float(r["lam_per_day"] * r["w_days_closed"]),
        "L_avg_inventory": float(np.mean(inv)),
    }


def coverholder_monitoring(wh: ClaimsWarehouse, alpha: float = 0.05) -> pd.DataFrame:
    """Funnel-plot flags on claim frequency + incurred loss ratio and notification lag per coverholder."""
    df = wh.sql("""
        WITH line_freq AS (
            SELECT p.line, count(c.claim_id)::DOUBLE / count(DISTINCT p.policy_id) AS freq
            FROM policies p LEFT JOIN claims c USING (policy_id)
            WHERE p.placement_type = 'delegated_authority' GROUP BY p.line
        ),
        pol AS (
            SELECT p.coverholder_id, count(*) AS policies, sum(p.gross_premium) AS gwp, sum(f.freq) AS expected_claims
            FROM policies p JOIN line_freq f USING (line)
            WHERE p.placement_type = 'delegated_authority' GROUP BY 1
        ),
        clm AS (
            SELECT coverholder_id, count(*) AS claims, sum(incurred_to_date) AS incurred,
                   median(date_diff('day', loss_date, report_date)) AS median_notification_lag
            FROM claims WHERE placement_type = 'delegated_authority' GROUP BY 1
        )
        SELECT pol.*, coalesce(clm.claims, 0) AS claims, coalesce(clm.incurred, 0) AS incurred,
               clm.median_notification_lag
        FROM pol LEFT JOIN clm USING (coverholder_id) ORDER BY coverholder_id
    """)
    df["lo"] = stats.poisson.ppf(alpha / 2, df["expected_claims"])
    df["hi"] = stats.poisson.ppf(1 - alpha / 2, df["expected_claims"])
    df["ae_frequency"] = df["claims"] / df["expected_claims"]
    df["incurred_lr"] = df["incurred"] / df["gwp"]
    df["flag"] = np.select([df["claims"] > df["hi"], df["claims"] < df["lo"]], ["high", "low"], "in_control")
    return df
