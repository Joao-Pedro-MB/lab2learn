"""DuckDB 2.0 analytical SQL helpers, EXPLAIN inspector, CPM verifier & pharmacovigilance."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import duckdb
import polars as pl


def query_pl(
    con: duckdb.DuckDBPyConnection, sql: str, params: list[Any] | None = None
) -> pl.DataFrame:
    """Execute a DuckDB SQL query and return a Polars DataFrame."""
    rel = con.execute(sql, params) if params is not None else con.execute(sql)
    cols = [desc[0] for desc in (rel.description or [])]
    rows = rel.fetchall()
    if not cols:
        return pl.DataFrame()
    if not rows:
        return pl.DataFrame({c: [] for c in cols})
    return pl.DataFrame(rows, schema=cols, orient="row")


def explain_operators(con: duckdb.DuckDBPyConnection, sql: str, analyze: bool = False) -> list[str]:
    """Extract the physical operator names from DuckDB EXPLAIN / EXPLAIN ANALYZE output."""
    prefix = "EXPLAIN ANALYZE" if analyze else "EXPLAIN"
    rows = con.execute(f"{prefix} {sql}").fetchall()
    text = "\n".join(str(cell) for row in rows for cell in row).upper().replace(" ", "_")
    known_ops = [
        "HASH_JOIN",
        "NESTED_LOOP_JOIN",
        "PIECEWISE_MERGE_JOIN",
        "HASH_GROUP_BY",
        "PERFECT_HASH_GROUP_BY",
        "WINDOW",
        "FILTER",
        "PROJECTION",
        "SEQ_SCAN",
        "TABLE_SCAN",
        "ORDER_BY",
        "TOP_N",
        "RECURSIVE_CTE",
        "CTE_SCAN",
        "DELIM_JOIN",
        "MARK_JOIN",
    ]
    found = [op for op in known_ops if op in text]
    return found if found else ["PLAN_CAPTURED"]


@dataclass(frozen=True)
class SafetySignal:
    """Pharmacovigilance 2x2 disproportionality signal for a (drug, adverse_event) pair."""

    drug_name: str
    event_name: str
    a_both: int
    b_drug_other: int
    c_other_event: int
    d_neither: int
    prr: float
    ror: float
    ror_ci95_low: float
    ror_ci95_high: float
    ic: float


def compute_faers_safety_signals(
    con: duckdb.DuckDBPyConnection,
    min_cooccurrence: int = 10,
    top_n: int = 15,
) -> list[SafetySignal]:
    """Compute PRR, ROR (with 95% CI), and Bayesian Information Component (IC) in DuckDB SQL.

    Uses the standard FDA/WHO 2x2 contingency table over distinct patient reports:
      - a = patients taking Drug D AND experiencing Event E
      - b = patients taking Drug D WITHOUT Event E
      - c = patients NOT taking Drug D WITH Event E
      - d = patients with neither Drug D nor Event E
    """
    sql = """
    WITH
      drug_reports AS (
        SELECT DISTINCT person_id, drug_code
        FROM faers_drug_use
      ),
      event_reports AS (
        SELECT DISTINCT person_id, pathology_code
        FROM faers_sideeffect
      ),
      total_n AS (
        SELECT COUNT(DISTINCT person_id)::DOUBLE AS n_total
        FROM faers_demo
      ),
      drug_totals AS (
        SELECT drug_code, COUNT(*)::DOUBLE AS n_drug
        FROM drug_reports
        GROUP BY drug_code
      ),
      event_totals AS (
        SELECT pathology_code, COUNT(*)::DOUBLE AS n_event
        FROM event_reports
        GROUP BY pathology_code
      ),
      pairs AS (
        SELECT
          du.drug_code,
          se.pathology_code,
          COUNT(*)::DOUBLE AS a
        FROM drug_reports du
        JOIN event_reports se ON du.person_id = se.person_id
        GROUP BY du.drug_code, se.pathology_code
        HAVING COUNT(*) >= ?
      ),
      contingency AS (
        SELECT
          d.name AS drug_name,
          p.name AS event_name,
          CAST(pairs.a AS BIGINT) AS a,
          CAST(dt.n_drug - pairs.a AS BIGINT) AS b,
          CAST(et.n_event - pairs.a AS BIGINT) AS c,
          CAST(tn.n_total - dt.n_drug - et.n_event + pairs.a AS BIGINT) AS d,
          dt.n_drug,
          et.n_event,
          tn.n_total
        FROM pairs
        JOIN drug_totals dt ON pairs.drug_code = dt.drug_code
        JOIN event_totals et ON pairs.pathology_code = et.pathology_code
        JOIN faers_drug d ON pairs.drug_code = d.code
        JOIN faers_pathology p ON pairs.pathology_code = p.code
        CROSS JOIN total_n tn
        WHERE (dt.n_drug - pairs.a) > 0
          AND (et.n_event - pairs.a) > 0
          AND (tn.n_total - dt.n_drug - et.n_event + pairs.a) > 0
      )
    SELECT
      drug_name,
      event_name,
      a, b, c, d,
      (a / (a + b)::DOUBLE) / (c / (c + d)::DOUBLE) AS prr,
      (a * d)::DOUBLE / (b * c)::DOUBLE AS ror,
      LOG2((a + 0.5) / (((n_drug * n_event) / n_total) + 0.5)) AS ic
    FROM contingency
    ORDER BY ic DESC, a DESC
    LIMIT ?
    """
    rows = con.execute(sql, [min_cooccurrence, top_n]).fetchall()
    signals: list[SafetySignal] = []
    for drug_name, event_name, a, b, c, d, prr, ror, ic in rows:
        se_log_ror = math.sqrt(1.0 / a + 1.0 / b + 1.0 / c + 1.0 / d)
        log_ror = math.log(ror)
        signals.append(
            SafetySignal(
                drug_name=str(drug_name),
                event_name=str(event_name),
                a_both=int(a),
                b_drug_other=int(b),
                c_other_event=int(c),
                d_neither=int(d),
                prr=float(prr),
                ror=float(ror),
                ror_ci95_low=math.exp(log_ror - 1.96 * se_log_ror),
                ror_ci95_high=math.exp(log_ror + 1.96 * se_log_ror),
                ic=float(ic),
            )
        )
    return signals


def compute_cpm_schedule(con: duckdb.DuckDBPyConnection) -> pl.DataFrame:
    """Compute Critical Path Method (ES, EF, LS, LF, Slack, IsCritical) purely in DuckDB SQL."""
    sql = """
    WITH RECURSIVE
      forward_paths AS (
        SELECT
          t.id,
          t.duration_days,
          0 AS es,
          t.duration_days AS ef
        FROM task t
        WHERE NOT EXISTS (SELECT 1 FROM dependency d WHERE d.after = t.id)
        UNION ALL
        SELECT
          nxt.id,
          nxt.duration_days,
          fp.ef + dep.lag_days AS es,
          fp.ef + dep.lag_days + nxt.duration_days AS ef
        FROM forward_paths fp
        JOIN dependency dep ON dep.before = fp.id
        JOIN task nxt ON nxt.id = dep.after
      ),
      earliest AS (
        SELECT id, MAX(duration_days) AS duration_days, MAX(es) AS es, MAX(ef) AS ef
        FROM forward_paths
        GROUP BY id
      ),
      project_makespan AS (
        SELECT MAX(ef) AS total_days FROM earliest
      ),
      backward_paths AS (
        SELECT
          e.id,
          e.duration_days,
          pm.total_days AS lf,
          pm.total_days - e.duration_days AS ls
        FROM earliest e
        CROSS JOIN project_makespan pm
        WHERE NOT EXISTS (SELECT 1 FROM dependency d WHERE d.before = e.id)
        UNION ALL
        SELECT
          prev.id,
          prev.duration_days,
          bp.ls - dep.lag_days AS lf,
          bp.ls - dep.lag_days - prev.duration_days AS ls
        FROM backward_paths bp
        JOIN dependency dep ON dep.after = bp.id
        JOIN earliest prev ON prev.id = dep.before
      ),
      latest AS (
        SELECT id, MIN(ls) AS ls, MIN(lf) AS lf
        FROM backward_paths
        GROUP BY id
      )
    SELECT
      e.id,
      t.name,
      e.duration_days,
      e.es,
      e.ef,
      l.ls,
      l.lf,
      (l.ls - e.es) AS slack,
      (l.ls = e.es) AS is_critical
    FROM earliest e
    JOIN latest l ON e.id = l.id
    JOIN task t ON e.id = t.id
    ORDER BY e.es, e.id
    """
    return query_pl(con, sql)
