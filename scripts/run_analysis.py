"""Execute churn analysis SQL queries, export BI-ready CSVs, and build customer risk scores.

Reads the 6 queries from `sql/churn_analysis.sql`, runs them against `data/churn.db`,
prints formatted summary tables, exports each result to `data/analysis_outputs/`,
and materializes active subscriber risk scores into both SQLite (`customer_risk_scores`)
and `data/customer_risk_scores.csv`.
"""

from pathlib import Path
import re
import sqlite3
import pandas as pd

QUERY_OUTPUT_FILES = {
    "query_1_executive_kpis": ("Query 1: Executive KPIs", "01_executive_kpis.csv"),
    "query_2_city_leakage": ("Query 2: City-Level Revenue Leakage", "02_city_leakage.csv"),
    "query_3_plan_type_breakdown": ("Query 3: Plan Type Breakdown", "03_plan_type_breakdown.csv"),
    "query_4_operational_friction": ("Query 4: Operational Friction Impact", "04_operational_friction.csv"),
    "query_5_tenure_cohorts": ("Query 5: Tenure Cohort Analysis", "05_tenure_cohorts.csv"),
    "query_6_active_risk_scoring": ("Query 6: Active Customer Risk Tier Summary", "06_active_risk_summary.csv"),
}

RISK_SCORE_TABLE_SQL = """
WITH scored_active_customers AS (
    SELECT
        customer_id,
        city,
        plan_type,
        tenure_months,
        monthly_orders,
        late_deliveries_30d,
        support_tickets_30d,
        days_since_last_order,
        monthly_revenue_inr,
        (
            CASE
                WHEN late_deliveries_30d >= 3 THEN 30
                WHEN late_deliveries_30d = 2 THEN 20
                WHEN late_deliveries_30d = 1 THEN 10
                ELSE 0
            END
            + CASE
                WHEN support_tickets_30d >= 2 THEN 25
                WHEN support_tickets_30d = 1 THEN 12
                ELSE 0
            END
            + CASE
                WHEN days_since_last_order >= 21 THEN 30
                WHEN days_since_last_order >= 14 THEN 20
                WHEN days_since_last_order >= 7 THEN 10
                ELSE 0
            END
            + CASE
                WHEN plan_type = 'Monthly ₹199' THEN 15
                WHEN plan_type = 'Quarterly ₹499' THEN 8
                ELSE 0
            END
        ) AS risk_score
    FROM subscriptions
    WHERE is_churned = 0
)
SELECT
    customer_id,
    city,
    plan_type,
    tenure_months,
    monthly_orders,
    late_deliveries_30d,
    support_tickets_30d,
    days_since_last_order,
    risk_score,
    CASE
        WHEN risk_score >= 60 THEN 'High Risk'
        WHEN risk_score >= 30 THEN 'Medium Risk'
        ELSE 'Low Risk'
    END AS risk_tier,
    ROUND(monthly_revenue_inr, 2) AS monthly_revenue_inr
FROM scored_active_customers
ORDER BY risk_score DESC, monthly_revenue_inr DESC
"""


def parse_named_queries(sql_text: str) -> dict[str, str]:
    """Split a SQL file into named queries marked by `-- [query_name]` headers."""
    pattern = re.compile(r"^--\s*\[([a-zA-Z0-9_]+)\]\s*$", re.MULTILINE)
    matches = list(pattern.finditer(sql_text))
    if not matches:
        raise ValueError("No named query markers found in SQL file.")

    queries: dict[str, str] = {}
    for i, match in enumerate(matches):
        name = match.group(1)
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(sql_text)
        statement = sql_text[start:end].strip().rstrip(";")
        queries[name] = statement
    return queries


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    db_path = project_root / "data" / "churn.db"
    sql_path = project_root / "sql" / "churn_analysis.sql"
    outputs_dir = project_root / "data" / "analysis_outputs"
    risk_csv_path = project_root / "data" / "customer_risk_scores.csv"

    outputs_dir.mkdir(parents=True, exist_ok=True)
    sql_text = sql_path.read_text(encoding="utf-8")
    queries = parse_named_queries(sql_text)

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 140)

    with sqlite3.connect(db_path) as conn:
        for query_key, (title, filename) in QUERY_OUTPUT_FILES.items():
            if query_key not in queries:
                raise KeyError(f"Expected query '{query_key}' not found in {sql_path}")

            df = pd.read_sql_query(queries[query_key], conn)
            csv_out = outputs_dir / filename
            df.to_csv(csv_out, index=False, encoding="utf-8")

            print("\n" + "=" * 80)
            print(title)
            print("=" * 80)
            print(df.to_string(index=False))
            print(f"-> Saved to {csv_out}")

        # Build and persist active customer risk scores table + CSV
        conn.execute("DROP TABLE IF EXISTS customer_risk_scores")
        conn.execute(f"CREATE TABLE customer_risk_scores AS {RISK_SCORE_TABLE_SQL}")
        conn.commit()

        risk_df = pd.read_sql_query("SELECT * FROM customer_risk_scores", conn)
        risk_df.to_csv(risk_csv_path, index=False, encoding="utf-8")

    print("\n" + "=" * 80)
    print("ACTIVE CUSTOMER RISK SCORING EXPORT")
    print("=" * 80)
    print(f"SQLite table 'customer_risk_scores' rows: {len(risk_df):,}")
    print(f"Exported CSV: {risk_csv_path}")
    print("\nTop 5 Highest-Risk High-Value Active Customers:")
    print(
        risk_df[
            [
                "customer_id",
                "city",
                "plan_type",
                "late_deliveries_30d",
                "support_tickets_30d",
                "days_since_last_order",
                "risk_score",
                "risk_tier",
                "monthly_revenue_inr",
            ]
        ]
        .head(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
