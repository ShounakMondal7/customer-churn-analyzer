-- ============================================================================
-- Quick-Commerce Subscription Churn & Revenue Leakage Analysis (SQLite)
-- Source table: subscriptions (in data/churn.db)
-- ============================================================================

-- [query_1_executive_kpis]
-- Query 1: Executive KPIs
-- Summarizes overall subscriber health, churn rate, total monthly revenue,
-- and monthly revenue already lost to churned accounts.
SELECT
    COUNT(*) AS total_subscribers,
    SUM(CASE WHEN is_churned = 0 THEN 1 ELSE 0 END) AS active_subscribers,
    SUM(CASE WHEN is_churned = 1 THEN 1 ELSE 0 END) AS churned_subscribers,
    ROUND(100.0 * SUM(is_churned) / COUNT(*), 2) AS churn_rate_pct,
    ROUND(SUM(monthly_revenue_inr), 2) AS total_monthly_revenue_inr,
    ROUND(SUM(CASE WHEN is_churned = 1 THEN monthly_revenue_inr ELSE 0 END), 2) AS monthly_revenue_lost_inr,
    ROUND(
        100.0 * SUM(CASE WHEN is_churned = 1 THEN monthly_revenue_inr ELSE 0 END)
        / SUM(monthly_revenue_inr),
        2
    ) AS revenue_leakage_pct
FROM subscriptions;


-- [query_2_city_leakage]
-- Query 2: City-Level Leakage
-- Breaks down churn rate and monthly revenue lost by city, ranked from
-- highest to lowest monthly revenue lost using RANK() window function.
SELECT
    RANK() OVER (
        ORDER BY SUM(CASE WHEN is_churned = 1 THEN monthly_revenue_inr ELSE 0 END) DESC
    ) AS revenue_loss_rank,
    city,
    COUNT(*) AS total_subscribers,
    SUM(is_churned) AS churned_subscribers,
    ROUND(100.0 * SUM(is_churned) / COUNT(*), 2) AS churn_rate_pct,
    ROUND(SUM(CASE WHEN is_churned = 1 THEN monthly_revenue_inr ELSE 0 END), 2) AS monthly_revenue_lost_inr,
    ROUND(SUM(monthly_revenue_inr), 2) AS total_monthly_revenue_inr
FROM subscriptions
GROUP BY city
ORDER BY revenue_loss_rank ASC;


-- [query_3_plan_type_breakdown]
-- Query 3: Plan Type Breakdown
-- Compares subscriber counts, churn rates, average tenure, and revenue lost
-- across Monthly ₹199, Quarterly ₹499, and Annual ₹1499 membership tiers.
SELECT
    plan_type,
    COUNT(*) AS total_subscribers,
    SUM(is_churned) AS churned_subscribers,
    ROUND(100.0 * SUM(is_churned) / COUNT(*), 2) AS churn_rate_pct,
    ROUND(AVG(tenure_months), 2) AS avg_tenure_months,
    ROUND(SUM(CASE WHEN is_churned = 1 THEN monthly_revenue_inr ELSE 0 END), 2) AS monthly_revenue_lost_inr,
    ROUND(SUM(monthly_revenue_inr), 2) AS total_monthly_revenue_inr
FROM subscriptions
GROUP BY plan_type
ORDER BY monthly_revenue_lost_inr DESC;


-- [query_4_operational_friction]
-- Query 4: Operational Friction Impact (Late Deliveries)
-- Groups late_deliveries_30d into 0, 1-2, and 3+ buckets using CASE WHEN
-- to measure how delivery delays accelerate churn and support tickets.
SELECT
    CASE
        WHEN late_deliveries_30d = 0 THEN '0'
        WHEN late_deliveries_30d BETWEEN 1 AND 2 THEN '1-2'
        ELSE '3+'
    END AS late_delivery_bucket,
    COUNT(*) AS total_subscribers,
    SUM(is_churned) AS churned_subscribers,
    ROUND(100.0 * SUM(is_churned) / COUNT(*), 2) AS churn_rate_pct,
    ROUND(AVG(support_tickets_30d), 2) AS avg_support_tickets_30d,
    ROUND(SUM(CASE WHEN is_churned = 1 THEN monthly_revenue_inr ELSE 0 END), 2) AS monthly_revenue_lost_inr
FROM subscriptions
GROUP BY late_delivery_bucket
ORDER BY MIN(late_deliveries_30d) ASC;


-- [query_5_tenure_cohorts]
-- Query 5: Tenure Cohort Analysis
-- Buckets tenure_months into New (1-3m), Mid (4-12m), and Loyal (13-24m)
-- cohorts to identify when subscribers are most likely to cancel.
SELECT
    CASE
        WHEN tenure_months BETWEEN 1 AND 3 THEN '1-3m (New)'
        WHEN tenure_months BETWEEN 4 AND 12 THEN '4-12m (Mid)'
        ELSE '13-24m (Loyal)'
    END AS tenure_cohort,
    COUNT(*) AS total_subscribers,
    SUM(is_churned) AS churned_subscribers,
    ROUND(100.0 * SUM(is_churned) / COUNT(*), 2) AS churn_rate_pct,
    ROUND(AVG(monthly_orders), 2) AS avg_monthly_orders,
    ROUND(SUM(CASE WHEN is_churned = 1 THEN monthly_revenue_inr ELSE 0 END), 2) AS monthly_revenue_lost_inr
FROM subscriptions
GROUP BY tenure_cohort
ORDER BY MIN(tenure_months) ASC;


-- [query_6_active_risk_scoring]
-- Query 6: Active Customer Risk Scoring (CTE)
-- Evaluates active customers (is_churned = 0) on a transparent 0-100 scale:
--   - Late deliveries (max 30 pts): 0 -> 0, 1 -> 10, 2 -> 20, 3+ -> 30
--   - Support tickets (max 25 pts): 0 -> 0, 1 -> 12, 2+ -> 25
--   - Inactivity days (max 30 pts): <7 -> 0, 7-13 -> 10, 14-20 -> 20, 21+ -> 30
--   - Plan flexibility (max 15 pts): Annual -> 0, Quarterly -> 8, Monthly -> 15
-- Risk Tiers: High Risk (60-100), Medium Risk (30-59), Low Risk (0-29)
WITH scored_active_customers AS (
    SELECT
        customer_id,
        city,
        plan_type,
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
),
tiered_customers AS (
    SELECT
        *,
        CASE
            WHEN risk_score >= 60 THEN 'High Risk'
            WHEN risk_score >= 30 THEN 'Medium Risk'
            ELSE 'Low Risk'
        END AS risk_tier
    FROM scored_active_customers
)
SELECT
    risk_tier,
    COUNT(*) AS active_customers,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct_of_active_base,
    ROUND(AVG(risk_score), 1) AS avg_risk_score,
    ROUND(SUM(monthly_revenue_inr), 2) AS monthly_revenue_at_risk_inr
FROM tiered_customers
GROUP BY risk_tier
ORDER BY
    CASE risk_tier
        WHEN 'High Risk' THEN 1
        WHEN 'Medium Risk' THEN 2
        ELSE 3
    END;
