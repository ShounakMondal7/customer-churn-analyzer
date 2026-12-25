# SQL Analysis & Interview Guide

**Project:** Quick-Commerce Subscription Churn & Revenue Leakage Analyzer  
**SQL File:** `sql/churn_analysis.sql`  
**Database:** `data/churn.db` (`subscriptions` & `customer_risk_scores`)  
**Runner Script:** `scripts/run_analysis.py`  

This guide explains the 6 SQL queries, the SQL concepts they demonstrate (`GROUP BY`, `CASE WHEN`, `RANK()`, and CTEs), and the real findings from our dataset in plain English so you can walk an interviewer through your work confidently.

---

## Quick SQL Concepts Cheat Sheet (How to Explain Them)

- **`GROUP BY`**: Combines individual customer rows into summary buckets (for example, one row per `city` or `plan_type`) so we can compute totals, counts, and averages for each group.
- **`CASE WHEN`**: Acts like an `if / else` statement inside SQL. We use it both for **conditional aggregation** (counting only churned revenue inside `SUM(...)`) and for **bucketing numbers into readable labels** (like `0`, `1-2`, `3+` late deliveries).
- **`RANK() OVER (ORDER BY ...)` (Window Function)**: Assigns a ranking (`1, 2, 3...`) across grouped results *without* collapsing rows. Unlike `LIMIT`, it lets us keep every city row while clearly labeling who ranks #1 in revenue loss.
- **CTE (`WITH ... AS (...)`)**: A Common Table Expression acts like a temporary named table inside one query. It breaks complex multi-step logic (calculate score → assign risk tier → summarize revenue at risk) into clean, readable steps.

---

## Query-by-Query Breakdown

### Query 1: Executive KPIs (`01_executive_kpis.csv`)
- **Business Question:** *"How big is our churn problem right now, and how much monthly revenue are we losing?"*
- **How the SQL Works:**
  - Uses `COUNT(*)` for total subscribers (`4,900`).
  - Uses `SUM(CASE WHEN is_churned = 1 THEN 1 ELSE 0 END)` to count churned users (`1,510`) vs. active users (`3,390`).
  - Divides `100.0 * SUM(is_churned) / COUNT(*)` (multiplying by `100.0` instead of `100` prevents integer division in SQLite).
  - Sums `monthly_revenue_inr` across churned rows only (`CASE WHEN is_churned = 1 THEN monthly_revenue_inr ELSE 0 END`) to quantify **Monthly Revenue Lost**.
- **Key Finding:** Overall churn is **30.82%**, causing **₹66,58,174.27** in monthly revenue leakage out of **₹2,52,02,085.89** total monthly revenue (**26.42%** leakage).

---

### Query 2: City-Level Leakage (`02_city_leakage.csv`)
- **Business Question:** *"Which cities are bleeding the most revenue, and which cities have the worst churn rate?"*
- **How the SQL Works:**
  - Uses `GROUP BY city` to aggregate subscriber metrics per city.
  - Uses the window function `RANK() OVER (ORDER BY SUM(CASE WHEN is_churned = 1 THEN monthly_revenue_inr ELSE 0 END) DESC)` to rank cities from #1 highest revenue lost downward.
- **Interview Tip (Why `RANK()` matters):** Notice that in SQL execution order, `GROUP BY` and `SUM()` run *before* window functions (`RANK()`), which is why we can rank directly on an aggregated `SUM(...)` expression.
- **Key Finding:**
  - **Bengaluru (#1)** loses the most absolute monthly revenue (**₹16,44,444.06** at `30.56%` churn) because it has the largest subscriber base.
  - **Noida (#5 in ₹ lost)** actually has the **highest churn rate (`34.49%`)**, flagging a local service quality problem worth investigating separately from volume.

---

### Query 3: Plan Type Breakdown (`03_plan_type_breakdown.csv`)
- **Business Question:** *"Do longer-term plans actually reduce churn and keep customers longer?"*
- **How the SQL Works:**
  - `GROUP BY plan_type` compares `Monthly ₹199`, `Quarterly ₹499`, and `Annual ₹1499` on subscriber volume, churn rate %, average tenure (`AVG(tenure_months)`), and revenue lost.
- **Key Finding:**
  - `Monthly ₹199` subscribers churn at **34.93%** (losing **₹42,01,829.77/month**) with an average tenure of **9.44 months**.
  - `Annual ₹1499` subscribers churn at only **21.33%** and stay an average of **16.41 months**.
  - **Recommendation:** Incentivize Monthly subscribers to upgrade to Quarterly or Annual plans after their first 2–3 months.

---

### Query 4: Operational Friction Impact (`04_operational_friction.csv`)
- **Business Question:** *"How strongly do late deliveries drive cancellations and support complaints?"*
- **How the SQL Works:**
  - Uses `CASE WHEN` to bucket `late_deliveries_30d` into `'0'`, `'1-2'`, and `'3+'`, then groups by that bucket (`GROUP BY late_delivery_bucket`) and orders naturally with `ORDER BY MIN(late_deliveries_30d)`.
- **Key Finding:**
  - **0 late deliveries:** only **7.46%** churn (`0.14` avg support tickets).
  - **1–2 late deliveries:** churn jumps to **31.18%** (`0.77` avg support tickets).
  - **3+ late deliveries:** churn spikes to **80.89%** (`1.94` avg support tickets), accounting for **₹31,57,743.90** in lost monthly revenue.
  - **Plain-English Story:** Delivery reliability is the #1 operational lever—customers who experience 3+ late deliveries in 30 days are more than **10x** as likely to churn as customers with zero late deliveries.

---

### Query 5: Tenure Cohort Analysis (`05_tenure_cohorts.csv`)
- **Business Question:** *"At what stage of the customer lifecycle are subscribers most likely to cancel?"*
- **How the SQL Works:**
  - Groups `tenure_months` with `CASE WHEN` into `'1-3m (New)'`, `'4-12m (Mid)'`, and `'13-24m (Loyal)'`, using `ORDER BY MIN(tenure_months)` so cohorts display in chronological order rather than alphabetical order.
- **Key Finding:**
  - **1–3m (New)** users have the highest churn rate at **39.10%**, compared to **32.16%** for **4–12m (Mid)** and **27.61%** for **13–24m (Loyal)**.
  - **Recommendation:** Focus onboarding check-ins and SLA protection (priority dispatch / instant apology credits for late orders) during a subscriber's first 90 days.

---

### Query 6: Active Customer Risk Scoring with CTEs (`06_active_risk_summary.csv` & `customer_risk_scores`)
- **Business Question:** *"Which active subscribers are most likely to churn next month, and how much monthly revenue is currently at risk?"*
- **Why Use a CTE Here?**
  Instead of nesting ugly subqueries inside subqueries, Query 6 uses two clean chained CTEs:
  1. `scored_active_customers`: Filters to active users (`WHERE is_churned = 0`, `3,390` users) and calculates a transparent `0–100` `risk_score`.
  2. `tiered_customers`: Maps `risk_score` into `High Risk`, `Medium Risk`, or `Low Risk`.
  3. Final `SELECT`: Groups by `risk_tier`, calculates `% of active base` using a window function (`SUM(COUNT(*)) OVER ()`), and totals `Monthly Revenue at Risk (₹)`.

#### Transparent 0–100 Risk Scoring Formula
We avoided a black-box ML model in SQL so business stakeholders can audit every point:

| Signal | Scoring Rule | Max Points | Why It Matters |
| :--- | :--- | :---: | :--- |
| `late_deliveries_30d` | `0` → 0, `1` → 10, `2` → 20, `3+` → 30 | **30** | Strongest operational trigger of churn. |
| `days_since_last_order` | `<7` → 0, `7–13` → 10, `14–20` → 20, `21+` → 30 | **30** | Detects silent disengagement before cancellation. |
| `support_tickets_30d` | `0` → 0, `1` → 12, `2+` → 25 | **25** | Unresolved complaints signal active frustration. |
| `plan_type` | `Annual ₹1499` → 0, `Quarterly ₹499` → 8, `Monthly ₹199` → 15 | **15** | Monthly users can cancel immediately with zero lock-in. |
| **Total Possible Score** | Sum of all 4 components | **100** | |

- **Risk Tier Thresholds & Results (3,390 Active Customers):**
  - **High Risk (`60–100`):** **364** customers (**10.74%** of active base) — **₹16,20,566.67/month** at risk (avg score `71.2`).
  - **Medium Risk (`30–59`):** **1,102** customers (**32.51%** of active base) — **₹57,20,269.74/month** at risk (avg score `42.3`).
  - **Low Risk (`0–29`):** **1,924** customers (**56.76%** of active base) — **₹1,12,03,075.21/month** healthy revenue (avg score `15.8`).

- **Actionable Retention Playbook:**
  Using the exported `data/customer_risk_scores.csv` (and SQLite table `customer_risk_scores`), the retention team can sort `High Risk` accounts by `monthly_revenue_inr` descending and target top-value at-risk users first with proactive apology credits or priority delivery guarantees.
