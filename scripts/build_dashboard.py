"""Build a self-contained two-stage interactive BI SaaS dashboard (`index.html`).

Stage 1 (Welcome / Data Selection Screen):
  - Upload Your Own CSV (drag-and-drop + file picker + 5-row template + privacy badge)
  - Choose from 3 realistic Indian subscription demo datasets:
      1. Quick-Commerce Membership (12 Indian Cities, 5,880 SQL-verified rows)
      2. OTT Streaming Subscriptions (10 Indian Cities, 1,500 rows)
      3. Fitness & Wellness Club Membership (10 Indian Cities, 1,200 rows)

Stage 2 (Interactive Analytics Dashboard):
  - City & Plan Type filters, 4 KPI cards, 4 Chart.js visualizations, Retention ROI
    Simulator, searchable/sortable High-Risk Watchlist with CSV export, and dynamic
    Key Business Recommendations.
  - Supports Light/Soft-Dark theme, A/A+/A++ accessibility scaling, and 7 Indian
    regional languages (en, hi, mr, kn, ta, te, bn).
"""

from pathlib import Path
import json
import re
import numpy as np
import pandas as pd


def assign_late_bucket(val: int) -> str:
    if val == 0:
        return "0"
    if val <= 2:
        return "1-2"
    return "3+"


def assign_tenure_cohort(months: int) -> str:
    if months <= 3:
        return "1-3m (New)"
    if months <= 12:
        return "4-12m (Mid)"
    return "13-24m (Loyal)"


def score_active_plan_points(plan_type: str) -> int:
    low = plan_type.lower()
    if "monthly" in low or "mobile" in low:
        return 15
    if "quarterly" in low or "super" in low:
        return 8
    return 0


def build_payload_from_tables(
    subs_df: pd.DataFrame,
    risk_df: pd.DataFrame,
    plans_order: list[str],
    watchlist_cap: int = 500,
) -> dict:
    """Aggregate a cleaned subscriptions + active risk DataFrame into compact dashboard cubes."""
    subs = subs_df.copy()
    subs["late_bucket"] = subs["late_deliveries_30d"].apply(assign_late_bucket)
    subs["tenure_cohort"] = subs["tenure_months"].apply(assign_tenure_cohort)
    subs["churned_revenue_inr"] = subs["monthly_revenue_inr"].where(subs["is_churned"] == 1, 0.0)

    subs_cube_df = (
        subs.groupby(["city", "plan_type", "late_bucket", "tenure_cohort"], as_index=False)
        .agg(
            subscribers=("customer_id", "count"),
            churned=("is_churned", "sum"),
            total_revenue=("monthly_revenue_inr", "sum"),
            lost_revenue=("churned_revenue_inr", "sum"),
        )
    )
    subs_cube_df["total_revenue"] = subs_cube_df["total_revenue"].round(2)
    subs_cube_df["lost_revenue"] = subs_cube_df["lost_revenue"].round(2)

    risk_cube_df = (
        risk_df.groupby(["city", "plan_type", "risk_tier"], as_index=False)
        .agg(
            customers=("customer_id", "count"),
            revenue_at_risk=("monthly_revenue_inr", "sum"),
        )
    )
    risk_cube_df["revenue_at_risk"] = risk_cube_df["revenue_at_risk"].round(2)

    high_risk_all_df = (
        risk_df[risk_df["risk_tier"] == "High Risk"][
            [
                "customer_id",
                "city",
                "plan_type",
                "late_deliveries_30d",
                "support_tickets_30d",
                "days_since_last_order",
                "risk_score",
                "monthly_revenue_inr",
            ]
        ]
        .sort_values(by=["risk_score", "monthly_revenue_inr"], ascending=[False, False])
        .reset_index(drop=True)
    )
    total_high_risk = int(len(high_risk_all_df))
    high_risk_df = high_risk_all_df.head(watchlist_cap)

    cities = sorted(subs["city"].unique().tolist())
    present_plans = set(subs["plan_type"].unique().tolist())
    ordered_plans = [p for p in plans_order if p in present_plans] + sorted(
        p for p in present_plans if p not in plans_order
    )

    return {
        "totalUniqueRows": int(len(subs)),
        "totalHighRiskCount": total_high_risk,
        "cities": cities,
        "plans": ordered_plans,
        "subsCube": subs_cube_df.to_dict(orient="records"),
        "riskCube": risk_cube_df.to_dict(orient="records"),
        "highRiskWatchlist": high_risk_df.to_dict(orient="records"),
    }


def score_synthetic_dataset(subs_df: pd.DataFrame) -> pd.DataFrame:
    """Compute transparent 0-100 risk scores and tiers for active rows (is_churned == 0)."""
    active = subs_df[subs_df["is_churned"] == 0].copy()

    late_pts = np.where(
        active["late_deliveries_30d"] >= 3,
        30,
        np.where(active["late_deliveries_30d"] == 2, 20, np.where(active["late_deliveries_30d"] == 1, 10, 0)),
    )
    ticket_pts = np.where(
        active["support_tickets_30d"] >= 2,
        25,
        np.where(active["support_tickets_30d"] == 1, 12, 0),
    )
    inact_pts = np.where(
        active["days_since_last_order"] >= 21,
        30,
        np.where(
            active["days_since_last_order"] >= 14,
            20,
            np.where(active["days_since_last_order"] >= 7, 10, 0),
        ),
    )
    plan_pts = active["plan_type"].apply(score_active_plan_points).to_numpy()

    active["risk_score"] = late_pts + ticket_pts + inact_pts + plan_pts
    active["risk_tier"] = np.where(
        active["risk_score"] >= 60,
        "High Risk",
        np.where(active["risk_score"] >= 30, "Medium Risk", "Low Risk"),
    )
    active["monthly_revenue_inr"] = active["monthly_revenue_inr"].round(2)
    return active


def generate_ott_demo() -> dict:
    """Generate a realistic 5,000-row Indian OTT Streaming demo dataset."""
    rng = np.random.default_rng(101)
    n = 5000
    cities = [
        "Mumbai", "Bengaluru", "Delhi", "Hyderabad", "Chennai",
        "Kolkata", "Pune", "Ahmedabad", "Jaipur", "Lucknow",
    ]
    city_weights = [0.19, 0.17, 0.15, 0.11, 0.09, 0.08, 0.08, 0.05, 0.04, 0.04]
    plans = ["Mobile ₹149", "Super ₹499", "Premium ₹1499"]
    plan_weights = [0.46, 0.34, 0.20]
    plan_mrr = {"Mobile ₹149": 149.0, "Super ₹499": 166.33, "Premium ₹1499": 299.0}

    chosen_cities = rng.choice(cities, size=n, p=city_weights)
    chosen_plans = rng.choice(plans, size=n, p=plan_weights)
    base_tenure = rng.integers(1, 18, size=n)
    tenure_boost = np.where(
        chosen_plans == "Premium ₹1499",
        rng.integers(3, 10, size=n),
        np.where(chosen_plans == "Super ₹499", rng.integers(1, 5, size=n), 0),
    )
    tenure_months = np.clip(base_tenure + tenure_boost, 1, 24)

    # Buffering/playback failure incidents in last 30 days
    late_deliveries_30d = rng.choice([0, 1, 2, 3, 4, 5], size=n, p=[0.46, 0.24, 0.14, 0.08, 0.05, 0.03])
    support_tickets_30d = np.clip(rng.poisson(lam=0.12 + 0.42 * late_deliveries_30d), 0, 5)
    days_since_last_order = np.clip(
        np.round(rng.exponential(scale=7.0, size=n) + late_deliveries_30d * 3.2 + support_tickets_30d * 2.5).astype(int),
        0,
        60,
    )

    addon_spend = np.where(chosen_plans == "Premium ₹1499", rng.uniform(120, 480, size=n), rng.uniform(0, 180, size=n))
    base_rev = np.array([plan_mrr[p] for p in chosen_plans])
    monthly_revenue_inr = np.round(base_rev + addon_spend, 2)

    plan_adj = np.where(chosen_plans == "Premium ₹1499", -0.80, np.where(chosen_plans == "Super ₹499", -0.25, 0.35))
    logit = -3.05 + 0.65 * late_deliveries_30d + 0.68 * support_tickets_30d + 0.08 * days_since_last_order - 0.04 * tenure_months + plan_adj
    is_churned = (rng.random(n) < (1.0 / (1.0 + np.exp(-logit)))).astype(int)

    df = pd.DataFrame(
        {
            "customer_id": [f"OTT-{200001 + i}" for i in range(n)],
            "city": chosen_cities,
            "plan_type": chosen_plans,
            "tenure_months": tenure_months,
            "late_deliveries_30d": late_deliveries_30d,
            "support_tickets_30d": support_tickets_30d,
            "days_since_last_order": days_since_last_order,
            "monthly_revenue_inr": monthly_revenue_inr,
            "is_churned": is_churned,
        }
    )
    risk_df = score_synthetic_dataset(df)
    return build_payload_from_tables(df, risk_df, plans)


def generate_fitness_demo() -> dict:
    """Generate a realistic 4,000-row Indian Fitness & Wellness Club demo dataset."""
    rng = np.random.default_rng(202)
    n = 4000
    cities = [
        "Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Gurugram",
        "Pune", "Chennai", "Noida", "Ahmedabad", "Jaipur",
    ]
    city_weights = [0.18, 0.17, 0.14, 0.10, 0.10, 0.09, 0.07, 0.06, 0.05, 0.04]
    plans = ["Monthly ₹999", "Quarterly ₹2499", "Annual ₹7999"]
    plan_weights = [0.48, 0.30, 0.22]
    plan_mrr = {"Monthly ₹999": 999.0, "Quarterly ₹2499": 833.0, "Annual ₹7999": 666.58}

    chosen_cities = rng.choice(cities, size=n, p=city_weights)
    chosen_plans = rng.choice(plans, size=n, p=plan_weights)
    base_tenure = rng.integers(1, 17, size=n)
    tenure_boost = np.where(
        chosen_plans == "Annual ₹7999",
        rng.integers(4, 11, size=n),
        np.where(chosen_plans == "Quarterly ₹2499", rng.integers(1, 6, size=n), 0),
    )
    tenure_months = np.clip(base_tenure + tenure_boost, 1, 24)

    # Missed / rescheduled trainer sessions or center issues in 30 days
    late_deliveries_30d = rng.choice([0, 1, 2, 3, 4], size=n, p=[0.44, 0.26, 0.15, 0.10, 0.05])
    support_tickets_30d = np.clip(rng.poisson(lam=0.14 + 0.40 * late_deliveries_30d), 0, 5)
    days_since_last_order = np.clip(
        np.round(rng.exponential(scale=8.5, size=n) + late_deliveries_30d * 3.0 + support_tickets_30d * 2.5).astype(int),
        0,
        65,
    )

    pt_addons = np.where(
        np.isin(chosen_cities, ["Mumbai", "Bengaluru", "Gurugram"]),
        rng.uniform(250, 1450, size=n),
        rng.uniform(100, 950, size=n),
    )
    base_rev = np.array([plan_mrr[p] for p in chosen_plans])
    monthly_revenue_inr = np.round(base_rev + pt_addons, 2)

    plan_adj = np.where(chosen_plans == "Annual ₹7999", -0.85, np.where(chosen_plans == "Quarterly ₹2499", -0.30, 0.30))
    logit = -2.95 + 0.58 * late_deliveries_30d + 0.65 * support_tickets_30d + 0.075 * days_since_last_order - 0.04 * tenure_months + plan_adj
    is_churned = (rng.random(n) < (1.0 / (1.0 + np.exp(-logit)))).astype(int)

    df = pd.DataFrame(
        {
            "customer_id": [f"FIT-{300001 + i}" for i in range(n)],
            "city": chosen_cities,
            "plan_type": chosen_plans,
            "tenure_months": tenure_months,
            "late_deliveries_30d": late_deliveries_30d,
            "support_tickets_30d": support_tickets_30d,
            "days_since_last_order": days_since_last_order,
            "monthly_revenue_inr": monthly_revenue_inr,
            "is_churned": is_churned,
        }
    )
    risk_df = score_synthetic_dataset(df)
    return build_payload_from_tables(df, risk_df, plans)


def build_all_demos(project_root: Path) -> dict:
    """Load the SQL-verified Quick-Commerce dataset plus OTT and Fitness demos."""
    subs_path = project_root / "data" / "clean_subscriptions.csv"
    risk_path = project_root / "data" / "customer_risk_scores.csv"
    kpi_path = project_root / "data" / "analysis_outputs" / "01_executive_kpis.csv"

    subs_df = pd.read_csv(subs_path, encoding="utf-8")
    risk_df = pd.read_csv(risk_path, encoding="utf-8")
    kpi_df = pd.read_csv(kpi_path, encoding="utf-8")

    expected_total = int(kpi_df.loc[0, "total_subscribers"])
    if len(subs_df) != expected_total:
        raise ValueError(
            f"Row mismatch between clean_subscriptions.csv ({len(subs_df)}) "
            f"and 01_executive_kpis.csv ({expected_total})."
        )

    qc_plans = ["Monthly ₹199", "Quarterly ₹499", "Annual ₹1499"]
    return {
        "quick_commerce": build_payload_from_tables(subs_df, risk_df, qc_plans),
        "ott_streaming": generate_ott_demo(),
        "fitness_club": generate_fitness_demo(),
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en" data-theme="light" data-text-size="normal">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>RetainPulse — Retention &amp; Revenue Intelligence</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Noto+Sans+Bengali:wght@400;600;700&family=Noto+Sans+Devanagari:wght@400;600;700&family=Noto+Sans+Kannada:wght@400;600;700&family=Noto+Sans+Tamil:wght@400;600;700&family=Noto+Sans+Telugu:wght@400;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap" rel="stylesheet" />
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.7/dist/chart.umd.min.js"></script>
  <style>
    :root {
      color-scheme: light;
      --bg: #FAF8F4;
      --surface: #FFFFFF;
      --surface-elevated: #FFFFFF;
      --surface-subtle: #F3EFE8;
      --surface-hover: #F7F4EE;
      --border: #E6E0D6;
      --border-strong: #D1C9BC;
      --text: #0F172A;
      --text-muted: #475569;
      --primary: #0F766E;
      --primary-hover: #0C625B;
      --primary-light: #D5F5F1;
      --primary-text: #0F766E;
      --accent: #E06D3E;
      --accent-light: #FDECE4;
      --accent-text: #B94E22;
      --secondary: #2E4B7C;
      --secondary-light: #E7EEF8;
      --secondary-text: #223A61;
      --danger: #DC2626;
      --danger-light: #FEF2F2;
      --danger-text: #B91C1C;
      --warning: #D97706;
      --warning-light: #FFFBEB;
      --warning-text: #B45309;
      --success: #059669;
      --success-light: #ECFDF5;
      --success-text: #047857;
      --sim-bg: linear-gradient(135deg, #FFFFFF 0%, #ECFDF5 100%);
      --sim-border: #A7F3D0;
      --nav-bg: rgba(250, 248, 244, 0.88);
      --glass-bg: rgba(255, 255, 255, 0.92);
      --ambient-1: rgba(15, 118, 110, 0.10);
      --ambient-2: rgba(224, 109, 62, 0.10);
      --shadow-sm: 0 1px 3px rgba(15, 23, 42, 0.05), 0 1px 2px rgba(15, 23, 42, 0.03);
      --shadow-md: 0 12px 30px -10px rgba(15, 23, 42, 0.10), 0 4px 12px -4px rgba(15, 23, 42, 0.05);
      --shadow-hover: 0 18px 36px -12px rgba(15, 23, 42, 0.14), 0 4px 12px -4px rgba(15, 23, 42, 0.05);
      --radius: 0.95rem;
      --sidebar-w: 15.25rem;
      --focus-ring: 0 0 0 3px rgba(15, 118, 110, 0.25);
    }

    html[data-theme="dark"] {
      color-scheme: dark;
      --bg: #0B1120;
      --surface: #111827;
      --surface-elevated: #162032;
      --surface-subtle: #1E293B;
      --surface-hover: #243247;
      --border: #263348;
      --border-strong: #3B4C66;
      --text: #F8FAFC;
      --text-muted: #CBD5E1;
      --primary: #14B8A6;
      --primary-hover: #2DD4BF;
      --primary-light: rgba(20, 184, 166, 0.16);
      --primary-text: #5EEAD4;
      --accent: #F59E0B;
      --accent-light: rgba(245, 158, 11, 0.16);
      --accent-text: #FCD34D;
      --secondary: #60A5FA;
      --secondary-light: rgba(96, 165, 250, 0.16);
      --secondary-text: #93C5FD;
      --danger: #F87171;
      --danger-light: rgba(248, 113, 113, 0.15);
      --danger-text: #FCA5A5;
      --warning: #F59E0B;
      --warning-light: rgba(245, 158, 11, 0.15);
      --warning-text: #FCD34D;
      --success: #34D399;
      --success-light: rgba(52, 211, 153, 0.15);
      --success-text: #6EE7B7;
      --sim-bg: linear-gradient(135deg, #111827 0%, #0E2A26 100%);
      --sim-border: #0F766E;
      --nav-bg: rgba(11, 17, 32, 0.86);
      --glass-bg: rgba(22, 32, 50, 0.90);
      --ambient-1: rgba(20, 184, 166, 0.14);
      --ambient-2: rgba(245, 158, 11, 0.10);
      --shadow-sm: 0 1px 3px rgba(0, 0, 0, 0.35);
      --shadow-md: 0 14px 32px -12px rgba(0, 0, 0, 0.55);
      --shadow-hover: 0 22px 44px -14px rgba(0, 0, 0, 0.65);
      --focus-ring: 0 0 0 3px rgba(45, 212, 191, 0.32);
    }

    html {
      font-size: 16px;
      scroll-behavior: smooth;
    }

    * {
      box-sizing: border-box;
      margin: 0;
      padding: 0;
    }

    body {
      font-family: 'Plus Jakarta Sans', 'Noto Sans Devanagari', 'Noto Sans Kannada', 'Noto Sans Tamil', 'Noto Sans Telugu', 'Noto Sans Bengali', system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
      background-color: var(--bg);
      color: var(--text);
      line-height: 1.55;
      -webkit-font-smoothing: antialiased;
      transition: background-color 0.2s ease, color 0.2s ease;
      overflow-x: hidden;
    }

    button, select, input {
      font-family: inherit;
    }

    button:focus-visible,
    select:focus-visible,
    input:focus-visible,
    a:focus-visible,
    th:focus-visible {
      outline: none;
      box-shadow: var(--focus-ring);
    }

    .hidden {
      display: none !important;
    }

    /* Shared Brand Logo */
    .rp-brand {
      display: inline-flex;
      align-items: center;
      gap: 0.6rem;
      text-decoration: none;
      color: var(--text);
      font-weight: 800;
      letter-spacing: -0.025em;
      font-size: 1.15rem;
      flex-shrink: 0;
    }

    .rp-brand-mark {
      width: 2rem;
      height: 2rem;
      flex-shrink: 0;
    }

    .rp-brand-sub {
      display: block;
      font-size: 0.68rem;
      font-weight: 600;
      letter-spacing: 0.04em;
      text-transform: uppercase;
      color: var(--text-muted);
      line-height: 1;
      margin-top: 0.15rem;
    }

    /* Shared Utility Controls */
    .utility-controls {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 0.5rem;
    }

    .a11y-group {
      display: inline-flex;
      align-items: center;
      background: var(--surface-subtle);
      border: 1px solid var(--border);
      border-radius: 0.6rem;
      padding: 0.18rem;
      gap: 0.12rem;
    }

    .a11y-btn {
      border: none;
      background: transparent;
      color: var(--text-muted);
      font-weight: 700;
      font-size: 0.78rem;
      padding: 0.34rem 0.55rem;
      border-radius: 0.42rem;
      cursor: pointer;
      line-height: 1.1;
      transition: background-color 0.15s ease, color 0.15s ease;
    }

    .a11y-btn:hover { color: var(--text); background: var(--surface); }
    .a11y-btn[aria-pressed="true"] { background: var(--primary); color: #FFFFFF; }

    .top-select {
      background: var(--surface-subtle);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 0.6rem;
      padding: 0.42rem 0.65rem;
      font-size: 0.82rem;
      font-weight: 600;
      cursor: pointer;
    }

    .top-select:hover { border-color: var(--border-strong); }

    .theme-toggle {
      display: inline-flex;
      align-items: center;
      gap: 0.35rem;
      background: var(--surface-subtle);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 0.6rem;
      padding: 0.42rem 0.72rem;
      font-size: 0.82rem;
      font-weight: 600;
      cursor: pointer;
      white-space: nowrap;
      transition: background-color 0.15s ease, border-color 0.15s ease;
    }

    .theme-toggle:hover {
      background: var(--surface-hover);
      border-color: var(--border-strong);
    }

    /* Buttons */
    .btn-primary {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 0.4rem;
      background: var(--primary);
      color: #FFFFFF;
      border: none;
      border-radius: 0.6rem;
      padding: 0.58rem 1.05rem;
      font-size: 0.86rem;
      font-weight: 700;
      cursor: pointer;
      white-space: nowrap;
      transition: background-color 0.15s ease, transform 0.15s ease, box-shadow 0.15s ease;
    }

    .btn-primary:hover {
      background: var(--primary-hover);
      transform: translateY(-1px);
    }

    .btn-pill {
      border-radius: 999px;
      padding: 0.52rem 1.15rem;
    }

    .btn-outline {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 0.4rem;
      background: var(--surface);
      color: var(--text);
      border: 1px solid var(--border-strong);
      border-radius: 0.6rem;
      padding: 0.54rem 0.95rem;
      font-size: 0.86rem;
      font-weight: 600;
      cursor: pointer;
      white-space: nowrap;
      transition: background-color 0.15s ease, border-color 0.15s ease;
    }

    .btn-outline:hover {
      background: var(--surface-hover);
      border-color: var(--primary);
    }

    .btn-hero-primary {
      display: inline-flex;
      align-items: center;
      gap: 0.45rem;
      background: var(--primary);
      color: #FFFFFF;
      border: none;
      border-radius: 999px;
      padding: 0.78rem 1.5rem;
      font-size: 0.94rem;
      font-weight: 700;
      cursor: pointer;
      box-shadow: 0 8px 20px -6px rgba(15, 118, 110, 0.45);
      transition: background-color 0.15s ease, transform 0.15s ease, box-shadow 0.15s ease;
    }

    .btn-hero-primary:hover {
      background: var(--primary-hover);
      transform: translateY(-2px);
      box-shadow: 0 12px 24px -6px rgba(15, 118, 110, 0.55);
    }

    .btn-hero-secondary {
      display: inline-flex;
      align-items: center;
      gap: 0.45rem;
      background: var(--surface);
      color: var(--text);
      border: 1px solid var(--border-strong);
      border-radius: 999px;
      padding: 0.76rem 1.35rem;
      font-size: 0.94rem;
      font-weight: 600;
      cursor: pointer;
      transition: background-color 0.15s ease, border-color 0.15s ease, transform 0.15s ease;
    }

    .btn-hero-secondary:hover {
      background: var(--surface-hover);
      border-color: var(--primary);
      transform: translateY(-1px);
    }

    /* Badges */
    .badge {
      display: inline-flex;
      align-items: center;
      padding: 0.24rem 0.68rem;
      border-radius: 999px;
      font-size: 0.74rem;
      font-weight: 700;
      line-height: 1.3;
      max-width: 100%;
    }

    .badge-danger { background: var(--danger-light); color: var(--danger-text); }
    .badge-primary { background: var(--primary-light); color: var(--primary-text); }
    .badge-accent { background: var(--accent-light); color: var(--accent-text); }
    .badge-secondary { background: var(--secondary-light); color: var(--secondary-text); }
    .badge-warning { background: var(--warning-light); color: var(--warning-text); }
    .badge-success { background: var(--success-light); color: var(--success-text); }

    /* =====================================================================
       STAGE 1: DEDICATED MARKETING LANDING PAGE (#landingView)
       ===================================================================== */
    .lp-shell {
      min-height: 100vh;
      background:
        radial-gradient(ellipse 65% 45% at 80% 4%, var(--ambient-1), transparent 65%),
        radial-gradient(ellipse 55% 40% at 8% 18%, var(--ambient-2), transparent 62%),
        var(--bg);
    }

    .lp-nav {
      position: sticky;
      top: 0;
      z-index: 60;
      background: var(--nav-bg);
      backdrop-filter: blur(12px);
      -webkit-backdrop-filter: blur(12px);
      border-bottom: 1px solid var(--border);
    }

    .lp-nav-inner {
      max-width: 1320px;
      margin: 0 auto;
      padding: 0.85rem 1.5rem;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 0.85rem 1.25rem;
    }

    .lp-links {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 1.35rem;
    }

    .lp-link {
      background: none;
      border: none;
      color: var(--text-muted);
      font-size: 0.88rem;
      font-weight: 600;
      text-decoration: none;
      cursor: pointer;
      padding: 0.25rem 0;
      transition: color 0.15s ease;
    }

    .lp-link:hover { color: var(--primary-text); }

    .lp-nav-right {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 0.55rem;
    }

    .lp-container {
      max-width: 1320px;
      margin: 0 auto;
      padding: 0 1.5rem;
    }

    /* Hero */
    .lp-hero {
      padding: 4.25rem 0 3.75rem;
      display: grid;
      grid-template-columns: minmax(0, 1.08fr) minmax(0, 0.92fr);
      gap: 3rem;
      align-items: center;
    }

    .lp-hero-left {
      display: flex;
      flex-direction: column;
      align-items: flex-start;
      gap: 1.25rem;
      min-width: 0;
    }

    .lp-pill {
      display: inline-flex;
      align-items: center;
      gap: 0.5rem;
      background: var(--primary-light);
      color: var(--primary-text);
      border: 1px solid rgba(15, 118, 110, 0.2);
      padding: 0.34rem 0.85rem;
      border-radius: 999px;
      font-size: 0.78rem;
      font-weight: 700;
      letter-spacing: 0.02em;
    }

    .lp-pill-dot {
      width: 0.48rem;
      height: 0.48rem;
      border-radius: 999px;
      background: var(--accent);
      flex-shrink: 0;
    }

    .lp-headline {
      font-size: 2.75rem;
      font-weight: 800;
      letter-spacing: -0.035em;
      line-height: 1.1;
      color: var(--text);
      overflow-wrap: break-word;
    }

    .lp-headline em {
      font-style: normal;
      color: var(--primary-text);
    }

    .lp-subheadline {
      font-size: 1.04rem;
      line-height: 1.65;
      color: var(--text-muted);
      max-width: 36rem;
    }

    .lp-ctas {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 0.85rem;
      margin-top: 0.25rem;
    }

    .lp-metrics {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 1rem;
      width: 100%;
      padding-top: 1.35rem;
      margin-top: 0.4rem;
      border-top: 1px solid var(--border);
    }

    .lp-metric-val {
      font-size: 1.25rem;
      font-weight: 800;
      color: var(--text);
      letter-spacing: -0.02em;
    }

    .lp-metric-lbl {
      font-size: 0.78rem;
      font-weight: 600;
      color: var(--text-muted);
      margin-top: 0.12rem;
    }

    /* Layered Product Preview Showcase */
    .lp-showcase {
      position: relative;
      padding: 1.6rem 0.6rem 2.2rem;
      min-width: 0;
    }

    .showcase-glow {
      position: absolute;
      inset: 10% 6%;
      background: radial-gradient(circle, var(--ambient-1) 0%, var(--ambient-2) 55%, transparent 78%);
      filter: blur(28px);
      pointer-events: none;
      z-index: 0;
    }

    .showcase-main {
      position: relative;
      z-index: 1;
      background: var(--surface-elevated);
      border: 1px solid var(--border);
      border-radius: 1.15rem;
      padding: 1.35rem;
      box-shadow: var(--shadow-hover);
      display: flex;
      flex-direction: column;
      gap: 1rem;
    }

    .showcase-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 0.75rem;
      padding-bottom: 0.75rem;
      border-bottom: 1px solid var(--border);
    }

    .showcase-dots {
      display: inline-flex;
      align-items: center;
      gap: 0.3rem;
    }

    .showcase-dots span {
      width: 0.5rem;
      height: 0.5rem;
      border-radius: 999px;
    }

    .showcase-dots span:nth-child(1) { background: var(--danger); }
    .showcase-dots span:nth-child(2) { background: var(--warning); }
    .showcase-dots span:nth-child(3) { background: var(--success); }

    .showcase-title {
      font-size: 0.84rem;
      font-weight: 700;
      color: var(--text);
      margin-left: 0.4rem;
    }

    .showcase-svg {
      width: 100%;
      height: 8.5rem;
      display: block;
    }

    .showcase-risk-labels {
      display: flex;
      justify-content: space-between;
      font-size: 0.74rem;
      font-weight: 600;
      color: var(--text-muted);
      gap: 0.5rem;
    }

    .showcase-risk-bar {
      display: flex;
      height: 0.6rem;
      border-radius: 999px;
      overflow: hidden;
      background: var(--border);
      gap: 2px;
      margin-top: 0.3rem;
    }

    .showcase-risk-bar .seg-high { background: var(--danger); }
    .showcase-risk-bar .seg-med { background: var(--warning); }
    .showcase-risk-bar .seg-low { background: var(--success); }

    .floating-card {
      position: relative;
      z-index: 2;
      background: var(--glass-bg);
      backdrop-filter: blur(12px);
      -webkit-backdrop-filter: blur(12px);
      border: 1px solid var(--border);
      border-radius: 0.85rem;
      padding: 0.8rem 1rem;
      box-shadow: var(--shadow-md);
      display: flex;
      align-items: center;
      gap: 0.75rem;
    }

    .floating-row {
      position: relative;
      z-index: 2;
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 0.85rem;
      margin-top: -1.15rem;
      padding: 0 0.75rem;
    }

    .float-icon {
      width: 2.25rem;
      height: 2.25rem;
      border-radius: 0.6rem;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      flex-shrink: 0;
    }

    .float-icon.alert { background: var(--danger-light); color: var(--danger-text); }
    .float-icon.roi { background: var(--success-light); color: var(--success-text); }
    .float-icon svg { width: 1.15rem; height: 1.15rem; }

    .float-lbl {
      font-size: 0.7rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--text-muted);
    }

    .float-val {
      font-size: 1rem;
      font-weight: 800;
      color: var(--text);
      line-height: 1.2;
    }

    .float-sub {
      font-size: 0.72rem;
      color: var(--text-muted);
    }

    /* Sections */
    .lp-section {
      padding: 3.5rem 0;
      scroll-margin-top: 5rem;
    }

    .lp-sec-head {
      max-width: 42rem;
      margin-bottom: 2rem;
    }

    .lp-sec-eyebrow {
      font-size: 0.75rem;
      font-weight: 800;
      text-transform: uppercase;
      letter-spacing: 0.07em;
      color: var(--accent-text);
      margin-bottom: 0.45rem;
    }

    .lp-sec-head h2 {
      font-size: 1.85rem;
      font-weight: 800;
      letter-spacing: -0.025em;
      line-height: 1.2;
      color: var(--text);
      margin-bottom: 0.45rem;
    }

    .lp-sec-head p {
      font-size: 0.96rem;
      color: var(--text-muted);
    }

    /* Asymmetric Capabilities Bento Grid */
    .bento-grid {
      display: grid;
      grid-template-columns: repeat(12, minmax(0, 1fr));
      gap: 1.15rem;
    }

    .bento-card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 1.05rem;
      padding: 1.65rem;
      box-shadow: var(--shadow-sm);
      display: flex;
      flex-direction: column;
      gap: 0.85rem;
      transition: transform 0.18s ease, box-shadow 0.18s ease, border-color 0.18s ease;
      min-width: 0;
    }

    .bento-card:hover {
      transform: translateY(-3px);
      box-shadow: var(--shadow-hover);
      border-color: var(--primary);
    }

    .bento-wide { grid-column: span 7; }
    .bento-narrow { grid-column: span 5; }

    .bento-icon {
      width: 2.75rem;
      height: 2.75rem;
      border-radius: 0.75rem;
      display: inline-flex;
      align-items: center;
      justify-content: center;
    }

    .bento-icon svg { width: 1.35rem; height: 1.35rem; }
    .bento-icon.teal { background: var(--primary-light); color: var(--primary-text); }
    .bento-icon.coral { background: var(--accent-light); color: var(--accent-text); }
    .bento-icon.indigo { background: var(--secondary-light); color: var(--secondary-text); }
    .bento-icon.emerald { background: var(--success-light); color: var(--success-text); }

    .bento-card h3 {
      font-size: 1.14rem;
      font-weight: 800;
      color: var(--text);
      letter-spacing: -0.015em;
    }

    .bento-card p {
      font-size: 0.9rem;
      color: var(--text-muted);
      line-height: 1.58;
    }

    .bento-tag {
      margin-top: auto;
      font-size: 0.75rem;
      font-weight: 700;
      color: var(--primary-text);
    }

    /* 3-Step How It Works */
    .how-grid {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 1.15rem;
    }

    .how-card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 1rem;
      padding: 1.5rem;
      box-shadow: var(--shadow-sm);
      display: flex;
      flex-direction: column;
      gap: 0.65rem;
      transition: transform 0.15s ease, border-color 0.15s ease;
      min-width: 0;
    }

    .how-card:hover {
      transform: translateY(-2px);
      border-color: var(--primary);
    }

    .how-num {
      width: 2.15rem;
      height: 2.15rem;
      border-radius: 0.6rem;
      background: var(--primary-light);
      color: var(--primary-text);
      font-size: 0.88rem;
      font-weight: 800;
      display: inline-flex;
      align-items: center;
      justify-content: center;
    }

    .how-card h3 {
      font-size: 1.02rem;
      font-weight: 700;
      color: var(--text);
    }

    .how-card p {
      font-size: 0.88rem;
      color: var(--text-muted);
      line-height: 1.52;
    }

    /* Final CTA Banner */
    .lp-cta-banner {
      margin: 2rem 0 3rem;
      background: linear-gradient(135deg, #0F766E 0%, #115E59 55%, #1E3A5F 100%);
      color: #FFFFFF;
      border-radius: 1.25rem;
      padding: 2.75rem 2.25rem;
      text-align: center;
      box-shadow: var(--shadow-hover);
      display: flex;
      flex-direction: column;
      align-items: center;
      gap: 1rem;
    }

    .lp-cta-banner h2 {
      font-size: 1.9rem;
      font-weight: 800;
      letter-spacing: -0.025em;
      max-width: 38rem;
    }

    .lp-cta-banner p {
      font-size: 0.96rem;
      color: #E2F1EF;
      max-width: 34rem;
    }

    .btn-cta-light {
      display: inline-flex;
      align-items: center;
      gap: 0.45rem;
      background: #FFFFFF;
      color: #0F172A;
      border: none;
      border-radius: 999px;
      padding: 0.82rem 1.7rem;
      font-size: 0.95rem;
      font-weight: 800;
      cursor: pointer;
      box-shadow: 0 8px 20px rgba(0, 0, 0, 0.2);
      transition: transform 0.15s ease, box-shadow 0.15s ease;
    }

    .btn-cta-light:hover {
      transform: translateY(-2px);
      box-shadow: 0 12px 26px rgba(0, 0, 0, 0.28);
    }

    /* Author Footer */
    .lp-footer {
      border-top: 1px solid var(--border);
      padding: 1.75rem 0 2.5rem;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 1rem 1.5rem;
    }

    .author-credit {
      font-size: 0.9rem;
      font-weight: 700;
      color: var(--text);
    }

    .author-links {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 0.9rem;
      margin-top: 0.3rem;
      font-size: 0.84rem;
    }

    .author-link {
      color: var(--primary-text);
      text-decoration: none;
      font-weight: 600;
      display: inline-flex;
      align-items: center;
      gap: 0.35rem;
    }

    .author-link:hover { text-decoration: underline; }

    .tech-tags {
      display: flex;
      flex-wrap: wrap;
      gap: 0.45rem;
    }

    .tech-tag {
      font-size: 0.74rem;
      font-weight: 700;
      color: var(--text-muted);
      background: var(--surface-subtle);
      border: 1px solid var(--border);
      padding: 0.24rem 0.65rem;
      border-radius: 999px;
    }

    /* =====================================================================
       STAGE 3: LEFT-SIDEBAR SAAS WORKSPACE (#workspaceView)
       ===================================================================== */
    .ws-shell {
      display: flex;
      min-height: 100vh;
      background: var(--bg);
    }

    .ws-sidebar {
      width: var(--sidebar-w);
      flex-shrink: 0;
      background: var(--surface);
      border-right: 1px solid var(--border);
      display: flex;
      flex-direction: column;
      padding: 1.15rem 0.9rem;
      position: sticky;
      top: 0;
      height: 100vh;
      overflow-y: auto;
      z-index: 80;
      transition: transform 0.22s ease, background-color 0.2s ease;
    }

    .ws-sidebar-brand {
      padding: 0.2rem 0.4rem 1rem;
      border-bottom: 1px solid var(--border);
      margin-bottom: 0.95rem;
    }

    .ws-profile {
      display: flex;
      align-items: center;
      gap: 0.65rem;
      width: 100%;
      text-align: left;
      background: var(--surface-subtle);
      border: 1px solid var(--border);
      border-radius: 0.75rem;
      padding: 0.65rem 0.75rem;
      margin-bottom: 1rem;
      cursor: pointer;
      color: inherit;
      transition: background-color 0.16s ease, border-color 0.16s ease, transform 0.12s ease;
    }

    .ws-profile:hover {
      background: var(--surface-hover);
      border-color: var(--primary);
    }

    .ws-profile-chevron {
      flex-shrink: 0;
      width: 0.95rem;
      height: 0.95rem;
      color: var(--text-muted);
      opacity: 0.78;
      transition: color 0.16s ease, opacity 0.16s ease;
    }

    .ws-profile:hover .ws-profile-chevron {
      color: var(--primary-text);
      opacity: 1;
    }

    .ws-avatar {
      width: 2.15rem;
      height: 2.15rem;
      border-radius: 999px;
      background: var(--primary);
      color: #FFFFFF;
      font-size: 0.8rem;
      font-weight: 800;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      flex-shrink: 0;
    }

    .ws-user-meta {
      min-width: 0;
      flex: 1;
    }

    .ws-user-name {
      font-size: 0.84rem;
      font-weight: 700;
      color: var(--text);
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }

    .ws-user-role {
      font-size: 0.72rem;
      color: var(--text-muted);
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }

    .ws-nav-label {
      font-size: 0.68rem;
      font-weight: 800;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--text-muted);
      padding: 0.35rem 0.55rem 0.35rem;
    }

    .ws-nav {
      display: flex;
      flex-direction: column;
      gap: 0.25rem;
    }

    .ws-nav-item {
      width: 100%;
      display: flex;
      align-items: center;
      gap: 0.6rem;
      background: transparent;
      border: none;
      color: var(--text-muted);
      font-size: 0.84rem;
      font-weight: 600;
      padding: 0.58rem 0.7rem;
      border-radius: 0.6rem;
      cursor: pointer;
      text-align: left;
      transition: background-color 0.15s ease, color 0.15s ease;
    }

    .ws-nav-item svg {
      width: 1.05rem;
      height: 1.05rem;
      flex-shrink: 0;
    }

    .ws-nav-item:hover:not(:disabled) {
      background: var(--surface-subtle);
      color: var(--text);
    }

    .ws-nav-item.active {
      background: var(--primary-light);
      color: var(--primary-text);
      font-weight: 700;
    }

    .ws-nav-item:disabled {
      opacity: 0.46;
      cursor: not-allowed;
    }

    .ws-sidebar-footer {
      margin-top: auto;
      padding-top: 0.9rem;
      border-top: 1px solid var(--border);
      display: flex;
      flex-direction: column;
      gap: 0.25rem;
    }

    .ws-nav-item.danger:hover {
      background: var(--danger-light);
      color: var(--danger-text);
    }

    .ws-content {
      flex: 1;
      min-width: 0;
      display: flex;
      flex-direction: column;
    }

    .ws-topbar {
      position: sticky;
      top: 0;
      z-index: 50;
      background: var(--nav-bg);
      backdrop-filter: blur(10px);
      -webkit-backdrop-filter: blur(10px);
      border-bottom: 1px solid var(--border);
      padding: 0.7rem 1.4rem;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 0.75rem;
    }

    .ws-topbar-left {
      display: flex;
      align-items: center;
      gap: 0.7rem;
      min-width: 0;
    }

    .ws-menu-btn {
      display: none;
      background: var(--surface-subtle);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 0.55rem;
      padding: 0.42rem 0.58rem;
      font-size: 1rem;
      cursor: pointer;
    }

    .ws-dataset-pill {
      display: inline-flex;
      align-items: center;
      gap: 0.4rem;
      font-size: 0.8rem;
      font-weight: 700;
      color: var(--text);
      background: var(--surface);
      border: 1px solid var(--border);
      padding: 0.34rem 0.78rem;
      border-radius: 999px;
      max-width: 24rem;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }

    .ws-pill-dot {
      width: 0.46rem;
      height: 0.46rem;
      border-radius: 999px;
      background: var(--text-muted);
      flex-shrink: 0;
    }

    .ws-pill-dot.live { background: var(--success); }

    .ws-main {
      padding: 1.45rem 1.5rem 2.75rem;
      max-width: 1320px;
      width: 100%;
      margin: 0 auto;
    }

    .ws-mobile-backdrop {
      display: none;
      position: fixed;
      inset: 0;
      background: rgba(11, 17, 32, 0.55);
      z-index: 75;
    }

    .ws-mobile-backdrop.open { display: block; }

    /* Data Hub Cards inside Workspace */
    .hub-head {
      margin-bottom: 1.25rem;
    }

    .hub-head h2 {
      font-size: 1.45rem;
      font-weight: 800;
      letter-spacing: -0.02em;
      color: var(--text);
      margin-bottom: 0.25rem;
    }

    .hub-head p {
      font-size: 0.92rem;
      color: var(--text-muted);
    }

    .welcome-grid {
      display: grid;
      grid-template-columns: minmax(18rem, 0.95fr) minmax(22rem, 1.25fr);
      gap: 1.25rem;
      align-items: stretch;
    }

    .welcome-card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 1.45rem;
      box-shadow: var(--shadow-sm);
      display: flex;
      flex-direction: column;
      gap: 1rem;
      min-width: 0;
    }

    .welcome-card-head {
      display: flex;
      flex-wrap: wrap;
      align-items: flex-start;
      justify-content: space-between;
      gap: 0.65rem;
    }

    .welcome-card-head h3 {
      font-size: 1.08rem;
      font-weight: 800;
      color: var(--text);
      margin-bottom: 0.18rem;
    }

    .welcome-card-head p {
      font-size: 0.84rem;
      color: var(--text-muted);
    }

    .dropzone {
      flex: 1;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      text-align: center;
      gap: 0.8rem;
      padding: 1.85rem 1.25rem;
      border: 2px dashed var(--border-strong);
      border-radius: 0.85rem;
      background: var(--surface-subtle);
      transition: border-color 0.2s ease, background-color 0.2s ease;
    }

    .dropzone.drag-over {
      border-color: var(--primary);
      background: var(--primary-light);
    }

    .dropzone-icon {
      width: 3rem;
      height: 3rem;
      border-radius: 0.85rem;
      background: var(--primary-light);
      color: var(--primary-text);
      display: inline-flex;
      align-items: center;
      justify-content: center;
    }

    .dropzone-icon svg { width: 1.5rem; height: 1.5rem; }
    .dropzone-title { font-size: 0.96rem; font-weight: 700; color: var(--text); }
    .dropzone-hint { font-size: 0.82rem; color: var(--text-muted); max-width: 25rem; }
    .dropzone-mapper-note {
      font-size: 0.76rem;
      font-weight: 600;
      color: var(--secondary-text);
      background: var(--secondary-light);
      padding: 0.25rem 0.65rem;
      border-radius: 999px;
    }
    .dropzone-actions { display: flex; flex-wrap: wrap; justify-content: center; gap: 0.6rem; margin-top: 0.2rem; }

    .demo-list { display: flex; flex-direction: column; gap: 0.8rem; flex: 1; justify-content: space-between; }

    .demo-item {
      background: var(--surface-subtle);
      border: 1px solid var(--border);
      border-radius: 0.85rem;
      padding: 0.95rem 1.1rem;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 0.8rem;
      transition: border-color 0.15s ease, transform 0.15s ease, background-color 0.15s ease;
    }

    .demo-item:hover {
      border-color: var(--primary);
      background: var(--surface-hover);
      transform: translateY(-1px);
    }

    .demo-left { display: flex; align-items: flex-start; gap: 0.8rem; flex: 1 1 15rem; min-width: 0; }
    .demo-icon {
      width: 2.4rem;
      height: 2.4rem;
      border-radius: 0.62rem;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      flex-shrink: 0;
    }
    .demo-icon.qc { background: var(--primary-light); color: var(--primary-text); }
    .demo-icon.ott { background: var(--secondary-light); color: var(--secondary-text); }
    .demo-icon.fit { background: var(--accent-light); color: var(--accent-text); }
    .demo-icon svg { width: 1.2rem; height: 1.2rem; }
    .demo-meta { flex: 1; min-width: 0; }
    .demo-title-row { display: flex; flex-wrap: wrap; align-items: center; gap: 0.45rem; margin-bottom: 0.2rem; }
    .demo-title-row h4 { font-size: 0.95rem; font-weight: 700; color: var(--text); }
    .demo-meta p { font-size: 0.81rem; color: var(--text-muted); margin-bottom: 0.35rem; }
    .demo-plan-pills { display: flex; flex-wrap: wrap; gap: 0.32rem; }
    .plan-chip {
      font-size: 0.69rem;
      font-weight: 600;
      color: var(--text-muted);
      background: var(--surface);
      border: 1px solid var(--border);
      padding: 0.1rem 0.45rem;
      border-radius: 999px;
    }

    .dataset-error {
      padding: 0.7rem 0.95rem;
      border-radius: 0.55rem;
      background: var(--danger-light);
      color: var(--danger-text);
      border: 1px solid var(--danger);
      font-size: 0.84rem;
      font-weight: 600;
      display: none;
    }
    .dataset-error.visible { display: block; }

    /* Dashboard Sections */
    .ws-section {
      scroll-margin-top: 4.75rem;
    }

    .role-focus-bar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 0.7rem 1rem;
      background: var(--surface-subtle);
      border: 1px solid var(--border);
      border-left: 4px solid var(--primary);
      border-radius: var(--radius);
      padding: 0.78rem 1.15rem;
      margin-bottom: 1rem;
      box-shadow: var(--shadow-sm);
    }

    .role-focus-meta {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 0.45rem 0.7rem;
      flex: 1 1 18rem;
      min-width: 0;
    }

    .role-focus-eyebrow {
      font-size: 0.68rem;
      font-weight: 800;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--text-muted);
    }

    .role-focus-desc {
      font-size: 0.84rem;
      color: var(--text-muted);
      line-height: 1.4;
      overflow-wrap: break-word;
    }

    .role-focus-actions {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 0.45rem;
    }

    .role-focus-btn {
      display: inline-flex;
      align-items: center;
      gap: 0.35rem;
      background: var(--surface);
      color: var(--text);
      border: 1px solid var(--border-strong);
      border-radius: 0.55rem;
      padding: 0.42rem 0.78rem;
      font-size: 0.8rem;
      font-weight: 700;
      cursor: pointer;
      text-decoration: none;
      white-space: nowrap;
      transition: background-color 0.15s ease, border-color 0.15s ease, color 0.15s ease;
    }

    .role-focus-btn:hover {
      background: var(--primary-light);
      border-color: var(--primary);
      color: var(--primary-text);
    }

    .role-focus-btn.primary {
      background: var(--primary);
      border-color: var(--primary);
      color: #FFFFFF;
    }

    .role-focus-btn.primary:hover {
      background: var(--primary-hover);
      border-color: var(--primary-hover);
      color: #FFFFFF;
    }

    @keyframes rpSectionPulse {
      0% { box-shadow: 0 0 0 0 rgba(15, 118, 110, 0.38); border-color: var(--primary); }
      65% { box-shadow: 0 0 0 6px rgba(15, 118, 110, 0); border-color: var(--primary); }
      100% { box-shadow: var(--shadow-sm); }
    }

    .section-highlight {
      animation: rpSectionPulse 1.15s ease-out;
    }

    .active-bar {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 1rem 1.3rem;
      margin-bottom: 1.25rem;
      box-shadow: var(--shadow-sm);
      display: flex;
      flex-direction: column;
      gap: 0.9rem;
    }

    .active-dataset-row {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 0.75rem 1rem;
      padding-bottom: 0.85rem;
      border-bottom: 1px solid var(--border);
    }

    .active-dataset-info {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 0.6rem;
      flex: 1 1 16rem;
      min-width: 0;
    }

    .dataset-name-label { font-size: 0.94rem; font-weight: 700; color: var(--text); }
    .dataset-status { font-size: 0.83rem; color: var(--text-muted); overflow-wrap: break-word; }
    .toolbar-actions { display: flex; flex-wrap: wrap; align-items: center; gap: 0.5rem; }

    .filter-bar { display: flex; flex-wrap: wrap; align-items: flex-end; justify-content: space-between; gap: 0.85rem; }
    .filters { display: flex; flex-wrap: wrap; align-items: flex-end; gap: 0.8rem; }
    .filter-group { display: flex; flex-direction: column; gap: 0.28rem; min-width: 11rem; }
    .filter-group label { font-size: 0.73rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: var(--text-muted); }
    .filter-group select {
      background: var(--surface);
      color: var(--text);
      border: 1px solid var(--border-strong);
      border-radius: 0.55rem;
      padding: 0.48rem 0.72rem;
      font-size: 0.86rem;
      font-weight: 600;
      cursor: pointer;
    }
    .btn-reset {
      background: var(--secondary-light);
      color: var(--secondary-text);
      border: 1px solid transparent;
      border-radius: 0.55rem;
      padding: 0.5rem 0.92rem;
      font-size: 0.85rem;
      font-weight: 700;
      cursor: pointer;
    }
    .btn-reset:hover { background: var(--secondary); color: #FFFFFF; }

    /* KPI Grid */
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 1rem;
      margin-bottom: 1.35rem;
    }

    .kpi-card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-top: 3px solid var(--primary);
      border-radius: var(--radius);
      padding: 1.25rem 1.3rem;
      box-shadow: var(--shadow-sm);
      transition: transform 0.18s ease, box-shadow 0.18s ease;
      min-width: 0;
    }
    .kpi-card:hover { transform: translateY(-2px); box-shadow: var(--shadow-hover); }
    .kpi-card.danger { border-top-color: var(--danger); }
    .kpi-card.warning { border-top-color: var(--warning); }
    .kpi-card.success { border-top-color: var(--success); }
    .kpi-label { font-size: 0.75rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; color: var(--text-muted); margin-bottom: 0.45rem; overflow-wrap: break-word; }
    .kpi-value { font-size: 1.7rem; font-weight: 800; letter-spacing: -0.025em; color: var(--text); margin-bottom: 0.35rem; line-height: 1.2; overflow-wrap: break-word; }
    .kpi-sub { font-size: 0.8rem; color: var(--text-muted); overflow-wrap: break-word; }

    /* Charts & Cards */
    .charts-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 1.1rem;
      margin-bottom: 1.35rem;
    }

    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 1.35rem 1.45rem;
      box-shadow: var(--shadow-sm);
      min-width: 0;
    }
    .card-header { display: flex; flex-wrap: wrap; align-items: flex-start; justify-content: space-between; gap: 0.7rem; margin-bottom: 0.95rem; }
    .card-header > div:first-child { flex: 1 1 13rem; min-width: 0; }
    .card-title { font-size: 1.02rem; font-weight: 700; color: var(--text); line-height: 1.3; overflow-wrap: break-word; }
    .card-subtitle { font-size: 0.82rem; color: var(--text-muted); margin-top: 0.18rem; overflow-wrap: break-word; }
    .chart-wrap { position: relative; height: 19rem; width: 100%; }
    .chart-wrap-tall { position: relative; height: 25rem; width: 100%; }

    /* ROI Simulator */
    .simulator-card { background: var(--sim-bg); border: 1px solid var(--sim-border); margin-bottom: 1.35rem; }
    .sim-body { display: grid; grid-template-columns: minmax(14rem, 1.35fr) repeat(3, minmax(10rem, 1fr)); gap: 0.95rem; align-items: center; }
    .slider-box label { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; gap: 0.5rem; font-size: 0.88rem; font-weight: 700; margin-bottom: 0.6rem; }
    .slider-pct { color: var(--success-text); font-size: 1.15rem; font-weight: 800; }
    input[type="range"] { width: 100%; accent-color: var(--success); cursor: pointer; height: 0.45rem; }
    .slider-scale { display: flex; justify-content: space-between; gap: 0.5rem; font-size: 0.74rem; color: var(--text-muted); margin-top: 0.35rem; }
    .sim-metric { background: var(--surface); border: 1px solid var(--sim-border); border-radius: 0.7rem; padding: 0.95rem 1.05rem; min-width: 0; }
    .sim-metric .label { font-size: 0.73rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.03em; color: var(--text-muted); }
    .sim-metric .val { font-size: 1.4rem; font-weight: 800; color: var(--success-text); margin-top: 0.25rem; line-height: 1.2; }
    .sim-metric .exact { font-size: 0.77rem; color: var(--text-muted); margin-top: 0.2rem; }

    /* Watchlist */
    .watchlist-card { margin-bottom: 1.35rem; }
    .table-controls { display: flex; flex-wrap: wrap; align-items: center; gap: 0.6rem; }
    .search-input { background: var(--surface); color: var(--text); border: 1px solid var(--border-strong); border-radius: 0.55rem; padding: 0.46rem 0.78rem; font-size: 0.84rem; min-width: 13.5rem; }
    .rows-select { background: var(--surface); color: var(--text); border: 1px solid var(--border-strong); border-radius: 0.55rem; padding: 0.46rem 0.7rem; font-size: 0.84rem; font-weight: 600; cursor: pointer; }
    .table-scroll { overflow-x: auto; max-height: 26rem; overflow-y: auto; border: 1px solid var(--border); border-radius: 0.7rem; }
    table { width: 100%; border-collapse: collapse; font-size: 0.85rem; }
    thead th { position: sticky; top: 0; z-index: 1; background: var(--surface-subtle); color: var(--text-muted); font-size: 0.73rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; padding: 0.72rem 0.85rem; text-align: left; border-bottom: 1px solid var(--border); cursor: pointer; user-select: none; white-space: nowrap; }
    thead th:hover { color: var(--text); background: var(--surface-hover); }
    thead th.num, tbody td.num { text-align: right; }
    tbody td { padding: 0.66rem 0.85rem; border-bottom: 1px solid var(--border); white-space: nowrap; color: var(--text); }
    tbody tr:hover { background: var(--surface-hover); }
    .score-pill { display: inline-block; padding: 0.14rem 0.58rem; border-radius: 999px; font-weight: 700; font-size: 0.77rem; background: var(--danger-light); color: var(--danger-text); }
    .table-footer { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 0.5rem 1rem; font-size: 0.79rem; color: var(--text-muted); margin-top: 0.75rem; }

    /* Recommendations */
    .rec-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(14rem, 1fr)); gap: 0.9rem; margin-top: 0.8rem; }
    .rec-item { background: var(--surface-subtle); border: 1px solid var(--border); border-left: 3px solid var(--accent); border-radius: 0.7rem; padding: 1rem 1.1rem; min-width: 0; }
    .rec-item h4 { font-size: 0.92rem; font-weight: 700; color: var(--text); margin-bottom: 0.4rem; }
    .rec-item p { font-size: 0.82rem; color: var(--text-muted); line-height: 1.5; }

    /* Modals (Auth, Mapper, SQL) */
    .modal-backdrop {
      position: fixed;
      inset: 0;
      z-index: 1000;
      background: rgba(11, 17, 32, 0.62);
      backdrop-filter: blur(4px);
      -webkit-backdrop-filter: blur(4px);
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 1rem;
    }

    .modal-card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-top: 4px solid var(--primary);
      border-radius: 1.05rem;
      box-shadow: var(--shadow-hover);
      width: 100%;
      max-width: 54rem;
      max-height: 90vh;
      display: flex;
      flex-direction: column;
      overflow: hidden;
    }

    .auth-card { max-width: 28rem; }

    .modal-header {
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 1rem;
      padding: 1.25rem 1.45rem;
      border-bottom: 1px solid var(--border);
    }

    .modal-header h2 { font-size: 1.15rem; font-weight: 800; color: var(--text); margin-bottom: 0.2rem; }
    .modal-header p { font-size: 0.84rem; color: var(--text-muted); }

    .modal-close {
      background: var(--surface-subtle);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 0.5rem;
      width: 2rem;
      height: 2rem;
      font-size: 1.15rem;
      font-weight: 700;
      cursor: pointer;
      flex-shrink: 0;
    }
    .modal-close:hover { background: var(--surface-hover); }

    .modal-body { padding: 1.25rem 1.45rem; overflow-y: auto; display: flex; flex-direction: column; gap: 1rem; }
    .modal-footer { display: flex; flex-wrap: wrap; align-items: center; justify-content: flex-end; gap: 0.65rem; padding: 1rem 1.45rem; border-top: 1px solid var(--border); background: var(--surface-subtle); }

    .form-field { display: flex; flex-direction: column; gap: 0.32rem; }
    .form-field label { font-size: 0.82rem; font-weight: 700; color: var(--text); }
    .form-field input,
    .form-field select,
    #authNameInput,
    #authRoleSelect {
      width: 100%;
      background: var(--surface-subtle);
      background-color: var(--surface-subtle);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 0.6rem;
      padding: 0.58rem 0.82rem;
      font-size: 0.9rem;
      font-weight: 500;
      transition: border-color 0.15s ease, box-shadow 0.15s ease, background-color 0.2s ease, color 0.2s ease;
    }
    #authNameInput::placeholder,
    .form-field input::placeholder {
      color: var(--text-muted);
      opacity: 0.78;
    }
    .form-field input:focus,
    .form-field select:focus,
    #authNameInput:focus,
    #authRoleSelect:focus {
      outline: none;
      border-color: var(--primary);
      box-shadow: var(--focus-ring);
    }
    #authNameInput:-webkit-autofill,
    #authNameInput:-webkit-autofill:hover,
    #authNameInput:-webkit-autofill:focus,
    .form-field input:-webkit-autofill,
    .form-field input:-webkit-autofill:hover,
    .form-field input:-webkit-autofill:focus {
      -webkit-box-shadow: 0 0 0 1000px var(--surface-subtle) inset !important;
      -webkit-text-fill-color: var(--text) !important;
      caret-color: var(--text) !important;
      border: 1px solid var(--border) !important;
      transition: background-color 5000s ease-in-out 0s;
    }
    html[data-theme="dark"] #authRoleSelect option {
      background-color: var(--surface);
      color: var(--text);
    }

    .auth-actions { display: flex; flex-direction: column; gap: 0.6rem; margin-top: 0.25rem; }
    .auth-actions button { width: 100%; justify-content: center; padding: 0.68rem 1rem; }
    .auth-note { font-size: 0.76rem; color: var(--text-muted); text-align: center; margin-top: 0.2rem; }

    /* Column Mapper */
    .mapper-section-title { font-size: 0.76rem; font-weight: 800; text-transform: uppercase; letter-spacing: 0.05em; color: var(--primary-text); margin-bottom: 0.6rem; }
    .mapper-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 0.8rem 1rem; }
    .mapper-field { display: flex; flex-direction: column; gap: 0.28rem; min-width: 0; }
    .mapper-field label { font-size: 0.81rem; font-weight: 700; color: var(--text); }
    .mapper-field select { background: var(--surface-subtle); color: var(--text); border: 1px solid var(--border-strong); border-radius: 0.55rem; padding: 0.46rem 0.68rem; font-size: 0.84rem; font-weight: 600; }
    .mapper-field select.unmapped-error { border-color: var(--danger); background: var(--danger-light); }
    .preview-table-wrap { overflow-x: auto; border: 1px solid var(--border); border-radius: 0.65rem; max-height: 11rem; }
    .preview-table-wrap table { font-size: 0.8rem; }

    /* SQL Modal */
    .sql-list { display: flex; flex-direction: column; gap: 0.95rem; }
    .sql-item { background: var(--surface-subtle); border: 1px solid var(--border); border-radius: 0.7rem; overflow: hidden; }
    .sql-item-head { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 0.65rem; padding: 0.75rem 1rem; border-bottom: 1px solid var(--border); background: var(--surface); }
    .sql-item-title { font-size: 0.9rem; font-weight: 700; color: var(--text); }
    .sql-item-desc { font-size: 0.79rem; color: var(--text-muted); margin-top: 0.14rem; }
    .sql-code { margin: 0; padding: 0.85rem 1rem; font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; font-size: 0.77rem; line-height: 1.5; color: var(--text); overflow-x: auto; white-space: pre; }

    /* Print */
    @media print {
      @page { margin: 0.45in; }
      html, body { background: #FFFFFF !important; color: #0F172A !important; font-size: 13px !important; }
      #landingView, #authModal, .ws-sidebar, .ws-topbar, .ws-mobile-backdrop, #wsDataHub,
      .role-focus-bar, .filter-bar, .toolbar-actions, .table-controls, #saveSlider, .slider-scale, .modal-backdrop {
        display: none !important;
      }
      .ws-shell, .ws-content, .ws-main { display: block !important; padding: 0 !important; margin: 0 !important; max-width: 100% !important; }
      .active-bar { border: none !important; box-shadow: none !important; padding: 0 0 0.7rem 0 !important; }
      .active-dataset-row { border-bottom: 2px solid #0F766E !important; }
      .card, .kpi-card, .sim-metric, .rec-item { background: #FFFFFF !important; color: #0F172A !important; border-color: #CBD5E1 !important; box-shadow: none !important; }
      .kpi-card, .charts-grid .card, .simulator-card, .sim-metric, .rec-card, .rec-item, tr {
        break-inside: avoid;
        page-break-inside: avoid;
      }
      .watchlist-card {
        break-inside: auto !important;
        page-break-inside: auto !important;
        overflow: visible !important;
      }
      .table-scroll {
        max-height: none !important;
        height: auto !important;
        overflow: visible !important;
        border-color: #CBD5E1 !important;
      }
      .watchlist-card table { width: 100% !important; font-size: 11px !important; }
      thead { display: table-header-group; }
      tfoot { display: table-footer-group; }
      thead th {
        position: static !important;
        background: #F1F5F9 !important;
        color: #0F172A !important;
        padding: 0.42rem 0.45rem !important;
        white-space: normal !important;
      }
      tbody td {
        color: #0F172A !important;
        padding: 0.38rem 0.45rem !important;
        border-bottom-color: #E2E8F0 !important;
        white-space: normal !important;
      }
      .score-pill {
        background: #FEF2F2 !important;
        color: #B91C1C !important;
        border: 1px solid #FCA5A5 !important;
      }
      .kpi-grid { grid-template-columns: repeat(4, minmax(0, 1fr)) !important; }
      .charts-grid { grid-template-columns: repeat(2, minmax(0, 1fr)) !important; }
    }

    /* Responsive Breakpoints */
    @media (max-width: 1320px) {
      html[data-text-size="xlarge"] .lp-hero { grid-template-columns: 1fr; }
      html[data-text-size="xlarge"] .bento-wide,
      html[data-text-size="xlarge"] .bento-narrow { grid-column: span 12; }
      html[data-text-size="xlarge"] .how-grid { grid-template-columns: 1fr; }
      html[data-text-size="xlarge"] .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      html[data-text-size="xlarge"] .welcome-grid { grid-template-columns: 1fr; }
    }

    @media (max-width: 1024px) {
      .lp-hero { grid-template-columns: 1fr; padding: 2.75rem 0 2.5rem; gap: 2rem; }
      .lp-headline { font-size: 2.2rem; }
      .bento-wide, .bento-narrow { grid-column: span 12; }
      .how-grid { grid-template-columns: 1fr; }
      .welcome-grid { grid-template-columns: 1fr; }
      .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .charts-grid { grid-template-columns: 1fr; }
      .sim-body { grid-template-columns: repeat(2, minmax(0, 1fr)); }

      .ws-sidebar {
        position: fixed;
        left: 0;
        top: 0;
        bottom: 0;
        transform: translateX(-105%);
        box-shadow: var(--shadow-hover);
      }
      .ws-sidebar.open { transform: translateX(0); }
      .ws-menu-btn { display: inline-flex; align-items: center; justify-content: center; }
    }

    @media (max-width: 680px) {
      .lp-nav-inner { padding: 0.75rem 1rem; }
      .lp-links { display: none; }
      .lp-container { padding: 0 1rem; }
      .lp-headline { font-size: 1.75rem; }
      .lp-metrics { grid-template-columns: 1fr; gap: 0.65rem; }
      .floating-row { grid-template-columns: 1fr; margin-top: 0.75rem; padding: 0; }
      .kpi-grid { grid-template-columns: 1fr; }
      .sim-body { grid-template-columns: 1fr; }
      .mapper-grid { grid-template-columns: 1fr; }
      .ws-main { padding: 1rem 0.9rem 2.25rem; }
      .ws-topbar { padding: 0.65rem 0.9rem; }
      .ws-dataset-pill { max-width: 11.5rem; }
      .lp-cta-banner { padding: 2rem 1.25rem; }
    }
  </style>
</head>
<body>
  <!-- Reusable SVG Logo Symbol -->
  <svg width="0" height="0" style="position:absolute" aria-hidden="true">
    <defs>
      <symbol id="rpLogoMark" viewBox="0 0 36 36">
        <rect x="2" y="2" width="32" height="32" rx="9" fill="currentColor" fill-opacity="0.14"/>
        <rect x="2" y="2" width="32" height="32" rx="9" stroke="currentColor" stroke-width="2" fill="none"/>
        <path d="M7.5 21 H12.5 L15.5 13 L19.5 24 L23 16 L25.5 19 H28.5" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" fill="none"/>
        <circle cx="28.5" cy="19" r="2.6" fill="#E06D3E"/>
      </symbol>
    </defs>
  </svg>

  <!-- =======================================================================
       STAGE 1: DEDICATED MARKETING LANDING PAGE (#landingView)
       ======================================================================= -->
  <div id="landingView" class="lp-shell">
    <nav class="lp-nav" aria-label="Primary navigation">
      <div class="lp-nav-inner">
        <a href="#landingView" class="rp-brand">
          <svg class="rp-brand-mark" style="color: var(--primary)" aria-hidden="true"><use href="#rpLogoMark"/></svg>
          <span>
            RetainPulse
            <span class="rp-brand-sub" data-i18n="rpBrandSub">Retention Intelligence</span>
          </span>
        </a>

        <div class="lp-links">
          <a href="#features" class="lp-link" data-i18n="lpNavFeatures">Features</a>
          <a href="#howItWorks" class="lp-link" data-i18n="lpNavHow">How It Works</a>
          <button type="button" class="lp-link" data-open-sql data-i18n="lpNavSql">SQL Engine</button>
        </div>

        <div class="lp-nav-right">
          <div class="utility-controls">
            <div class="a11y-group" role="group" aria-label="Text size" data-a11y-group>
              <button type="button" class="a11y-btn" data-a11y-btn="normal" aria-label="Normal text size (100%)" aria-pressed="true">A</button>
              <button type="button" class="a11y-btn" data-a11y-btn="large" aria-label="Large text size (118%)" aria-pressed="false">A+</button>
              <button type="button" class="a11y-btn" data-a11y-btn="xlarge" aria-label="Extra large text size (135%)" aria-pressed="false">A++</button>
            </div>

            <select class="top-select" data-lang-select aria-label="Language selector">
              <option value="en">English</option>
              <option value="hi">हिन्दी</option>
              <option value="mr">मराठी</option>
              <option value="kn">ಕನ್ನಡ</option>
              <option value="ta">தமிழ்</option>
              <option value="te">తెలుగు</option>
              <option value="bn">বাংলা</option>
            </select>

            <button type="button" class="theme-toggle" data-theme-toggle aria-pressed="false" aria-label="Toggle color theme">
              <span data-theme-icon aria-hidden="true">🌙</span>
              <span data-theme-label>Dark</span>
            </button>
          </div>

          <button type="button" class="btn-outline btn-pill" data-open-auth data-i18n="lpLoginBtn">Log In</button>
          <button type="button" class="btn-primary btn-pill" data-open-auth data-i18n="lpUseFreeNavBtn">Use Free →</button>
        </div>
      </div>
    </nav>

    <main class="lp-container">
      <!-- Signature 2-Column Editorial Hero -->
      <section class="lp-hero">
        <div class="lp-hero-left">
          <div class="lp-pill">
            <span class="lp-pill-dot" aria-hidden="true"></span>
            <span data-i18n="lpHeroPill">Free • Zero-Backend Retention Analytics</span>
          </div>

          <h1 class="lp-headline" id="lpHeadline">
            Losing Paying Subscribers? <em>Spot Revenue Leakage</em> Before They Cancel.
          </h1>

          <p class="lp-subheadline" data-i18n="lpHeroSub">
            Uncover city-level churn, flag High-Risk active accounts, and simulate retention ROI in seconds — with 34,000+ built-in Indian subscription records or any CSV processed privately in your browser.
          </p>

          <div class="lp-ctas">
            <button type="button" class="btn-hero-primary" data-open-auth data-i18n="lpHeroCtaPrimary">Use for Free →</button>
            <button type="button" class="btn-hero-secondary" data-open-sql data-i18n="lpHeroCtaSecondary">Inspect SQL Engine</button>
          </div>

          <div class="lp-metrics">
            <div>
              <div class="lp-metric-val">34,000+</div>
              <div class="lp-metric-lbl" data-i18n="lpMetric1">Built-In Records</div>
            </div>
            <div>
              <div class="lp-metric-val">100%</div>
              <div class="lp-metric-lbl" data-i18n="lpMetric2">Private In-Browser</div>
            </div>
            <div>
              <div class="lp-metric-val">7</div>
              <div class="lp-metric-lbl" data-i18n="lpMetric3">Indian Languages</div>
            </div>
          </div>
        </div>

        <!-- Layered Product Preview Showcase -->
        <div class="lp-showcase" aria-label="RetainPulse product preview">
          <div class="showcase-glow" aria-hidden="true"></div>

          <div class="showcase-main">
            <div class="showcase-head">
              <div style="display:flex;align-items:center;">
                <span class="showcase-dots" aria-hidden="true"><span></span><span></span><span></span></span>
                <span class="showcase-title" data-i18n="lpShowTitle">RetainPulse Live Preview • 12 Cities</span>
              </div>
              <span class="badge badge-danger" id="lpShowSpike">10.7x Spike</span>
            </div>

            <svg class="showcase-svg" viewBox="0 0 400 138" fill="none" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Churn escalation and recovery curve">
              <defs>
                <linearGradient id="rpArea" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stop-color="#0F766E" stop-opacity="0.28"/>
                  <stop offset="100%" stop-color="#0F766E" stop-opacity="0.02"/>
                </linearGradient>
                <linearGradient id="rpStroke" x1="0" y1="0" x2="1" y2="0">
                  <stop offset="0%" stop-color="#059669"/>
                  <stop offset="50%" stop-color="#E06D3E"/>
                  <stop offset="100%" stop-color="#DC2626"/>
                </linearGradient>
              </defs>
              <line x1="20" y1="26" x2="380" y2="26" stroke="currentColor" stroke-opacity="0.10" stroke-dasharray="4 4"/>
              <line x1="20" y1="64" x2="380" y2="64" stroke="currentColor" stroke-opacity="0.10" stroke-dasharray="4 4"/>
              <line x1="20" y1="102" x2="380" y2="102" stroke="currentColor" stroke-opacity="0.18"/>
              <path d="M40 98 C 110 96, 145 72, 200 66 C 255 60, 295 24, 360 20 L 360 102 L 40 102 Z" fill="url(#rpArea)"/>
              <path d="M40 98 C 110 96, 145 72, 200 66 C 255 60, 295 24, 360 20" stroke="url(#rpStroke)" stroke-width="3.5" stroke-linecap="round"/>
              <circle cx="40" cy="98" r="5.5" fill="#059669" stroke="#FFFFFF" stroke-width="2"/>
              <circle cx="200" cy="66" r="5.5" fill="#E06D3E" stroke="#FFFFFF" stroke-width="2"/>
              <circle cx="360" cy="20" r="6.5" fill="#DC2626" stroke="#FFFFFF" stroke-width="2"/>
              <text x="40" y="124" text-anchor="middle" font-size="11.5" font-weight="600" fill="currentColor" fill-opacity="0.7">0 late</text>
              <text x="200" y="124" text-anchor="middle" font-size="11.5" font-weight="600" fill="currentColor" fill-opacity="0.7">1–2 late</text>
              <text x="360" y="124" text-anchor="middle" font-size="11.5" font-weight="700" fill="#DC2626">3+ late</text>
            </svg>

            <div>
              <div class="showcase-risk-labels">
                <span data-i18n="prevRiskLabel">Active Risk Distribution</span>
                <span id="lpRiskSummary">High 10% • Med 34% • Low 56%</span>
              </div>
              <div class="showcase-risk-bar" aria-hidden="true">
                <div class="seg-high" id="lpBarHigh" style="width:10%"></div>
                <div class="seg-med" id="lpBarMed" style="width:34%"></div>
                <div class="seg-low" id="lpBarLow" style="width:56%"></div>
              </div>
            </div>
          </div>

          <div class="floating-row">
            <div class="floating-card">
              <div class="float-icon alert" aria-hidden="true">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M10.29 3.86 1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0Z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>
              </div>
              <div>
                <div class="float-lbl" data-i18n="lpFloatAlertLbl">High-Risk Alert</div>
                <div class="float-val" id="lpFloatAlertVal">1,696</div>
                <div class="float-sub" id="lpFloatAlertSub">₹79.59 L/mo at risk</div>
              </div>
            </div>

            <div class="floating-card">
              <div class="float-icon roi" aria-hidden="true">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><polyline points="23 6 13.5 15.5 8.5 10.5 1 18"/><polyline points="17 6 23 6 23 12"/></svg>
              </div>
              <div>
                <div class="float-lbl" data-i18n="lpFloatRoiLbl">ROI Saved (20%)</div>
                <div class="float-val" id="lpFloatRoiVal">₹15.92 L/mo</div>
                <div class="float-sub" id="lpFloatRoiSub">₹1.91 Cr/yr recovered</div>
              </div>
            </div>
          </div>
        </div>
      </section>

      <!-- Capabilities Bento Grid (#features) -->
      <section id="features" class="lp-section">
        <div class="lp-sec-head">
          <div class="lp-sec-eyebrow" data-i18n="lpFeatEyebrow">Capabilities</div>
          <h2 data-i18n="lpFeatHeading">Built Like a Real Retention Control Room</h2>
          <p data-i18n="lpFeatSub">Everything an analyst, PM, or ops lead needs to diagnose churn and protect recurring revenue.</p>
        </div>

        <div class="bento-grid">
          <article class="bento-card bento-wide">
            <div class="bento-icon teal" aria-hidden="true">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 10c0 7-9 13-9 13s-9-6-9-13a9 9 0 0 1 18 0Z"/><circle cx="12" cy="10" r="3"/></svg>
            </div>
            <h3 data-i18n="lpBento1Title">City &amp; Plan Revenue Leakage</h3>
            <p data-i18n="lpBento1Desc">Ranks 12 Indian Tier-1 &amp; Tier-2 hubs using SQLite RANK() OVER window queries and compares monthly vs. quarterly vs. annual attrition side by side.</p>
            <span class="bento-tag" data-i18n="lpBento1Tag">SQL Window Functions • Cohort Analysis</span>
          </article>

          <article class="bento-card bento-narrow">
            <div class="bento-icon coral" aria-hidden="true">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>
            </div>
            <h3 data-i18n="lpBento2Title">0–100 Active Customer Risk Engine</h3>
            <p data-i18n="lpBento2Desc">Transparent CTE-powered risk scoring flags High-Risk active accounts before cancellation using delivery delays, tickets, inactivity, and plan flexibility.</p>
            <span class="bento-tag" data-i18n="lpBento2Tag">Top-500 Watchlist • CSV Export</span>
          </article>

          <article class="bento-card bento-narrow">
            <div class="bento-icon indigo" aria-hidden="true">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>
            </div>
            <h3 data-i18n="lpBento3Title">Universal Private CSV Mapper</h3>
            <p data-i18n="lpBento3Desc">Upload any Telco, SaaS, OTT, or Quick-Commerce churn CSV. Smart alias matching cleans duplicates, normalizes cities, and imputes medians 100% locally.</p>
            <span class="bento-tag" data-i18n="lpBento3Tag">Zero Uploads to Server • Auto-Cleaning</span>
          </article>

          <article class="bento-card bento-wide">
            <div class="bento-icon emerald" aria-hidden="true">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><path d="M2 12h20"/><path d="M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z"/></svg>
            </div>
            <h3 data-i18n="lpBento4Title">Executive-Ready &amp; Accessible</h3>
            <p data-i18n="lpBento4Desc">Switch instantly across 7 Indian regional languages, scale typography smoothly with A / A+ / A++, toggle Light &amp; Obsidian Dark modes, and export print-ready PDF briefs in one click.</p>
            <span class="bento-tag" data-i18n="lpBento4Tag">7 Languages • WCAG AA • 1-Click PDF</span>
          </article>
        </div>
      </section>

      <!-- 3-Step How It Works (#howItWorks) -->
      <section id="howItWorks" class="lp-section">
        <div class="lp-sec-head">
          <div class="lp-sec-eyebrow" data-i18n="lpHowEyebrow">Workflow</div>
          <h2 id="howHeading" data-i18n="howHeading">How It Works</h2>
          <p id="howSub" data-i18n="howSub">From raw CSV export to boardroom-ready retention insights in three steps.</p>
        </div>

        <div class="how-grid">
          <article class="how-card">
            <span class="how-num" aria-hidden="true">1</span>
            <h3 id="how1Title" data-i18n="how1Title">Ingest &amp; Map</h3>
            <p id="how1Desc" data-i18n="how1Desc">Pick a demo or upload any churn CSV—auto-matches columns in seconds.</p>
          </article>
          <article class="how-card">
            <span class="how-num" aria-hidden="true">2</span>
            <h3 id="how2Title" data-i18n="how2Title">Auto-Clean &amp; Score</h3>
            <p id="how2Desc" data-i18n="how2Desc">Deduplicates IDs, standardizes cities, imputes missing values, and computes 0–100 risk scores locally.</p>
          </article>
          <article class="how-card">
            <span class="how-num" aria-hidden="true">3</span>
            <h3 id="how3Title" data-i18n="how3Title">Act &amp; Quantify ROI</h3>
            <p id="how3Desc" data-i18n="how3Desc">Filter city/plan leakage, simulate retention savings, inspect SQL, or export a High-Risk CSV &amp; PDF brief.</p>
          </article>
        </div>
      </section>

      <!-- Final CTA Banner -->
      <section class="lp-cta-banner">
        <h2 data-i18n="lpCtaTitle">Ready to Turn Churn Signals Into Recovered Revenue?</h2>
        <p data-i18n="lpCtaSub">Enter the free RetainPulse workspace in one click — no password, no credit card, no server required.</p>
        <button type="button" class="btn-cta-light" data-open-auth data-i18n="lpCtaBtn">Start Analyzing Churn for Free →</button>
      </section>

      <!-- Author Footer -->
      <footer class="lp-footer">
        <div>
          <div class="author-credit" data-i18n="footerCredit">Built by Shounak Mondal</div>
          <div class="author-links">
            <a href="https://github.com/ShounakMondal7/customer-churn-analyzer" target="_blank" rel="noopener noreferrer" class="author-link">
              <svg width="15" height="15" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M12 .5C5.65.5.5 5.65.5 12c0 5.08 3.29 9.39 7.86 10.91.58.1.79-.25.79-.56v-2c-3.2.7-3.87-1.36-3.87-1.36-.52-1.33-1.28-1.68-1.28-1.68-1.04-.71.08-.7.08-.7 1.15.08 1.76 1.18 1.76 1.18 1.03 1.76 2.69 1.25 3.35.96.1-.74.4-1.25.73-1.54-2.55-.29-5.24-1.28-5.24-5.68 0-1.26.45-2.28 1.18-3.09-.12-.29-.51-1.46.11-3.04 0 0 .97-.31 3.17 1.18a10.98 10.98 0 0 1 5.77 0c2.2-1.49 3.17-1.18 3.17-1.18.62 1.58.23 2.75.11 3.04.74.81 1.18 1.83 1.18 3.09 0 4.41-2.69 5.39-5.25 5.67.41.36.78 1.06.78 2.14v3.17c0 .31.21.67.8.56A11.51 11.51 0 0 0 23.5 12C23.5 5.65 18.35.5 12 .5Z"/></svg>
              <span data-i18n="footerGithubText">GitHub Repository</span>
            </a>
            <button type="button" class="lp-link" data-open-sql data-i18n="footerSqlBtn">View SQL Queries</button>
          </div>
        </div>
        <div class="tech-tags" aria-label="Tech stack">
          <span class="tech-tag">Python</span>
          <span class="tech-tag">SQLite</span>
          <span class="tech-tag">SQL</span>
          <span class="tech-tag">Chart.js</span>
        </div>
      </footer>
    </main>
  </div>

  <!-- =======================================================================
       STAGE 3: LEFT-SIDEBAR SAAS WORKSPACE (#workspaceView)
       ======================================================================= -->
  <div id="workspaceView" class="ws-shell hidden">
    <div id="wsMobileBackdrop" class="ws-mobile-backdrop" aria-hidden="true"></div>

    <!-- Collapsible Left Sidebar -->
    <aside id="wsSidebar" class="ws-sidebar" aria-label="Workspace navigation">
      <div class="ws-sidebar-brand">
        <a href="#workspaceView" class="rp-brand" id="wsBrandLink">
          <svg class="rp-brand-mark" style="color: var(--primary)" aria-hidden="true"><use href="#rpLogoMark"/></svg>
          <span>
            RetainPulse
            <span class="rp-brand-sub" data-i18n="rpBrandSub">Retention Intelligence</span>
          </span>
        </a>
      </div>

      <button type="button" class="ws-profile" id="wsProfileBtn" title="Switch role or edit profile" aria-label="Switch role or edit profile">
        <div class="ws-avatar" id="wsUserAvatar" aria-hidden="true">GR</div>
        <div class="ws-user-meta">
          <div class="ws-user-name" id="wsUserName">Guest Reviewer</div>
          <div class="ws-user-role" id="wsUserRole">Recruiter / Reviewer</div>
        </div>
        <svg class="ws-profile-chevron" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m7 15 5 5 5-5"/><path d="m7 9 5-5 5 5"/></svg>
      </button>

      <div class="ws-nav-label" data-i18n="wsNavWorkspace">Workspace</div>
      <nav class="ws-nav">
        <button type="button" class="ws-nav-item active" id="navDataHub" data-nav="dataHub">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/><path d="M3 12c0 1.66 4 3 9 3s9-1.34 9-3"/></svg>
          <span data-i18n="wsNavDataHub">Data Hub</span>
        </button>
        <button type="button" class="ws-nav-item" id="navOverview" data-nav="secOverview" disabled>
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/></svg>
          <span data-i18n="wsNavOverview">Executive Overview</span>
        </button>
        <button type="button" class="ws-nav-item" id="navCharts" data-nav="secCharts" disabled>
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/></svg>
          <span data-i18n="wsNavCharts">Leakage &amp; Friction Charts</span>
        </button>
        <button type="button" class="ws-nav-item" id="navSimulator" data-nav="secSimulator" disabled>
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/><line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/><line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/><line x1="1" y1="14" x2="7" y2="14"/><line x1="9" y1="8" x2="15" y2="8"/><line x1="17" y1="16" x2="23" y2="16"/></svg>
          <span data-i18n="wsNavRoi">ROI Simulator</span>
        </button>
        <button type="button" class="ws-nav-item" id="navWatchlist" data-nav="secWatchlist" disabled>
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg>
          <span data-i18n="wsNavWatchlist">High-Risk Watchlist</span>
        </button>
      </nav>

      <div class="ws-sidebar-footer">
        <div class="ws-nav-label" data-i18n="wsNavTools">Tools</div>
        <button type="button" class="ws-nav-item" data-open-sql>
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="16 18 22 12 16 6"/><polyline points="8 6 2 12 8 18"/></svg>
          <span data-i18n="footerSqlBtn">View SQL Queries</span>
        </button>
        <button type="button" class="ws-nav-item" id="wsPrintBtn">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="6 9 6 2 18 2 18 9"/><path d="M6 18H4a2 2 0 0 1-2-2v-5a2 2 0 0 1 2-2h16a2 2 0 0 1 2 2v5a2 2 0 0 1-2 2h-2"/><rect x="6" y="14" width="12" height="8"/></svg>
          <span data-i18n="savePdfBtn">Save PDF Report</span>
        </button>
        <button type="button" class="ws-nav-item danger" id="wsSignOutBtn">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4"/><polyline points="16 17 21 12 16 7"/><line x1="21" y1="12" x2="9" y2="12"/></svg>
          <span data-i18n="wsSignOut">Sign Out</span>
        </button>
      </div>
    </aside>

    <!-- Main Workspace Area -->
    <div class="ws-content">
      <header class="ws-topbar">
        <div class="ws-topbar-left">
          <button type="button" class="ws-menu-btn" id="wsMenuBtn" aria-label="Open navigation menu">&#9776;</button>
          <div class="ws-dataset-pill">
            <span class="ws-pill-dot" id="wsPillDot" aria-hidden="true"></span>
            <span id="wsDatasetPillText" data-i18n="wsNoDataset">No dataset loaded</span>
          </div>
        </div>

        <div class="utility-controls">
          <div class="a11y-group" role="group" aria-label="Text size" data-a11y-group>
            <button type="button" class="a11y-btn" data-a11y-btn="normal" aria-label="Normal text size (100%)" aria-pressed="true">A</button>
            <button type="button" class="a11y-btn" data-a11y-btn="large" aria-label="Large text size (118%)" aria-pressed="false">A+</button>
            <button type="button" class="a11y-btn" data-a11y-btn="xlarge" aria-label="Extra large text size (135%)" aria-pressed="false">A++</button>
          </div>

          <select class="top-select" data-lang-select aria-label="Language selector">
            <option value="en">English</option>
            <option value="hi">हिन्दी</option>
            <option value="mr">मराठी</option>
            <option value="kn">ಕನ್ನಡ</option>
            <option value="ta">தமிழ்</option>
            <option value="te">తెలుగు</option>
            <option value="bn">বাংলা</option>
          </select>

          <button type="button" class="theme-toggle" data-theme-toggle aria-pressed="false" aria-label="Toggle color theme">
            <span data-theme-icon aria-hidden="true">🌙</span>
            <span data-theme-label>Dark</span>
          </button>
        </div>
      </header>

      <main class="ws-main">
        <!-- Sub-view 3a: Data Hub (Upload CSV + 3 Demo Datasets) -->
        <section id="wsDataHub">
          <div class="hub-head">
            <h2 id="welcomeHeading">Select or Upload a Subscription Dataset</h2>
            <p id="welcomeSub">Choose one of three ready-to-run Indian subscription demos, or drop any customer churn CSV to analyze locally.</p>
          </div>

          <div class="welcome-grid">
            <section class="welcome-card">
              <div class="welcome-card-head">
                <div>
                  <h3 id="uploadCardTitle">Upload Your Own CSV</h3>
                  <p id="uploadCardSub">Bring your subscriber export to auto-clean, score churn risk (0–100), and quantify revenue leakage.</p>
                </div>
                <span class="badge badge-success" id="privacyBadge">100% private — processed locally in your browser</span>
              </div>

              <div class="dropzone" id="welcomeDropZone">
                <div class="dropzone-icon" aria-hidden="true">
                  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>
                </div>
                <div class="dropzone-title" id="dropzoneTitle">Drag &amp; drop your CSV file here</div>
                <p class="dropzone-hint" id="dropzoneHint">Auto-removes duplicate customer_ids, standardizes city casing, median-imputes missing numbers, and scores active accounts.</p>
                <span class="dropzone-mapper-note" id="dropzoneMapperNote">Any column names work via Smart Column Mapper</span>
                <input type="file" id="csvFileInput" accept=".csv,text/csv" hidden />
                <div class="dropzone-actions">
                  <button type="button" class="btn-primary" id="uploadCsvBtn">Upload CSV</button>
                  <button type="button" class="btn-outline" id="downloadTemplateBtn">Download Template CSV</button>
                </div>
              </div>

              <div class="dataset-error" id="welcomeErrorBox" role="alert"></div>
            </section>

            <section class="welcome-card">
              <div class="welcome-card-head">
                <div>
                  <h3 id="demoCardTitle">Explore Built-In Indian Demo Datasets</h3>
                  <p id="demoCardSub">Explore real-world churn patterns across three Indian subscription verticals.</p>
                </div>
                <span class="badge badge-primary" id="demoCountBadge">3 Curated Demos</span>
              </div>

              <div class="demo-list">
                <article class="demo-item">
                  <div class="demo-left">
                    <div class="demo-icon qc" aria-hidden="true">
                      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M6 2 3 6v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2V6l-3-4Z"/><line x1="3" y1="6" x2="21" y2="6"/><path d="M16 10a4 4 0 0 1-8 0"/></svg>
                    </div>
                    <div class="demo-meta">
                      <div class="demo-title-row">
                        <h4 id="demo1Title">Quick-Commerce Membership (12 Indian Cities)</h4>
                        <span class="badge badge-primary" id="demo1Rows">24,500 rows</span>
                      </div>
                      <p id="demo1Desc">SQL-verified Indian 10-minute delivery membership across 12 Tier-1 &amp; Tier-2 cities.</p>
                      <div class="demo-plan-pills">
                        <span class="plan-chip">Monthly ₹199</span>
                        <span class="plan-chip">Quarterly ₹499</span>
                        <span class="plan-chip">Annual ₹1499</span>
                      </div>
                    </div>
                  </div>
                  <button type="button" class="btn-primary demo-load-btn" data-demo="quick_commerce" id="demo1Btn">Launch Dashboard →</button>
                </article>

                <article class="demo-item">
                  <div class="demo-left">
                    <div class="demo-icon ott" aria-hidden="true">
                      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="2" y="4" width="20" height="16" rx="2"/><polygon points="10 9 15 12 10 15 10 9"/></svg>
                    </div>
                    <div class="demo-meta">
                      <div class="demo-title-row">
                        <h4 id="demo2Title">OTT Streaming Subscriptions (India)</h4>
                        <span class="badge badge-secondary" id="demo2Rows">5,000 rows</span>
                      </div>
                      <p id="demo2Desc">Video streaming subscriber retention across 10 Indian cities.</p>
                      <div class="demo-plan-pills">
                        <span class="plan-chip">Mobile ₹149</span>
                        <span class="plan-chip">Super ₹499</span>
                        <span class="plan-chip">Premium ₹1499</span>
                      </div>
                    </div>
                  </div>
                  <button type="button" class="btn-primary demo-load-btn" data-demo="ott_streaming" id="demo2Btn">Launch Dashboard →</button>
                </article>

                <article class="demo-item">
                  <div class="demo-left">
                    <div class="demo-icon fit" aria-hidden="true">
                      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M6.5 6.5 17.5 17.5"/><path d="m21 21-1-1"/><path d="m3 3 1 1"/><path d="m18 22 4-4"/><path d="m2 6 4-4"/><path d="m3 10 7-7"/><path d="m14 21 7-7"/></svg>
                    </div>
                    <div class="demo-meta">
                      <div class="demo-title-row">
                        <h4 id="demo3Title">Fitness &amp; Wellness Club Membership (India)</h4>
                        <span class="badge badge-accent" id="demo3Rows">4,000 rows</span>
                      </div>
                      <p id="demo3Desc">Gym and wellness studio memberships across 10 Indian cities.</p>
                      <div class="demo-plan-pills">
                        <span class="plan-chip">Monthly ₹999</span>
                        <span class="plan-chip">Quarterly ₹2499</span>
                        <span class="plan-chip">Annual ₹7999</span>
                      </div>
                    </div>
                  </div>
                  <button type="button" class="btn-primary demo-load-btn" data-demo="fitness_club" id="demo3Btn">Launch Dashboard →</button>
                </article>
              </div>
            </section>
          </div>
        </section>

        <!-- Sub-view 3b: Full Interactive Dashboard -->
        <div id="dashboardView" class="hidden">
          <div id="roleFocusBar" class="role-focus-bar" aria-live="polite">
            <div class="role-focus-meta">
              <span class="role-focus-eyebrow" id="roleFocusEyebrow">Role Focus</span>
              <span class="badge badge-primary" id="roleFocusBadge">Recruiter / Reviewer</span>
              <span class="role-focus-desc" id="roleFocusDesc">-</span>
            </div>
            <div class="role-focus-actions" id="roleFocusActions"></div>
          </div>

          <section id="secOverview" class="ws-section">
            <div class="active-bar" aria-label="Active dataset and filters">
              <div class="active-dataset-row">
                <div class="active-dataset-info">
                  <span class="badge badge-primary" id="activeDatasetBadge">Demo</span>
                  <span class="dataset-name-label" id="activeDatasetName">-</span>
                  <span class="dataset-status" id="activeDatasetSummary">-</span>
                </div>
                <div class="toolbar-actions">
                  <button type="button" class="btn-outline" id="sqlModalBtn">View SQL</button>
                  <button type="button" class="btn-outline" id="printReportBtn">Save PDF Report</button>
                  <button type="button" class="btn-outline" id="switchDatasetBtn">Switch Dataset</button>
                </div>
              </div>

              <div class="filter-bar">
                <div class="filters">
                  <div class="filter-group">
                    <label for="cityFilter" id="cityFilterLabel">City</label>
                    <select id="cityFilter"></select>
                  </div>
                  <div class="filter-group">
                    <label for="planFilter" id="planFilterLabel">Plan Type</label>
                    <select id="planFilter"></select>
                  </div>
                  <button class="btn-reset" id="resetFiltersBtn" type="button">Reset Filters</button>
                </div>
              </div>
            </div>

            <div class="kpi-grid">
              <div class="kpi-card">
                <div class="kpi-label" id="kpiLabelSubs">Total Subscribers</div>
                <div class="kpi-value" id="kpiTotalSubs">-</div>
                <div class="kpi-sub" id="kpiSubsBreakdown">-</div>
              </div>
              <div class="kpi-card warning">
                <div class="kpi-label" id="kpiLabelChurn">Churn Rate (%)</div>
                <div class="kpi-value" id="kpiChurnRate">-</div>
                <div class="kpi-sub" id="kpiChurnedCount">-</div>
              </div>
              <div class="kpi-card danger">
                <div class="kpi-label" id="kpiLabelLost">Monthly Revenue Lost (₹)</div>
                <div class="kpi-value" id="kpiRevLost">-</div>
                <div class="kpi-sub" id="kpiRevLostExact">-</div>
              </div>
              <div class="kpi-card success">
                <div class="kpi-label" id="kpiLabelRisk">High-Risk Active Revenue at Risk (₹)</div>
                <div class="kpi-value" id="kpiHighRiskRev">-</div>
                <div class="kpi-sub" id="kpiHighRiskCount">-</div>
              </div>
            </div>
          </section>

          <section id="secCharts" class="ws-section charts-grid">
            <div class="card">
              <div class="card-header">
                <div>
                  <div class="card-title" id="chart1Title">Monthly Revenue Lost by City</div>
                  <div class="card-subtitle" id="chart1Sub">Ranked from highest to lowest monthly leakage (₹)</div>
                </div>
                <span class="badge badge-danger" id="cityLeakBadge">Revenue Leakage</span>
              </div>
              <div class="chart-wrap-tall"><canvas id="cityChart"></canvas></div>
            </div>

            <div class="card">
              <div class="card-header">
                <div>
                  <div class="card-title" id="chart2Title">Churn Rate by Late Deliveries (30d)</div>
                  <div class="card-subtitle" id="chart2Sub">Operational friction impact across 0, 1-2, and 3+ late orders</div>
                </div>
                <span class="badge badge-danger" id="lateSpikeBadge">10x+ Spike</span>
              </div>
              <div class="chart-wrap-tall"><canvas id="lateChart"></canvas></div>
            </div>

            <div class="card">
              <div class="card-header">
                <div>
                  <div class="card-title" id="chart3Title">Churn Rate by Plan Type &amp; Tenure Cohort</div>
                  <div class="card-subtitle" id="chart3Sub">Early-tenure flexible plans experience the sharpest attrition</div>
                </div>
                <span class="badge badge-secondary" id="cohortBadge">Cohort Comparison</span>
              </div>
              <div class="chart-wrap"><canvas id="cohortChart"></canvas></div>
            </div>

            <div class="card">
              <div class="card-header">
                <div>
                  <div class="card-title" id="chart4Title">Active Customer Risk Tier Breakdown</div>
                  <div class="card-subtitle" id="chart4Sub">Distribution of active subscribers &amp; monthly revenue at risk</div>
                </div>
                <span class="badge badge-warning" id="riskBadge">Risk Scoring (0–100)</span>
              </div>
              <div class="chart-wrap"><canvas id="riskChart"></canvas></div>
            </div>
          </section>

          <section id="secSimulator" class="ws-section card simulator-card">
            <div class="card-header">
              <div>
                <div class="card-title" id="simTitle">Retention ROI Simulator</div>
                <div class="card-subtitle" id="simSub">Estimate monthly &amp; annual revenue recovered by saving High-Risk active subscribers</div>
              </div>
              <span class="badge badge-success" id="simBadge">What-If Modeling</span>
            </div>
            <div class="sim-body">
              <div class="slider-box">
                <label for="saveSlider">
                  <span id="simSliderLabel">Target % of High-Risk Customers Saved</span>
                  <span class="slider-pct" id="sliderPctLabel">20%</span>
                </label>
                <input type="range" id="saveSlider" min="5" max="50" step="1" value="20" />
                <div class="slider-scale">
                  <span id="simScaleMin">5% (Conservative)</span>
                  <span id="simScaleMid">25% (Target)</span>
                  <span id="simScaleMax">50% (Aggressive)</span>
                </div>
              </div>
              <div class="sim-metric">
                <div class="label" id="simMetric1Label">High-Risk Customers Saved</div>
                <div class="val" id="simCustomersSaved">-</div>
                <div class="exact" id="simCustomersBase">-</div>
              </div>
              <div class="sim-metric">
                <div class="label" id="simMetric2Label">Monthly Revenue Saved</div>
                <div class="val" id="simMonthlySaved">-</div>
                <div class="exact" id="simMonthlySavedExact">-</div>
              </div>
              <div class="sim-metric">
                <div class="label" id="simMetric3Label">Annual Revenue Saved</div>
                <div class="val" id="simAnnualSaved">-</div>
                <div class="exact" id="simAnnualSavedExact">-</div>
              </div>
            </div>
          </section>

          <section id="secWatchlist" class="ws-section card watchlist-card">
            <div class="card-header">
              <div>
                <div class="card-title" id="watchTitle">Top High-Risk Active Customers Watchlist</div>
                <div class="card-subtitle" id="watchSub">Active subscribers with Risk Score &ge; 60 &mdash; click any column header to sort</div>
              </div>
              <div class="table-controls">
                <input type="text" id="watchlistSearch" class="search-input" placeholder="Search customer ID, city, plan..." aria-label="Search watchlist" />
                <select id="rowLimitSelect" class="rows-select" aria-label="Rows to display">
                  <option value="25" id="optTop25">Show Top 25</option>
                  <option value="50" id="optTop50">Show Top 50</option>
                  <option value="ALL" id="optShowAll">Show All</option>
                </select>
                <button class="btn-primary" id="downloadCsvBtn" type="button">Download High-Risk CSV</button>
              </div>
            </div>
            <div class="table-scroll">
              <table>
                <thead>
                  <tr>
                    <th data-sort="customer_id" tabindex="0"><span id="thCustomerId">Customer ID</span> <span aria-hidden="true">&#8597;</span></th>
                    <th data-sort="city" tabindex="0"><span id="thCity">City</span> <span aria-hidden="true">&#8597;</span></th>
                    <th data-sort="plan_type" tabindex="0"><span id="thPlan">Plan Type</span> <span aria-hidden="true">&#8597;</span></th>
                    <th class="num" data-sort="late_deliveries_30d" tabindex="0"><span id="thLate">Late Deliveries (30d)</span> <span aria-hidden="true">&#8597;</span></th>
                    <th class="num" data-sort="support_tickets_30d" tabindex="0"><span id="thTickets">Support Tickets (30d)</span> <span aria-hidden="true">&#8597;</span></th>
                    <th class="num" data-sort="risk_score" tabindex="0"><span id="thScore">Risk Score</span> <span aria-hidden="true">&#8597;</span></th>
                    <th class="num" data-sort="monthly_revenue_inr" tabindex="0"><span id="thRevenue">Monthly Revenue (₹)</span> <span aria-hidden="true">&#8597;</span></th>
                  </tr>
                </thead>
                <tbody id="watchlistBody"></tbody>
              </table>
            </div>
            <div class="table-footer">
              <span id="watchlistCountLabel">-</span>
              <span id="riskFormulaFooter">Risk Score = Late Deliveries (30) + Inactivity (30) + Support Tickets (25) + Plan Type (15)</span>
            </div>
          </section>

          <section class="card rec-card">
            <div class="card-header">
              <div>
                <div class="card-title" id="recTitle">Key Business Recommendations</div>
                <div class="card-subtitle" id="recSub">Prioritized retention actions derived from cohort &amp; operational friction analysis</div>
              </div>
            </div>
            <div class="rec-grid">
              <div class="rec-item">
                <h4 id="rec1Title">1. Protect SLA on Friction Events</h4>
                <p id="rec1Body">-</p>
              </div>
              <div class="rec-item">
                <h4 id="rec2Title">2. Fix Early 90-Day Onboarding</h4>
                <p id="rec2Body">-</p>
              </div>
              <div class="rec-item">
                <h4 id="rec3Title">3. Upgrade High-Churn Plans</h4>
                <p id="rec3Body">-</p>
              </div>
              <div class="rec-item">
                <h4 id="rec4Title">4. City-Specific Ops Interventions</h4>
                <p id="rec4Body">-</p>
              </div>
            </div>
          </section>
        </div>
      </main>
    </div>
  </div>

  <!-- =======================================================================
       STAGE 2: FRICTIONLESS WORKSPACE ACCESS MODAL (#authModal)
       ======================================================================= -->
  <div id="authModal" class="modal-backdrop hidden" role="dialog" aria-modal="true" aria-labelledby="authModalTitle">
    <div class="modal-card auth-card">
      <div class="modal-header">
        <div>
          <h2 id="authModalTitle" data-i18n="authTitle">Open Free RetainPulse Workspace</h2>
          <p data-i18n="authSub">Personalize your session or jump straight in as a guest reviewer.</p>
        </div>
        <button type="button" id="authCloseBtn" class="modal-close" aria-label="Close">&times;</button>
      </div>
      <div class="modal-body">
        <div class="form-field">
          <label for="authNameInput" data-i18n="authNameLabel">Your Name (optional)</label>
          <input type="text" id="authNameInput" placeholder="Shounak Mondal" autocomplete="name" />
        </div>
        <div class="form-field">
          <label for="authRoleSelect" data-i18n="authRoleLabel">Your Role</label>
          <select id="authRoleSelect">
            <option value="Data Analyst" data-i18n="roleAnalyst">Data Analyst</option>
            <option value="Product Manager" data-i18n="rolePm">Product Manager</option>
            <option value="Ops Lead" data-i18n="roleOps">Ops Lead</option>
            <option value="Recruiter / Reviewer" data-i18n="roleRecruiter">Recruiter / Reviewer</option>
          </select>
        </div>
        <div class="auth-actions">
          <button type="button" class="btn-primary btn-pill" id="authEnterBtn" data-i18n="authEnterBtn">Enter Free Workspace →</button>
          <button type="button" class="btn-outline btn-pill" id="authGuestBtn" data-i18n="authGuestBtn">Continue as Guest</button>
        </div>
        <p class="auth-note" data-i18n="authNote">Local browser workspace — no account server or password required.</p>
      </div>
    </div>
  </div>

  <!-- Smart CSV Column Mapper Modal -->
  <div id="mapperModal" class="modal-backdrop hidden" role="dialog" aria-modal="true" aria-labelledby="mapperTitle">
    <div class="modal-card">
      <div class="modal-header">
        <div>
          <h2 id="mapperTitle">Map Your CSV Columns</h2>
          <p id="mapperSub">Match your file's columns to our churn schema. Required fields are pre-matched automatically.</p>
        </div>
        <button type="button" id="mapperCloseBtn" class="modal-close" aria-label="Close">&times;</button>
      </div>
      <div class="modal-body">
        <div class="dataset-status" id="mapperFileInfo">-</div>
        <div>
          <div class="mapper-section-title" id="mapperRequiredTitle">Required Fields (6)</div>
          <div class="mapper-grid" id="mapperRequiredGrid"></div>
        </div>
        <div>
          <div class="mapper-section-title" id="mapperOptionalTitle">Optional Operational Fields (3)</div>
          <div class="mapper-grid" id="mapperOptionalGrid"></div>
        </div>
        <div>
          <div class="mapper-section-title" id="mapperPreviewTitle">Live 3-Row CSV Preview</div>
          <div class="preview-table-wrap">
            <table>
              <thead id="mapperPreviewHead"></thead>
              <tbody id="mapperPreviewBody"></tbody>
            </table>
          </div>
        </div>
        <div class="dataset-error" id="mapperErrorBox" role="alert"></div>
      </div>
      <div class="modal-footer">
        <button type="button" class="btn-outline" id="mapperCancelBtn">Cancel</button>
        <button type="button" class="btn-primary" id="mapperAnalyzeBtn">Analyze Dataset</button>
      </div>
    </div>
  </div>

  <!-- View SQL Queries Modal -->
  <div id="sqlModal" class="modal-backdrop hidden" role="dialog" aria-modal="true" aria-labelledby="sqlModalTitle">
    <div class="modal-card">
      <div class="modal-header">
        <div>
          <h2 id="sqlModalTitle">SQLite Analysis Queries (sql/churn_analysis.sql)</h2>
          <p id="sqlModalSub">6 production SQL queries powering KPIs, Window Function rankings, Cohort CASE logic, and CTE Risk Scoring.</p>
        </div>
        <button type="button" id="sqlModalCloseBtn" class="modal-close" aria-label="Close">&times;</button>
      </div>
      <div class="modal-body">
        <div class="sql-list" id="sqlListContainer"></div>
      </div>
      <div class="modal-footer">
        <button type="button" class="btn-primary" id="sqlModalDoneBtn">Close</button>
      </div>
    </div>
  </div>

  <script>
    const DEMO_DATASETS = __DEMO_DATASETS_JSON__;
    const SQL_QUERIES = __SQL_QUERIES_JSON__;
    let activeData = null;

    const I18N = {
      en: {
        brandEyebrow: "Retention Intelligence",
        pageTitle: "Quick-Commerce Subscription Churn & Revenue Leakage Analyzer",
        pageSubtitle: "Interactive Retention Intelligence Platform • SQLite + Python + Chart.js",
        a11yLabel: "Text size",
        langLabel: "Language selector",
        themeLight: "Light Mode",
        themeDark: "Soft Dark",
        welcomeHeading: "Select or Upload a Subscription Dataset",
        welcomeSub: "Choose one of three ready-to-run Indian subscription demos, or drop any customer churn CSV to analyze locally.",
        heroBadgeText: "Retention Intelligence Platform • Zero Backend",
        heroTitle: "Spot Customer Churn & Revenue Leakage in Seconds",
        heroSubtitle: "Explore 34,000+ built-in Indian subscription records or upload any CSV privately in your browser to uncover revenue loss and High-Risk accounts.",
        heroLaunchDemoBtn: "Launch 25k Demo →",
        heroUploadCsvBtn: "Upload Your CSV",
        trust1: "100% Private (In-Browser)",
        trust2: "SQLite-Verified Queries",
        trust3: "7 Indian Languages",
        trust4: "A/A+/A++ Accessible",
        previewCardTitle: "Quick-Commerce • 12 Cities",
        previewLiveBadge: "Live Snapshot",
        prevKpi1Label: "Churn Spike",
        prevKpi1Sub: "3+ late orders",
        prevKpi2Label: "High-Risk Watchlist",
        prevKpi2Sub: "{rev}/mo at risk",
        prevKpi3Label: "ROI Simulator",
        prevKpi3Sub: "20% saved/mo",
        prevChartTitle: "Late Delivery Churn Escalation",
        prevRiskLabel: "Active Risk Distribution",
        prevRiskSummary: "High {high}% • Med {med}% • Low {low}%",
        dropzoneMapperNote: "Any column names work via Smart Column Mapper",
        howHeading: "How It Works",
        howSub: "From raw CSV export to boardroom-ready retention insights in three steps.",
        how1Title: "Ingest & Map",
        how1Desc: "Pick a demo or upload any churn CSV—auto-matches columns in seconds.",
        how2Title: "Auto-Clean & Score",
        how2Desc: "Deduplicates IDs, standardizes cities, imputes missing values, and computes 0–100 risk scores locally.",
        how3Title: "Act & Quantify ROI",
        how3Desc: "Filter city/plan leakage, simulate retention savings, inspect SQL, or export a High-Risk CSV & PDF brief.",
        footerCredit: "Built by Shounak Mondal",
        footerGithubText: "GitHub Repository",
        footerSqlBtn: "View SQL Queries",
        uploadCardTitle: "Upload Your Own CSV",
        uploadCardSub: "Bring your subscriber export to auto-clean, score churn risk (0–100), and quantify revenue leakage.",
        privacyBadge: "100% private — processed locally in your browser",
        dropzoneTitle: "Drag & drop your CSV file here",
        dropzoneHint: "Auto-removes duplicate customer_ids, standardizes city casing, median-imputes missing numbers, and scores active accounts.",
        uploadCsvBtn: "Upload CSV",
        downloadTemplateBtn: "Download Template CSV",
        demoCardTitle: "Explore Built-In Indian Demo Datasets",
        demoCardSub: "Explore real-world churn patterns across three Indian subscription verticals.",
        demoCountBadge: "3 Curated Demos",
        loadDemoBtn: "Launch Dashboard →",
        rowsBadge: "{rows} rows",
        demo1Title: "Quick-Commerce Membership (12 Indian Cities)",
        demo1Desc: "SQL-verified Indian 10-minute delivery membership across 12 Tier-1 & Tier-2 cities (Monthly ₹199, Quarterly ₹499, Annual ₹1499).",
        demo2Title: "OTT Streaming Subscriptions (India)",
        demo2Desc: "Video streaming subscriber retention across 10 Indian cities comparing Mobile ₹149, Super ₹499, and Premium ₹1499 plans.",
        demo3Title: "Fitness & Wellness Club Membership (India)",
        demo3Desc: "Gym and wellness studio memberships across 10 Indian cities covering Monthly ₹999, Quarterly ₹2499, and Annual ₹7999 plans.",
        demoActiveBadge: "Demo Dataset",
        customActiveBadge: "Custom CSV",
        demoActiveSummary: "{rows} unique subscribers loaded",
        customActiveSummary: "{cleanRows} clean rows • {dupsRemoved} duplicates removed • {missingImputed} missing values imputed",
        switchDatasetBtn: "Switch Dataset",
        viewSqlBtn: "View SQL",
        savePdfBtn: "Save PDF Report",
        sqlModalTitle: "SQLite Analysis Queries (sql/churn_analysis.sql)",
        sqlModalSub: "6 production SQL queries powering KPIs, Window Function rankings, Cohort CASE logic, and CTE Risk Scoring.",
        copySqlBtn: "Copy SQL",
        copiedSqlBtn: "Copied!",
        sqlModalDoneBtn: "Close",
        sqlDescriptions: [
          "Query 1 (Executive KPIs): Total subscribers, active vs. churned counts, churn rate %, and monthly revenue lost (₹).",
          "Query 2 (City-Level Leakage): Ranks cities from highest to lowest monthly revenue lost using RANK() OVER (...).",
          "Query 3 (Plan Type Breakdown): Compares subscribers, churn rate %, average tenure, and revenue lost across plans.",
          "Query 4 (Operational Friction): Groups late_deliveries_30d into 0, 1-2, and 3+ buckets using CASE WHEN.",
          "Query 5 (Tenure Cohorts): Groups tenure_months into 1-3m (New), 4-12m (Mid), and 13-24m (Loyal) cohorts.",
          "Query 6 (CTE Risk Scoring): Scores active customers (0–100) via chained CTEs and summarizes Monthly Revenue at Risk."
        ],
        uploadMissingColsErr: "Missing required columns: {cols}. Download the template CSV to see the expected format.",
        uploadEmptyErr: "The uploaded CSV has no valid data rows.",
        uploadReadErr: "Could not read CSV file. Please verify it is a valid UTF-8 CSV file.",
        cityLabel: "City",
        allCities: "All Cities",
        unknownCity: "Unknown",
        planLabel: "Plan Type",
        allPlans: "All Plans",
        planNames: {
          "Monthly ₹199": "Monthly ₹199",
          "Quarterly ₹499": "Quarterly ₹499",
          "Annual ₹1499": "Annual ₹1499",
          "Mobile ₹149": "Mobile ₹149",
          "Super ₹499": "Super ₹499",
          "Premium ₹1499": "Premium ₹1499",
          "Monthly ₹999": "Monthly ₹999",
          "Quarterly ₹2499": "Quarterly ₹2499",
          "Annual ₹7999": "Annual ₹7999"
        },
        resetBtn: "Reset Filters",
        kpiLabelSubs: "Total Subscribers",
        kpiSubsBreakdown: "{active} active · {churned} churned",
        kpiLabelChurn: "Churn Rate (%)",
        kpiChurnedCount: "{churned} cancelled accounts",
        kpiLabelLost: "Monthly Revenue Lost (₹)",
        kpiLostSub: "{exact} ({pct}% of {total})",
        kpiLabelRisk: "High-Risk Active Revenue at Risk (₹)",
        kpiRiskSub: "{count} High-Risk active subscribers ({exact})",
        chart1Title: "Monthly Revenue Lost by City",
        chart1Sub: "Ranked from highest to lowest monthly leakage (₹)",
        chart1XAxis: "Monthly Revenue Lost (₹ Lakhs)",
        chart1Tooltip: "Lost: {exact} ({pct}% churn)",
        noData: "No Data",
        chart2Title: "Churn Rate by Late Deliveries (30d)",
        chart2Sub: "Operational friction impact across 0, 1-2, and 3+ friction events",
        lateSpikeBadge: "{mult}x spike at 3+ late",
        deliveryImpactBadge: "Friction Impact",
        lateLabels: ["0 Late Events", "1-2 Late Events", "3+ Late Events"],
        churnRatePct: "Churn Rate (%)",
        lateTooltip: "Churn: {pct}% ({churned}/{subs} subscribers)",
        chart3Title: "Churn Rate by Plan Type & Tenure Cohort",
        chart3Sub: "Early-tenure flexible plans experience the sharpest attrition",
        cohortBadge: "Cohort Comparison",
        cohortLabels: ["1-3m (New)", "4-12m (Mid)", "13-24m (Loyal)"],
        cohortTooltip: "{plan}: {pct}% churn",
        chart4Title: "Active Customer Risk Tier Breakdown",
        chart4Sub: "Distribution of active subscribers & monthly revenue at risk",
        riskBadge: "Risk Scoring (0–100)",
        tierNames: {
          "High Risk": "High Risk",
          "Medium Risk": "Medium Risk",
          "Low Risk": "Low Risk"
        },
        riskTooltip: "{tier}: {count} users ({rev}/mo)",
        simTitle: "Retention ROI Simulator",
        simSub: "Estimate monthly & annual revenue recovered by saving High-Risk active subscribers (dynamically responds to City & Plan filters)",
        simBadge: "What-If Modeling",
        simSliderLabel: "Target % of High-Risk Customers Saved",
        simScaleMin: "5% (Conservative)",
        simScaleMid: "25% (Target)",
        simScaleMax: "50% (Aggressive)",
        simMetric1Label: "High-Risk Customers Saved",
        simMetric1Sub: "Out of {count} High-Risk users",
        simMetric2Label: "Monthly Revenue Saved",
        simMetric2Unit: "/ month",
        simMetric3Label: "Annual Revenue Saved",
        simMetric3Unit: "/ year",
        watchTitle: "Top High-Risk Active Customers Watchlist",
        watchSub: "Active subscribers with Risk Score ≥ 60 — click any column header to sort",
        searchPlaceholder: "Search customer ID, city, plan...",
        optTop25: "Show Top 25",
        optTop50: "Show Top 50",
        optShowAll: "Show All",
        downloadBtn: "Download High-Risk CSV",
        thCustomerId: "Customer ID",
        thCity: "City",
        thPlan: "Plan Type",
        thLate: "Late Deliveries (30d)",
        thTickets: "Support Tickets (30d)",
        thScore: "Risk Score",
        thRevenue: "Monthly Revenue (₹)",
        watchEmpty: "No High-Risk active customers match the current filters.",
        watchShowing: "Showing {visible} of {total} High-Risk active customers",
        watchShowingCapped: "Showing {visible} of {total} preview rows (Top {cap} High-Risk pool · {fullTotal} total High-Risk)",
        mapperTitle: "Map Your CSV Columns",
        mapperSub: "Match your file's columns to our churn schema. Required fields are pre-matched automatically.",
        mapperFileInfo: "File: {filename} ({rows} data rows, {cols} columns detected)",
        mapperRequiredTitle: "Required Fields (6)",
        mapperOptionalTitle: "Optional Operational Fields (3)",
        mapperSelectPlaceholder: "-- Select Column --",
        mapperDefaultZero: "Not in dataset (default 0)",
        mapperPreviewTitle: "Live 3-Row CSV Preview",
        mapperCancelBtn: "Cancel",
        mapperAnalyzeBtn: "Analyze Dataset",
        mapperMissingRequiredErr: "Please map all 6 required fields before analyzing.",
        mapFields: {
          customer_id: "Customer ID",
          city: "City / Location",
          plan_type: "Plan / Contract Type",
          tenure_months: "Tenure (Months)",
          monthly_revenue_inr: "Monthly Revenue / Charges",
          is_churned: "Churn Status (1/0 or Yes/No)",
          late_deliveries_30d: "Late Deliveries / Friction (30d)",
          support_tickets_30d: "Support Tickets (30d)",
          days_since_last_order: "Days Since Last Activity"
        },
        riskFormulaFooter: "Risk Score = Late Deliveries (30) + Inactivity (30) + Support Tickets (25) + Plan Type (15)",
        recTitle: "Key Business Recommendations",
        recSub: "Prioritized retention actions derived from cohort & operational friction analysis",
        rec1Title: "1. Protect SLA on Friction Events",
        rec1Body: "Churn jumps from <strong>{zeroRate}%</strong> (0 events) to <strong>{threeRate}%</strong> (3+ events). Trigger automated ₹50–₹100 apology credits and priority resolution on a subscriber's 2nd issue in 30 days.",
        rec2Title: "2. Fix Early 90-Day Onboarding",
        rec2Body: "New members (<strong>1–3m</strong>) churn at <strong>{newRate}%</strong> vs. <strong>{loyalRate}%</strong> for loyal (13–24m) members. Run a 7-day inactivity win-back nudge and onboarding check-in during the first 60 days.",
        rec3Title: "3. Upgrade High-Churn Plans",
        rec3Body: "<strong>{highPlan}</strong> shows <strong>{highRate}%</strong> churn ({highLost} lost/mo) vs. <strong>{lowRate}%</strong> on <strong>{lowPlan}</strong>. Offer a targeted renewal upgrade incentive to active {highPlan} users at month 3.",
        rec4Title: "4. City-Specific Ops Interventions",
        rec4Body: "<strong>{topCity}</strong> drives the largest leakage (<strong>{topCityLost}</strong>/mo, {topCityRate}% churn), while <strong>{highRateCity}</strong> shows <strong>{highRateVal}%</strong> churn. Audit local SLAs and deploy VIP outreach in top-loss hubs.",
        footerText: "Quick-Commerce Subscription Churn & Revenue Leakage Analyzer • Built with Python, SQLite, SQL & Chart.js"
      },
      hi: {
        brandEyebrow: "रिटेंशन इंटेलिजेंस",
        pageTitle: "क्विक-कॉमर्स सब्सक्रिप्शन चर्न और रेवेन्यू लीकेज एनालाइज़र",
        pageSubtitle: "इंटरैक्टिव रिटेंशन इंटेलिजेंस प्लेटफ़ॉर्म • SQLite + Python + Chart.js",
        a11yLabel: "फ़ॉन्ट आकार",
        langLabel: "भाषा चुनें",
        themeLight: "लाइट मोड",
        themeDark: "सॉफ्ट डार्क",
        welcomeHeading: "डेटासेट चुनें या अपना CSV अपलोड करें",
        welcomeSub: "तीन तैयार भारतीय सब्सक्रिप्शन डेमो चुनें या स्थानीय विश्लेषण के लिए कोई भी ग्राहक चर्न CSV ड्रॉप करें।",
        heroBadgeText: "रिटेंशन इंटेलिजेंस प्लेटफ़ॉर्म • ज़ीरो बैकएंड",
        heroTitle: "कुछ ही सेकंड में ग्राहक चर्न और रेवेन्यू लीकेज पहचानें",
        heroSubtitle: "34,000+ भारतीय सब्सक्रिप्शन रिकॉर्ड एक्सप्लोर करें या राजस्व हानि व उच्च-जोखिम खातों को खोजने के लिए ब्राउज़र में निजी रूप से कोई भी CSV अपलोड करें।",
        heroLaunchDemoBtn: "25k डेमो चलाएँ →",
        heroUploadCsvBtn: "अपना CSV अपलोड करें",
        trust1: "100% निजी (इन-ब्राउज़र)",
        trust2: "SQLite-सत्यापित क्वेरीज़",
        trust3: "7 भारतीय भाषाएँ",
        trust4: "A/A+/A++ सुलभ",
        previewCardTitle: "क्विक-कॉमर्स • 12 शहर",
        previewLiveBadge: "लाइव स्नैपशॉट",
        prevKpi1Label: "चर्न उछाल",
        prevKpi1Sub: "3+ विलंबित ऑर्डर",
        prevKpi2Label: "उच्च-जोखिम सूची",
        prevKpi2Sub: "{rev}/माह जोखिम में",
        prevKpi3Label: "ROI सिम्युलेटर",
        prevKpi3Sub: "20% बचत/माह",
        prevChartTitle: "विलंबित डिलीवरी से चर्न वृद्धि",
        prevRiskLabel: "सक्रिय जोखिम वितरण",
        prevRiskSummary: "उच्च {high}% • मध्यम {med}% • कम {low}%",
        dropzoneMapperNote: "स्मार्ट कॉलम मैपर से कोई भी कॉलम नाम चलता है",
        howHeading: "यह कैसे काम करता है",
        howSub: "कच्ची CSV फ़ाइल से निर्णय-तैयार रिटेंशन इनसाइट्स तक तीन सरल चरण।",
        how1Title: "डेटा जोड़ें और मैप करें",
        how1Desc: "डेमो चुनें या कोई भी चर्न CSV अपलोड करें—कॉलम सेकंडों में अपने-आप मैच होते हैं।",
        how2Title: "ऑटो-क्लीन और स्कोर",
        how2Desc: "डुप्लिकेट हटाता है, शहर मानकीकृत करता है, रिक्त मान भरता है और 0–100 जोखिम स्कोर निकालता है।",
        how3Title: "कार्रवाई और ROI गणना",
        how3Desc: "शहर/प्लान लीकेज फ़िल्टर करें, बचत सिम्युलेट करें, SQL देखें या उच्च-जोखिम CSV और PDF रिपोर्ट निकालें।",
        footerCredit: "शौनक मंडल द्वारा निर्मित",
        footerGithubText: "GitHub रिपॉज़िटरी",
        footerSqlBtn: "SQL क्वेरीज़ देखें",
        uploadCardTitle: "अपना CSV अपलोड करें",
        uploadCardSub: "डेटा ऑटो-क्लीन करने, चर्न जोखिम (0–100) स्कोर करने और राजस्व हानि मापने के लिए अपनी फ़ाइल चुनें।",
        privacyBadge: "100% निजी — केवल आपके ब्राउज़र में प्रोसेस होता है",
        dropzoneTitle: "अपनी CSV फ़ाइल यहाँ खींचें और छोड़ें",
        dropzoneHint: "डुप्लिकेट customer_id हटाता है, शहर के नाम सुधारता है, रिक्त मान भरता है और सक्रिय खातों को स्कोर करता है।",
        uploadCsvBtn: "CSV अपलोड करें",
        downloadTemplateBtn: "टेम्पलेट CSV डाउनलोड करें",
        demoCardTitle: "भारतीय डेमो डेटासेट एक्सप्लोर करें",
        demoCardSub: "तीन भारतीय सब्सक्रिप्शन क्षेत्रों में वास्तविक चर्न पैटर्न देखें।",
        demoCountBadge: "3 डेमो डेटासेट",
        loadDemoBtn: "डैशबोर्ड खोलें →",
        rowsBadge: "{rows} पंक्तियाँ",
        demo1Title: "क्विक-कॉमर्स मेंबरशिप (12 भारतीय शहर)",
        demo1Desc: "12 टियर-1 और टियर-2 शहरों में SQL-सत्यापित 10-मिनट डिलीवरी सदस्यता (मासिक ₹199, तिमाही ₹499, वार्षिक ₹1499)।",
        demo2Title: "OTT स्ट्रीमिंग सब्सक्रिप्शन (भारत)",
        demo2Desc: "10 भारतीय शहरों में मोबाइल ₹149, सुपर ₹499 और प्रीमियम ₹1499 प्लान की वीडियो स्ट्रीमिंग रिटेंशन तुलना।",
        demo3Title: "फ़िटनेस और वेलनेस क्लब मेंबरशिप (भारत)",
        demo3Desc: "10 भारतीय शहरों में मासिक ₹999, तिमाही ₹2499 और वार्षिक ₹7999 जिम व वेलनेस सदस्यता।",
        demoActiveBadge: "डेमो डेटासेट",
        customActiveBadge: "कस्टम CSV",
        demoActiveSummary: "{rows} अद्वितीय सब्सक्राइबर लोड किए गए",
        customActiveSummary: "{cleanRows} साफ़ पंक्तियाँ • {dupsRemoved} डुप्लिकेट हटाए गए • {missingImputed} रिक्त मान भरे गए",
        switchDatasetBtn: "डेटासेट बदलें",
        viewSqlBtn: "SQL देखें",
        savePdfBtn: "PDF रिपोर्ट सहेजें",
        sqlModalTitle: "SQLite विश्लेषण क्वेरीज़ (sql/churn_analysis.sql)",
        sqlModalSub: "KPI, विंडो फ़ंक्शन रैंकिंग, कोहोर्ट CASE लॉजिक और CTE जोखिम स्कोरिंग को चलाने वाली 6 SQL क्वेरीज़।",
        copySqlBtn: "SQL कॉपी करें",
        copiedSqlBtn: "कॉपी हो गया!",
        sqlModalDoneBtn: "बंद करें",
        sqlDescriptions: [
          "क्वेरी 1 (कार्यकारी KPI): कुल सब्सक्राइबर, सक्रिय बनाम चर्न, चर्न दर % और मासिक राजस्व हानि (₹)।",
          "क्वेरी 2 (शहर-स्तरीय लीकेज): RANK() OVER (...) का उपयोग करके शहरों को हानि के अनुसार रैंक करता है।",
          "क्वेरी 3 (प्लान विभाजन): प्लान के अनुसार सब्सक्राइबर, चर्न दर %, औसत अवधि और हानि की तुलना करता है।",
          "क्वेरी 4 (परिचालन घर्षण): CASE WHEN द्वारा late_deliveries_30d को 0, 1-2 और 3+ बकेट में बाँटता है।",
          "क्वेरी 5 (टेन्योर कोहोर्ट): tenure_months को 1-3m (नए), 4-12m (मध्यम) और 13-24m (वफादार) में समूहबद्ध करता है।",
          "क्वेरी 6 (CTE जोखिम स्कोरिंग): सक्रिय ग्राहकों को 0–100 स्कोर देकर जोखिम में मासिक राजस्व का सारांश देता है।"
        ],
        uploadMissingColsErr: "आवश्यक कॉलम अनुपस्थित हैं: {cols}। सही प्रारूप देखने के लिए टेम्पलेट CSV डाउनलोड करें।",
        uploadEmptyErr: "अपलोड की गई CSV फ़ाइल में कोई वैध डेटा पंक्ति नहीं है।",
        uploadReadErr: "CSV फ़ाइल पढ़ी नहीं जा सकी। कृपया मान्य UTF-8 CSV फ़ाइल चुनें।",
        cityLabel: "शहर",
        allCities: "सभी शहर",
        unknownCity: "अज्ञात",
        planLabel: "प्लान प्रकार",
        allPlans: "सभी प्लान",
        planNames: {
          "Monthly ₹199": "मासिक ₹199",
          "Quarterly ₹499": "तिमाही ₹499",
          "Annual ₹1499": "वार्षिक ₹1499",
          "Mobile ₹149": "मोबाइल ₹149",
          "Super ₹499": "सुपर ₹499",
          "Premium ₹1499": "प्रीमियम ₹1499",
          "Monthly ₹999": "मासिक ₹999",
          "Quarterly ₹2499": "तिमाही ₹2499",
          "Annual ₹7999": "वार्षिक ₹7999"
        },
        resetBtn: "फ़िल्टर रीसेट करें",
        kpiLabelSubs: "कुल सब्सक्राइबर",
        kpiSubsBreakdown: "{active} सक्रिय · {churned} चर्न",
        kpiLabelChurn: "चर्न दर (%)",
        kpiChurnedCount: "{churned} रद्द खाते",
        kpiLabelLost: "मासिक राजस्व हानि (₹)",
        kpiLostSub: "{exact} (कुल {total} का {pct}%)",
        kpiLabelRisk: "उच्च-जोखिम सक्रिय राजस्व (₹)",
        kpiRiskSub: "{count} उच्च-जोखिम सक्रिय सब्सक्राइबर ({exact})",
        chart1Title: "शहर के अनुसार मासिक राजस्व हानि",
        chart1Sub: "उच्चतम से न्यूनतम मासिक लीकेज (₹) के क्रम में",
        chart1XAxis: "मासिक राजस्व हानि (₹ लाख)",
        chart1Tooltip: "हानि: {exact} ({pct}% चर्न)",
        noData: "कोई डेटा नहीं",
        chart2Title: "विलंब / घर्षण घटनाओं (30 दिन) के अनुसार चर्न दर",
        chart2Sub: "0, 1-2 और 3+ घटनाओं पर चर्न का प्रभाव",
        lateSpikeBadge: "3+ पर {mult}x उछाल",
        deliveryImpactBadge: "घर्षण प्रभाव",
        lateLabels: ["0 घटनाएँ", "1-2 घटनाएँ", "3+ घटनाएँ"],
        churnRatePct: "चर्न दर (%)",
        lateTooltip: "चर्न: {pct}% ({churned}/{subs} सब्सक्राइबर)",
        chart3Title: "प्लान प्रकार और टेन्योर कोहोर्ट के अनुसार चर्न दर",
        chart3Sub: "शुरुआती महीनों में लचीले प्लान में सबसे अधिक चर्न देखा गया",
        cohortBadge: "कोहोर्ट तुलना",
        cohortLabels: ["1-3 माह (नए)", "4-12 माह (मध्यम)", "13-24 माह (वफादार)"],
        cohortTooltip: "{plan}: {pct}% चर्न",
        chart4Title: "सक्रिय ग्राहक जोखिम स्तर विभाजन",
        chart4Sub: "सक्रिय सब्सक्राइबर और जोखिम में मासिक राजस्व का वितरण",
        riskBadge: "जोखिम स्कोर (0–100)",
        tierNames: {
          "High Risk": "उच्च जोखिम",
          "Medium Risk": "मध्यम जोखिम",
          "Low Risk": "कम जोखिम"
        },
        riskTooltip: "{tier}: {count} ग्राहक ({rev}/माह)",
        simTitle: "रिटेंशन ROI सिम्युलेटर",
        simSub: "उच्च-जोखिम सक्रिय ग्राहकों को बचाकर संभावित मासिक और वार्षिक राजस्व बचत का अनुमान लगाएँ",
        simBadge: "परिदृश्य मॉडलिंग",
        simSliderLabel: "बचाए जाने वाले उच्च-जोखिम ग्राहकों का लक्ष्य %",
        simScaleMin: "5% (न्यूनतम)",
        simScaleMid: "25% (लक्ष्य)",
        simScaleMax: "50% (आक्रामक)",
        simMetric1Label: "बचाए गए उच्च-जोखिम ग्राहक",
        simMetric1Sub: "कुल {count} उच्च-जोखिम उपयोगकर्ताओं में से",
        simMetric2Label: "मासिक राजस्व बचत",
        simMetric2Unit: "/ माह",
        simMetric3Label: "वार्षिक राजस्व बचत",
        simMetric3Unit: "/ वर्ष",
        watchTitle: "शीर्ष उच्च-जोखिम सक्रिय ग्राहक सूची",
        watchSub: "जोखिम स्कोर ≥ 60 वाले सक्रिय सब्सक्राइबर — सॉर्ट करने के लिए कॉलम हेडर पर क्लिक करें",
        searchPlaceholder: "ग्राहक ID, शहर या प्लान खोजें...",
        optTop25: "शीर्ष 25 दिखाएँ",
        optTop50: "शीर्ष 50 दिखाएँ",
        optShowAll: "सभी दिखाएँ",
        downloadBtn: "उच्च-जोखिम CSV डाउनलोड करें",
        thCustomerId: "ग्राहक ID",
        thCity: "शहर",
        thPlan: "प्लान प्रकार",
        thLate: "विलंब / घटनाएँ (30 दिन)",
        thTickets: "सपोर्ट टिकट (30 दिन)",
        thScore: "जोखिम स्कोर",
        thRevenue: "मासिक राजस्व (₹)",
        watchEmpty: "वर्तमान फ़िल्टर से कोई उच्च-जोखिम सक्रिय ग्राहक मेल नहीं खाता।",
        watchShowing: "{total} में से {visible} उच्च-जोखिम सक्रिय ग्राहक दिखाए जा रहे हैं",
        watchShowingCapped: "{total} प्रीव्यू पंक्तियों में से {visible} दिखाए जा रहे हैं (शीर्ष {cap} पूल · कुल {fullTotal} उच्च-जोखिम)",
        mapperTitle: "अपनी CSV कॉलम मैप करें",
        mapperSub: "अपनी फ़ाइल के कॉलम को हमारे चर्न स्कीमा से मिलाएँ। आवश्यक फ़ील्ड अपने-आप मिलान किए गए हैं।",
        mapperFileInfo: "फ़ाइल: {filename} ({rows} डेटा पंक्तियाँ, {cols} कॉलम मिले)",
        mapperRequiredTitle: "आवश्यक फ़ील्ड (6)",
        mapperOptionalTitle: "वैकल्पिक परिचालन फ़ील्ड (3)",
        mapperSelectPlaceholder: "-- कॉलम चुनें --",
        mapperDefaultZero: "डेटासेट में नहीं है (डिफ़ॉल्ट 0)",
        mapperPreviewTitle: "लाइव 3-पंक्ति CSV प्रीव्यू",
        mapperCancelBtn: "रद्द करें",
        mapperAnalyzeBtn: "डेटासेट विश्लेषित करें",
        mapperMissingRequiredErr: "कृपया विश्लेषण से पहले सभी 6 आवश्यक फ़ील्ड मैप करें।",
        mapFields: {
          customer_id: "ग्राहक ID",
          city: "शहर / स्थान",
          plan_type: "प्लान / अनुबंध प्रकार",
          tenure_months: "अवधि (महीने)",
          monthly_revenue_inr: "मासिक राजस्व / शुल्क",
          is_churned: "चर्न स्थिति (1/0 या Yes/No)",
          late_deliveries_30d: "विलंब / घर्षण (30 दिन)",
          support_tickets_30d: "सपोर्ट टिकट (30 दिन)",
          days_since_last_order: "अंतिम गतिविधि के बाद के दिन"
        },
        riskFormulaFooter: "जोखिम स्कोर = विलंब/घटनाएँ (30) + निष्क्रियता (30) + सपोर्ट टिकट (25) + प्लान प्रकार (15)",
        recTitle: "मुख्य व्यावसायिक सुझाव",
        recSub: "कोहोर्ट और घर्षण विश्लेषण से प्राप्त प्राथमिकता वाले रिटेंशन कदम",
        rec1Title: "1. घर्षण घटनाओं पर SLA सुरक्षा",
        rec1Body: "चर्न <strong>{zeroRate}%</strong> (0 घटना) से बढ़कर <strong>{threeRate}%</strong> (3+ घटनाएँ) हो जाता है। 30 दिनों में दूसरी समस्या पर तुरंत ₹50–₹100 क्रेडिट और प्राथमिकता समाधान दें।",
        rec2Title: "2. शुरुआती 90-दिन ऑनबोर्डिंग सुधारें",
        rec2Body: "नए सदस्य (<strong>1–3 माह</strong>) <strong>{newRate}%</strong> पर छोड़ते हैं, जबकि वफादार (13–24 माह) <strong>{loyalRate}%</strong> पर। पहले 60 दिनों में 7-दिन की निष्क्रियता पर रिमाइंडर भेजें।",
        rec3Title: "3. उच्च-चर्न प्लान को अपग्रेड करें",
        rec3Body: "<strong>{highPlan}</strong> में <strong>{highRate}%</strong> चर्न ({highLost}/माह हानि) है बनाम <strong>{lowPlan}</strong> में <strong>{lowRate}%</strong>। तीसरे महीने में सक्रिय {highPlan} उपयोगकर्ताओं को अपग्रेड छूट दें।",
        rec4Title: "4. शहर-विशिष्ट ऑपरेशंस हस्तक्षेप",
        rec4Body: "<strong>{topCity}</strong> में सर्वाधिक लीकेज (<strong>{topCityLost}</strong>/माह, {topCityRate}% चर्न) है और <strong>{highRateCity}</strong> में <strong>{highRateVal}%</strong> चर्न है। स्थानीय SLA सुधारें।",
        footerText: "क्विक-कॉमर्स सब्सक्रिप्शन चर्न और रेवेन्यू लीकेज एनालाइज़र • Python, SQLite, SQL और Chart.js से निर्मित"
      },
      mr: {
        brandEyebrow: "रिटेन्शन इंटेलिजन्स",
        pageTitle: "क्विक-कॉमर्स सबस्क्रिप्शन चर्न आणि रेव्हेन्यू लीकेज विश्लेषक",
        pageSubtitle: "इंटरअॅक्टिव्ह रिटेन्शन प्लॅटफॉर्म • SQLite + Python + Chart.js",
        a11yLabel: "मजकूर आकार",
        langLabel: "भाषा निवडा",
        themeLight: "लाइट मोड",
        themeDark: "सॉफ्ट डार्क",
        welcomeHeading: "डेटासेट निवडा किंवा तुमचा CSV अपलोड करा",
        welcomeSub: "तीन तयार भारतीय डेमो डेटासेट निवडा किंवा स्थानिक विश्लेषणासाठी कोणताही ग्राहक चर्न CSV ड्रॉप करा.",
        heroBadgeText: "रिटेन्शन इंटेलिजन्स प्लॅटफॉर्म • झिरो बॅकएंड",
        heroTitle: "काही सेकंदात ग्राहक चर्न आणि रेव्हेन्यू लीकेज ओळखा",
        heroSubtitle: "34,000+ भारतीय सबस्क्रिप्शन नोंदी एक्सप्लोर करा किंवा महसूल तोटा व उच्च-जोखीम खाती शोधण्यासाठी ब्राउझरमध्ये खाजगीरित्या कोणताही CSV अपलोड करा.",
        heroLaunchDemoBtn: "25k डेमो सुरू करा →",
        heroUploadCsvBtn: "तुमचा CSV अपलोड करा",
        trust1: "100% खाजगी (इन-ब्राउझर)",
        trust2: "SQLite-सत्यापित क्वेरी",
        trust3: "7 भारतीय भाषा",
        trust4: "A/A+/A++ सुलभ",
        previewCardTitle: "क्विक-कॉमर्स • 12 शहरे",
        previewLiveBadge: "थेट आढावा",
        prevKpi1Label: "चर्न वाढ",
        prevKpi1Sub: "3+ उशीरा ऑर्डर",
        prevKpi2Label: "उच्च-जोखीम यादी",
        prevKpi2Sub: "{rev}/महिना जोखमीत",
        prevKpi3Label: "ROI सिम्युलेटर",
        prevKpi3Sub: "20% बचत/महिना",
        prevChartTitle: "उशीरा डिलिव्हरीमुळे चर्न वाढ",
        prevRiskLabel: "सक्रिय जोखीम वितरण",
        prevRiskSummary: "उच्च {high}% • मध्यम {med}% • कमी {low}%",
        dropzoneMapperNote: "स्मार्ट कॉलम मॅपरमुळे कोणतीही कॉलम नावे चालतात",
        howHeading: "हे कसे कार्य करते",
        howSub: "कच्च्या CSV फाइलपासून अचूक रिटेन्शन निर्णयापर्यंत तीन सोप्या पायऱ्या.",
        how1Title: "डेटा घ्या आणि मॅप करा",
        how1Desc: "डेमो निवडा किंवा कोणताही चर्न CSV अपलोड करा—कॉलम काही सेकंदात आपोआप जुळतात.",
        how2Title: "ऑटो-क्लीन आणि गुण",
        how2Desc: "डुप्लिकेट काढते, शहरे प्रमाणित करते, रिक्त मूल्ये भरते आणि 0–100 जोखीम गुण काढते.",
        how3Title: "कृती आणि ROI मोजणी",
        how3Desc: "शहर/प्लॅन गळती फिल्टर करा, बचत अंदाज घ्या, SQL पहा किंवा उच्च-जोखीम CSV व PDF अहवाल काढा.",
        footerCredit: "शौनक मंडल यांनी निर्मित",
        footerGithubText: "GitHub रिपॉझिटरी",
        footerSqlBtn: "SQL क्वेरी पहा",
        uploadCardTitle: "तुमचा CSV अपलोड करा",
        uploadCardSub: "डेटा ऑटो-क्लीन करण्यासाठी, चर्न जोखीम (0–100) मोजण्यासाठी आणि महसूल तोटा पाहण्यासाठी फाइल निवडा.",
        privacyBadge: "100% खाजगी — फक्त तुमच्या ब्राउझरमध्ये प्रक्रिया होते",
        dropzoneTitle: "तुमची CSV फाइल येथे ड्रॅग आणि ड्रॉप करा",
        dropzoneHint: "डुप्लिकेट customer_id काढते, शहरांची नावे सुधारते, रिक्त मूल्ये भरते आणि सक्रिय खात्यांना गुण देते.",
        uploadCsvBtn: "CSV अपलोड करा",
        downloadTemplateBtn: "टेम्पलेट CSV डाउनलोड करा",
        demoCardTitle: "भारतीय डेमो डेटासेट एक्सप्लोर करा",
        demoCardSub: "तीन भारतीय सबस्क्रिप्शन क्षेत्रांमधील वास्तविक चर्न नमुने पहा.",
        demoCountBadge: "3 डेमो डेटासेट",
        loadDemoBtn: "डॅशबोर्ड उघडा →",
        rowsBadge: "{rows} ओळी",
        demo1Title: "क्विक-कॉमर्स मेंबरशिप (12 भारतीय शहरे)",
        demo1Desc: "12 टियर-1 आणि टियर-2 शहरांमध्ये SQL-सत्यापित 10-मिनिट डिलिव्हरी सदस्यता (मासिक ₹199, त्रैमासिक ₹499, वार्षिक ₹1499).",
        demo2Title: "OTT स्ट्रीमिंग सबस्क्रिप्शन (भारत)",
        demo2Desc: "10 भारतीय शहरांमध्ये मोबाइल ₹149, सुपर ₹499 आणि प्रीमियम ₹1499 प्लॅनची व्हिडिओ स्ट्रीमिंग तुलना.",
        demo3Title: "फिटनेस आणि वेलनेस क्लब मेंबरशिप (भारत)",
        demo3Desc: "10 भारतीय शहरांमध्ये मासिक ₹999, त्रैमासिक ₹2499 आणि वार्षिक ₹7999 जिम सदस्यता.",
        demoActiveBadge: "डेमो डेटासेट",
        customActiveBadge: "कस्टम CSV",
        demoActiveSummary: "{rows} अद्वितीय सदस्य लोड झाले",
        customActiveSummary: "{cleanRows} स्वच्छ ओळी • {dupsRemoved} डुप्लिकेट काढले • {missingImputed} रिक्त मूल्ये भरली",
        switchDatasetBtn: "डेटासेट बदला",
        viewSqlBtn: "SQL पहा",
        savePdfBtn: "PDF अहवाल जतन करा",
        sqlModalTitle: "SQLite विश्लेषण क्वेरी (sql/churn_analysis.sql)",
        sqlModalSub: "KPI, विंडो फंक्शन रँकिंग, कोहोर्ट CASE आणि CTE जोखीम स्कोअरिंगसाठी 6 SQL क्वेरी.",
        copySqlBtn: "SQL कॉपी करा",
        copiedSqlBtn: "कॉपी झाले!",
        sqlModalDoneBtn: "बंद करा",
        sqlDescriptions: [
          "क्वेरी 1 (कार्यकारी KPI): एकूण सदस्य, सक्रिय वि. रद्द, चर्न दर % आणि मासिक महसूल तोटा (₹).",
          "क्वेरी 2 (शहरानुसार गळती): RANK() OVER (...) वापरून शहरांची महसूल तोट्यानुसार क्रमवारी लावते.",
          "क्वेरी 3 (प्लॅन प्रकार): विविध प्लॅनमधील सदस्य, चर्न दर %, सरासरी कालावधी आणि तोटा तुलना करते.",
          "क्वेरी 4 (परिचालन अडचण): CASE WHEN वापरून late_deliveries_30d चे 0, 1-2 आणि 3+ गट तयार करते.",
          "क्वेरी 5 (कालावधी कोहोर्ट): tenure_months चे 1-3m (नवीन), 4-12m (मध्यम) आणि 13-24m (निष्ठावान) गट करते.",
          "क्वेरी 6 (CTE जोखीम स्कोअरिंग): सक्रिय ग्राहकांना 0–100 गुण देऊन जोखमीतील महसुलाचा सारांश देते."
        ],
        uploadMissingColsErr: "आवश्यक स्तंभ गहाळ आहेत: {cols}. अपेक्षित स्वरूपासाठी टेम्पलेट CSV डाउनलोड करा.",
        uploadEmptyErr: "अपलोड केलेल्या CSV फाइलमध्ये वैध डेटा ओळी नाहीत.",
        uploadReadErr: "CSV फाइल वाचता आली नाही. कृपया वैध UTF-8 CSV फाइल निवडा.",
        cityLabel: "शहर",
        allCities: "सर्व शहरे",
        unknownCity: "अज्ञात",
        planLabel: "प्लॅन प्रकार",
        allPlans: "सर्व प्लॅन",
        planNames: {
          "Monthly ₹199": "मासिक ₹199",
          "Quarterly ₹499": "त्रैमासिक ₹499",
          "Annual ₹1499": "वार्षिक ₹1499",
          "Mobile ₹149": "मोबाइल ₹149",
          "Super ₹499": "सुपर ₹499",
          "Premium ₹1499": "प्रीमियम ₹1499",
          "Monthly ₹999": "मासिक ₹999",
          "Quarterly ₹2499": "त्रैमासिक ₹2499",
          "Annual ₹7999": "वार्षिक ₹7999"
        },
        resetBtn: "फिल्टर रीसेट करा",
        kpiLabelSubs: "एकूण सदस्य",
        kpiSubsBreakdown: "{active} सक्रिय · {churned} रद्द",
        kpiLabelChurn: "चर्न दर (%)",
        kpiChurnedCount: "{churned} रद्द खाती",
        kpiLabelLost: "मासिक महसूल तोटा (₹)",
        kpiLostSub: "{exact} (एकूण {total} पैकी {pct}%)",
        kpiLabelRisk: "उच्च-जोखीम सक्रिय महसूल (₹)",
        kpiRiskSub: "{count} उच्च-जोखीम सक्रिय सदस्य ({exact})",
        chart1Title: "शहरानुसार मासिक महसूल तोटा",
        chart1Sub: "उच्चतम ते न्यूनतम मासिक गळतीनुसार क्रमवारी (₹)",
        chart1XAxis: "मासिक महसूल तोटा (₹ लाख)",
        chart1Tooltip: "तोटा: {exact} ({pct}% चर्न)",
        noData: "डेटा नाही",
        chart2Title: "विलंब / अडचण घटनांनुसार (30d) चर्न दर",
        chart2Sub: "0, 1-2 आणि 3+ घटनांचा सदस्य टिकण्यावर परिणाम",
        lateSpikeBadge: "3+ वर {mult}x वाढ",
        deliveryImpactBadge: "अडचण परिणाम",
        lateLabels: ["0 घटना", "1-2 घटना", "3+ घटना"],
        churnRatePct: "चर्न दर (%)",
        lateTooltip: "चर्न: {pct}% ({churned}/{subs} सदस्य)",
        chart3Title: "प्लॅन प्रकार आणि कालावधी गटानुसार चर्न दर",
        chart3Sub: "सुरुवातीच्या महिन्यांत लवचिक प्लॅनमध्ये सर्वाधिक चर्न दिसतो",
        cohortBadge: "कालावधी तुलना",
        cohortLabels: ["1-3म (नवीन)", "4-12म (मध्यम)", "13-24म (निष्ठावान)"],
        cohortTooltip: "{plan}: {pct}% चर्न",
        chart4Title: "सक्रिय ग्राहक जोखीम स्तर विभाजन",
        chart4Sub: "सक्रिय सदस्य आणि जोखमीतील मासिक महसुलाचे वितरण",
        riskBadge: "जोखीम गुण (0–100)",
        tierNames: {
          "High Risk": "उच्च जोखीम",
          "Medium Risk": "मध्यम जोखीम",
          "Low Risk": "कमी जोखीम"
        },
        riskTooltip: "{tier}: {count} ग्राहक ({rev}/महिना)",
        simTitle: "रिटेन्शन ROI सिम्युलेटर",
        simSub: "उच्च-जोखीम सक्रिय ग्राहकांना वाचवून मासिक आणि वार्षिक महसूल बचतीचा अंदाज घ्या",
        simBadge: "अंदाज मॉडेलिंग",
        simSliderLabel: "वाचवलेल्या उच्च-जोखीम ग्राहकांचे लक्ष्य %",
        simScaleMin: "5% (सौम्य)",
        simScaleMid: "25% (लक्ष्य)",
        simScaleMax: "50% (आक्रमक)",
        simMetric1Label: "वाचवलेले उच्च-जोखीम ग्राहक",
        simMetric1Sub: "एकूण {count} उच्च-जोखीम वापरकर्त्यांपैकी",
        simMetric2Label: "मासिक महसूल बचत",
        simMetric2Unit: "/ महिना",
        simMetric3Label: "वार्षिक महसूल बचत",
        simMetric3Unit: "/ वर्ष",
        watchTitle: "शीर्ष उच्च-जोखीम सक्रिय ग्राहक यादी",
        watchSub: "जोखीम गुण ≥ 60 असलेले सक्रिय सदस्य — क्रमवारी लावण्यासाठी स्तंभावर क्लिक करा",
        searchPlaceholder: "ग्राहक ID, शहर किंवा प्लॅन शोधा...",
        optTop25: "शीर्ष 25 दाखवा",
        optTop50: "शीर्ष 50 दाखवा",
        optShowAll: "सर्व दाखवा",
        downloadBtn: "उच्च-जोखीम CSV डाउनलोड करा",
        thCustomerId: "ग्राहक ID",
        thCity: "शहर",
        thPlan: "प्लॅन प्रकार",
        thLate: "विलंब / घटना (30d)",
        thTickets: "सपोर्ट तिकीट (30d)",
        thScore: "जोखीम गुण",
        thRevenue: "मासिक महसूल (₹)",
        watchEmpty: "सध्याच्या फिल्टरशी जुळणारे कोणतेही उच्च-जोखीम सक्रिय ग्राहक नाहीत.",
        watchShowing: "{total} पैकी {visible} उच्च-जोखीम सक्रिय ग्राहक दाखवत आहे",
        watchShowingCapped: "{total} प्रीव्ह्यू ओळींपैकी {visible} दाखवत आहे (शीर्ष {cap} पूल · एकूण {fullTotal} उच्च-जोखीम)",
        mapperTitle: "तुमचे CSV स्तंभ मॅप करा",
        mapperSub: "तुमच्या फाइलचे स्तंभ आमच्या चर्न स्कीमाशी जुळवा. आवश्यक फील्ड आपोआप जुळवली आहेत.",
        mapperFileInfo: "फाइल: {filename} ({rows} डेटा ओळी, {cols} स्तंभ)",
        mapperRequiredTitle: "आवश्यक फील्ड (6)",
        mapperOptionalTitle: "पर्यायी परिचालन फील्ड (3)",
        mapperSelectPlaceholder: "-- स्तंभ निवडा --",
        mapperDefaultZero: "डेटासेटमध्ये नाही (डीफॉल्ट 0)",
        mapperPreviewTitle: "थेट 3-ओळ CSV प्रीव्ह्यू",
        mapperCancelBtn: "रद्द करा",
        mapperAnalyzeBtn: "डेटासेटचे विश्लेषण करा",
        mapperMissingRequiredErr: "कृपया विश्लेषण करण्यापूर्वी सर्व 6 आवश्यक फील्ड मॅप करा.",
        mapFields: {
          customer_id: "ग्राहक ID",
          city: "शहर / स्थान",
          plan_type: "प्लॅन / करार प्रकार",
          tenure_months: "कालावधी (महिने)",
          monthly_revenue_inr: "मासिक महसूल / शुल्क",
          is_churned: "चर्न स्थिती (1/0 किंवा Yes/No)",
          late_deliveries_30d: "विलंब / अडचण (30 दिवस)",
          support_tickets_30d: "सपोर्ट तिकिटे (30 दिवस)",
          days_since_last_order: "शेवटच्या क्रियेनंतरचे दिवस"
        },
        riskFormulaFooter: "जोखीम गुण = विलंब/घटना (30) + निष्क्रियता (30) + तिकिटे (25) + प्लॅन (15)",
        recTitle: "मुख्य व्यावसायिक शिफारसी",
        recSub: "कालावधी आणि अडचणींच्या विश्लेषणावर आधारित प्राधान्यकृत उपाय",
        rec1Title: "1. अडचणींवर SLA संरक्षण",
        rec1Body: "चर्न <strong>{zeroRate}%</strong> (0 घटना) वरून <strong>{threeRate}%</strong> (3+ घटना) पर्यंत वाढतो. 30 दिवसांत दुसऱ्या समस्येवर स्वयंचलित ₹50–₹100 क्रेडिट द्या.",
        rec2Title: "2. सुरुवातीचे 90 दिवस ऑनबोर्डिंग सुधारा",
        rec2Body: "नवीन सदस्य (<strong>1–3म</strong>) <strong>{newRate}%</strong> दराने सोडतात, तर निष्ठावान (13–24म) <strong>{loyalRate}%</strong> दराने. पहिल्या 60 दिवसांत 7 दिवसांच्या निष्क्रियतेवर संदेश पाठवा.",
        rec3Title: "3. उच्च-चर्न प्लॅन अपग्रेड करा",
        rec3Body: "<strong>{highPlan}</strong> चा चर्न <strong>{highRate}%</strong> ({highLost}/महिना तोटा) आहे, तर <strong>{lowPlan}</strong> चा <strong>{lowRate}%</strong>. तिसऱ्या महिन्यात {highPlan} वापरकर्त्यांना नूतनीकरण सूट द्या.",
        rec4Title: "4. शहर-विशिष्ट ऑपरेशन्स उपाय",
        rec4Body: "<strong>{topCity}</strong> मध्ये सर्वाधिक गळती (<strong>{topCityLost}</strong>/महिना, {topCityRate}% चर्न) आहे आणि <strong>{highRateCity}</strong> मध्ये <strong>{highRateVal}%</strong> चर्न आहे. स्थानिक SLA तपासा.",
        footerText: "क्विक-कॉमर्स सबस्क्रिप्शन चर्न आणि रेव्हेन्यू लीकेज विश्लेषक • Python, SQLite, SQL आणि Chart.js द्वारे निर्मित"
      },
      kn: {
        brandEyebrow: "ರಿಟೆನ್ಷನ್ ಇಂಟೆಲಿಜೆನ್ಸ್",
        pageTitle: "ಕ್ವಿಕ್-ಕಾಮರ್ಸ್ ಚಂದಾದಾರಿಕೆ ಚರ್ನ್ ಮತ್ತು ಆದಾಯ ಸೋರಿಕೆ ವಿಶ್ಲೇಷಕ",
        pageSubtitle: "ಇಂಟರಾಕ್ಟಿವ್ ರಿಟೆನ್ಷನ್ ವೇದಿಕೆ • SQLite + Python + Chart.js",
        a11yLabel: "ಪಠ್ಯ ಗಾತ್ರ",
        langLabel: "ಭಾಷೆ ಆಯ್ಕೆಮಾಡಿ",
        themeLight: "ಲೈಟ್ ಮೋಡ್",
        themeDark: "ಸಾಫ್ಟ್ ಡಾರ್ಕ್",
        welcomeHeading: "ಡೇಟಾಸೆಟ್ ಆಯ್ಕೆಮಾಡಿ ಅಥವಾ ನಿಮ್ಮ CSV ಅಪ್‌ಲೋಡ್ ಮಾಡಿ",
        welcomeSub: "ಮೂರು ಭಾರತೀಯ ಡೆಮೊಗಳಲ್ಲಿ ಒಂದನ್ನು ಆಯ್ಕೆಮಾಡಿ ಅಥವಾ ಸ್ಥಳೀಯ ವಿಶ್ಲೇಷಣೆಗಾಗಿ ಯಾವುದೇ ಚರ್ನ್ CSV ಬಿಡಿ.",
        heroBadgeText: "ರಿಟೆನ್ಷನ್ ಇಂಟೆಲಿಜೆನ್ಸ್ ವೇದಿಕೆ • ಶೂನ್ಯ ಬ್ಯಾಕೆಂಡ್",
        heroTitle: "ಕೆಲವೇ ಸೆಕೆಂಡ್‌ಗಳಲ್ಲಿ ಗ್ರಾಹಕ ಚರ್ನ್ ಮತ್ತು ಆದಾಯ ಸೋರಿಕೆ ಪತ್ತೆಹಚ್ಚಿ",
        heroSubtitle: "34,000+ ಭಾರತೀಯ ಚಂದಾದಾರಿಕೆ ದಾಖಲೆಗಳನ್ನು ಅನ್ವೇಷಿಸಿ ಅಥವಾ ಆದಾಯ ನಷ್ಟ ಮತ್ತು ಹೆಚ್ಚು-ಅಪಾಯದ ಖಾತೆಗಳನ್ನು ಕಂಡುಹಿಡಿಯಲು ನಿಮ್ಮ ಬ್ರೌಸರ್‌ನಲ್ಲಿ ಖಾಸಗಿಯಾಗಿ CSV ಅಪ್‌ಲೋಡ್ ಮಾಡಿ.",
        heroLaunchDemoBtn: "25k ಡೆಮೊ ಪ್ರಾರಂಭಿಸಿ →",
        heroUploadCsvBtn: "ನಿಮ್ಮ CSV ಅಪ್‌ಲೋಡ್ ಮಾಡಿ",
        trust1: "100% ಖಾಸಗಿ (ಇನ್-ಬ್ರೌಸರ್)",
        trust2: "SQLite-ಪರಿಶೀಲಿತ ಪ್ರಶ್ನೆಗಳು",
        trust3: "7 ಭಾರತೀಯ ಭಾಷೆಗಳು",
        trust4: "A/A+/A++ ಸುಲಭ ಪ್ರವೇಶ",
        previewCardTitle: "ಕ್ವಿಕ್-ಕಾಮರ್ಸ್ • 12 ನಗರಗಳು",
        previewLiveBadge: "ಲೈವ್ ಸ್ನ್ಯಾಪ್‌ಶಾಟ್",
        prevKpi1Label: "ಚರ್ನ್ ಏರಿಕೆ",
        prevKpi1Sub: "3+ ತಡ ಆರ್ಡರ್",
        prevKpi2Label: "ಹೆಚ್ಚು-ಅಪಾಯ ಪಟ್ಟಿ",
        prevKpi2Sub: "{rev}/ತಿಂ ಅಪಾಯದಲ್ಲಿ",
        prevKpi3Label: "ROI ಸಿಮ್ಯುಲೇಟರ್",
        prevKpi3Sub: "20% ಉಳಿತಾಯ/ತಿಂ",
        prevChartTitle: "ತಡವಾದ ವಿತರಣೆಯಿಂದ ಚರ್ನ್ ಏರಿಕೆ",
        prevRiskLabel: "ಸಕ್ರಿಯ ಅಪಾಯ ವಿತರಣೆ",
        prevRiskSummary: "ಹೆಚ್ಚು {high}% • ಮಧ್ಯಮ {med}% • ಕಡಿಮೆ {low}%",
        dropzoneMapperNote: "ಸ್ಮಾರ್ಟ್ ಕಾಲಮ್ ಮ್ಯಾಪರ್ ಮೂಲಕ ಯಾವುದೇ ಕಾಲಮ್ ಹೆಸರು ಕೆಲಸ ಮಾಡುತ್ತದೆ",
        howHeading: "ಇದು ಹೇಗೆ ಕೆಲಸ ಮಾಡುತ್ತದೆ",
        howSub: "ಕಚ್ಚಾ CSV ಫೈಲ್‌ನಿಂದ ನಿರ್ಧಾರ-ಸಿದ್ಧ ರಿಟೆನ್ಷನ್ ಒಳನೋಟಗಳಿಗೆ ಮೂರು ಹಂತಗಳು.",
        how1Title: "ಸೇರಿಸಿ ಮತ್ತು ಮ್ಯಾಪ್ ಮಾಡಿ",
        how1Desc: "ಡೆಮೊ ಆಯ್ಕೆಮಾಡಿ ಅಥವಾ ಯಾವುದೇ ಚರ್ನ್ CSV ಅಪ್‌ಲೋಡ್ ಮಾಡಿ—ಕಾಲಮ್‌ಗಳು ತಕ್ಷಣ ಹೊಂದಾಣಿಕೆಯಾಗುತ್ತವೆ.",
        how2Title: "ಆಟೋ-ಕ್ಲೀನ್ ಮತ್ತು ಸ್ಕೋರ್",
        how2Desc: "ನಕಲುಗಳನ್ನು ತೆಗೆಯುತ್ತದೆ, ನಗರಗಳನ್ನು ಸರಿಪಡಿಸುತ್ತದೆ, ಖಾಲಿ ಮೌಲ್ಯ ತುಂಬುತ್ತದೆ ಮತ್ತು 0–100 ಅಪಾಯ ಸ್ಕೋರ್ ನೀಡುತ್ತದೆ.",
        how3Title: "ಕ್ರಿಯೆ ಮತ್ತು ROI ಲೆಕ್ಕಾಚಾರ",
        how3Desc: "ನಗರ/ಪ್ಲಾನ್ ಸೋರಿಕೆ ಫಿಲ್ಟರ್ ಮಾಡಿ, ಉಳಿತಾಯ ಸಿಮ್ಯುಲೇಟ್ ಮಾಡಿ, SQL ನೋಡಿ ಅಥವಾ CSV/PDF ರಫ್ತು ಮಾಡಿ.",
        footerCredit: "ಶೌನಕ್ ಮಂಡಲ್ ಅವರಿಂದ ನಿರ್ಮಿತ",
        footerGithubText: "GitHub ರೆಪೊಸಿಟರಿ",
        footerSqlBtn: "SQL ಪ್ರಶ್ನೆಗಳನ್ನು ನೋಡಿ",
        uploadCardTitle: "ನಿಮ್ಮ ಸ್ವಂತ CSV ಅಪ್‌ಲೋಡ್ ಮಾಡಿ",
        uploadCardSub: "ಡೇಟಾ ಸ್ವಚ್ಛಗೊಳಿಸಲು, ಚರ್ನ್ ಅಪಾಯ (0–100) ಲೆಕ್ಕಾಚಾರ ಮಾಡಲು ಮತ್ತು ಆದಾಯ ಸೋರಿಕೆ ನೋಡಲು ಫೈಲ್ ಆರಿಸಿ.",
        privacyBadge: "100% ಖಾಸಗಿ — ನಿಮ್ಮ ಬ್ರೌಸರ್‌ನಲ್ಲಿಯೇ ಪ್ರಕ್ರಿಯೆಗೊಳ್ಳುತ್ತದೆ",
        dropzoneTitle: "ನಿಮ್ಮ CSV ಫೈಲ್ ಅನ್ನು ಇಲ್ಲಿ ಎಳೆಯಿರಿ ಮತ್ತು ಬಿಡಿ",
        dropzoneHint: "ನಕಲಿ customer_id ತೆಗೆಯುತ್ತದೆ, ನಗರದ ಹೆಸರುಗಳನ್ನು ಸರಿಪಡಿಸುತ್ತದೆ, ಖಾಲಿ ಸಂಖ್ಯೆಗಳನ್ನು ತುಂಬುತ್ತದೆ ಮತ್ತು ಸಕ್ರಿಯ ಖಾತೆಗಳನ್ನು ಸ್ಕೋರ್ ಮಾಡುತ್ತದೆ.",
        uploadCsvBtn: "CSV ಅಪ್‌ಲೋಡ್ ಮಾಡಿ",
        downloadTemplateBtn: "ಟೆಂಪ್ಲೇಟ್ CSV ಡೌನ್‌ಲೋಡ್ ಮಾಡಿ",
        demoCardTitle: "ಭಾರತೀಯ ಡೆಮೊ ಡೇಟಾಸೆಟ್‌ಗಳನ್ನು ಅನ್ವೇಷಿಸಿ",
        demoCardSub: "ಮೂರು ಭಾರತೀಯ ಚಂದಾದಾರಿಕೆ ವಲಯಗಳಲ್ಲಿ ನೈಜ ಚರ್ನ್ ಮಾದರಿಗಳನ್ನು ಅನ್ವೇಷಿಸಿ.",
        demoCountBadge: "3 ಡೆಮೊ ಡೇಟಾಸೆಟ್",
        loadDemoBtn: "ಡ್ಯಾಶ್‌ಬೋರ್ಡ್ ತೆರೆಯಿರಿ →",
        rowsBadge: "{rows} ಸಾಲುಗಳು",
        demo1Title: "ಕ್ವಿಕ್-ಕಾಮರ್ಸ್ ಸದಸ್ಯತ್ವ (12 ಭಾರತೀಯ ನಗರಗಳು)",
        demo1Desc: "12 ಟೈಯರ್-1 ಮತ್ತು ಟೈಯರ್-2 ನಗರಗಳಲ್ಲಿ SQL-ಪರಿಶೀಲಿತ 10-ನಿಮಿಷ ವಿತರಣಾ ಸದಸ್ಯತ್ವ (ಮಾಸಿಕ ₹199, ತ್ರೈಮಾಸಿಕ ₹499, ವಾರ್ಷಿಕ ₹1499).",
        demo2Title: "OTT ಸ್ಟ್ರೀಮಿಂಗ್ ಚಂದಾದಾರಿಕೆಗಳು (ಭಾರತ)",
        demo2Desc: "10 ಭಾರತೀಯ ನಗರಗಳಲ್ಲಿ ಮೊಬೈಲ್ ₹149, ಸೂಪರ್ ₹499 ಮತ್ತು ಪ್ರೀಮಿಯಂ ₹1499 ಪ್ಲಾನ್‌ಗಳ ಹೋಲಿಕೆ.",
        demo3Title: "ಫಿಟ್‌ನೆಸ್ ಮತ್ತು ವೆಲ್‌ನೆಸ್ ಕ್ಲಬ್ ಸದಸ್ಯತ್ವ (ಭಾರತ)",
        demo3Desc: "10 ಭಾರತೀಯ ನಗರಗಳಲ್ಲಿ ಮಾಸಿಕ ₹999, ತ್ರೈಮಾಸಿಕ ₹2499 ಮತ್ತು ವಾರ್ಷಿಕ ₹7999 ಜಿಮ್ ಸದಸ್ಯತ್ವ.",
        demoActiveBadge: "ಡೆಮೊ ಡೇಟಾಸೆಟ್",
        customActiveBadge: "ಕಸ್ಟಮ್ CSV",
        demoActiveSummary: "{rows} ಅನನ್ಯ ಚಂದಾದಾರರು ಲೋಡ್ ಆಗಿದ್ದಾರೆ",
        customActiveSummary: "{cleanRows} ಸ್ವಚ್ಛ ಸಾಲುಗಳು • {dupsRemoved} ನಕಲುಗಳು ತೆಗೆಯಲಾಗಿದೆ • {missingImputed} ಖಾಲಿ ಮೌಲ್ಯಗಳು ತುಂಬಲಾಗಿದೆ",
        switchDatasetBtn: "ಡೇಟಾಸೆಟ್ ಬದಲಿಸಿ",
        viewSqlBtn: "SQL ನೋಡಿ",
        savePdfBtn: "PDF ವರದಿ ಉಳಿಸಿ",
        sqlModalTitle: "SQLite ವಿಶ್ಲೇಷಣಾ ಪ್ರಶ್ನೆಗಳು (sql/churn_analysis.sql)",
        sqlModalSub: "KPIಗಳು, ವಿಂಡೋ ಫಂಕ್ಷನ್ ಶ್ರೇಣಿಗಳು, CASE ತರ್ಕ ಮತ್ತು CTE ಅಪಾಯ ಸ್ಕೋರಿಂಗ್ ನಡೆಸುವ 6 SQL ಪ್ರಶ್ನೆಗಳು.",
        copySqlBtn: "SQL ನಕಲಿಸಿ",
        copiedSqlBtn: "ನಕಲಿಸಲಾಗಿದೆ!",
        sqlModalDoneBtn: "ಮುಚ್ಚಿ",
        sqlDescriptions: [
          "ಪ್ರಶ್ನೆ 1 (ಕಾರ್ಯನಿರ್ವಾಹಕ KPI): ಒಟ್ಟು ಚಂದಾದಾರರು, ಸಕ್ರಿಯ vs ರದ್ದು, ಚರ್ನ್ ದರ % ಮತ್ತು ಮಾಸಿಕ ನಷ್ಟ (₹).",
          "ಪ್ರಶ್ನೆ 2 (ನಗರವಾರು ಸೋರಿಕೆ): RANK() OVER (...) ಬಳಸಿ ನಗರಗಳನ್ನು ನಷ್ಟದ ಆಧಾರದ ಮೇಲೆ ಶ್ರೇಣೀಕರಿಸುತ್ತದೆ.",
          "ಪ್ರಶ್ನೆ 3 (ಪ್ಲಾನ್ ವಿಭಜನೆ): ಪ್ಲಾನ್‌ಗಳಾದ್ಯಂತ ಚಂದಾದಾರರು, ಚರ್ನ್ ದರ %, ಸರಾಸರಿ ಅವಧಿ ಮತ್ತು ನಷ್ಟವನ್ನು ಹೋಲಿಸುತ್ತದೆ.",
          "ಪ್ರಶ್ನೆ 4 (ಕಾರ್ಯಾಚರಣೆ ಘರ್ಷಣೆ): CASE WHEN ಮೂಲಕ late_deliveries_30d ಅನ್ನು 0, 1-2, 3+ ಗುಂಪುಗಳಾಗಿ ವಿಂಗಡಿಸುತ್ತದೆ.",
          "ಪ್ರಶ್ನೆ 5 (ಅವಧಿ ಗುಂಪುಗಳು): tenure_months ಅನ್ನು 1-3m (ಹೊಸ), 4-12m (ಮಧ್ಯಮ), 13-24m (ನಿಷ್ಠಾವಂತ) ಗುಂಪು ಮಾಡುತ್ತದೆ.",
          "ಪ್ರಶ್ನೆ 6 (CTE ಅಪಾಯ ಸ್ಕೋರಿಂಗ್): ಸಕ್ರಿಯ ಗ್ರಾಹಕರಿಗೆ 0–100 ಸ್ಕೋರ್ ನೀಡಿ ಅಪಾಯದ ಆದಾಯವನ್ನು ಸಾರಾಂಶಿಸುತ್ತದೆ."
        ],
        uploadMissingColsErr: "ಅಗತ್ಯವಿರುವ ಕಾಲಮ್‌ಗಳು ಕಾಣೆಯಾಗಿವೆ: {cols}. ನಿರೀಕ್ಷಿತ ಸ್ವರೂಪಕ್ಕಾಗಿ ಟೆಂಪ್ಲೇಟ್ CSV ಡೌನ್‌ಲೋಡ್ ಮಾಡಿ.",
        uploadEmptyErr: "ಅಪ್‌ಲೋಡ್ ಮಾಡಿದ CSV ನಲ್ಲಿ ಮಾನ್ಯ ಡೇಟಾ ಸಾಲುಗಳಿಲ್ಲ.",
        uploadReadErr: "CSV ಫೈಲ್ ಓದಲು ಸಾಧ್ಯವಾಗಲಿಲ್ಲ. ದಯವಿಟ್ಟು ಮಾನ್ಯ UTF-8 CSV ಫೈಲ್ ಆಯ್ಕೆಮಾಡಿ.",
        cityLabel: "ನಗರ",
        allCities: "ಎಲ್ಲಾ ನಗರಗಳು",
        unknownCity: "ತಿಳಿದಿಲ್ಲ",
        planLabel: "ಪ್ಲಾನ್ ಪ್ರಕಾರ",
        allPlans: "ಎಲ್ಲಾ ಪ್ಲಾನ್‌ಗಳು",
        planNames: {
          "Monthly ₹199": "ಮಾಸಿಕ ₹199",
          "Quarterly ₹499": "ತ್ರೈಮಾಸಿಕ ₹499",
          "Annual ₹1499": "ವಾರ್ಷಿಕ ₹1499",
          "Mobile ₹149": "ಮೊಬೈಲ್ ₹149",
          "Super ₹499": "ಸೂಪರ್ ₹499",
          "Premium ₹1499": "ಪ್ರೀಮಿಯಂ ₹1499",
          "Monthly ₹999": "ಮಾಸಿಕ ₹999",
          "Quarterly ₹2499": "ತ್ರೈಮಾಸಿಕ ₹2499",
          "Annual ₹7999": "ವಾರ್ಷಿಕ ₹7999"
        },
        resetBtn: "ಫಿಲ್ಟರ್ ಮರುಹೊಂದಿಸಿ",
        kpiLabelSubs: "ಒಟ್ಟು ಚಂದಾದಾರರು",
        kpiSubsBreakdown: "{active} ಸಕ್ರಿಯ · {churned} ರದ್ದು",
        kpiLabelChurn: "ಚರ್ನ್ ದರ (%)",
        kpiChurnedCount: "{churned} ರದ್ದಾದ ಖಾತೆಗಳು",
        kpiLabelLost: "ಮಾಸಿಕ ಆದಾಯ ನಷ್ಟ (₹)",
        kpiLostSub: "{exact} (ಒಟ್ಟು {total} ನಲ್ಲಿ {pct}%)",
        kpiLabelRisk: "ಹೆಚ್ಚು-ಅಪಾಯದ ಸಕ್ರಿಯ ಆದಾಯ (₹)",
        kpiRiskSub: "{count} ಹೆಚ್ಚು-ಅಪಾಯದ ಸಕ್ರಿಯ ಚಂದಾದಾರರು ({exact})",
        chart1Title: "ನಗರವಾರು ಮಾಸಿಕ ಆದಾಯ ನಷ್ಟ",
        chart1Sub: "ಹೆಚ್ಚಿನದರಿಂದ ಕಡಿಮೆ ಮಾಸಿಕ ಸೋರಿಕೆ ಶ್ರೇಣಿ (₹)",
        chart1XAxis: "ಮಾಸಿಕ ಆದಾಯ ನಷ್ಟ (₹ ಲಕ್ಷ)",
        chart1Tooltip: "ನಷ್ಟ: {exact} ({pct}% ಚರ್ನ್)",
        noData: "ಡೇಟಾ ಇಲ್ಲ",
        chart2Title: "ತಡವಾದ / ಘರ್ಷಣೆ ಘಟನೆಗಳ ಪ್ರಕಾರ ಚರ್ನ್ ದರ (30d)",
        chart2Sub: "0, 1-2 ಮತ್ತು 3+ ಘಟನೆಗಳ ಪ್ರಭಾವ",
        lateSpikeBadge: "3+ ನಲ್ಲಿ {mult}x ಏರಿಕೆ",
        deliveryImpactBadge: "ಘರ್ಷಣೆ ಪ್ರಭಾವ",
        lateLabels: ["0 ಘಟನೆಗಳು", "1-2 ಘಟನೆಗಳು", "3+ ಘಟನೆಗಳು"],
        churnRatePct: "ಚರ್ನ್ ದರ (%)",
        lateTooltip: "ಚರ್ನ್: {pct}% ({churned}/{subs} ಚಂದಾದಾರರು)",
        chart3Title: "ಪ್ಲಾನ್ ಪ್ರಕಾರ ಮತ್ತು ಅವಧಿ ಗುಂಪಿನ ಚರ್ನ್ ದರ",
        chart3Sub: "ಆರಂಭಿಕ ತಿಂಗಳುಗಳಲ್ಲಿ ಹೊಂದಿಕೊಳ್ಳುವ ಪ್ಲಾನ್‌ಗಳು ಹೆಚ್ಚಿನ ಚರ್ನ್ ಹೊಂದಿವೆ",
        cohortBadge: "ಗುಂಪು ಹೋಲಿಕೆ",
        cohortLabels: ["1-3ತಿಂ (ಹೊಸ)", "4-12ತಿಂ (ಮಧ್ಯಮ)", "13-24ತಿಂ (ನಿಷ್ಠಾವಂತ)"],
        cohortTooltip: "{plan}: {pct}% ಚರ್ನ್",
        chart4Title: "ಸಕ್ರಿಯ ಗ್ರಾಹಕರ ಅಪಾಯ ಹಂತದ ವಿಭಜನೆ",
        chart4Sub: "ಸಕ್ರಿಯ ಚಂದಾದಾರರು ಮತ್ತು ಅಪಾಯದಲ್ಲಿರುವ ಮಾಸಿಕ ಆದಾಯ",
        riskBadge: "ಅಪಾಯ ಸ್ಕೋರ್ (0–100)",
        tierNames: {
          "High Risk": "ಹೆಚ್ಚು ಅಪಾಯ",
          "Medium Risk": "ಮಧ್ಯಮ ಅಪಾಯ",
          "Low Risk": "ಕಡಿಮೆ ಅಪಾಯ"
        },
        riskTooltip: "{tier}: {count} ಬಳಕೆದಾರರು ({rev}/ತಿಂ)",
        simTitle: "ರಿಟೆನ್ಷನ್ ROI ಸಿಮ್ಯುಲೇಟರ್",
        simSub: "ಹೆಚ್ಚು-ಅಪಾಯದ ಚಂದಾದಾರರನ್ನು ಉಳಿಸುವುದರಿಂದ ಆಗುವ ಮಾಸಿಕ ಮತ್ತು ವಾರ್ಷಿಕ ಉಳಿತಾಯ ಅಂದಾಜಿಸಿ",
        simBadge: "ಅಂದಾಜು ಮಾದರಿ",
        simSliderLabel: "ಉಳಿಸುವ ಹೆಚ್ಚು-ಅಪಾಯದ ಗ್ರಾಹಕರ ಗುರಿ %",
        simScaleMin: "5% (ಕಡಿಮೆ)",
        simScaleMid: "25% (ಗುರಿ)",
        simScaleMax: "50% (ಹೆಚ್ಚು)",
        simMetric1Label: "ಉಳಿಸಿದ ಹೆಚ್ಚು-ಅಪಾಯದ ಗ್ರಾಹಕರು",
        simMetric1Sub: "ಒಟ್ಟು {count} ಹೆಚ್ಚು-ಅಪಾಯದ ಬಳಕೆದಾರರಲ್ಲಿ",
        simMetric2Label: "ಮಾಸಿಕ ಆದಾಯ ಉಳಿತಾಯ",
        simMetric2Unit: "/ ತಿಂಗಳು",
        simMetric3Label: "ವಾರ್ಷಿಕ ಆದಾಯ ಉಳಿತಾಯ",
        simMetric3Unit: "/ ವರ್ಷ",
        watchTitle: "ಅಗ್ರ ಹೆಚ್ಚು-ಅಪಾಯದ ಸಕ್ರಿಯ ಗ್ರಾಹಕರ ಪಟ್ಟಿ",
        watchSub: "ಅಪಾಯ ಸ್ಕೋರ್ ≥ 60 ಹೊಂದಿರುವ ಸಕ್ರಿಯ ಚಂದಾದಾರರು — ವಿಂಗಡಿಸಲು ಕಾಲಮ್ ಕ್ಲಿಕ್ ಮಾಡಿ",
        searchPlaceholder: "ಗ್ರಾಹಕ ID, ನಗರ, ಪ್ಲಾನ್ ಹುಡುಕಿ...",
        optTop25: "ಅಗ್ರ 25 ತೋರಿಸಿ",
        optTop50: "ಅಗ್ರ 50 ತೋರಿಸಿ",
        optShowAll: "ಎಲ್ಲವನ್ನೂ ತೋರಿಸಿ",
        downloadBtn: "ಹೆಚ್ಚು-ಅಪಾಯದ CSV ಡೌನ್‌ಲೋಡ್",
        thCustomerId: "ಗ್ರಾಹಕ ID",
        thCity: "ನಗರ",
        thPlan: "ಪ್ಲಾನ್ ಪ್ರಕಾರ",
        thLate: "ತಡವಾದ / ಘಟನೆ (30d)",
        thTickets: "ಬೆಂಬಲ ಟಿಕೆಟ್ (30d)",
        thScore: "ಅಪಾಯ ಸ್ಕೋರ್",
        thRevenue: "ಮಾಸಿಕ ಆದಾಯ (₹)",
        watchEmpty: "ಪ್ರಸ್ತುತ ಫಿಲ್ಟರ್‌ಗಳಿಗೆ ಯಾವುದೇ ಹೆಚ್ಚು-ಅಪಾಯದ ಸಕ್ರಿಯ ಗ್ರಾಹಕರು ಹೊಂದಿಕೆಯಾಗುತ್ತಿಲ್ಲ.",
        watchShowing: "{total} ರಲ್ಲಿ {visible} ಹೆಚ್ಚು-ಅಪಾಯದ ಸಕ್ರಿಯ ಗ್ರಾಹಕರನ್ನು ತೋರಿಸಲಾಗುತ್ತಿದೆ",
        watchShowingCapped: "{total} ಪೂರ್ವವೀಕ್ಷಣೆ ಸಾಲುಗಳಲ್ಲಿ {visible} ತೋರಿಸಲಾಗುತ್ತಿದೆ (ಅಗ್ರ {cap} ಪೂಲ್ · ಒಟ್ಟು {fullTotal} ಹೆಚ್ಚು-ಅಪಾಯ)",
        mapperTitle: "ನಿಮ್ಮ CSV ಕಾಲಮ್‌ಗಳನ್ನು ಮ್ಯಾಪ್ ಮಾಡಿ",
        mapperSub: "ನಿಮ್ಮ ಫೈಲ್‌ನ ಕಾಲಮ್‌ಗಳನ್ನು ನಮ್ಮ ಚರ್ನ್ ಸ್ಕೀಮಾಗೆ ಹೊಂದಿಸಿ. ಅಗತ್ಯ ಕ್ಷೇತ್ರಗಳು ಸ್ವಯಂಚಾಲಿತವಾಗಿ ಹೊಂದಾಣಿಕೆಯಾಗಿವೆ.",
        mapperFileInfo: "ಫೈಲ್: {filename} ({rows} ಡೇಟಾ ಸಾಲುಗಳು, {cols} ಕಾಲಮ್‌ಗಳು)",
        mapperRequiredTitle: "ಅಗತ್ಯ ಕ್ಷೇತ್ರಗಳು (6)",
        mapperOptionalTitle: "ಐಚ್ಛಿಕ ಕಾರ್ಯಾಚರಣೆ ಕ್ಷೇತ್ರಗಳು (3)",
        mapperSelectPlaceholder: "-- ಕಾಲಮ್ ಆಯ್ಕೆಮಾಡಿ --",
        mapperDefaultZero: "ಡೇಟಾಸೆಟ್‌ನಲ್ಲಿಲ್ಲ (ಡೀಫಾಲ್ಟ್ 0)",
        mapperPreviewTitle: "ನೇರ 3-ಸಾಲು CSV ಪೂರ್ವವೀಕ್ಷಣೆ",
        mapperCancelBtn: "ರದ್ದುಮಾಡಿ",
        mapperAnalyzeBtn: "ಡೇಟಾಸೆಟ್ ವಿಶ್ಲೇಷಿಸಿ",
        mapperMissingRequiredErr: "ದಯವಿಟ್ಟು ವಿಶ್ಲೇಷಿಸುವ ಮೊದಲು ಎಲ್ಲಾ 6 ಅಗತ್ಯ ಕ್ಷೇತ್ರಗಳನ್ನು ಮ್ಯಾಪ್ ಮಾಡಿ.",
        mapFields: {
          customer_id: "ಗ್ರಾಹಕ ID",
          city: "ನಗರ / ಸ್ಥಳ",
          plan_type: "ಪ್ಲಾನ್ / ಒಪ್ಪಂದ ಪ್ರಕಾರ",
          tenure_months: "ಅವಧಿ (ತಿಂಗಳುಗಳು)",
          monthly_revenue_inr: "ಮಾಸಿಕ ಆದಾಯ / ಶುಲ್ಕ",
          is_churned: "ಚರ್ನ್ ಸ್ಥಿತಿ (1/0 ಅಥವಾ Yes/No)",
          late_deliveries_30d: "ತಡ / ಘರ್ಷಣೆ (30 ದಿನ)",
          support_tickets_30d: "ಬೆಂಬಲ ಟಿಕೆಟ್ (30 ದಿನ)",
          days_since_last_order: "ಕೊನೆಯ ಚಟುವಟಿಕೆಯ ನಂತರದ ದಿನಗಳು"
        },
        riskFormulaFooter: "ಅಪಾಯ ಸ್ಕೋರ್ = ಘಟನೆಗಳು (30) + ನಿಷ್ಕ್ರಿಯತೆ (30) + ಟಿಕೆಟ್ (25) + ಪ್ಲಾನ್ (15)",
        recTitle: "ಪ್ರಮುಖ ವ್ಯಾಪಾರ ಶಿಫಾರಸುಗಳು",
        recSub: "ಅವಧಿ ಮತ್ತು ಘರ್ಷಣೆ ವಿಶ್ಲೇಷಣೆಯಿಂದ ಪಡೆದ ಆದ್ಯತೆಯ ಕ್ರಮಗಳು",
        rec1Title: "1. ಘರ್ಷಣೆ ಘಟನೆಗಳಲ್ಲಿ SLA ರಕ್ಷಣೆ",
        rec1Body: "ಚರ್ನ್ <strong>{zeroRate}%</strong> (0 ಘಟನೆ) ದಿಂದ <strong>{threeRate}%</strong> (3+ ಘಟನೆ) ಕ್ಕೆ ಏರುತ್ತದೆ. 30 ದಿನಗಳಲ್ಲಿ 2ನೇ ಸಮಸ್ಯೆಯಲ್ಲಿ ₹50–₹100 ಕ್ರೆಡಿಟ್ ನೀಡಿ.",
        rec2Title: "2. ಮೊದಲ 90 ದಿನಗಳ ಆನ್‌ಬೋರ್ಡಿಂಗ್ ಸುಧಾರಿಸಿ",
        rec2Body: "ಹೊಸ ಸದಸ್ಯರು (<strong>1–3ತಿಂ</strong>) <strong>{newRate}%</strong> ದರದಲ್ಲಿ ಬಿಡುತ್ತಾರೆ, ನಿಷ್ಠಾವಂತರು (13–24ತಿಂ) <strong>{loyalRate}%</strong>. ಮೊದಲ 60 ದಿನಗಳಲ್ಲಿ 7-ದಿನದ ನಿಷ್ಕ್ರಿಯತೆ ಜ್ಞಾಪನೆ ಕಳುಹಿಸಿ.",
        rec3Title: "3. ಹೆಚ್ಚು-ಚರ್ನ್ ಪ್ಲಾನ್‌ಗಳನ್ನು ಅಪ್‌ಗ್ರೇಡ್ ಮಾಡಿ",
        rec3Body: "<strong>{highPlan}</strong> ಚರ್ನ್ <strong>{highRate}%</strong> ({highLost}/ತಿಂ ನಷ್ಟ) vs <strong>{lowPlan}</strong> <strong>{lowRate}%</strong>. 3ನೇ ತಿಂಗಳಲ್ಲಿ {highPlan} ಬಳಕೆದಾರರಿಗೆ ನವೀಕರಣ ರಿಯಾಯಿತಿ ನೀಡಿ.",
        rec4Title: "4. ನಗರ-ನಿರ್ದಿಷ್ಟ ಕಾರ್ಯಾಚರಣೆ ಕ್ರಮಗಳು",
        rec4Body: "<strong>{topCity}</strong> ಅತ್ಯಧಿಕ ನಷ್ಟ ಹೊಂದಿದೆ (<strong>{topCityLost}</strong>/ತಿಂ, {topCityRate}% ಚರ್ನ್), ಮತ್ತು <strong>{highRateCity}</strong> ನಲ್ಲಿ <strong>{highRateVal}%</strong> ಚರ್ನ್ ಇದೆ. ಸ್ಥಳೀಯ SLA ಸರಿಪಡಿಸಿ.",
        footerText: "ಕ್ವಿಕ್-ಕಾಮರ್ಸ್ ಚಂದಾದಾರಿಕೆ ಚರ್ನ್ ಮತ್ತು ಆದಾಯ ಸೋರಿಕೆ ವಿಶ್ಲೇಷಕ • Python, SQLite, SQL & Chart.js ನಿಂದ ನಿರ್ಮಿಸಲಾಗಿದೆ"
      },
      ta: {
        brandEyebrow: "தக்கவைப்பு நுண்ணறிவு",
        pageTitle: "குவிக்-காமர்ஸ் சந்தா இழப்பு & வருவாய் கசிவு பகுப்பாய்வி",
        pageSubtitle: "ஊடாடும் தக்கவைப்பு தளம் • SQLite + Python + Chart.js",
        a11yLabel: "எழுத்து அளவு",
        langLabel: "மொழி தேர்வு",
        themeLight: "ஒளி பயன்முறை",
        themeDark: "மென் இருள்",
        welcomeHeading: "தரவுத்தொகுப்பைத் தேர்ந்தெடுக்கவும் அல்லது CSV பதிவேற்றவும்",
        welcomeSub: "மூன்று இந்திய டெமோக்களில் ஒன்றைத் தேர்ந்தெடுக்கவும் அல்லது உள்ளூர் பகுப்பாய்விற்கு எந்த CSV கோப்பையும் இடவும்.",
        heroBadgeText: "தக்கவைப்பு நுண்ணறிவு தளம் • பேக்கெண்ட் இல்லை",
        heroTitle: "வாடிக்கையாளர் இழப்பு & வருவாய் கசிவை வினாடிகளில் கண்டறியுங்கள்",
        heroSubtitle: "34,000+ இந்திய சந்தா பதிவுகளை ஆராயுங்கள் அல்லது வருவாய் இழப்பையும் உயர்-ஆபத்து கணக்குகளையும் கண்டறிய உலாவியில் பாதுகாப்பாக CSV பதிவேற்றுங்கள்.",
        heroLaunchDemoBtn: "25k டெமோவைத் திற →",
        heroUploadCsvBtn: "உங்கள் CSV ஐ பதிவேற்று",
        trust1: "100% தனிப்பட்டது (உலாவியில்)",
        trust2: "SQLite-சரிபார்க்கப்பட்ட வினவல்கள்",
        trust3: "7 இந்திய மொழிகள்",
        trust4: "A/A+/A++ அணுகக்கூடியது",
        previewCardTitle: "குவிக்-காமர்ஸ் • 12 நகரங்கள்",
        previewLiveBadge: "நேரடி காட்சி",
        prevKpi1Label: "இழப்பு உயர்வு",
        prevKpi1Sub: "3+ தாமத ஆர்டர்",
        prevKpi2Label: "உயர்-ஆபத்து பட்டியல்",
        prevKpi2Sub: "{rev}/மாதம் ஆபத்தில்",
        prevKpi3Label: "ROI சிமுலேட்டர்",
        prevKpi3Sub: "20% சேமிப்பு/மாதம்",
        prevChartTitle: "தாமத டெலிவரி இழப்பு உயர்வு",
        prevRiskLabel: "செயலில் உள்ள ஆபத்து பகிர்வு",
        prevRiskSummary: "உயர் {high}% • நடுத்தர {med}% • குறை {low}%",
        dropzoneMapperNote: "ஸ்மார்ட் நெடுவரிசை இணைப்பி மூலம் எந்தத் தலைப்பும் பொருந்தும்",
        howHeading: "இது எப்படி செயல்படுகிறது",
        howSub: "CSV கோப்பிலிருந்து தெளிவான தக்கவைப்பு முடிவுகளுக்கு மூன்று படிகள்.",
        how1Title: "சேர்த்து இணைக்கவும்",
        how1Desc: "டெமோவைத் தேர்ந்தெடுக்கவும் அல்லது எந்த CSV ஐயும் பதிவேற்றவும்—நெடுவரிசைகள் வினாடிகளில் பொருந்தும்.",
        how2Title: "தானியங்கி சுத்தம் & மதிப்பெண்",
        how2Desc: "நகல்களை நீக்கி, நகரங்களைச் சீராக்கி, வெற்று மதிப்புகளை நிரப்பி 0–100 மதிப்பெண் கணக்கிடுகிறது.",
        how3Title: "நடவடிக்கை & ROI கணக்கீடு",
        how3Desc: "நகர/திட்ட கசிவை வடிகட்டி, சேமிப்பைக் கணித்து, SQL பார்த்து CSV/PDF அறிக்கை பதிவிறக்குங்கள்.",
        footerCredit: "ஷௌனக் மண்டல் உருவாக்கியது",
        footerGithubText: "GitHub களஞ்சியம்",
        footerSqlBtn: "SQL வினவல்களைக் காண்க",
        uploadCardTitle: "உங்கள் CSV ஐ பதிவேற்றவும்",
        uploadCardSub: "தரவை சுத்தம் செய்ய, இழப்பு அபாயத்தை (0–100) கணிக்க மற்றும் வருவாய் இழப்பை அளவிட கோப்பைத் தேர்ந்தெடுக்கவும்.",
        privacyBadge: "100% தனிப்பட்டது — உங்கள் உலாவியிலேயே செயலாக்கப்படுகிறது",
        dropzoneTitle: "உங்கள் CSV கோப்பை இங்கே இழுத்து விடவும்",
        dropzoneHint: "நகல் customer_id களை நீக்கி, நகரப் பெயர்களைச் சீராக்கி, வெற்று எண்களை நிரப்பி செயலில் உள்ள கணக்குகளை மதிப்பிடுகிறது.",
        uploadCsvBtn: "CSV பதிவேற்று",
        downloadTemplateBtn: "மாதிரி CSV பதிவிறக்கு",
        demoCardTitle: "இந்திய டெமோ தரவுத்தொகுப்புகளை ஆராயுங்கள்",
        demoCardSub: "மூன்று இந்திய சந்தா துறைகளில் உண்மையான இழப்பு முறைகளை ஆராயுங்கள்.",
        demoCountBadge: "3 டெமோ தரவுகள்",
        loadDemoBtn: "டாஷ்போர்டைத் திற →",
        rowsBadge: "{rows} வரிசைகள்",
        demo1Title: "குவிக்-காமர்ஸ் உறுப்பினர் (12 இந்திய நகரங்கள்)",
        demo1Desc: "12 டயர்-1 & டயர்-2 நகரங்களில் SQL-சரிபார்க்கப்பட்ட 10-நிமிட டெலிவரி சந்தா (மாதாந்திர ₹199, காலாண்டு ₹499, ஆண்டு ₹1499).",
        demo2Title: "OTT ஸ்ட்ரீமிங் சந்தாக்கள் (இந்தியா)",
        demo2Desc: "10 இந்திய நகரங்களில் மொபைல் ₹149, சூப்பர் ₹499 மற்றும் பிரீமியம் ₹1499 திட்டங்களின் ஒப்பீடு.",
        demo3Title: "ஃபிட்னஸ் & வெல்னஸ் கிளப் சந்தா (இந்தியா)",
        demo3Desc: "10 இந்திய நகரங்களில் மாதாந்திர ₹999, காலாண்டு ₹2499 மற்றும் ஆண்டு ₹7999 ஜிம் சந்தாக்கள்.",
        demoActiveBadge: "டெமோ தரவு",
        customActiveBadge: "தனிப்பயன் CSV",
        demoActiveSummary: "{rows} தனித்த சந்தாதாரர்கள் ஏற்றப்பட்டனர்",
        customActiveSummary: "{cleanRows} சுத்த வரிசைகள் • {dupsRemoved} நகல்கள் நீக்கப்பட்டன • {missingImputed} வெற்று மதிப்புகள் நிரப்பப்பட்டன",
        switchDatasetBtn: "தரவுத்தொகுப்பை மாற்று",
        viewSqlBtn: "SQL காண்க",
        savePdfBtn: "PDF அறிக்கை சேமி",
        sqlModalTitle: "SQLite பகுப்பாய்வு வினவல்கள் (sql/churn_analysis.sql)",
        sqlModalSub: "KPIகள், Window Function தரவரிசை, CASE தர்க்கம் & CTE ஆபத்து மதிப்பெண்ணுக்கான 6 SQL வினவல்கள்.",
        copySqlBtn: "SQL நகலெடு",
        copiedSqlBtn: "நகலெடுக்கப்பட்டது!",
        sqlModalDoneBtn: "மூடு",
        sqlDescriptions: [
          "வினவல் 1 (நிர்வாக KPI): மொத்த சந்தாதாரர்கள், செயலில் vs ரத்து, இழப்பு % மற்றும் மாத வருவாய் இழப்பு (₹).",
          "வினவல் 2 (நகரக் கசிவு): RANK() OVER (...) மூலம் நகரங்களை வருவாய் இழப்பு அடிப்படையில் வரிசைப்படுத்துகிறது.",
          "வினவல் 3 (திட்டப் பிரிவு): திட்டங்களுக்கிடையே சந்தாதாரர்கள், இழப்பு %, சராசரி காலம் & இழப்பை ஒப்பிடுகிறது.",
          "வினவல் 4 (செயல்பாட்டு சிக்கல்): CASE WHEN மூலம் late_deliveries_30d ஐ 0, 1-2, 3+ எனப் பிரிக்கிறது.",
          "வினவல் 5 (காலக் குழுக்கள்): tenure_months ஐ 1-3m (புதிய), 4-12m (நடுத்தர), 13-24m (நிரந்தர) எனப் பிரிக்கிறது.",
          "வினவல் 6 (CTE ஆபத்து மதிப்பெண்): செயலில் உள்ள வாடிக்கையாளர்களுக்கு 0–100 மதிப்பெண் வழங்கி வருவாயைக் கணக்கிடுகிறது."
        ],
        uploadMissingColsErr: "தேவையான நெடுவரிசைகள் இல்லை: {cols}. சரியான வடிவத்தைக் காண மாதிரி CSV ஐப் பதிவிறக்கவும்.",
        uploadEmptyErr: "பதிவேற்றிய CSV கோப்பில் செல்லுபடியாகும் தரவு வரிசைகள் இல்லை.",
        uploadReadErr: "CSV கோப்பைப் படிக்க முடியவில்லை. சரியான UTF-8 CSV கோப்பைத் தேர்ந்தெடுக்கவும்.",
        cityLabel: "நகரம்",
        allCities: "அனைத்து நகரங்கள்",
        unknownCity: "தெரியாதது",
        planLabel: "திட்ட வகை",
        allPlans: "அனைத்து திட்டங்கள்",
        planNames: {
          "Monthly ₹199": "மாதாந்திர ₹199",
          "Quarterly ₹499": "காலாண்டு ₹499",
          "Annual ₹1499": "ஆண்டு ₹1499",
          "Mobile ₹149": "மொபைல் ₹149",
          "Super ₹499": "சூப்பர் ₹499",
          "Premium ₹1499": "பிரீமியம் ₹1499",
          "Monthly ₹999": "மாதாந்திர ₹999",
          "Quarterly ₹2499": "காலாண்டு ₹2499",
          "Annual ₹7999": "ஆண்டு ₹7999"
        },
        resetBtn: "வடிகட்டியை மீட்டமை",
        kpiLabelSubs: "மொத்த சந்தாதாரர்கள்",
        kpiSubsBreakdown: "{active} செயலில் · {churned} ரத்து",
        kpiLabelChurn: "சந்தா இழப்பு விகிதம் (%)",
        kpiChurnedCount: "{churned} ரத்து செய்யப்பட்ட கணக்குகள்",
        kpiLabelLost: "மாதாந்திர வருவாய் இழப்பு (₹)",
        kpiLostSub: "{exact} (மொத்தம் {total} இல் {pct}%)",
        kpiLabelRisk: "உயர்-ஆபத்து செயலில் உள்ள வருவாய் (₹)",
        kpiRiskSub: "{count} உயர்-ஆபத்து செயலில் உள்ள சந்தாதாரர்கள் ({exact})",
        chart1Title: "நகரம் வாரியான மாதாந்திர வருவாய் இழப்பு",
        chart1Sub: "அதிக இழப்பிலிருந்து குறைந்த இழப்பு வரிசை (₹)",
        chart1XAxis: "மாதாந்திர வருவாய் இழப்பு (₹ லட்சம்)",
        chart1Tooltip: "இழப்பு: {exact} ({pct}% இழப்பு)",
        noData: "தரவு இல்லை",
        chart2Title: "தாமதம் / சிக்கல் நிகழ்வுகள் (30d) வாரியான இழப்பு",
        chart2Sub: "0, 1-2 மற்றும் 3+ நிகழ்வுகளின் தாக்கம்",
        lateSpikeBadge: "3+ இல் {mult}x உயர்வு",
        deliveryImpactBadge: "சிக்கல் தாக்கம்",
        lateLabels: ["0 நிகழ்வுகள்", "1-2 நிகழ்வுகள்", "3+ நிகழ்வுகள்"],
        churnRatePct: "இழப்பு விகிதம் (%)",
        lateTooltip: "இழப்பு: {pct}% ({churned}/{subs} சந்தாதாரர்கள்)",
        chart3Title: "திட்ட வகை & கால அளவு வாரியான இழப்பு விகிதம்",
        chart3Sub: "ஆரம்ப மாதங்களில் நெகிழ்வான திட்டங்களில் அதிக இழப்பு ஏற்படுகிறது",
        cohortBadge: "குழு ஒப்பீடு",
        cohortLabels: ["1-3மாதம் (புதிய)", "4-12மாதம் (நடுத்தர)", "13-24மாதம் (நிரந்தர)"],
        cohortTooltip: "{plan}: {pct}% இழப்பு",
        chart4Title: "செயலில் உள்ள வாடிக்கையாளர் ஆபத்து நிலை பிரிவு",
        chart4Sub: "செயலில் உள்ள சந்தாதாரர்கள் & ஆபத்தில் உள்ள மாதாந்திர வருவாய்",
        riskBadge: "ஆபத்து மதிப்பெண் (0–100)",
        tierNames: {
          "High Risk": "உயர் ஆபத்து",
          "Medium Risk": "நடுத்தர ஆபத்து",
          "Low Risk": "குறைந்த ஆபத்து"
        },
        riskTooltip: "{tier}: {count} பயனர்கள் ({rev}/மாதம்)",
        simTitle: "தக்கவைப்பு ROI சிமுலேட்டர்",
        simSub: "உயர்-ஆபத்து சந்தாதாரர்களைக் காப்பதன் மூலம் கிடைக்கும் மாதாந்திர & ஆண்டு சேமிப்பை கணக்கிடுங்கள்",
        simBadge: "மாதிரி கணிப்பு",
        simSliderLabel: "காக்கப்படும் உயர்-ஆபத்து வாடிக்கையாளர் இலக்கு %",
        simScaleMin: "5% (குறைவு)",
        simScaleMid: "25% (இலக்கு)",
        simScaleMax: "50% (உயர்வு)",
        simMetric1Label: "காக்கப்பட்ட உயர்-ஆபத்து வாடிக்கையாளர்கள்",
        simMetric1Sub: "மொத்தம் {count} உயர்-ஆபத்து பயனர்களில்",
        simMetric2Label: "மாதாந்திர வருவாய் சேமிப்பு",
        simMetric2Unit: "/ மாதம்",
        simMetric3Label: "ஆண்டு வருவாய் சேமிப்பு",
        simMetric3Unit: "/ ஆண்டு",
        watchTitle: "முதன்மை உயர்-ஆபத்து செயலில் உள்ள வாடிக்கையாளர்கள்",
        watchSub: "ஆபத்து மதிப்பெண் ≥ 60 உள்ள சந்தாதாரர்கள் — வரிசைப்படுத்த தலைப்பைக் கிளிக் செய்க",
        searchPlaceholder: "வாடிக்கையாளர் ID, நகரம், திட்டம் தேடு...",
        optTop25: "முதல் 25 காட்டு",
        optTop50: "முதல் 50 காட்டு",
        optShowAll: "அனைத்தையும் காட்டு",
        downloadBtn: "உயர்-ஆபத்து CSV பதிவிறக்கு",
        thCustomerId: "வாடிக்கையாளர் ID",
        thCity: "நகரம்",
        thPlan: "திட்ட வகை",
        thLate: "தாமதம் / நிகழ்வு (30d)",
        thTickets: "ஆதரவு டிக்கெட் (30d)",
        thScore: "ஆபத்து மதிப்பெண்",
        thRevenue: "மாத வருவாய் (₹)",
        watchEmpty: "தற்போதைய வடிகட்டிகளுக்கு பொருந்தும் உயர்-ஆபத்து வாடிக்கையாளர்கள் இல்லை.",
        watchShowing: "{total} இல் {visible} உயர்-ஆபத்து வாடிக்கையாளர்கள் காட்டப்படுகிறார்கள்",
        watchShowingCapped: "{total} முன்னோட்ட வரிசைகளில் {visible} காட்டப்படுகிறது (முதல் {cap} தொகுப்பு · மொத்தம் {fullTotal} உயர்-ஆபத்து)",
        mapperTitle: "உங்கள் CSV நெடுவரிசைகளை இணைக்கவும்",
        mapperSub: "உங்கள் கோப்பின் நெடுவரிசைகளை எங்கள் சந்தா இழப்பு அமைப்புடன் பொருத்தவும். தேவையானவை தானாகப் பொருத்தப்பட்டுள்ளன.",
        mapperFileInfo: "கோப்பு: {filename} ({rows} தரவு வரிசைகள், {cols} நெடுவரிசைகள்)",
        mapperRequiredTitle: "தேவையான புலங்கள் (6)",
        mapperOptionalTitle: "விருப்ப செயல்பாட்டு புலங்கள் (3)",
        mapperSelectPlaceholder: "-- நெடுவரிசையைத் தேர்ந்தெடுக்கவும் --",
        mapperDefaultZero: "தரவில் இல்லை (இயல்புநிலை 0)",
        mapperPreviewTitle: "நேரடி 3-வரிசை CSV முன்னோட்டம்",
        mapperCancelBtn: "ரத்து செய்",
        mapperAnalyzeBtn: "தரவைப் பகுப்பாய்வு செய்",
        mapperMissingRequiredErr: "பகுப்பாய்வு செய்வதற்கு முன் 6 தேவையான புலங்களையும் இணைக்கவும்.",
        mapFields: {
          customer_id: "வாடிக்கையாளர் ID",
          city: "நகரம் / இடம்",
          plan_type: "திட்டம் / ஒப்பந்த வகை",
          tenure_months: "கால அளவு (மாதங்கள்)",
          monthly_revenue_inr: "மாத வருவாய் / கட்டணம்",
          is_churned: "இழப்பு நிலை (1/0 அல்லது Yes/No)",
          late_deliveries_30d: "தாமதம் / சிக்கல் (30 நாட்கள்)",
          support_tickets_30d: "ஆதரவு டிக்கெட் (30 நாட்கள்)",
          days_since_last_order: "கடைசி செயல்பாட்டுக்குப் பின் நாட்கள்"
        },
        riskFormulaFooter: "மதிப்பெண் = நிகழ்வுகள் (30) + செயலற்ற நாட்கள் (30) + டிக்கெட் (25) + திட்டம் (15)",
        recTitle: "முக்கிய வணிக பரிந்துரைகள்",
        recSub: "தரவு மற்றும் செயல்பாட்டு பகுப்பாய்வின் அடிப்படையில் முன்னுரிமை நடவடிக்கைகள்",
        rec1Title: "1. சிக்கல் நிகழ்வுகளில் SLA பாதுகாப்பு",
        rec1Body: "இழப்பு <strong>{zeroRate}%</strong> (0 நிகழ்வு) இலிருந்து <strong>{threeRate}%</strong> (3+ நிகழ்வுகள்) ஆக உயர்கிறது. 30 நாளில் 2வது சிக்கலில் ₹50–₹100 உடனடி கடன் வழங்குக.",
        rec2Title: "2. முதல் 90 நாட்கள் ஆன்போர்டிங்கை சரிசெய்க",
        rec2Body: "புதிய உறுப்பினர்கள் (<strong>1–3மாதம்</strong>) <strong>{newRate}%</strong> இழப்பில் உள்ளனர்; நிரந்தர உறுப்பினர்கள் (13–24மாதம்) <strong>{loyalRate}%</strong>. 7 நாள் செயலற்ற நினைவூட்டல் அனுப்புக.",
        rec3Title: "3. அதிக இழப்பு திட்டங்களை மேம்படுத்துக",
        rec3Body: "<strong>{highPlan}</strong> இழப்பு <strong>{highRate}%</strong> ({highLost}/மாதம் இழப்பு) vs <strong>{lowPlan}</strong> <strong>{lowRate}%</strong>. 3வது மாதத்தில் {highPlan} பயனர்களுக்கு புதுப்பித்தல் சலுகை வழங்குக.",
        rec4Title: "4. நகரம் வாரியான செயல்பாட்டு நடவடிக்கை",
        rec4Body: "<strong>{topCity}</strong> அதிகபட்ச இழப்பை (<strong>{topCityLost}</strong>/மாதம், {topCityRate}% இழப்பு) கொண்டுள்ளது; <strong>{highRateCity}</strong> <strong>{highRateVal}%</strong> இழப்பில் உள்ளது. உள்ளூர் SLA ஐ மேம்படுத்துக.",
        footerText: "குவிக்-காமர்ஸ் சந்தா இழப்பு & வருவாய் கசிவு பகுப்பாய்வி • Python, SQLite, SQL & Chart.js மூலம் உருவாக்கப்பட்டது"
      },
      te: {
        brandEyebrow: "రిటెన్షన్ ఇంటెలిజెన్స్",
        pageTitle: "క్విక్-కామర్స్ సబ్‌స్క్రిప్షన్ చర్న్ & రెవెన్యూ లీకేజ్ ఎనలైజర్",
        pageSubtitle: "ఇంటరాక్టివ్ రిటెన్షన్ ప్లాట్‌ఫారమ్ • SQLite + Python + Chart.js",
        a11yLabel: "టెక్స్ట్ పరిమాణం",
        langLabel: "భాషను ఎంచుకోండి",
        themeLight: "లైట్ మోడ్",
        themeDark: "సాఫ్ట్ డార్క్",
        welcomeHeading: "డేటాసెట్ ఎంచుకోండి లేదా మీ CSV అప్‌లోడ్ చేయండి",
        welcomeSub: "మూడు భారతీయ డెమోలలో ఒకదాన్ని ఎంచుకోండి లేదా స్థానిక విశ్లేషణకు ఏదైనా చర్న్ CSV ని డ్రాప్ చేయండి.",
        heroBadgeText: "రిటెన్షన్ ఇంటెలిజెన్స్ ప్లాట్‌ఫారమ్ • జీరో బ్యాకెండ్",
        heroTitle: "క్షణాల్లో కస్టమర్ చర్న్ & రెవెన్యూ లీకేజీని గుర్తించండి",
        heroSubtitle: "34,000+ భారతీయ సబ్‌స్క్రిప్షన్ రికార్డులను అన్వేషించండి లేదా ఆదాయ నష్టాన్ని మరియు హై-రిస్క్ ఖాతాలను కనుగొనడానికి బ్రౌజర్‌లో ప్రైవేట్‌గా ఏదైనా CSV అప్‌లోడ్ చేయండి.",
        heroLaunchDemoBtn: "25k డెమో ప్రారంభించండి →",
        heroUploadCsvBtn: "మీ CSV అప్‌లోడ్ చేయండి",
        trust1: "100% ప్రైవేట్ (బ్రౌజర్‌లోనే)",
        trust2: "SQLite-ధృవీకరించిన క్వెరీలు",
        trust3: "7 భారతీయ భాషలు",
        trust4: "A/A+/A++ సులభ ప్రాప్తి",
        previewCardTitle: "క్విక్-కామర్స్ • 12 నగరాలు",
        previewLiveBadge: "లైవ్ స్నాప్‌షాట్",
        prevKpi1Label: "చర్న్ పెరుగుదల",
        prevKpi1Sub: "3+ ఆలస్య ఆర్డర్లు",
        prevKpi2Label: "హై-రిస్క్ జాబితా",
        prevKpi2Sub: "{rev}/నెల రిస్క్‌లో",
        prevKpi3Label: "ROI సిమ్యులేటర్",
        prevKpi3Sub: "20% ఆదా/నెల",
        prevChartTitle: "ఆలస్య డెలివరీ చర్న్ పెరుగుదల",
        prevRiskLabel: "క్రియాశీల రిస్క్ విభజన",
        prevRiskSummary: "హై {high}% • మీడియం {med}% • లో {low}%",
        dropzoneMapperNote: "స్మార్ట్ కాలమ్ మ్యాపర్ ద్వారా ఏ కాలమ్ పేర్లయినా పనిచేస్తాయి",
        howHeading: "ఇది ఎలా పనిచేస్తుంది",
        howSub: "రా CSV నుండి నిర్ణయాలకు సిద్ధమైన రిటెన్షన్ అంతర్దృష్టుల వరకు మూడు దశలు.",
        how1Title: "తీసుకుని మ్యాప్ చేయండి",
        how1Desc: "డెమో ఎంచుకోండి లేదా ఏదైనా చర్న్ CSV అప్‌లోడ్ చేయండి—కాలమ్‌లు క్షణాల్లో సరిపోలుతాయి.",
        how2Title: "ఆటో-క్లీన్ & స్కోర్",
        how2Desc: "నకిలీలను తొలగించి, నగరాలను సరిచేసి, ఖాళీ విలువలను పూరించి 0–100 రిస్క్ స్కోర్ ఇస్తుంది.",
        how3Title: "చర్య & ROI అంచనా",
        how3Desc: "నగర/ప్లాన్ లీకేజీ ఫిల్టర్ చేసి, ఆదాను లెక్కించి, SQL చూసి CSV/PDF ఎగుమతి చేయండి.",
        footerCredit: "శౌనక్ మండల్ రూపొందించారు",
        footerGithubText: "GitHub రిపోజిటరీ",
        footerSqlBtn: "SQL క్వెరీలు చూడండి",
        uploadCardTitle: "మీ స్వంత CSV అప్‌లోడ్ చేయండి",
        uploadCardSub: "డేటాను ఆటో-క్లీన్ చేయడానికి, రిస్క్ స్కోర్ (0–100) లెక్కించడానికి మరియు ఆదాయ నష్టాన్ని చూడటానికి ఫైల్‌ను ఎంచుకోండి.",
        privacyBadge: "100% ప్రైవేట్ — మీ బ్రౌజర్‌లోనే ప్రాసెస్ చేయబడుతుంది",
        dropzoneTitle: "మీ CSV ఫైల్‌ను ఇక్కడ డ్రాగ్ & డ్రాప్ చేయండి",
        dropzoneHint: "నకిలీ customer_id లను తొలగిస్తుంది, నగరాల పేర్లను సరిచేస్తుంది, ఖాళీ సంఖ్యలను పూరించి క్రియాశీల ఖాతాలను స్కోర్ చేస్తుంది.",
        uploadCsvBtn: "CSV అప్‌లోడ్ చేయండి",
        downloadTemplateBtn: "టెంప్లేట్ CSV డౌన్‌లోడ్",
        demoCardTitle: "భారతీయ డెమో డేటాసెట్‌లను అన్వేషించండి",
        demoCardSub: "మూడు భారతీయ సబ్‌స్క్రిప్షన్ రంగాలలో వాస్తవ చర్న్ ధోరణులను అన్వేషించండి.",
        demoCountBadge: "3 డెమో డేటాసెట్లు",
        loadDemoBtn: "డ్యాష్‌బోర్డ్ తెరవండి →",
        rowsBadge: "{rows} వరుసలు",
        demo1Title: "క్విక్-కామర్స్ సభ్యత్వం (12 భారతీయ నగరాలు)",
        demo1Desc: "12 టైర్-1 & టైర్-2 నగరాలలో SQL-ధృవీకరించబడిన 10-నిమిషాల డెలివరీ సభ్యత్వం (నెలవారీ ₹199, త్రైమాసిక ₹499, వార్షిక ₹1499).",
        demo2Title: "OTT స్ట్రీమింగ్ సబ్‌స్క్రిప్షన్లు (భారత్)",
        demo2Desc: "10 భారతీయ నగరాలలో మొబైల్ ₹149, సూపర్ ₹499 మరియు ప్రీమియం ₹1499 ప్లాన్‌ల పోలిక.",
        demo3Title: "ఫిట్‌నెస్ & వెల్‌నెస్ క్లబ్ సభ్యత్వం (భారత్)",
        demo3Desc: "10 భారతీయ నగరాలలో నెలవారీ ₹999, త్రైమాసిక ₹2499 మరియు వార్షిక ₹7999 జిమ్ సభ్యత్వాలు.",
        demoActiveBadge: "డెమో డేటా",
        customActiveBadge: "కస్టమ్ CSV",
        demoActiveSummary: "{rows} ప్రత్యేక సభ్యులు లోడ్ అయ్యారు",
        customActiveSummary: "{cleanRows} శుభ్రమైన వరుసలు • {dupsRemoved} నకిలీలు తొలగించబడ్డాయి • {missingImputed} ఖాళీలు పూరించబడ్డాయి",
        switchDatasetBtn: "డేటాసెట్ మార్చండి",
        viewSqlBtn: "SQL చూడండి",
        savePdfBtn: "PDF నివేదిక సేవ్ చేయండి",
        sqlModalTitle: "SQLite విశ్లేషణ క్వెరీలు (sql/churn_analysis.sql)",
        sqlModalSub: "KPIలు, Window Function ర్యాంకింగ్, CASE లాజిక్ & CTE రిస్క్ స్కోరింగ్ నడిపే 6 SQL క్వెరీలు.",
        copySqlBtn: "SQL కాపీ చేయి",
        copiedSqlBtn: "కాపీ అయింది!",
        sqlModalDoneBtn: "మూసివేయి",
        sqlDescriptions: [
          "క్వెరీ 1 (ఎగ్జిక్యూటివ్ KPIలు): మొత్తం సభ్యులు, క్రియాశీల vs రద్దు, చర్న్ % మరియు నెలవారీ నష్టం (₹).",
          "క్వెరీ 2 (నగరాల లీకేజీ): RANK() OVER (...) ఉపయోగించి నగరాలను ఆదాయ నష్టం ప్రకారం ర్యాంక్ చేస్తుంది.",
          "క్వెరీ 3 (ప్లాన్ విభజన): ప్లాన్‌ల వారీగా సభ్యులు, చర్న్ %, సగటు కాలం & నష్టాన్ని పోలుస్తుంది.",
          "క్వెరీ 4 (ఆపరేషనల్ ఘర్షణ): CASE WHEN తో late_deliveries_30d ని 0, 1-2, 3+ బకెట్లుగా విభజిస్తుంది.",
          "క్వెరీ 5 (కాలపరిమితి కోహోర్ట్): tenure_months ని 1-3m (కొత్త), 4-12m (మధ్య), 13-24m (నిబద్ధత) గా వర్గీకరిస్తుంది.",
          "క్వెరీ 6 (CTE రిస్క్ స్కోరింగ్): క్రియాశీల కస్టమర్లకు 0–100 స్కోర్ ఇచ్చి రిస్క్ ఆదాయాన్ని సంగ్రహిస్తుంది."
        ],
        uploadMissingColsErr: "అవసరమైన కాలమ్‌లు లేవు: {cols}. సరైన ఫార్మాట్ కోసం టెంప్లేట్ CSV డౌన్‌లోడ్ చేయండి.",
        uploadEmptyErr: "అప్‌లోడ్ చేసిన CSV ఫైల్‌లో సరైన డేటా వరుసలు లేవు.",
        uploadReadErr: "CSV ఫైల్ చదవలేకపోయాము. దయచేసి సరైన UTF-8 CSV ఫైల్‌ను ఎంచుకోండి.",
        cityLabel: "నగరం",
        allCities: "అన్ని నగరాలు",
        unknownCity: "తెలియదు",
        planLabel: "ప్లాన్ రకం",
        allPlans: "అన్ని ప్లాన్‌లు",
        planNames: {
          "Monthly ₹199": "నెలవారీ ₹199",
          "Quarterly ₹499": "త్రైమాసిక ₹499",
          "Annual ₹1499": "వార్షిక ₹1499",
          "Mobile ₹149": "మొబైల్ ₹149",
          "Super ₹499": "సూపర్ ₹499",
          "Premium ₹1499": "ప్రీమియం ₹1499",
          "Monthly ₹999": "నెలవారీ ₹999",
          "Quarterly ₹2499": "త్రైమాసిక ₹2499",
          "Annual ₹7999": "వార్షిక ₹7999"
        },
        resetBtn: "ఫిల్టర్‌లు రీసెట్",
        kpiLabelSubs: "మొత్తం సభ్యులు",
        kpiSubsBreakdown: "{active} క్రియాశీల · {churned} రద్దు",
        kpiLabelChurn: "చర్న్ రేటు (%)",
        kpiChurnedCount: "{churned} రద్దు చేసిన ఖాతాలు",
        kpiLabelLost: "నెలవారీ ఆదాయ నష్టం (₹)",
        kpiLostSub: "{exact} (మొత్తం {total} లో {pct}%)",
        kpiLabelRisk: "హై-రిస్క్ క్రియాశీల ఆదాయం (₹)",
        kpiRiskSub: "{count} హై-రిస్క్ క్రియాశీల సభ్యులు ({exact})",
        chart1Title: "నగరాల వారీగా నెలవారీ ఆదాయ నష్టం",
        chart1Sub: "గరిష్టం నుండి కనిష్టం వరకు నెలవారీ ఆదాయ లీకేజీ ర్యాంకింగ్ (₹)",
        chart1XAxis: "నెలవారీ ఆదాయ నష్టం (₹ లక్షలు)",
        chart1Tooltip: "నష్టం: {exact} ({pct}% చర్న్)",
        noData: "డేటా లేదు",
        chart2Title: "ఆలస్య / ఘర్షణ సంఘటనల (30d) వారీగా చర్న్ రేటు",
        chart2Sub: "0, 1-2 మరియు 3+ సంఘటనల ప్రభావం",
        lateSpikeBadge: "3+ వద్ద {mult}x పెరుగుదల",
        deliveryImpactBadge: "ఘర్షణ ప్రభావం",
        lateLabels: ["0 సంఘటనలు", "1-2 సంఘటనలు", "3+ సంఘటనలు"],
        churnRatePct: "చర్న్ రేటు (%)",
        lateTooltip: "చర్న్: {pct}% ({churned}/{subs} సభ్యులు)",
        chart3Title: "ప్లాన్ రకం & కాలపరిమితి వారీగా చర్న్ రేటు",
        chart3Sub: "ప్రారంభ నెలల్లో ఫ్లెక్సిబుల్ ప్లాన్‌లలో అధిక చర్న్ కనిపిస్తోంది",
        cohortBadge: "కోహోర్ట్ పోలిక",
        cohortLabels: ["1-3నెలలు (కొత్త)", "4-12నెలలు (మధ్య)", "13-24నెలలు (నిబద్ధత)"],
        cohortTooltip: "{plan}: {pct}% చర్న్",
        chart4Title: "క్రియాశీల కస్టమర్ల రిస్క్ శ్రేణి విభజన",
        chart4Sub: "క్రియాశీల సభ్యులు & రిస్క్‌లో ఉన్న నెలవారీ ఆదాయం",
        riskBadge: "రిస్క్ స్కోర్ (0–100)",
        tierNames: {
          "High Risk": "హై రిస్క్",
          "Medium Risk": "మీడియం రిస్క్",
          "Low Risk": "లో రిస్క్"
        },
        riskTooltip: "{tier}: {count} వినియోగదారులు ({rev}/నెల)",
        simTitle: "రిటెన్షన్ ROI సిమ్యులేటర్",
        simSub: "హై-రిస్క్ సభ్యులను నిలుపుకోవడం ద్వారా పొందే నెలవారీ & వార్షిక ఆదాయాన్ని అంచనా వేయండి",
        simBadge: "అంచనా మోడలింగ్",
        simSliderLabel: "నిలుపుకునే హై-రిస్క్ కస్టమర్ల లక్ష్యం %",
        simScaleMin: "5% (తక్కువ)",
        simScaleMid: "25% (లక్ష్యం)",
        simScaleMax: "50% (అధికం)",
        simMetric1Label: "రక్షించబడిన హై-రిస్క్ కస్టమర్లు",
        simMetric1Sub: "మొత్తం {count} హై-రిస్క్ వినియోగదారులలో",
        simMetric2Label: "నెలవారీ ఆదాయ ఆదా",
        simMetric2Unit: "/ నెల",
        simMetric3Label: "వార్షిక ఆదాయ ఆదా",
        simMetric3Unit: "/ సంవత్సరం",
        watchTitle: "అగ్ర హై-రిస్క్ క్రియాశీల కస్టమర్ల జాబితా",
        watchSub: "రిస్క్ స్కోర్ ≥ 60 ఉన్న సభ్యులు — క్రమబద్ధీకరించడానికి కాలమ్‌పై క్లిక్ చేయండి",
        searchPlaceholder: "కస్టమర్ ID, నగరం, ప్లాన్ వెతకండి...",
        optTop25: "టాప్ 25 చూపు",
        optTop50: "టాప్ 50 చూపు",
        optShowAll: "అన్నీ చూపు",
        downloadBtn: "హై-రిస్క్ CSV డౌన్‌లోడ్",
        thCustomerId: "కస్టమర్ ID",
        thCity: "నగరం",
        thPlan: "ప్లాన్ రకం",
        thLate: "ఆలస్యం / సంఘటన (30d)",
        thTickets: "సపోర్ట్ టికెట్లు (30d)",
        thScore: "రిస్క్ స్కోర్",
        thRevenue: "నెలవారీ ఆదాయం (₹)",
        watchEmpty: "ప్రస్తుత ఫిల్టర్‌లకు సరిపోయే హై-రిస్క్ కస్టమర్లు లేరు.",
        watchShowing: "{total} లో {visible} హై-రిస్క్ క్రియాశీల కస్టమర్లు చూపబడుతున్నారు",
        watchShowingCapped: "{total} ప్రివ్యూ వరుసలలో {visible} చూపబడుతున్నాయి (టాప్ {cap} పూల్ · మొత్తం {fullTotal} హై-రిస్క్)",
        mapperTitle: "మీ CSV కాలమ్‌లను మ్యాప్ చేయండి",
        mapperSub: "మీ ఫైల్ కాలమ్‌లను మా చర్న్ స్కీమాకు సరిపోల్చండి. అవసరమైన ఫీల్డ్‌లు స్వయంచాలకంగా సరిపోల్చబడ్డాయి.",
        mapperFileInfo: "ఫైల్: {filename} ({rows} డేటా వరుసలు, {cols} కాలమ్‌లు)",
        mapperRequiredTitle: "అవసరమైన ఫీల్డ్‌లు (6)",
        mapperOptionalTitle: "ఐచ్ఛిక ఆపరేషనల్ ఫీల్డ్‌లు (3)",
        mapperSelectPlaceholder: "-- కాలమ్ ఎంచుకోండి --",
        mapperDefaultZero: "డేటాసెట్‌లో లేదు (డిఫాల్ట్ 0)",
        mapperPreviewTitle: "లైవ్ 3-వరుసల CSV ప్రివ్యూ",
        mapperCancelBtn: "రద్దు చేయండి",
        mapperAnalyzeBtn: "డేటాసెట్ విశ్లేషించండి",
        mapperMissingRequiredErr: "దయచేసి విశ్లేషించే ముందు అన్ని 6 అవసరమైన ఫీల్డ్‌లను మ్యాప్ చేయండి.",
        mapFields: {
          customer_id: "కస్టమర్ ID",
          city: "నగరం / ప్రాంతం",
          plan_type: "ప్లాన్ / కాంట్రాక్ట్ రకం",
          tenure_months: "కాలపరిమితి (నెలలు)",
          monthly_revenue_inr: "నెలవారీ ఆదాయం / ఛార్జీలు",
          is_churned: "చర్న్ స్థితి (1/0 లేదా Yes/No)",
          late_deliveries_30d: "ఆలస్యం / ఘర్షణ (30 రోజులు)",
          support_tickets_30d: "సపోర్ట్ టికెట్లు (30 రోజులు)",
          days_since_last_order: "చివరి యాక్టివిటీ తర్వాత రోజులు"
        },
        riskFormulaFooter: "రిస్క్ స్కోర్ = సంఘటనలు (30) + నిష్క్రియాత్మకత (30) + టికెట్లు (25) + ప్లాన్ (15)",
        recTitle: "ప్రధాన వ్యాపార సిఫార్సులు",
        recSub: "కోహోర్ట్ & ఘర్షణ విశ్లేషణ ఆధారిత ప్రాధాన్యత చర్యలు",
        rec1Title: "1. ఘర్షణ సంఘటనలపై SLA రక్షణ",
        rec1Body: "చర్న్ <strong>{zeroRate}%</strong> (0 సంఘటనలు) నుండి <strong>{threeRate}%</strong> (3+ సంఘటనలు) కి పెరుగుతుంది. 30 రోజుల్లో 2వ సమస్యపై ₹50–₹100 ఆటోమేటిక్ క్రెడిట్ ఇవ్వండి.",
        rec2Title: "2. మొదటి 90 రోజుల ఆన్‌బోర్డింగ్ మెరుగుపరచండి",
        rec2Body: "కొత్త సభ్యులు (<strong>1–3నెలలు</strong>) <strong>{newRate}%</strong> వద్ద చర్న్ అవుతున్నారు vs నిబద్ధత గలవారు <strong>{loyalRate}%</strong>. మొదటి 60 రోజుల్లో 7-రోజుల నిష్క్రియాత్మక అలర్ట్ పంపండి.",
        rec3Title: "3. అధిక-చర్న్ ప్లాన్‌లను అప్‌గ్రేడ్ చేయండి",
        rec3Body: "<strong>{highPlan}</strong> లో <strong>{highRate}%</strong> చర్న్ ({highLost}/నెల నష్టం) vs <strong>{lowPlan}</strong> లో <strong>{lowRate}%</strong>. 3వ నెలలో {highPlan} వినియోగదారులకు పునరుద్ధరణ డిస్కౌంట్ ఇవ్వండి.",
        rec4Title: "4. నగరాల వారీగా ఆపరేషన్స్ చర్యలు",
        rec4Body: "<strong>{topCity}</strong> అత్యధిక నష్టాన్ని (<strong>{topCityLost}</strong>/నెల, {topCityRate}% చర్న్) కలిగి ఉంది; <strong>{highRateCity}</strong> లో <strong>{highRateVal}%</strong> చర్న్ ఉంది. స్థానిక SLA ను తనిఖీ చేయండి.",
        footerText: "క్విక్-కామర్స్ సబ్‌స్క్రిప్షన్ చర్న్ & రెవెన్యూ లీకేజ్ ఎనలైజర్ • Python, SQLite, SQL & Chart.js తో నిర్మించబడింది"
      },
      bn: {
        brandEyebrow: "রিটেনশন ইন্টেলিজেন্স",
        pageTitle: "কুইক-কমার্স সাবস্ক্রিপশন চার্ন ও রেভিনিউ লিকেজ অ্যানালাইজার",
        pageSubtitle: "ইন্টারেক্টিভ রিটেনশন প্ল্যাটফর্ম • SQLite + Python + Chart.js",
        a11yLabel: "টেক্সটের আকার",
        langLabel: "ভাষা নির্বাচন করুন",
        themeLight: "লাইট মোড",
        themeDark: "সফট ডার্ক",
        welcomeHeading: "ডেটাসেট বেছে নিন অথবা আপনার CSV আপলোড করুন",
        welcomeSub: "তিনটি প্রস্তুত ভারতীয় ডেমো বেছে নিন অথবা স্থানীয় বিশ্লেষণের জন্য যেকোনো গ্রাহক চার্ন CSV ড্রপ করুন।",
        heroBadgeText: "রিটেনশন ইন্টেলিজেন্স প্ল্যাটফর্ম • জিরো ব্যাকএন্ড",
        heroTitle: "কয়েক সেকেন্ডে গ্রাহক চার্ন ও রেভিনিউ লিকেজ শনাক্ত করুন",
        heroSubtitle: "34,000+ ভারতীয় সাবস্ক্রিপশন রেকর্ড এক্সপ্লোর করুন অথবা রাজস্ব ক্ষতি ও উচ্চ-ঝুঁকির অ্যাকাউন্ট খুঁজতে ব্রাউজারে নিরাপদভাবে যেকোনো CSV আপলোড করুন।",
        heroLaunchDemoBtn: "25k ডেমো চালু করুন →",
        heroUploadCsvBtn: "আপনার CSV আপলোড করুন",
        trust1: "100% ব্যক্তিগত (ইন-ব্রাউজার)",
        trust2: "SQLite-যাচাইকৃত কোয়েরি",
        trust3: "7টি ভারতীয় ভাষা",
        trust4: "A/A+/A++ সহজলভ্য",
        previewCardTitle: "কুইক-কমার্স • ১২ শহর",
        previewLiveBadge: "লাইভ স্ন্যাপশট",
        prevKpi1Label: "চার্ন বৃদ্ধি",
        prevKpi1Sub: "3+ বিলম্বিত অর্ডার",
        prevKpi2Label: "উচ্চ-ঝুঁকি তালিকা",
        prevKpi2Sub: "{rev}/মাস ঝুঁকিতে",
        prevKpi3Label: "ROI সিমুলেটর",
        prevKpi3Sub: "20% সাশ্রয়/মাস",
        prevChartTitle: "বিলম্বিত ডেলিভারিতে চার্ন বৃদ্ধি",
        prevRiskLabel: "সক্রিয় ঝুঁকি বণ্টন",
        prevRiskSummary: "উচ্চ {high}% • মাঝারি {med}% • কম {low}%",
        dropzoneMapperNote: "স্মার্ট কলাম ম্যাপারের মাধ্যমে যেকোনো কলাম নাম কাজ করে",
        howHeading: "এটি কীভাবে কাজ করে",
        howSub: "কাঁচা CSV ফাইল থেকে বোর্ডরুম-রেডি রিটেনশন ইনসাইটে তিনটি ধাপ।",
        how1Title: "যুক্ত ও ম্যাপ করুন",
        how1Desc: "ডেমো বেছে নিন বা যেকোনো চার্ন CSV আপলোড করুন—কলামগুলো কয়েক সেকেন্ডে মিলে যায়।",
        how2Title: "অটো-ক্লিন ও স্কোর",
        how2Desc: "ডুপ্লিকেট বাদ দেয়, শহর ঠিক করে, ফাঁকা মান পূরণ করে ও 0–100 ঝুঁকি স্কোর তৈরি করে।",
        how3Title: "পদক্ষেপ ও ROI হিসাব",
        how3Desc: "শহর/প্ল্যান ক্ষতি ফিল্টার করুন, সাশ্রয় অনুমান করুন, SQL দেখুন বা CSV ও PDF রিপোর্ট নিন।",
        footerCredit: "শৌনক মন্ডল নির্মিত",
        footerGithubText: "GitHub রিপোজিটরি",
        footerSqlBtn: "SQL কোয়েরি দেখুন",
        uploadCardTitle: "আপনার CSV আপলোড করুন",
        uploadCardSub: "ডেটা স্বয়ংক্রিয়ভাবে পরিষ্কার করতে, ঝুঁকি স্কোর (0–100) তৈরি করতে এবং রাজস্ব ক্ষতি দেখতে ফাইল বেছে নিন।",
        privacyBadge: "100% ব্যক্তিগত — আপনার ব্রাউজারেই প্রসেস হয়",
        dropzoneTitle: "আপনার CSV ফাইল এখানে ড্র্যাগ ও ড্রপ করুন",
        dropzoneHint: "ডুপ্লিকেট customer_id বাদ দেয়, শহরের নাম ঠিক করে, ফাঁকা সংখ্যা পূরণ করে এবং সক্রিয় অ্যাকাউন্ট স্কোর করে।",
        uploadCsvBtn: "CSV আপলোড করুন",
        downloadTemplateBtn: "টেমপ্লেট CSV ডাউনলোড",
        demoCardTitle: "ভারতীয় ডেমো ডেটাসেট এক্সপ্লোর করুন",
        demoCardSub: "তিনটি ভারতীয় সাবস্ক্রিপশন খাতে বাস্তবসম্মত চার্ন প্যাটার্ন অন্বেষণ করুন।",
        demoCountBadge: "3টি ডেমো ডেটা",
        loadDemoBtn: "ড্যাশবোর্ড খুলুন →",
        rowsBadge: "{rows} সারি",
        demo1Title: "কুইক-কমার্স মেম্বারশিপ (১২টি ভারতীয় শহর)",
        demo1Desc: "১২টি টিয়ার-১ ও টিয়ার-২ শহরে SQL-যাচাইকৃত ১০-মিনিট ডেলিভারি সদস্যতা (মাসিক ₹199, ত্রৈমাসিক ₹499, বার্ষিক ₹1499)।",
        demo2Title: "OTT স্ট্রিমিং সাবস্ক্রিপশন (ভারত)",
        demo2Desc: "১০টি ভারতীয় শহরে মোবাইল ₹149, সুপার ₹499 এবং প্রিমিয়াম ₹1499 প্ল্যানের তুলনা।",
        demo3Title: "ফিটনেস ও ওয়েলনেস ক্লাব মেম্বারশিপ (ভারত)",
        demo3Desc: "১০টি ভারতীয় শহরে মাসিক ₹999, ত্রৈমাসিক ₹2499 এবং বার্ষিক ₹7999 জিম সদস্যতা।",
        demoActiveBadge: "ডেমো ডেটা",
        customActiveBadge: "কাস্টম CSV",
        demoActiveSummary: "{rows} জন স্বতন্ত্র গ্রাহক লোড হয়েছে",
        customActiveSummary: "{cleanRows} পরিষ্কার সারি • {dupsRemoved} ডুপ্লিকেট বাদ • {missingImputed} অনুপস্থিত মান পূরণ",
        switchDatasetBtn: "ডেটাসেট পরিবর্তন করুন",
        viewSqlBtn: "SQL দেখুন",
        savePdfBtn: "PDF রিপোর্ট সেভ করুন",
        sqlModalTitle: "SQLite বিশ্লেষণ কোয়েরি (sql/churn_analysis.sql)",
        sqlModalSub: "KPI, Window Function র‍্যাঙ্কিং, CASE লজিক ও CTE ঝুঁকি স্কোরিং পরিচালনাকারী ৬টি SQL কোয়েরি।",
        copySqlBtn: "SQL কপি করুন",
        copiedSqlBtn: "কপি হয়েছে!",
        sqlModalDoneBtn: "বন্ধ করুন",
        sqlDescriptions: [
          "কোয়েরি ১ (এক্সিকিউটিভ KPI): মোট গ্রাহক, সক্রিয় বনাম বাতিল, চার্ন % এবং মাসিক রাজস্ব ক্ষতি (₹)।",
          "কোয়েরি ২ (শহর লিকেজ): RANK() OVER (...) ব্যবহার করে শহরগুলোকে ক্ষতির ভিত্তিতে র‍্যাঙ্ক করে।",
          "কোয়েরি ৩ (প্ল্যান বিভাজন): প্ল্যান অনুযায়ী গ্রাহক, চার্ন %, গড় মেয়াদ ও ক্ষতি তুলনা করে।",
          "কোয়েরি ৪ (অপারেশনাল ঘর্ষণ): CASE WHEN দিয়ে late_deliveries_30d কে 0, 1-2, 3+ বাকেটে ভাগ করে।",
          "কোয়েরি ৫ (মেয়াদ কোহর্ট): tenure_months কে 1-3m (নতুন), 4-12m (মাঝারি), 13-24m (বিশ্বস্ত)-এ ভাগ করে।",
          "কোয়েরি ৬ (CTE ঝুঁকি স্কোরিং): সক্রিয় গ্রাহকদের 0–100 স্কোর দিয়ে ঝুঁকিতে থাকা রাজস্বের সারসংক্ষেপ দেয়।"
        ],
        uploadMissingColsErr: "প্রয়োজনীয় কলাম অনুপস্থিত: {cols}। সঠিক ফরম্যাট দেখতে টেমপ্লেট CSV ডাউনলোড করুন।",
        uploadEmptyErr: "আপলোড করা CSV ফাইলে কোনো বৈধ ডেটা সারি নেই।",
        uploadReadErr: "CSV ফাইল পড়া যায়নি। অনুগ্রহ করে একটি বৈধ UTF-8 CSV ফাইল নির্বাচন করুন।",
        cityLabel: "শহর",
        allCities: "সব শহর",
        unknownCity: "অজানা",
        planLabel: "প্ল্যানের ধরন",
        allPlans: "সব প্ল্যান",
        planNames: {
          "Monthly ₹199": "মাসিক ₹199",
          "Quarterly ₹499": "ত্রৈমাসিক ₹499",
          "Annual ₹1499": "বার্ষিক ₹1499",
          "Mobile ₹149": "মোবাইল ₹149",
          "Super ₹499": "সুপার ₹499",
          "Premium ₹1499": "প্রিমিয়াম ₹1499",
          "Monthly ₹999": "মাসিক ₹999",
          "Quarterly ₹2499": "ত্রৈমাসিক ₹2499",
          "Annual ₹7999": "বার্ষিক ₹7999"
        },
        resetBtn: "ফিল্টার রিসেট",
        kpiLabelSubs: "মোট গ্রাহক",
        kpiSubsBreakdown: "{active} সক্রিয় · {churned} বাতিল",
        kpiLabelChurn: "চার্ন হার (%)",
        kpiChurnedCount: "{churned} বাতিল অ্যাকাউন্ট",
        kpiLabelLost: "মাসিক রাজস্ব ক্ষতি (₹)",
        kpiLostSub: "{exact} (মোট {total}-এর {pct}%)",
        kpiLabelRisk: "উচ্চ-ঝুঁকির সক্রিয় রাজস্ব (₹)",
        kpiRiskSub: "{count} জন উচ্চ-ঝুঁকির সক্রিয় গ্রাহক ({exact})",
        chart1Title: "শহর অনুযায়ী মাসিক রাজস্ব ক্ষতি",
        chart1Sub: "সর্বোচ্চ থেকে সর্বনিম্ন মাসিক রাজস্ব ক্ষতির ক্রম (₹)",
        chart1XAxis: "মাসিক রাজস্ব ক্ষতি (₹ লক্ষ)",
        chart1Tooltip: "ক্ষতি: {exact} ({pct}% চার্ন)",
        noData: "কোনো ডেটা নেই",
        chart2Title: "বিলম্ব / ঘর্ষণ ঘটনা (30d) অনুযায়ী চার্ন হার",
        chart2Sub: "0, 1-2 এবং 3+ ঘটনার প্রভাব",
        lateSpikeBadge: "3+-এ {mult}x বৃদ্ধি",
        deliveryImpactBadge: "ঘর্ষণ প্রভাব",
        lateLabels: ["0 ঘটনা", "1-2 ঘটনা", "3+ ঘটনা"],
        churnRatePct: "চার্ন হার (%)",
        lateTooltip: "চার্ন: {pct}% ({churned}/{subs} গ্রাহক)",
        chart3Title: "প্ল্যান ও মেয়াদ কোহর্ট অনুযায়ী চার্ন হার",
        chart3Sub: "প্রাথমিক মাসগুলোতে নমনীয় প্ল্যানে সবচেয়ে বেশি চার্ন দেখা যায়",
        cohortBadge: "কোহর্ট তুলনা",
        cohortLabels: ["1-3মাস (নতুন)", "4-12মাস (মাঝারি)", "13-24মাস (বিশ্বস্ত)"],
        cohortTooltip: "{plan}: {pct}% চার্ন",
        chart4Title: "সক্রিয় গ্রাহক ঝুঁকি স্তর বিভাজন",
        chart4Sub: "সক্রিয় গ্রাহক ও ঝুঁকিতে থাকা মাসিক রাজস্বের বণ্টন",
        riskBadge: "ঝুঁকি স্কোর (0–100)",
        tierNames: {
          "High Risk": "উচ্চ ঝুঁকি",
          "Medium Risk": "মাঝারি ঝুঁকি",
          "Low Risk": "কম ঝুঁকি"
        },
        riskTooltip: "{tier}: {count} জন ({rev}/মাস)",
        simTitle: "রিটেনশন ROI সিমুলেটর",
        simSub: "উচ্চ-ঝুঁকির সক্রিয় গ্রাহকদের ধরে রাখলে মাসিক ও বার্ষিক রাজস্ব সাশ্রয় অনুমান করুন",
        simBadge: "অনুমান মডেলিং",
        simSliderLabel: "রক্ষিত উচ্চ-ঝুঁকির গ্রাহকের লক্ষ্য %",
        simScaleMin: "5% (সীমিত)",
        simScaleMid: "25% (লক্ষ্য)",
        simScaleMax: "50% (উচ্চ)",
        simMetric1Label: "রক্ষিত উচ্চ-ঝুঁকির গ্রাহক",
        simMetric1Sub: "মোট {count} জন উচ্চ-ঝুঁকির গ্রাহকের মধ্যে",
        simMetric2Label: "মাসিক রাজস্ব সাশ্রয়",
        simMetric2Unit: "/ মাস",
        simMetric3Label: "বার্ষিক রাজস্ব সাশ্রয়",
        simMetric3Unit: "/ বছর",
        watchTitle: "শীর্ষ উচ্চ-ঝুঁকির সক্রিয় গ্রাহক তালিকা",
        watchSub: "ঝুঁকি স্কোর ≥ 60 সহ সক্রিয় গ্রাহক — সাজাতে কলাম হেডারে ক্লিক করুন",
        searchPlaceholder: "গ্রাহক ID, শহর বা প্ল্যান খুঁজুন...",
        optTop25: "শীর্ষ ২৫ দেখান",
        optTop50: "শীর্ষ ৫০ দেখান",
        optShowAll: "সব দেখান",
        downloadBtn: "উচ্চ-ঝুঁকি CSV ডাউনলোড",
        thCustomerId: "গ্রাহক ID",
        thCity: "শহর",
        thPlan: "প্ল্যানের ধরন",
        thLate: "বিলম্ব / ঘটনা (30d)",
        thTickets: "সাপোর্ট টিকিট (30d)",
        thScore: "ঝুঁকি স্কোর",
        thRevenue: "মাসিক রাজস্ব (₹)",
        watchEmpty: "বর্তমান ফিল্টারের সাথে কোনো উচ্চ-ঝুঁকির সক্রিয় গ্রাহক মেলে না।",
        watchShowing: "{total}-এর মধ্যে {visible} জন উচ্চ-ঝুঁকির সক্রিয় গ্রাহক দেখানো হচ্ছে",
        watchShowingCapped: "{total} প্রিভিউ সারির মধ্যে {visible} দেখানো হচ্ছে (শীর্ষ {cap} পুল · মোট {fullTotal} উচ্চ-ঝুঁকি)",
        mapperTitle: "আপনার CSV কলাম ম্যাপ করুন",
        mapperSub: "আপনার ফাইলের কলামগুলো আমাদের চার্ন স্কিমার সাথে মিলান। প্রয়োজনীয় ফিল্ডগুলো স্বয়ংক্রিয়ভাবে মেলানো হয়েছে।",
        mapperFileInfo: "ফাইল: {filename} ({rows} ডেটা সারি, {cols} কলাম)",
        mapperRequiredTitle: "প্রয়োজনীয় ফিল্ড (6)",
        mapperOptionalTitle: "ঐচ্ছিক অপারেশনাল ফিল্ড (3)",
        mapperSelectPlaceholder: "-- কলাম নির্বাচন করুন --",
        mapperDefaultZero: "ডেটাসেটে নেই (ডিফল্ট 0)",
        mapperPreviewTitle: "লাইভ ৩-সারি CSV প্রিভিউ",
        mapperCancelBtn: "বাতিল",
        mapperAnalyzeBtn: "ডেটাসেট বিশ্লেষণ করুন",
        mapperMissingRequiredErr: "অনুগ্রহ করে বিশ্লেষণের আগে সব ৬টি প্রয়োজনীয় ফিল্ড ম্যাপ করুন।",
        mapFields: {
          customer_id: "গ্রাহক ID",
          city: "শহর / অবস্থান",
          plan_type: "প্ল্যান / চুক্তির ধরন",
          tenure_months: "মেয়াদ (মাস)",
          monthly_revenue_inr: "মাসিক রাজস্ব / চার্জ",
          is_churned: "চার্ন স্ট্যাটাস (1/0 বা Yes/No)",
          late_deliveries_30d: "বিলম্ব / ঘর্ষণ (30 দিন)",
          support_tickets_30d: "সাপোর্ট টিকিট (30 দিন)",
          days_since_last_order: "শেষ কার্যকলাপের পর দিন"
        },
        riskFormulaFooter: "ঝুঁকি স্কোর = ঘটনা (30) + নিষ্ক্রিয়তা (30) + টিকিট (25) + প্ল্যান (15)",
        recTitle: "মূল ব্যবসায়িক সুপারিশ",
        recSub: "কোহর্ট ও অপারেশনাল বিশ্লেষণ থেকে প্রাপ্ত অগ্রাধিকারমূলক পদক্ষেপ",
        rec1Title: "1. সমস্যায় SLA সুরক্ষা",
        rec1Body: "চার্ন <strong>{zeroRate}%</strong> (0 ঘটনা) থেকে <strong>{threeRate}%</strong> (3+ ঘটনা)-এ পৌঁছায়। ৩০ দিনে ২য় সমস্যায় ₹50–₹100 ক্রেডিট দিন।",
        rec2Title: "2. প্রথম ৯০ দিনের অনবোর্ডিং উন্নত করুন",
        rec2Body: "নতুন সদস্যরা (<strong>1–3মাস</strong>) <strong>{newRate}%</strong> হারে চলে যাচ্ছেন, যেখানে বিশ্বস্তরা (13–24মাস) <strong>{loyalRate}%</strong>। প্রথম ৬০ দিনে ৭-দিনের নিষ্ক্রিয়তা রিমাইন্ডার পাঠান।",
        rec3Title: "3. উচ্চ-চার্ন প্ল্যান আপগ্রেড করুন",
        rec3Body: "<strong>{highPlan}</strong>-এ চার্ন <strong>{highRate}%</strong> ({highLost}/মাস ক্ষতি) বনাম <strong>{lowPlan}</strong>-এ <strong>{lowRate}%</strong>। ৩য় মাসে {highPlan} ব্যবহারকারীদের রিনিউয়াল ছাড় দিন।",
        rec4Title: "4. শহর-ভিত্তিক অপারেশনস পদক্ষেপ",
        rec4Body: "<strong>{topCity}</strong> সবচেয়ে বেশি ক্ষতি করে (<strong>{topCityLost}</strong>/মাস, {topCityRate}% চার্ন), আর <strong>{highRateCity}</strong>-এ চার্ন <strong>{highRateVal}%</strong>। স্থানীয় SLA পরীক্ষা করুন।",
        footerText: "কুইক-কমার্স সাবস্ক্রিপশন চার্ন ও রেভিনিউ লিকেজ অ্যানালাইজার • Python, SQLite, SQL ও Chart.js দ্বারা নির্মিত"
      }
    };

    const RETAINPULSE_I18N = {
      en: {
        rpPageTitle: "RetainPulse — Retention & Revenue Intelligence",
        rpBrandSub: "Retention Intelligence",
        lpNavFeatures: "Features",
        lpNavHow: "How It Works",
        lpNavSql: "SQL Engine",
        lpLoginBtn: "Log In",
        lpUseFreeNavBtn: "Use Free →",
        lpHeroPill: "Free • Zero-Backend Retention Analytics",
        lpHeadlineHtml: "Losing Paying Subscribers? <em>Spot Revenue Leakage</em> Before They Cancel.",
        lpHeroSub: "Uncover city-level churn, flag High-Risk active accounts, and simulate retention ROI in seconds — with 34,000+ built-in Indian subscription records or any CSV processed privately in your browser.",
        lpHeroCtaPrimary: "Use for Free →",
        lpHeroCtaSecondary: "Inspect SQL Engine",
        lpMetric1: "Built-In Records",
        lpMetric2: "Private In-Browser",
        lpMetric3: "Indian Languages",
        lpShowTitle: "RetainPulse Live Preview • 12 Cities",
        lpFloatAlertLbl: "High-Risk Alert",
        lpFloatAlertSub: "{rev}/mo at risk",
        lpFloatRoiLbl: "ROI Saved (20%)",
        lpFloatRoiSub: "{yr}/yr recovered",
        lpFeatEyebrow: "Capabilities",
        lpFeatHeading: "Built Like a Real Retention Control Room",
        lpFeatSub: "Everything an analyst, PM, or ops lead needs to diagnose churn and protect recurring revenue.",
        lpBento1Title: "City & Plan Revenue Leakage",
        lpBento1Desc: "Ranks 12 Indian Tier-1 & Tier-2 hubs using SQLite RANK() OVER window queries and compares monthly vs. quarterly vs. annual attrition side by side.",
        lpBento1Tag: "SQL Window Functions • Cohort Analysis",
        lpBento2Title: "0–100 Active Customer Risk Engine",
        lpBento2Desc: "Transparent CTE-powered risk scoring flags High-Risk active accounts before cancellation using delivery delays, tickets, inactivity, and plan flexibility.",
        lpBento2Tag: "Top-500 Watchlist • CSV Export",
        lpBento3Title: "Universal Private CSV Mapper",
        lpBento3Desc: "Upload any Telco, SaaS, OTT, or Quick-Commerce churn CSV. Smart alias matching cleans duplicates, normalizes cities, and imputes medians 100% locally.",
        lpBento3Tag: "Zero Uploads to Server • Auto-Cleaning",
        lpBento4Title: "Executive-Ready & Accessible",
        lpBento4Desc: "Switch instantly across 7 Indian regional languages, scale typography smoothly with A / A+ / A++, toggle Light & Obsidian Dark modes, and export print-ready PDF briefs in one click.",
        lpBento4Tag: "7 Languages • WCAG AA • 1-Click PDF",
        lpHowEyebrow: "Workflow",
        lpCtaTitle: "Ready to Turn Churn Signals Into Recovered Revenue?",
        lpCtaSub: "Enter the free RetainPulse workspace in one click — no password, no credit card, no server required.",
        lpCtaBtn: "Start Analyzing Churn for Free →",
        authTitle: "Open Free RetainPulse Workspace",
        authSub: "Personalize your session or jump straight in as a guest reviewer.",
        authNameLabel: "Your Name (optional)",
        authRoleLabel: "Your Role",
        roleAnalyst: "Data Analyst",
        rolePm: "Product Manager",
        roleOps: "Ops Lead",
        roleRecruiter: "Recruiter / Reviewer",
        authEnterBtn: "Enter Free Workspace →",
        authGuestBtn: "Continue as Guest",
        authNote: "Local browser workspace — no account server or password required.",
        wsNavWorkspace: "Workspace",
        wsNavTools: "Tools",
        wsNavDataHub: "Data Hub",
        wsNavOverview: "Executive Overview",
        wsNavCharts: "Leakage & Friction Charts",
        wsNavRoi: "ROI Simulator",
        wsNavWatchlist: "High-Risk Watchlist",
        wsSignOut: "Sign Out",
        wsNoDataset: "No dataset loaded",
        themeLightShort: "Light",
        themeDarkShort: "Dark",
        profileSwitchTitle: "Switch role or edit profile",
        roleFocusEyebrow: "Role Focus",
        roleFocusAnalystDesc: "SQL & data hygiene workflow — inspect underlying queries or export cleaned high-risk cohorts.",
        roleFocusPmDesc: "Plan retention & ROI workflow — stress-test recovery targets and compare tenure attrition.",
        roleFocusOpsDesc: "SLA friction & intervention workflow — prioritize delayed high-risk accounts for outreach.",
        roleFocusRecruiterDesc: "Portfolio review mode — verify SQL rigor, save an executive PDF brief, or browse the source repo.",
        rfBtnSql: "Inspect 6 SQL Queries",
        rfBtnExportCsv: "Export Watchlist CSV",
        rfBtnRoi: "ROI Simulator",
        rfBtnCohort: "Plan & Cohort Charts",
        rfBtnWatchlist: "High-Risk Watchlist",
        rfBtnPdf: "Save Executive PDF",
        rfBtnGithub: "Open GitHub Repo"
      },
      hi: {
        rpPageTitle: "RetainPulse — रिटेंशन और रेवेन्यू इंटेलिजेंस",
        rpBrandSub: "रिटेंशन इंटेलिजेंस",
        lpNavFeatures: "फ़ीचर्स",
        lpNavHow: "कैसे काम करता है",
        lpNavSql: "SQL इंजन",
        lpLoginBtn: "लॉग इन",
        lpUseFreeNavBtn: "मुफ़्त उपयोग करें →",
        lpHeroPill: "मुफ़्त • ज़ीरो-बैकएंड रिटेंशन एनालिटिक्स",
        lpHeadlineHtml: "क्या पेइंग सब्सक्राइबर छूट रहे हैं? <em>रद्द करने से पहले</em> रेवेन्यू लीकेज पहचानें।",
        lpHeroSub: "34,000+ भारतीय सब्सक्रिप्शन रिकॉर्ड या ब्राउज़र में निजी रूप से किसी भी CSV के साथ शहर-स्तरीय चर्न खोजें, उच्च-जोखिम खाते पहचानें और ROI सिम्युलेट करें।",
        lpHeroCtaPrimary: "मुफ़्त उपयोग करें →",
        lpHeroCtaSecondary: "SQL इंजन देखें",
        lpMetric1: "बिल्ट-इन रिकॉर्ड",
        lpMetric2: "निजी इन-ब्राउज़र",
        lpMetric3: "भारतीय भाषाएँ",
        lpShowTitle: "RetainPulse लाइव प्रीव्यू • 12 शहर",
        lpFloatAlertLbl: "उच्च-जोखिम अलर्ट",
        lpFloatAlertSub: "{rev}/माह जोखिम में",
        lpFloatRoiLbl: "ROI बचत (20%)",
        lpFloatRoiSub: "{yr}/वर्ष रिकवरी",
        lpFeatEyebrow: "क्षमताएँ",
        lpFeatHeading: "एक वास्तविक रिटेंशन कंट्रोल रूम की तरह निर्मित",
        lpFeatSub: "चर्न का निदान करने और आवर्ती राजस्व सुरक्षित रखने के लिए आवश्यक हर सुविधा।",
        lpBento1Title: "शहर और प्लान रेवेन्यू लीकेज",
        lpBento1Desc: "SQLite RANK() OVER क्वेरी द्वारा 12 भारतीय शहरों को रैंक करता है और मासिक, तिमाही व वार्षिक चर्न की तुलना करता है।",
        lpBento1Tag: "SQL विंडो फ़ंक्शन • कोहोर्ट विश्लेषण",
        lpBento2Title: "0–100 सक्रिय ग्राहक जोखिम इंजन",
        lpBento2Desc: "डिलीवरी देरी, टिकट, निष्क्रियता और प्लान प्रकार के आधार पर रद्द होने से पहले उच्च-जोखिम खाते पहचानता है।",
        lpBento2Tag: "शीर्ष-500 सूची • CSV निर्यात",
        lpBento3Title: "यूनिवर्सल निजी CSV मैपर",
        lpBento3Desc: "कोई भी चर्न CSV अपलोड करें। स्मार्ट एलियास मिलान स्थानीय रूप से डुप्लिकेट हटाता है और रिक्त मान भरता है।",
        lpBento3Tag: "सर्वर अपलोड नहीं • ऑटो-क्लीनिंग",
        lpBento4Title: "एग्ज़ीक्यूटिव-रेडी और सुलभ",
        lpBento4Desc: "7 भारतीय भाषाओं, A / A+ / A++ फ़ॉन्ट स्केलिंग, लाइट/डार्क मोड और 1-क्लिक PDF रिपोर्ट का समर्थन।",
        lpBento4Tag: "7 भाषाएँ • WCAG AA • 1-क्लिक PDF",
        lpHowEyebrow: "कार्यप्रवाह",
        lpCtaTitle: "क्या आप चर्न संकेतों को बचाए गए राजस्व में बदलने के लिए तैयार हैं?",
        lpCtaSub: "एक क्लिक में मुफ़्त RetainPulse वर्कस्पेस खोलें — कोई पासवर्ड या सर्वर आवश्यक नहीं।",
        lpCtaBtn: "मुफ़्त में चर्न विश्लेषण शुरू करें →",
        authTitle: "मुफ़्त RetainPulse वर्कस्पेस खोलें",
        authSub: "अपना सत्र व्यक्तिगत बनाएँ या अतिथि के रूप में तुरंत प्रवेश करें।",
        authNameLabel: "आपका नाम (वैकल्पिक)",
        authRoleLabel: "आपकी भूमिका",
        roleAnalyst: "डेटा एनालिस्ट",
        rolePm: "प्रोडक्ट मैनेजर",
        roleOps: "ऑप्स लीड",
        roleRecruiter: "रिक्रूटर / समीक्षक",
        authEnterBtn: "मुफ़्त वर्कस्पेस में प्रवेश करें →",
        authGuestBtn: "अतिथि के रूप में जारी रखें",
        authNote: "स्थानीय ब्राउज़र वर्कस्पेस — किसी सर्वर या पासवर्ड की आवश्यकता नहीं।",
        wsNavWorkspace: "वर्कस्पेस",
        wsNavTools: "टूल्स",
        wsNavDataHub: "डेटा हब",
        wsNavOverview: "कार्यकारी सारांश",
        wsNavCharts: "लीकेज और घर्षण चार्ट",
        wsNavRoi: "ROI सिम्युलेटर",
        wsNavWatchlist: "उच्च-जोखिम सूची",
        wsSignOut: "साइन आउट",
        wsNoDataset: "कोई डेटासेट लोड नहीं",
        themeLightShort: "लाइट",
        themeDarkShort: "डार्क",
        profileSwitchTitle: "भूमिका बदलें या प्रोफ़ाइल संपादित करें",
        roleFocusEyebrow: "भूमिका फोकस",
        roleFocusAnalystDesc: "SQL और डेटा हाइजीन मोड — 6 क्वेरीज़ की जांच करें या उच्च-जोखिम सूची CSV में निर्यात करें।",
        roleFocusPmDesc: "प्लान रिटेंशन और ROI मोड — रिकवरी लक्ष्य सिम्युलेट करें और कोहोर्ट चर्न की तुलना करें।",
        roleFocusOpsDesc: "SLA घर्षण और हस्तक्षेप मोड — विलंबित उच्च-जोखिम खातों को तुरंत प्राथमिकता दें।",
        roleFocusRecruiterDesc: "पोर्टफोलियो समीक्षा मोड — SQL क्वेरीज़ देखें, कार्यकारी PDF सहेजें या GitHub रेपो खोलें।",
        rfBtnSql: "6 SQL क्वेरीज़ देखें",
        rfBtnExportCsv: "वॉचलिस्ट CSV निर्यात",
        rfBtnRoi: "ROI सिम्युलेटर",
        rfBtnCohort: "प्लान और कोहोर्ट चार्ट",
        rfBtnWatchlist: "उच्च-जोखिम सूची",
        rfBtnPdf: "कार्यकारी PDF सहेजें",
        rfBtnGithub: "GitHub रेपो खोलें"
      },
      mr: {
        rpPageTitle: "RetainPulse — रिटेन्शन आणि रेव्हेन्यू इंटेलिजन्स",
        rpBrandSub: "रिटेन्शन इंटेलिजन्स",
        lpNavFeatures: "वैशिष्ट्ये",
        lpNavHow: "कसे कार्य करते",
        lpNavSql: "SQL इंजिन",
        lpLoginBtn: "लॉग इन",
        lpUseFreeNavBtn: "मोफत वापरा →",
        lpHeroPill: "मोफत • झिरो-बॅकएंड रिटेन्शन अॅनालिटिक्स",
        lpHeadlineHtml: "पेड सदस्य गमावत आहात? <em>रद्द करण्यापूर्वीच</em> महसूल गळती ओळखा.",
        lpHeroSub: "34,000+ भारतीय सबस्क्रिप्शन नोंदी किंवा ब्राउझरमध्ये खाजगीरित्या कोणताही CSV वापरून चर्न शोधा, उच्च-जोखीम खाती ओळखा आणि ROI मोजा.",
        lpHeroCtaPrimary: "मोफत वापरा →",
        lpHeroCtaSecondary: "SQL इंजिन पहा",
        lpMetric1: "अंगभूत नोंदी",
        lpMetric2: "खाजगी इन-ब्राउझर",
        lpMetric3: "भारतीय भाषा",
        lpShowTitle: "RetainPulse थेट आढावा • 12 शहरे",
        lpFloatAlertLbl: "उच्च-जोखीम सूचना",
        lpFloatAlertSub: "{rev}/महिना जोखमीत",
        lpFloatRoiLbl: "ROI बचत (20%)",
        lpFloatRoiSub: "{yr}/वर्ष बचत",
        lpFeatEyebrow: "क्षमता",
        lpFeatHeading: "खऱ्या रिटेन्शन कंट्रोल रूमसारखी रचना",
        lpFeatSub: "चर्न ओळखण्यासाठी आणि महसूल वाचवण्यासाठी आवश्यक प्रत्येक साधन.",
        lpBento1Title: "शहर आणि प्लॅन महसूल गळती",
        lpBento1Desc: "SQLite RANK() OVER वापरून 12 भारतीय शहरांची क्रमवारी लावते आणि विविध प्लॅनमधील चर्न तुलना करते.",
        lpBento1Tag: "SQL विंडो फंक्शन्स • कोहोर्ट विश्लेषण",
        lpBento2Title: "0–100 सक्रिय ग्राहक जोखीम इंजिन",
        lpBento2Desc: "डिलिव्हरी विलंब, तिकिटे आणि निष्क्रियतेनुसार रद्द होण्यापूर्वी उच्च-जोखीम खाती दर्शवते.",
        lpBento2Tag: "शीर्ष-500 यादी • CSV निर्यात",
        lpBento3Title: "युनिव्हर्सल खाजगी CSV मॅपर",
        lpBento3Desc: "कोणताही चर्न CSV अपलोड करा; डुप्लिकेट काढणे व रिक्त मूल्ये भरणे स्थानिकरित्या होते.",
        lpBento3Tag: "सर्व्हर अपलोड नाही • ऑटो-क्लीनिंग",
        lpBento4Title: "एक्झिक्युटिव्ह-रेडी आणि सुलभ",
        lpBento4Desc: "7 भारतीय भाषा, A / A+ / A++ आकार, लाइट/डार्क मोड आणि 1-क्लिक PDF अहवाल.",
        lpBento4Tag: "7 भाषा • WCAG AA • 1-क्लिक PDF",
        lpHowEyebrow: "कार्यप्रवाह",
        lpCtaTitle: "चर्न संकेतांचे महसूल बचतीत रूपांतर करण्यास तयार आहात?",
        lpCtaSub: "एका क्लिकमध्ये मोफत RetainPulse वर्कस्पेस उघडा — पासवर्ड किंवा सर्व्हरची गरज नाही.",
        lpCtaBtn: "मोफत विश्लेषण सुरू करा →",
        authTitle: "मोफत RetainPulse वर्कस्पेस उघडा",
        authSub: "तुमचे सत्र वैयक्तिक करा किंवा अतिथी म्हणून थेट प्रवेश करा.",
        authNameLabel: "तुमचे नाव (पर्यायी)",
        authRoleLabel: "तुमची भूमिका",
        roleAnalyst: "डेटा अॅनालिस्ट",
        rolePm: "प्रोडक्ट मॅनेजर",
        roleOps: "ऑप्स लीड",
        roleRecruiter: "रिक्रूटर / समीक्षक",
        authEnterBtn: "मोफत वर्कस्पेसमध्ये जा →",
        authGuestBtn: "अतिथी म्हणून सुरू ठेवा",
        authNote: "स्थानिक ब्राउझर वर्कस्पेस — पासवर्ड किंवा सर्व्हर आवश्यक नाही.",
        wsNavWorkspace: "वर्कस्पेस",
        wsNavTools: "साधने",
        wsNavDataHub: "डेटा हब",
        wsNavOverview: "कार्यकारी आढावा",
        wsNavCharts: "गळती आणि अडचण चार्ट",
        wsNavRoi: "ROI सिम्युलेटर",
        wsNavWatchlist: "उच्च-जोखीम यादी",
        wsSignOut: "साइन आउट",
        wsNoDataset: "कोणताही डेटासेट नाही",
        themeLightShort: "लाइट",
        themeDarkShort: "डार्क",
        profileSwitchTitle: "भूमिका बदला किंवा प्रोफाइल संपादित करा",
        roleFocusEyebrow: "भूमिका फोकस",
        roleFocusAnalystDesc: "SQL आणि डेटा स्वच्छता मोड — मूळ क्वेरी तपासा किंवा उच्च-जोखीम यादी CSV मध्ये निर्यात करा.",
        roleFocusPmDesc: "प्लॅन रिटेन्शन आणि ROI मोड — बचत उद्दिष्टे तपासा आणि कालावधीनुसार चर्नची तुलना करा.",
        roleFocusOpsDesc: "SLA अडचणी आणि कार्यवाही मोड — विलंबित उच्च-जोखीम खात्यांना प्राधान्य द्या.",
        roleFocusRecruiterDesc: "पोर्टफोलिओ समीक्षा मोड — SQL क्वेरी पहा, कार्यकारी PDF जतन करा किंवा GitHub रेपो उघडा.",
        rfBtnSql: "6 SQL क्वेरी तपासा",
        rfBtnExportCsv: "वॉचलिस्ट CSV निर्यात",
        rfBtnRoi: "ROI सिम्युलेटर",
        rfBtnCohort: "प्लॅन आणि कोहोर्ट चार्ट",
        rfBtnWatchlist: "उच्च-जोखीम यादी",
        rfBtnPdf: "कार्यकारी PDF जतन करा",
        rfBtnGithub: "GitHub रेपो उघडा"
      },
      kn: {
        rpPageTitle: "RetainPulse — ರಿಟೆನ್ಷನ್ ಮತ್ತು ಆದಾಯ ಇಂಟೆಲಿಜೆನ್ಸ್",
        rpBrandSub: "ರಿಟೆನ್ಷನ್ ಇಂಟೆಲಿಜೆನ್ಸ್",
        lpNavFeatures: "ವೈಶಿಷ್ಟ್ಯಗಳು",
        lpNavHow: "ಹೇಗೆ ಕೆಲಸ ಮಾಡುತ್ತದೆ",
        lpNavSql: "SQL ಇಂಜಿನ್",
        lpLoginBtn: "ಲಾಗ್ ಇನ್",
        lpUseFreeNavBtn: "ಉಚಿತವಾಗಿ ಬಳಸಿ →",
        lpHeroPill: "ಉಚಿತ • ಶೂನ್ಯ-ಬ್ಯಾಕೆಂಡ್ ರಿಟೆನ್ಷನ್ ವಿಶ್ಲೇಷಣೆ",
        lpHeadlineHtml: "ಪಾವತಿಸುವ ಚಂದಾದಾರರನ್ನು ಕಳೆದುಕೊಳ್ಳುತ್ತಿದ್ದೀರಾ? <em>ರದ್ದುಗೊಳಿಸುವ ಮುನ್ನವೇ</em> ಆದಾಯ ಸೋರಿಕೆ ಗುರುತಿಸಿ.",
        lpHeroSub: "34,000+ ಭಾರತೀಯ ದಾಖಲೆಗಳು ಅಥವಾ ಬ್ರೌಸರ್‌ನಲ್ಲಿ ಖಾಸಗಿಯಾಗಿ ಯಾವುದೇ CSV ಮೂಲಕ ಚರ್ನ್ ಪತ್ತೆಹಚ್ಚಿ ಮತ್ತು ROI ಅಂದಾಜಿಸಿ.",
        lpHeroCtaPrimary: "ಉಚಿತವಾಗಿ ಬಳಸಿ →",
        lpHeroCtaSecondary: "SQL ಇಂಜಿನ್ ನೋಡಿ",
        lpMetric1: "ಅಂತರ್ನಿರ್ಮಿತ ದಾಖಲೆಗಳು",
        lpMetric2: "ಖಾಸಗಿ ಇನ್-ಬ್ರೌಸರ್",
        lpMetric3: "ಭಾರತೀಯ ಭಾಷೆಗಳು",
        lpShowTitle: "RetainPulse ಲೈವ್ ಪೂರ್ವವೀಕ್ಷಣೆ • 12 ನಗರಗಳು",
        lpFloatAlertLbl: "ಹೆಚ್ಚು-ಅಪಾಯ ಎಚ್ಚರಿಕೆ",
        lpFloatAlertSub: "{rev}/ತಿಂ ಅಪಾಯದಲ್ಲಿ",
        lpFloatRoiLbl: "ROI ಉಳಿತಾಯ (20%)",
        lpFloatRoiSub: "{yr}/ವರ್ಷ ಉಳಿತಾಯ",
        lpFeatEyebrow: "ಸಾಮರ್ಥ್ಯಗಳು",
        lpFeatHeading: "ನೈಜ ರಿಟೆನ್ಷನ್ ಕಂಟ್ರೋಲ್ ರೂಮ್‌ನಂತೆ ನಿರ್ಮಿತ",
        lpFeatSub: "ಚರ್ನ್ ಪತ್ತೆಹಚ್ಚಲು ಮತ್ತು ಆದಾಯ ರಕ್ಷಿಸಲು ಅಗತ್ಯವಿರುವ ಪ್ರತಿಯೊಂದು ಸಾಧನ.",
        lpBento1Title: "ನಗರ ಮತ್ತು ಪ್ಲಾನ್ ಆದಾಯ ಸೋರಿಕೆ",
        lpBento1Desc: "SQLite RANK() OVER ಮೂಲಕ 12 ಭಾರತೀಯ ನಗರಗಳನ್ನು ಶ್ರೇಣೀಕರಿಸುತ್ತದೆ ಮತ್ತು ಪ್ಲಾನ್ ಚರ್ನ್ ಹೋಲಿಸುತ್ತದೆ.",
        lpBento1Tag: "SQL ವಿಂಡೋ ಫಂಕ್ಷನ್ • ಗುಂಪು ವಿಶ್ಲೇಷಣೆ",
        lpBento2Title: "0–100 ಸಕ್ರಿಯ ಗ್ರಾಹಕ ಅಪಾಯ ಇಂಜಿನ್",
        lpBento2Desc: "ವಿತರಣಾ ತಡ, ಟಿಕೆಟ್ ಮತ್ತು ನಿಷ್ಕ್ರಿಯತೆ ಆಧರಿಸಿ ಹೆಚ್ಚು-ಅಪಾಯದ ಖಾತೆಗಳನ್ನು ಗುರುತಿಸುತ್ತದೆ.",
        lpBento2Tag: "ಅಗ್ರ-500 ಪಟ್ಟಿ • CSV ರಫ್ತು",
        lpBento3Title: "ಯುನಿವರ್ಸಲ್ ಖಾಸಗಿ CSV ಮ್ಯಾಪರ್",
        lpBento3Desc: "ಯಾವುದೇ ಚರ್ನ್ CSV ಅಪ್‌ಲೋಡ್ ಮಾಡಿ; ನಕಲು ತೆಗೆಯುವಿಕೆ ಮತ್ತು ಸ್ವಚ್ಛಗೊಳಿಸುವಿಕೆ ಬ್ರೌಸರ್‌ನಲ್ಲಿಯೇ ನಡೆಯುತ್ತದೆ.",
        lpBento3Tag: "ಸರ್ವರ್ ಅಪ್‌ಲೋಡ್ ಇಲ್ಲ • ಆಟೋ-ಕ್ಲೀನ್",
        lpBento4Title: "ಕಾರ್ಯನಿರ್ವಾಹಕ-ಸಿದ್ಧ ಮತ್ತು ಸುಲಭ",
        lpBento4Desc: "7 ಭಾರತೀಯ ಭಾಷೆಗಳು, A / A+ / A++ ಗಾತ್ರ, ಲೈಟ್/ಡಾರ್ಕ್ ಮೋಡ್ ಮತ್ತು 1-ಕ್ಲಿಕ್ PDF ವರದಿ.",
        lpBento4Tag: "7 ಭಾಷೆಗಳು • WCAG AA • 1-ಕ್ಲಿಕ್ PDF",
        lpHowEyebrow: "ಕಾರ್ಯವಿಧಾನ",
        lpCtaTitle: "ಚರ್ನ್ ಸಂಕೇತಗಳನ್ನು ಉಳಿಸಿದ ಆದಾಯವಾಗಿ ಪರಿವರ್ತಿಸಲು ಸಿದ್ಧರಿದ್ದೀರಾ?",
        lpCtaSub: "ಒಂದೇ ಕ್ಲಿಕ್‌ನಲ್ಲಿ ಉಚಿತ RetainPulse ವರ್ಕ್‌ಸ್ಪೇಸ್ ತೆರೆಯಿರಿ — ಪಾಸ್‌ವರ್ಡ್ ಅಗತ್ಯವಿಲ್ಲ.",
        lpCtaBtn: "ಉಚಿತವಾಗಿ ವಿಶ್ಲೇಷಣೆ ಪ್ರಾರಂಭಿಸಿ →",
        authTitle: "ಉಚಿತ RetainPulse ವರ್ಕ್‌ಸ್ಪೇಸ್ ತೆರೆಯಿರಿ",
        authSub: "ನಿಮ್ಮ ವಿವರಗಳನ್ನು ನಮೂದಿಸಿ ಅಥವಾ ಅತಿಥಿಯಾಗಿ ತಕ್ಷಣ ಪ್ರವೇಶಿಸಿ.",
        authNameLabel: "ನಿಮ್ಮ ಹೆಸರು (ಐಚ್ಛಿಕ)",
        authRoleLabel: "ನಿಮ್ಮ ಪಾತ್ರ",
        roleAnalyst: "ಡೇಟಾ ವಿಶ್ಲೇಷಕ",
        rolePm: "ಪ್ರಾಡಕ್ಟ್ ಮ್ಯಾನೇಜರ್",
        roleOps: "ಆಪ್ಸ್ ಲೀಡ್",
        roleRecruiter: "ರಿಕ್ರೂಟರ್ / ವಿಮರ್ಶಕ",
        authEnterBtn: "ವರ್ಕ್‌ಸ್ಪೇಸ್ ಪ್ರವೇಶಿಸಿ →",
        authGuestBtn: "ಅತಿಥಿಯಾಗಿ ಮುಂದುವರಿಯಿರಿ",
        authNote: "ಸ್ಥಳೀಯ ಬ್ರೌಸರ್ ವರ್ಕ್‌ಸ್ಪೇಸ್ — ಸರ್ವರ್ ಅಥವಾ ಪಾಸ್‌ವರ್ಡ್ ಅಗತ್ಯವಿಲ್ಲ.",
        wsNavWorkspace: "ವರ್ಕ್‌ಸ್ಪೇಸ್",
        wsNavTools: "ಸಾಧನಗಳು",
        wsNavDataHub: "ಡೇಟಾ ಹಬ್",
        wsNavOverview: "ಕಾರ್ಯನಿರ್ವಾಹಕ ಅವಲೋಕನ",
        wsNavCharts: "ಸೋರಿಕೆ ಮತ್ತು ಘರ್ಷಣೆ ಚಾರ್ಟ್",
        wsNavRoi: "ROI ಸಿಮ್ಯುಲೇಟರ್",
        wsNavWatchlist: "ಹೆಚ್ಚು-ಅಪಾಯದ ಪಟ್ಟಿ",
        wsSignOut: "ಸೈನ್ ಔಟ್",
        wsNoDataset: "ಡೇಟಾಸೆಟ್ ಲೋಡ್ ಆಗಿಲ್ಲ",
        themeLightShort: "ಲೈಟ್",
        themeDarkShort: "ಡಾರ್ಕ್",
        profileSwitchTitle: "ಪಾತ್ರ ಬದಲಿಸಿ ಅಥವಾ ಪ್ರೊಫೈಲ್ ಸಂಪಾದಿಸಿ",
        roleFocusEyebrow: "ಪಾತ್ರದ ಗಮನ",
        roleFocusAnalystDesc: "SQL ಮತ್ತು ಡೇಟಾ ಸ್ವಚ್ಛತೆ ವಿಧಾನ — 6 ಕ್ವೆರಿಗಳನ್ನು ಪರಿಶೀಲಿಸಿ ಅಥವಾ ಹೆಚ್ಚು-ಅಪಾಯದ CSV ರಫ್ತು ಮಾಡಿ.",
        roleFocusPmDesc: "ಪ್ಲಾನ್ ರಿಟೆನ್ಷನ್ ಮತ್ತು ROI ವಿಧಾನ — ಉಳಿತಾಯ ಗುರಿಗಳನ್ನು ಪರೀಕ್ಷಿಸಿ ಮತ್ತು ಅವಧಿ ಚರ್ನ್ ಹೋಲಿಸಿ.",
        roleFocusOpsDesc: "SLA ಘರ್ಷಣೆ ಮತ್ತು ಕ್ರಮ ವಿಧಾನ — ತಡವಾದ ಹೆಚ್ಚು-ಅಪಾಯದ ಖಾತೆಗಳಿಗೆ ಆದ್ಯತೆ ನೀಡಿ.",
        roleFocusRecruiterDesc: "ಪೋರ್ಟ್‌ಫೋಲಿಯೊ ವಿಮರ್ಶೆ ಮೋಡ್ — SQL ಕ್ವೆರಿ ನೋಡಿ, PDF ಉಳಿಸಿ ಅಥವಾ GitHub ರೆಪೊ ತೆರೆಯಿರಿ.",
        rfBtnSql: "6 SQL ಕ್ವೆರಿ ನೋಡಿ",
        rfBtnExportCsv: "ವಾಚ್‌ಲಿಸ್ಟ್ CSV ರಫ್ತು",
        rfBtnRoi: "ROI ಸಿಮ್ಯುಲೇಟರ್",
        rfBtnCohort: "ಪ್ಲಾನ್ & ಕೋಹೋರ್ಟ್ ಚಾರ್ಟ್",
        rfBtnWatchlist: "ಹೆಚ್ಚು-ಅಪಾಯದ ಪಟ್ಟಿ",
        rfBtnPdf: "ಕಾರ್ಯನಿರ್ವಾಹಕ PDF ಉಳಿಸಿ",
        rfBtnGithub: "GitHub ರೆಪೊ ತೆರೆಯಿರಿ"
      },
      ta: {
        rpPageTitle: "RetainPulse — தக்கவைப்பு & வருவாய் நுண்ணறிவு",
        rpBrandSub: "தக்கவைப்பு நுண்ணறிவு",
        lpNavFeatures: "அம்சங்கள்",
        lpNavHow: "செயல்முறை",
        lpNavSql: "SQL இயந்திரம்",
        lpLoginBtn: "உள்நுழை",
        lpUseFreeNavBtn: "இலவசமாகப் பயன்படுத்து →",
        lpHeroPill: "இலவசம் • பேக்கெண்ட் இல்லா பகுப்பாய்வு",
        lpHeadlineHtml: "சந்தாதாரர்களை இழக்கிறீர்களா? <em>ரத்து செய்வதற்கு முன்</em> வருவாய் கசிவைக் கண்டறியுங்கள்.",
        lpHeroSub: "34,000+ இந்திய பதிவுகள் அல்லது உலாவியில் பாதுகாப்பாக எந்த CSV ஐயும் பதிவேற்றி இழப்புகளையும் ROI ஐயும் கணக்கிடுங்கள்.",
        lpHeroCtaPrimary: "இலவசமாகப் பயன்படுத்து →",
        lpHeroCtaSecondary: "SQL இயந்திரத்தைக் காண்க",
        lpMetric1: "உள்ளமைந்த பதிவுகள்",
        lpMetric2: "தனிப்பட்ட உலாவி",
        lpMetric3: "இந்திய மொழிகள்",
        lpShowTitle: "RetainPulse நேரடி முன்னோட்டம் • 12 நகரங்கள்",
        lpFloatAlertLbl: "உயர்-ஆபத்து எச்சரிக்கை",
        lpFloatAlertSub: "{rev}/மாதம் ஆபத்தில்",
        lpFloatRoiLbl: "ROI சேமிப்பு (20%)",
        lpFloatRoiSub: "{yr}/ஆண்டு மீட்பு",
        lpFeatEyebrow: "திறன்கள்",
        lpFeatHeading: "நவீன தக்கவைப்பு கட்டுப்பாட்டு அறை போல வடிவமைக்கப்பட்டது",
        lpFeatSub: "இழப்பைக் கண்டறிந்து வருவாயைப் பாதுகாக்க தேவையான அனைத்தும்.",
        lpBento1Title: "நகர & திட்ட வருவாய் கசிவு",
        lpBento1Desc: "SQLite RANK() OVER மூலம் 12 இந்திய நகரங்களைத் தரவரிசைப்படுத்தி திட்ட இழப்பை ஒப்பிடுகிறது.",
        lpBento1Tag: "SQL Window Functions • குழு பகுப்பாய்வு",
        lpBento2Title: "0–100 செயலில் உள்ள ஆபத்து இயந்திரம்",
        lpBento2Desc: "தாமதம், டிக்கெட், செயலற்ற நாட்கள் கொண்டு ரத்து செய்யும் முன் உயர்-ஆபத்து கணக்குகளைக் குறிக்கிறது.",
        lpBento2Tag: "முதல்-500 பட்டியல் • CSV ஏற்றுமதி",
        lpBento3Title: "உலகளாவிய தனிப்பட்ட CSV இணைப்பி",
        lpBento3Desc: "எந்த CSV ஐயும் பதிவேற்றவும்; சுத்தம் செய்தல் மற்றும் இணைத்தல் 100% உலாவியிலேயே நடக்கிறது.",
        lpBento3Tag: "சர்வர் பதிவேற்றம் இல்லை • தானியங்கி சுத்தம்",
        lpBento4Title: "நிர்வாகத்திற்குத் தயார் & அணுகக்கூடியது",
        lpBento4Desc: "7 இந்திய மொழிகள், A / A+ / A++ அளவு, ஒளி/இருள் பயன்முறை & 1-கிளிக் PDF அறிக்கை.",
        lpBento4Tag: "7 மொழிகள் • WCAG AA • 1-கிளிக் PDF",
        lpHowEyebrow: "பணிப்பாய்வு",
        lpCtaTitle: "இழப்பு சமிக்ஞைகளை மீட்டெடுக்கப்பட்ட வருவாயாக மாற்றத் தயாரா?",
        lpCtaSub: "ஒரு கிளிக்கில் இலவச RetainPulse பணியிடத்தைத் திறக்கவும் — கடவுச்சொல் தேவையில்லை.",
        lpCtaBtn: "இலவசமாகப் பகுப்பாய்வு தொடங்கு →",
        authTitle: "இலவச RetainPulse பணியிடத்தைத் திற",
        authSub: "உங்கள் பெயர்/பணியைச் சேர்க்கவும் அல்லது விருந்தினராக உடனே தொடங்கவும்.",
        authNameLabel: "உங்கள் பெயர் (விருப்பம்)",
        authRoleLabel: "உங்கள் பணி",
        roleAnalyst: "தரவு பகுப்பாய்வாளர்",
        rolePm: "தயாரிப்பு மேலாளர்",
        roleOps: "செயல்பாட்டுத் தலைவர்",
        roleRecruiter: "பணியமர்த்துநர் / மதிப்பாய்வாளர்",
        authEnterBtn: "பணியிடத்தில் நுழைக →",
        authGuestBtn: "விருந்தினராகத் தொடர்க",
        authNote: "உள்ளூர் உலாவி பணியிடம் — சர்வர் அல்லது கடவுச்சொல் தேவையில்லை.",
        wsNavWorkspace: "பணியிடம்",
        wsNavTools: "கருவிகள்",
        wsNavDataHub: "தரவு மையம்",
        wsNavOverview: "நிர்வாக சுருக்கம்",
        wsNavCharts: "கசிவு & சிக்கல் விளக்கப்படங்கள்",
        wsNavRoi: "ROI சிமுலேட்டர்",
        wsNavWatchlist: "உயர்-ஆபத்து பட்டியல்",
        wsSignOut: "வெளியேறு",
        wsNoDataset: "தரவுத்தொகுப்பு இல்லை",
        themeLightShort: "ஒளி",
        themeDarkShort: "இருள்",
        profileSwitchTitle: "பணியை மாற்ற அல்லது சுயவிவரத்தைத் திருத்த கிளிக் செய்க",
        roleFocusEyebrow: "பணி கவனம்",
        roleFocusAnalystDesc: "SQL & தரவு தூய்மை முறை — 6 வினவல்களை ஆய்வு செய்யவும் அல்லது உயர்-ஆபத்து CSV ஏற்றுமதி செய்யவும்.",
        roleFocusPmDesc: "திட்ட தக்கவைப்பு & ROI முறை — மீட்பு இலக்குகளை சோதித்து காலவரிசை இழப்பை ஒப்பிடுங்கள்.",
        roleFocusOpsDesc: "SLA சிக்கல் & நடவடிக்கை முறை — தாமதமான உயர்-ஆபத்து கணக்குகளுக்கு முன்னுரிமை அளிக்கவும்.",
        roleFocusRecruiterDesc: "போர்ட்ஃபோலியோ மதிப்பாய்வு முறை — SQL தரத்தைச் சரிபார்க்கவும், PDF சேமிக்கவும் அல்லது GitHub திறக்கவும்.",
        rfBtnSql: "6 SQL வினவல்களைக் காண்க",
        rfBtnExportCsv: "பட்டியல் CSV ஏற்றுமதி",
        rfBtnRoi: "ROI சிமுலேட்டர்",
        rfBtnCohort: "திட்டம் & குழு விளக்கப்படம்",
        rfBtnWatchlist: "உயர்-ஆபத்து பட்டியல்",
        rfBtnPdf: "நிர்வாக PDF சேமி",
        rfBtnGithub: "GitHub களஞ்சியத்தைத் திற"
      },
      te: {
        rpPageTitle: "RetainPulse — రిటెన్షన్ & రెవెన్యూ ఇంటెలిజెన్స్",
        rpBrandSub: "రిటెన్షన్ ఇంటెలిజెన్స్",
        lpNavFeatures: "ఫీచర్లు",
        lpNavHow: "పని విధానం",
        lpNavSql: "SQL ఇంజిన్",
        lpLoginBtn: "లాగిన్",
        lpUseFreeNavBtn: "ఉచితంగా వాడండి →",
        lpHeroPill: "ఉచితం • జీరో-బ్యాకెండ్ అనలిటిక్స్",
        lpHeadlineHtml: "సభ్యులను కోల్పోతున్నారా? <em>రద్దు చేసే ముందే</em> ఆదాయ లీకేజీని గుర్తించండి.",
        lpHeroSub: "34,000+ భారతీయ రికార్డులతో లేదా బ్రౌజర్‌లో ప్రైవేట్‌గా ఏదైనా CSV అప్‌లోడ్ చేసి చర్న్ & ROI ని క్షణాల్లో విశ్లేషించండి.",
        lpHeroCtaPrimary: "ఉచితంగా ప్రారంభించండి →",
        lpHeroCtaSecondary: "SQL ఇంజిన్ చూడండి",
        lpMetric1: "బిల్ట్-ఇన్ రికార్డులు",
        lpMetric2: "ప్రైవేట్ ఇన్-బ్రౌజర్",
        lpMetric3: "భారతీయ భాషలు",
        lpShowTitle: "RetainPulse లైవ్ ప్రివ్యూ • 12 నగరాలు",
        lpFloatAlertLbl: "హై-రిస్క్ అలర్ట్",
        lpFloatAlertSub: "{rev}/నెల రిస్క్‌లో",
        lpFloatRoiLbl: "ROI ఆదా (20%)",
        lpFloatRoiSub: "{yr}/సంవత్సరం రికవరీ",
        lpFeatEyebrow: "సామర్థ్యాలు",
        lpFeatHeading: "నిజమైన రిటెన్షన్ కంట్రోల్ రూమ్‌లా నిర్మించబడింది",
        lpFeatSub: "చర్న్ విశ్లేషించడానికి మరియు ఆదాయాన్ని రక్షించడానికి కావలసిన ప్రతిదీ.",
        lpBento1Title: "నగర & ప్లాన్ ఆదాయ లీకేజీ",
        lpBento1Desc: "SQLite RANK() OVER ద్వారా 12 భారతీయ నగరాలను ర్యాంక్ చేసి ప్లాన్ చర్న్‌ను పోలుస్తుంది.",
        lpBento1Tag: "SQL Window Functions • కోహోర్ట్",
        lpBento2Title: "0–100 క్రియాశీల రిస్క్ ఇంజిన్",
        lpBento2Desc: "ఆలస్యాలు, టికెట్లు, నిష్క్రియాత్మకత ఆధారంగా రద్దు కాకముందే హై-రిస్క్ ఖాతాలను గుర్తిస్తుంది.",
        lpBento2Tag: "టాప్-500 జాబితా • CSV ఎగుమతి",
        lpBento3Title: "యూనివర్సల్ ప్రైవేట్ CSV మ్యాపర్",
        lpBento3Desc: "ఏదైనా చర్న్ CSV అప్‌లోడ్ చేయండి; శుభ్రపరచడం & మ్యాపింగ్ 100% బ్రౌజర్‌లోనే జరుగుతుంది.",
        lpBento3Tag: "సర్వర్ అప్‌లోడ్ లేదు • ఆటో-క్లీన్",
        lpBento4Title: "ఎగ్జిక్యూటివ్-రెడీ & సులభం",
        lpBento4Desc: "7 భారతీయ భాషలు, A / A+ / A++ సైజింగ్, లైట్/డార్క్ మోడ్ & 1-క్లిక్ PDF నివేదిక.",
        lpBento4Tag: "7 భాషలు • WCAG AA • PDF",
        lpHowEyebrow: "వర్క్‌ఫ్లో",
        lpCtaTitle: "చర్న్ సిగ్నల్స్‌ను తిరిగి పొందిన ఆదాయంగా మార్చడానికి సిద్ధమా?",
        lpCtaSub: "ఒకే క్లిక్‌లో ఉచిత RetainPulse వర్క్‌స్పేస్ తెరవండి — పాస్‌వర్డ్ అవసరం లేదు.",
        lpCtaBtn: "ఉచితంగా చర్న్ విశ్లేషణ ప్రారంభించండి →",
        authTitle: "ఉచిత RetainPulse వర్క్‌స్పేస్ తెరవండి",
        authSub: "మీ పేరును జోడించండి లేదా గెస్ట్‌గా వెంటనే ప్రవేశించండి.",
        authNameLabel: "మీ పేరు (ఐచ్ఛికం)",
        authRoleLabel: "మీ పాత్ర",
        roleAnalyst: "డేటా అనలిస్ట్",
        rolePm: "ప్రొడక్ట్ మేనేజర్",
        roleOps: "ఆప్స్ లీడ్",
        roleRecruiter: "రిక్రూటర్ / సమీక్షకులు",
        authEnterBtn: "వర్క్‌స్పేస్‌లోకి ప్రవేశించండి →",
        authGuestBtn: "గెస్ట్‌గా కొనసాగండి",
        authNote: "లోకల్ బ్రౌజర్ వర్క్‌స్పేస్ — సర్వర్ లేదా పాస్‌వర్డ్ అవసరం లేదు.",
        wsNavWorkspace: "వర్క్‌స్పేస్",
        wsNavTools: "టూల్స్",
        wsNavDataHub: "డేటా హబ్",
        wsNavOverview: "ఎగ్జిక్యూటివ్ అవలోకనం",
        wsNavCharts: "లీకేజీ & ఘర్షణ చార్ట్లు",
        wsNavRoi: "ROI సిమ్యులేటర్",
        wsNavWatchlist: "హై-రిస్క్ జాబితా",
        wsSignOut: "సైన్ అవుట్",
        wsNoDataset: "డేటాసెట్ లోడ్ కాలేదు",
        themeLightShort: "లైట్",
        themeDarkShort: "డార్క్",
        profileSwitchTitle: "పాత్రను మార్చండి లేదా ప్రొఫైల్ సవరించండి",
        roleFocusEyebrow: "పాత్ర దృష్టి",
        roleFocusAnalystDesc: "SQL & డేటా శుభ్రత విధానం — 6 క్వెరీలను తనిఖీ చేయండి లేదా హై-రిస్క్ CSV ఎగుమతి చేయండి.",
        roleFocusPmDesc: "ప్లాన్ రిటెన్షన్ & ROI విధానం — రికవరీ లక్ష్యాలను పరీక్షించి కోహోర్ట్ చర్న్‌ను పోల్చండి.",
        roleFocusOpsDesc: "SLA ఘర్షణ & చర్య విధానం — ఆలస్యమైన హై-రిస్క్ ఖాతాలకు ప్రాధాన్యత ఇవ్వండి.",
        roleFocusRecruiterDesc: "పోర్ట్‌ఫోలియో సమీక్ష మోడ్ — SQL క్వెరీలను చూడండి, PDF సేవ్ చేయండి లేదా GitHub తెరవండి.",
        rfBtnSql: "6 SQL క్వెరీలను చూడండి",
        rfBtnExportCsv: "వాచ్‌లిస్ట్ CSV ఎగుమతి",
        rfBtnRoi: "ROI సిమ్యులేటర్",
        rfBtnCohort: "ప్లాన్ & కోహోర్ట్ చార్ట్లు",
        rfBtnWatchlist: "హై-రిస్క్ జాబితా",
        rfBtnPdf: "ఎగ్జిక్యూటివ్ PDF సేవ్",
        rfBtnGithub: "GitHub రెపో తెరవండి"
      },
      bn: {
        rpPageTitle: "RetainPulse — রিটেনশন ও রেভিনিউ ইন্টেলিজেন্স",
        rpBrandSub: "রিটেনশন ইন্টেলিজেন্স",
        lpNavFeatures: "বৈশিষ্ট্য",
        lpNavHow: "কীভাবে কাজ করে",
        lpNavSql: "SQL ইঞ্জিন",
        lpLoginBtn: "লগ ইন",
        lpUseFreeNavBtn: "বিনামূল্যে ব্যবহার →",
        lpHeroPill: "বিনামূল্যে • জিরো-ব্যাকএন্ড অ্যানালিটিক্স",
        lpHeadlineHtml: "পেয়িং গ্রাহক হারাচ্ছেন? <em>বাতিলের আগেই</em> রেভিনিউ লিকেজ শনাক্ত করুন।",
        lpHeroSub: "34,000+ ভারতীয় রেকর্ড অথবা ব্রাউজারে নিরাপদভাবে যেকোনো CSV দিয়ে কয়েক সেকেন্ডে চার্ন খুঁজুন ও ROI হিসাব করুন।",
        lpHeroCtaPrimary: "বিনামূল্যে শুরু করুন →",
        lpHeroCtaSecondary: "SQL ইঞ্জিন দেখুন",
        lpMetric1: "বিল্ট-ইন রেকর্ড",
        lpMetric2: "ব্যক্তিগত ইন-ব্রাউজার",
        lpMetric3: "ভারতীয় ভাষা",
        lpShowTitle: "RetainPulse লাইভ প্রিভিউ • ১২ শহর",
        lpFloatAlertLbl: "উচ্চ-ঝুঁকি অ্যালার্ট",
        lpFloatAlertSub: "{rev}/মাস ঝুঁকিতে",
        lpFloatRoiLbl: "ROI সাশ্রয় (20%)",
        lpFloatRoiSub: "{yr}/বছর উদ্ধার",
        lpFeatEyebrow: "সক্ষমতা",
        lpFeatHeading: "বাস্তব রিটেনশন কন্ট্রোল রুমের মতো নির্মিত",
        lpFeatSub: "চার্ন বিশ্লেষণ ও রাজস্ব সুরক্ষার জন্য প্রয়োজনীয় সবকিছু।",
        lpBento1Title: "শহর ও প্ল্যান রেভিনিউ লিকেজ",
        lpBento1Desc: "SQLite RANK() OVER দিয়ে ১২টি ভারতীয় শহর র‍্যাঙ্ক করে ও প্ল্যান চার্ন তুলনা করে।",
        lpBento1Tag: "SQL উইন্ডো ফাংশন • কোহর্ট",
        lpBento2Title: "0–100 সক্রিয় ঝুঁকি ইঞ্জিন",
        lpBento2Desc: "বিলম্ব, টিকিট ও নিষ্ক্রিয়তার ভিত্তিতে বাতিলের আগেই উচ্চ-ঝুঁকির অ্যাকাউন্ট চিহ্নিত করে।",
        lpBento2Tag: "শীর্ষ-500 তালিকা • CSV রপ্তানি",
        lpBento3Title: "ইউনিভার্সাল প্রাইভেট CSV ম্যাপার",
        lpBento3Desc: "যেকোনো চার্ন CSV আপলোড করুন; ক্লিনিং ও ম্যাপিং 100% ব্রাউজারেই সম্পন্ন হয়।",
        lpBento3Tag: "সার্ভার আপলোড নেই • অটো-ক্লিন",
        lpBento4Title: "এক্সিকিউটিভ-রেডি ও সহজলভ্য",
        lpBento4Desc: "7টি ভারতীয় ভাষা, A / A+ / A++ স্কেলিং, লাইট/ডার্ক মোড ও ১-ক্লিক PDF রিপোর্ট।",
        lpBento4Tag: "7 ভাষা • WCAG AA • PDF",
        lpHowEyebrow: "ওয়ার্কফ্লো",
        lpCtaTitle: "চার্ন সিগন্যালকে উদ্ধারকৃত রাজস্বে রূপান্তর করতে প্রস্তুত?",
        lpCtaSub: "এক ক্লিকেই বিনামূল্যে RetainPulse ওয়ার্কস্পেস খুলুন — কোনো পাসওয়ার্ড লাগবে না।",
        lpCtaBtn: "বিনামূল্যে চার্ন বিশ্লেষণ শুরু →",
        authTitle: "বিনামূল্যে RetainPulse ওয়ার্কস্পেস খুলুন",
        authSub: "আপনার নাম দিন অথবা অতিথি হিসেবে সরাসরি প্রবেশ করুন।",
        authNameLabel: "আপনার নাম (ঐচ্ছিক)",
        authRoleLabel: "আপনার ভূমিকা",
        roleAnalyst: "ডেটা অ্যানালিস্ট",
        rolePm: "প্রোডাক্ট ম্যানেজার",
        roleOps: "অপস লিড",
        roleRecruiter: "রিক্রুটার / পর্যালোচক",
        authEnterBtn: "ওয়ার্কস্পেসে প্রবেশ করুন →",
        authGuestBtn: "অতিথি হিসেবে চালিয়ে যান",
        authNote: "স্থানীয় ব্রাউজার ওয়ার্কস্পেস — সার্ভার বা পাসওয়ার্ড প্রয়োজন নেই।",
        wsNavWorkspace: "ওয়ার্কস্পেস",
        wsNavTools: "টুলস",
        wsNavDataHub: "ডেটা হাব",
        wsNavOverview: "এক্সিকিউটিভ ওভারভিউ",
        wsNavCharts: "লিকেজ ও ঘর্ষণ চার্ট",
        wsNavRoi: "ROI সিমুলেটর",
        wsNavWatchlist: "উচ্চ-ঝুঁকি তালিকা",
        wsSignOut: "সাইন আউট",
        wsNoDataset: "কোনো ডেটাসেট লোড হয়নি",
        themeLightShort: "লাইট",
        themeDarkShort: "ডার্ক",
        profileSwitchTitle: "ভূমিকা পরিবর্তন বা প্রোফাইল সম্পাদনা করুন",
        roleFocusEyebrow: "ভূমিকা ফোকাস",
        roleFocusAnalystDesc: "SQL ও ডেটা হাইজিন মোড — 6টি কুয়েরি পরীক্ষা করুন অথবা উচ্চ-ঝুঁকি তালিকা CSV রপ্তানি করুন।",
        roleFocusPmDesc: "প্ল্যান রিটেনশন ও ROI মোড — পুনরুদ্ধার লক্ষ্যমাত্রা পরীক্ষা করুন ও কোহর্ট চার্ন তুলনা করুন।",
        roleFocusOpsDesc: "SLA ঘর্ষণ ও পদক্ষেপ মোড — বিলম্বিত উচ্চ-ঝুঁকি অ্যাকাউন্টগুলিকে অগ্রাধিকার দিন।",
        roleFocusRecruiterDesc: "পোর্টফোলিও পর্যালোচনা মোড — SQL কুয়েরি দেখুন, নির্বাহী PDF সংরক্ষণ করুন বা GitHub খুলুন।",
        rfBtnSql: "6টি SQL কুয়েরি দেখুন",
        rfBtnExportCsv: "ওয়াচলিস্ট CSV রপ্তানি",
        rfBtnRoi: "ROI সিমুলেটর",
        rfBtnCohort: "প্ল্যান ও কোহর্ট চার্ট",
        rfBtnWatchlist: "উচ্চ-ঝুঁকি তালিকা",
        rfBtnPdf: "নির্বাহী PDF সংরক্ষণ",
        rfBtnGithub: "GitHub রেপো খুলুন"
      }
    };
    Object.keys(RETAINPULSE_I18N).forEach(lang => {
      if (I18N[lang]) Object.assign(I18N[lang], RETAINPULSE_I18N[lang]);
    });

    const FONT_SCALE_PX = { normal: 16, large: 19, xlarge: 22 };
    const CHART_FONT_PX = {
      normal: { tick: 12, title: 13, legend: 12, tooltip: 12 },
      large: { tick: 14, title: 15, legend: 14, tooltip: 14 },
      xlarge: { tick: 15, title: 16, legend: 15, tooltip: 15 }
    };

    const STANDARD_CSV_COLUMNS = [
      "customer_id",
      "city",
      "plan_type",
      "tenure_months",
      "late_deliveries_30d",
      "support_tickets_30d",
      "days_since_last_order",
      "monthly_revenue_inr",
      "is_churned"
    ];

    const REQUIRED_MAP_FIELDS = [
      "customer_id",
      "city",
      "plan_type",
      "tenure_months",
      "monthly_revenue_inr",
      "is_churned"
    ];

    const OPTIONAL_MAP_FIELDS = [
      "late_deliveries_30d",
      "support_tickets_30d",
      "days_since_last_order"
    ];

    const FIELD_ALIASES = {
      customer_id: ["customer_id", "customerid", "cust_id", "user_id", "userid", "account_id", "member_id", "client_id", "id"],
      city: ["city", "location", "region", "state", "geography", "area", "metro", "market", "branch"],
      plan_type: ["plan_type", "plantype", "plan", "contract", "tier", "subscription", "package", "membership"],
      tenure_months: ["tenure_months", "tenure", "months", "tenure_in_months", "duration", "age_months"],
      monthly_revenue_inr: ["monthly_revenue_inr", "monthly_revenue", "monthlycharges", "monthly_charges", "mrr", "revenue", "charges", "amount", "spend", "arpu", "totalcharges"],
      is_churned: ["is_churned", "churned", "churn", "exited", "cancelled", "canceled", "attrition", "status", "left"],
      late_deliveries_30d: ["late_deliveries_30d", "late_deliveries", "late", "delay", "delays", "sla_breach", "incidents"],
      support_tickets_30d: ["support_tickets_30d", "support_tickets", "ticket", "tickets", "complaint", "complaints", "support", "issues"],
      days_since_last_order: ["days_since_last_order", "days_since", "inactive", "inactivity", "recency", "last_order", "dormant"]
    };

    const WATCHLIST_CAP = 500;

    let pendingUpload = null; // { filename, parsedRows, columnMap }

    const SESSION_KEY = "retainpulse_session";
    const ROLE_KEY_MAP = {
      "Data Analyst": "roleAnalyst",
      "Product Manager": "rolePm",
      "Ops Lead": "roleOps",
      "Recruiter / Reviewer": "roleRecruiter"
    };

    const state = {
      stage: "landing", // "landing" | "workspace"
      wsView: "dataHub", // "dataHub" | "dashboard"
      view: "welcome", // kept in sync for renderAll guard ("dashboard" when showing charts)
      user: null, // { name, role, isGuest }
      city: "ALL",
      plan: "ALL",
      savePct: 20,
      search: "",
      rowLimit: "25",
      sortKey: "risk_score",
      sortDir: "desc",
      lang: "en",
      textSize: "normal",
      theme: "light",
      datasetSource: null,
      demoId: null,
      customMeta: null,
      uploadError: null
    };

    const charts = {};

    function safeGetStorage(key) {
      try { return window.localStorage.getItem(key); } catch (_) { return null; }
    }

    function safeSetStorage(key, val) {
      try { window.localStorage.setItem(key, val); } catch (_) {}
    }

    function safeRemoveStorage(key) {
      try { window.localStorage.removeItem(key); } catch (_) {}
    }

    function t(key, vars = {}) {
      const dict = I18N[state.lang] || I18N.en;
      let str = dict[key] !== undefined ? dict[key] : (I18N.en[key] || key);
      Object.entries(vars).forEach(([k, v]) => {
        str = str.replaceAll(`{${k}}`, v);
      });
      return str;
    }

    function displayCity(city) {
      return city === "Unknown" ? t("unknownCity") : city;
    }

    function displayPlan(plan) {
      const dict = I18N[state.lang] || I18N.en;
      return (dict.planNames && dict.planNames[plan]) || plan;
    }

    function displayTier(tier) {
      const dict = I18N[state.lang] || I18N.en;
      return (dict.tierNames && dict.tierNames[tier]) || tier;
    }

    function getInitials(name) {
      const parts = String(name || "G").trim().split(/\s+/).filter(Boolean);
      if (parts.length === 0) return "GR";
      if (parts.length === 1) return parts[0].slice(0, 2).toUpperCase();
      return (parts[0][0] + parts[parts.length - 1][0]).toUpperCase();
    }

    function scrollAndHighlightSection(targetEl, navKey) {
      if (!targetEl) return;
      if (navKey) setActiveSidebarNav(navKey);
      targetEl.scrollIntoView({ behavior: "smooth", block: "start" });
      targetEl.classList.remove("section-highlight");
      void targetEl.offsetWidth;
      targetEl.classList.add("section-highlight");
      setTimeout(() => targetEl.classList.remove("section-highlight"), 1250);
    }

    function renderRoleFocusBar() {
      const bar = document.getElementById("roleFocusBar");
      if (!bar) return;
      const u = state.user || { name: "Guest Reviewer", role: "Recruiter / Reviewer", isGuest: true };
      const roleKey = ROLE_KEY_MAP[u.role];
      document.getElementById("roleFocusEyebrow").textContent = t("roleFocusEyebrow");
      document.getElementById("roleFocusBadge").textContent = roleKey ? t(roleKey) : u.role;

      const badge = document.getElementById("roleFocusBadge");
      const descEl = document.getElementById("roleFocusDesc");
      const actionsEl = document.getElementById("roleFocusActions");
      actionsEl.innerHTML = "";

      const makeBtn = (label, onClick, isPrimary) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = isPrimary ? "role-focus-btn primary" : "role-focus-btn";
        btn.textContent = label;
        btn.addEventListener("click", onClick);
        return btn;
      };

      const makeLink = (label, href) => {
        const a = document.createElement("a");
        a.className = "role-focus-btn";
        a.href = href;
        a.target = "_blank";
        a.rel = "noopener noreferrer";
        a.textContent = label;
        return a;
      };

      if (u.role === "Data Analyst") {
        badge.className = "badge badge-secondary";
        descEl.textContent = t("roleFocusAnalystDesc");
        actionsEl.appendChild(makeBtn(t("rfBtnSql"), openSqlModal, true));
        actionsEl.appendChild(makeBtn(t("rfBtnExportCsv"), downloadHighRiskCsv, false));
      } else if (u.role === "Product Manager") {
        badge.className = "badge badge-success";
        descEl.textContent = t("roleFocusPmDesc");
        actionsEl.appendChild(makeBtn(t("rfBtnRoi"), () => {
          scrollAndHighlightSection(document.getElementById("secSimulator"), "secSimulator");
        }, true));
        actionsEl.appendChild(makeBtn(t("rfBtnCohort"), () => {
          const cohortCanvas = document.getElementById("cohortChart");
          const target = (cohortCanvas && cohortCanvas.closest(".card")) || document.getElementById("secCharts");
          scrollAndHighlightSection(target, "secCharts");
        }, false));
      } else if (u.role === "Ops Lead") {
        badge.className = "badge badge-accent";
        descEl.textContent = t("roleFocusOpsDesc");
        actionsEl.appendChild(makeBtn(t("rfBtnWatchlist"), () => {
          scrollAndHighlightSection(document.getElementById("secWatchlist"), "secWatchlist");
        }, true));
        actionsEl.appendChild(makeBtn(t("rfBtnExportCsv"), downloadHighRiskCsv, false));
      } else {
        badge.className = "badge badge-primary";
        descEl.textContent = t("roleFocusRecruiterDesc");
        actionsEl.appendChild(makeBtn(t("rfBtnSql"), openSqlModal, true));
        actionsEl.appendChild(makeBtn(t("rfBtnPdf"), () => window.print(), false));
        actionsEl.appendChild(makeLink(t("rfBtnGithub"), "https://github.com/ShounakMondal7/customer-churn-analyzer"));
      }
    }

    function applyUserProfileUI() {
      const u = state.user || { name: "Guest Reviewer", role: "Recruiter / Reviewer", isGuest: true };
      document.getElementById("wsUserAvatar").textContent = getInitials(u.name);
      document.getElementById("wsUserName").textContent = u.name;
      const roleKey = ROLE_KEY_MAP[u.role];
      document.getElementById("wsUserRole").textContent = roleKey ? t(roleKey) : u.role;
      const profileBtn = document.getElementById("wsProfileBtn");
      if (profileBtn) {
        const tip = t("profileSwitchTitle");
        profileBtn.setAttribute("title", tip);
        profileBtn.setAttribute("aria-label", tip);
      }
      renderRoleFocusBar();
    }

    function applyTextSize(sizeKey) {
      if (!FONT_SCALE_PX[sizeKey]) sizeKey = "normal";
      state.textSize = sizeKey;
      document.documentElement.setAttribute("data-text-size", sizeKey);
      document.documentElement.style.fontSize = FONT_SCALE_PX[sizeKey] + "px";
      document.querySelectorAll("[data-a11y-btn]").forEach(btn => {
        btn.setAttribute("aria-pressed", btn.getAttribute("data-a11y-btn") === sizeKey ? "true" : "false");
      });
      safeSetStorage("dashboard_text_size", sizeKey);
      applyChartThemeAndFonts();
    }

    function applyTheme(themeKey) {
      if (themeKey !== "dark" && themeKey !== "light") themeKey = "light";
      state.theme = themeKey;
      document.documentElement.setAttribute("data-theme", themeKey);
      document.querySelectorAll("[data-theme-toggle]").forEach(btn => {
        btn.setAttribute("aria-pressed", themeKey === "dark" ? "true" : "false");
      });
      document.querySelectorAll("[data-theme-icon]").forEach(el => {
        el.textContent = themeKey === "dark" ? "☀️" : "🌙";
      });
      document.querySelectorAll("[data-theme-label]").forEach(el => {
        el.textContent = themeKey === "dark" ? t("themeLightShort") : t("themeDarkShort");
      });
      safeSetStorage("dashboard_theme", themeKey);
      applyChartThemeAndFonts();
    }

    function applyChartThemeAndFonts() {
      if (!charts.city) return;
      const c = getThemeColors();
      const f = CHART_FONT_PX[state.textSize] || CHART_FONT_PX.normal;

      Chart.defaults.font.family = "'Plus Jakarta Sans', 'Noto Sans Devanagari', 'Noto Sans Kannada', 'Noto Sans Tamil', 'Noto Sans Telugu', 'Noto Sans Bengali', system-ui, sans-serif";
      Chart.defaults.font.size = f.tick;
      Chart.defaults.color = c.muted;

      charts.city.data.datasets[0].backgroundColor = c.danger;
      charts.city.options.scales.x.title.color = c.muted;
      charts.city.options.scales.x.title.font = { size: f.title, weight: "600" };
      charts.city.options.scales.x.ticks.color = c.muted;
      charts.city.options.scales.x.ticks.font = { size: f.tick };
      charts.city.options.scales.x.grid.color = c.grid;
      charts.city.options.scales.y.ticks.color = c.text;
      charts.city.options.scales.y.ticks.font = { size: f.tick, weight: "600" };

      charts.late.data.datasets[0].backgroundColor = [c.success, c.warning, c.danger];
      charts.late.options.scales.y.title.color = c.muted;
      charts.late.options.scales.y.title.font = { size: f.title, weight: "600" };
      charts.late.options.scales.y.ticks.color = c.muted;
      charts.late.options.scales.y.ticks.font = { size: f.tick };
      charts.late.options.scales.y.grid.color = c.grid;
      charts.late.options.scales.x.ticks.color = c.text;
      charts.late.options.scales.x.ticks.font = { size: f.tick, weight: "600" };

      charts.cohort.options.plugins.legend.labels.color = c.text;
      charts.cohort.options.plugins.legend.labels.font = { size: f.legend, weight: "600" };
      charts.cohort.options.scales.y.title.color = c.muted;
      charts.cohort.options.scales.y.title.font = { size: f.title, weight: "600" };
      charts.cohort.options.scales.y.ticks.color = c.muted;
      charts.cohort.options.scales.y.ticks.font = { size: f.tick };
      charts.cohort.options.scales.y.grid.color = c.grid;
      charts.cohort.options.scales.x.ticks.color = c.text;
      charts.cohort.options.scales.x.ticks.font = { size: f.tick, weight: "600" };

      charts.risk.data.datasets[0].backgroundColor = [c.danger, c.warning, c.success];
      charts.risk.data.datasets[0].borderColor = c.surface;
      charts.risk.options.plugins.legend.labels.color = c.text;
      charts.risk.options.plugins.legend.labels.font = { size: f.legend, weight: "600" };

      Object.values(charts).forEach(ch => {
        ch.options.plugins.tooltip.titleFont = { size: f.tooltip, weight: "700" };
        ch.options.plugins.tooltip.bodyFont = { size: f.tooltip };
        ch.resize();
        ch.update();
      });
    }

    function updateWelcomeErrorBox() {
      const errorBox = document.getElementById("welcomeErrorBox");
      if (state.uploadError) {
        errorBox.textContent = t(state.uploadError.key, state.uploadError.vars || {});
        errorBox.classList.add("visible");
      } else {
        errorBox.textContent = "";
        errorBox.classList.remove("visible");
      }
    }

    function updateActiveDatasetBanner() {
      const badge = document.getElementById("activeDatasetBadge");
      const nameEl = document.getElementById("activeDatasetName");
      const summaryEl = document.getElementById("activeDatasetSummary");
      const pillDot = document.getElementById("wsPillDot");
      const pillText = document.getElementById("wsDatasetPillText");

      if (state.datasetSource === "custom" && state.customMeta) {
        badge.textContent = t("customActiveBadge");
        badge.className = "badge badge-success";
        nameEl.textContent = state.customMeta.filename;
        summaryEl.textContent = t("customActiveSummary", {
          cleanRows: state.customMeta.cleanRows.toLocaleString("en-IN"),
          dupsRemoved: state.customMeta.dupsRemoved.toLocaleString("en-IN"),
          missingImputed: state.customMeta.missingImputed.toLocaleString("en-IN")
        });
        pillDot.classList.add("live");
        pillText.textContent = `${state.customMeta.filename} • ${state.customMeta.cleanRows.toLocaleString("en-IN")}`;
      } else if (state.datasetSource === "demo" && state.demoId && activeData) {
        const titleKeys = {
          quick_commerce: "demo1Title",
          ott_streaming: "demo2Title",
          fitness_club: "demo3Title"
        };
        const title = t(titleKeys[state.demoId] || "demo1Title");
        badge.textContent = t("demoActiveBadge");
        badge.className = "badge badge-primary";
        nameEl.textContent = title;
        summaryEl.textContent = t("demoActiveSummary", {
          rows: activeData.totalUniqueRows.toLocaleString("en-IN")
        });
        pillDot.classList.add("live");
        pillText.textContent = `${title.split(" (")[0]} • ${activeData.totalUniqueRows.toLocaleString("en-IN")}`;
      } else {
        pillDot.classList.remove("live");
        pillText.textContent = t("wsNoDataset");
      }
    }

    function populateLandingShowcase() {
      const qc = DEMO_DATASETS.quick_commerce;
      if (!qc) return;
      let zSubs = 0, zCh = 0, tSubs = 0, tCh = 0;
      qc.subsCube.forEach(r => {
        if (r.late_bucket === "0") { zSubs += r.subscribers; zCh += r.churned; }
        if (r.late_bucket === "3+") { tSubs += r.subscribers; tCh += r.churned; }
      });
      const zRate = zSubs > 0 ? (zCh / zSubs) * 100 : 0;
      const tRate = tSubs > 0 ? (tCh / tSubs) * 100 : 0;
      const spike = zRate > 0 ? (tRate / zRate).toFixed(1) : "10.7";

      let highC = 0, medC = 0, lowC = 0, highRev = 0;
      qc.riskCube.forEach(r => {
        if (r.risk_tier === "High Risk") { highC += r.customers; highRev += r.revenue_at_risk; }
        else if (r.risk_tier === "Medium Risk") { medC += r.customers; }
        else { lowC += r.customers; }
      });
      const totalActive = highC + medC + lowC || 1;
      const highPct = Math.round((highC / totalActive) * 100);
      const medPct = Math.round((medC / totalActive) * 100);
      const lowPct = Math.max(0, 100 - highPct - medPct);

      document.getElementById("lpShowSpike").textContent = `${spike}x (${zRate.toFixed(1)}% → ${tRate.toFixed(1)}%)`;
      document.getElementById("lpFloatAlertVal").textContent = highC.toLocaleString("en-IN");
      document.getElementById("lpFloatAlertSub").textContent = t("lpFloatAlertSub", { rev: formatINRCompact(highRev) });
      document.getElementById("lpFloatRoiVal").textContent = `${formatINRCompact(highRev * 0.20)}/mo`;
      document.getElementById("lpFloatRoiSub").textContent = t("lpFloatRoiSub", { yr: formatINRCompact(highRev * 0.20 * 12) });
      document.getElementById("lpRiskSummary").textContent = t("prevRiskSummary", { high: highPct, med: medPct, low: lowPct });
      document.getElementById("lpBarHigh").style.width = `${highPct}%`;
      document.getElementById("lpBarMed").style.width = `${medPct}%`;
      document.getElementById("lpBarLow").style.width = `${lowPct}%`;
    }

    function applyLanguageStaticUI() {
      const dict = I18N[state.lang] || I18N.en;
      document.documentElement.lang = state.lang;
      document.title = dict.rpPageTitle || "RetainPulse — Retention & Revenue Intelligence";

      document.querySelectorAll("[data-i18n]").forEach(el => {
        const key = el.getAttribute("data-i18n");
        if (dict[key] !== undefined) el.textContent = dict[key];
      });
      document.getElementById("lpHeadline").innerHTML = dict.lpHeadlineHtml || I18N.en.lpHeadlineHtml;

      document.querySelectorAll("[data-a11y-group]").forEach(el => el.setAttribute("aria-label", dict.a11yLabel));
      document.querySelectorAll("[data-lang-select]").forEach(sel => {
        sel.setAttribute("aria-label", dict.langLabel);
        sel.value = state.lang;
      });
      document.querySelectorAll("[data-theme-label]").forEach(el => {
        el.textContent = state.theme === "dark" ? dict.themeLightShort : dict.themeDarkShort;
      });

      populateLandingShowcase();
      applyUserProfileUI();

      // Data Hub labels
      document.getElementById("welcomeHeading").textContent = dict.welcomeHeading;
      document.getElementById("welcomeSub").textContent = dict.welcomeSub;
      document.getElementById("uploadCardTitle").textContent = dict.uploadCardTitle;
      document.getElementById("uploadCardSub").textContent = dict.uploadCardSub;
      document.getElementById("privacyBadge").textContent = dict.privacyBadge;
      document.getElementById("dropzoneTitle").textContent = dict.dropzoneTitle;
      document.getElementById("dropzoneHint").textContent = dict.dropzoneHint;
      document.getElementById("dropzoneMapperNote").textContent = dict.dropzoneMapperNote;
      document.getElementById("uploadCsvBtn").textContent = dict.uploadCsvBtn;
      document.getElementById("downloadTemplateBtn").textContent = dict.downloadTemplateBtn;
      document.getElementById("demoCardTitle").textContent = dict.demoCardTitle;
      document.getElementById("demoCardSub").textContent = dict.demoCardSub;
      document.getElementById("demoCountBadge").textContent = dict.demoCountBadge;

      document.getElementById("demo1Title").textContent = dict.demo1Title;
      document.getElementById("demo1Desc").textContent = dict.demo1Desc;
      document.getElementById("demo1Rows").textContent = t("rowsBadge", { rows: DEMO_DATASETS.quick_commerce.totalUniqueRows.toLocaleString("en-IN") });
      document.getElementById("demo1Btn").textContent = dict.loadDemoBtn;

      document.getElementById("demo2Title").textContent = dict.demo2Title;
      document.getElementById("demo2Desc").textContent = dict.demo2Desc;
      document.getElementById("demo2Rows").textContent = t("rowsBadge", { rows: DEMO_DATASETS.ott_streaming.totalUniqueRows.toLocaleString("en-IN") });
      document.getElementById("demo2Btn").textContent = dict.loadDemoBtn;

      document.getElementById("demo3Title").textContent = dict.demo3Title;
      document.getElementById("demo3Desc").textContent = dict.demo3Desc;
      document.getElementById("demo3Rows").textContent = t("rowsBadge", { rows: DEMO_DATASETS.fitness_club.totalUniqueRows.toLocaleString("en-IN") });
      document.getElementById("demo3Btn").textContent = dict.loadDemoBtn;
      updateWelcomeErrorBox();

      // Dashboard & Modals
      document.getElementById("sqlModalBtn").textContent = dict.viewSqlBtn;
      document.getElementById("printReportBtn").textContent = dict.savePdfBtn;
      document.getElementById("switchDatasetBtn").textContent = dict.switchDatasetBtn;
      document.getElementById("sqlModalTitle").textContent = dict.sqlModalTitle;
      document.getElementById("sqlModalSub").textContent = dict.sqlModalSub;
      document.getElementById("sqlModalDoneBtn").textContent = dict.sqlModalDoneBtn;
      if (!document.getElementById("sqlModal").classList.contains("hidden")) renderSqlModalList();

      document.getElementById("cityFilterLabel").textContent = dict.cityLabel;
      document.getElementById("planFilterLabel").textContent = dict.planLabel;
      document.getElementById("resetFiltersBtn").textContent = dict.resetBtn;
      updateActiveDatasetBanner();

      document.getElementById("kpiLabelSubs").textContent = dict.kpiLabelSubs;
      document.getElementById("kpiLabelChurn").textContent = dict.kpiLabelChurn;
      document.getElementById("kpiLabelLost").textContent = dict.kpiLabelLost;
      document.getElementById("kpiLabelRisk").textContent = dict.kpiLabelRisk;

      document.getElementById("chart1Title").textContent = dict.chart1Title;
      document.getElementById("chart1Sub").textContent = dict.chart1Sub;
      document.getElementById("chart2Title").textContent = dict.chart2Title;
      document.getElementById("chart2Sub").textContent = dict.chart2Sub;
      document.getElementById("chart3Title").textContent = dict.chart3Title;
      document.getElementById("chart3Sub").textContent = dict.chart3Sub;
      document.getElementById("cohortBadge").textContent = dict.cohortBadge;
      document.getElementById("chart4Title").textContent = dict.chart4Title;
      document.getElementById("chart4Sub").textContent = dict.chart4Sub;
      document.getElementById("riskBadge").textContent = dict.riskBadge;

      document.getElementById("simTitle").textContent = dict.simTitle;
      document.getElementById("simSub").textContent = dict.simSub;
      document.getElementById("simBadge").textContent = dict.simBadge;
      document.getElementById("simSliderLabel").textContent = dict.simSliderLabel;
      document.getElementById("simScaleMin").textContent = dict.simScaleMin;
      document.getElementById("simScaleMid").textContent = dict.simScaleMid;
      document.getElementById("simScaleMax").textContent = dict.simScaleMax;
      document.getElementById("simMetric1Label").textContent = dict.simMetric1Label;
      document.getElementById("simMetric2Label").textContent = dict.simMetric2Label;
      document.getElementById("simMetric3Label").textContent = dict.simMetric3Label;

      document.getElementById("watchTitle").textContent = dict.watchTitle;
      document.getElementById("watchSub").textContent = dict.watchSub;
      document.getElementById("watchlistSearch").placeholder = dict.searchPlaceholder;
      document.getElementById("optTop25").textContent = dict.optTop25;
      document.getElementById("optTop50").textContent = dict.optTop50;
      document.getElementById("optShowAll").textContent = dict.optShowAll;
      document.getElementById("downloadCsvBtn").textContent = dict.downloadBtn;
      document.getElementById("thCustomerId").textContent = dict.thCustomerId;
      document.getElementById("thCity").textContent = dict.thCity;
      document.getElementById("thPlan").textContent = dict.thPlan;
      document.getElementById("thLate").textContent = dict.thLate;
      document.getElementById("thTickets").textContent = dict.thTickets;
      document.getElementById("thScore").textContent = dict.thScore;
      document.getElementById("thRevenue").textContent = dict.thRevenue;
      document.getElementById("riskFormulaFooter").textContent = dict.riskFormulaFooter;

      document.getElementById("recTitle").textContent = dict.recTitle;
      document.getElementById("recSub").textContent = dict.recSub;
      document.getElementById("rec1Title").textContent = dict.rec1Title;
      document.getElementById("rec2Title").textContent = dict.rec2Title;
      document.getElementById("rec3Title").textContent = dict.rec3Title;
      document.getElementById("rec4Title").textContent = dict.rec4Title;

      document.getElementById("mapperTitle").textContent = dict.mapperTitle;
      document.getElementById("mapperSub").textContent = dict.mapperSub;
      document.getElementById("mapperRequiredTitle").textContent = dict.mapperRequiredTitle;
      document.getElementById("mapperOptionalTitle").textContent = dict.mapperOptionalTitle;
      document.getElementById("mapperPreviewTitle").textContent = dict.mapperPreviewTitle;
      document.getElementById("mapperCancelBtn").textContent = dict.mapperCancelBtn;
      document.getElementById("mapperAnalyzeBtn").textContent = dict.mapperAnalyzeBtn;
      if (pendingUpload) renderMapperControls();

      if (activeData) populateFilters();
    }

    function populateFilters() {
      if (!activeData) return;
      const citySelect = document.getElementById("cityFilter");
      const currentCity = activeData.cities.includes(state.city) ? state.city : "ALL";
      state.city = currentCity;
      citySelect.innerHTML = "";
      const allCitiesOpt = document.createElement("option");
      allCitiesOpt.value = "ALL";
      allCitiesOpt.textContent = t("allCities");
      citySelect.appendChild(allCitiesOpt);
      activeData.cities.forEach(c => {
        const opt = document.createElement("option");
        opt.value = c;
        opt.textContent = displayCity(c);
        citySelect.appendChild(opt);
      });
      citySelect.value = currentCity;

      const planSelect = document.getElementById("planFilter");
      const currentPlan = activeData.plans.includes(state.plan) ? state.plan : "ALL";
      state.plan = currentPlan;
      planSelect.innerHTML = "";
      const allPlansOpt = document.createElement("option");
      allPlansOpt.value = "ALL";
      allPlansOpt.textContent = t("allPlans");
      planSelect.appendChild(allPlansOpt);
      activeData.plans.forEach(p => {
        const opt = document.createElement("option");
        opt.value = p;
        opt.textContent = displayPlan(p);
        planSelect.appendChild(opt);
      });
      planSelect.value = currentPlan;
    }

    function setActiveSidebarNav(target) {
      document.querySelectorAll(".ws-nav-item[data-nav]").forEach(btn => {
        btn.classList.toggle("active", btn.getAttribute("data-nav") === target);
      });
    }

    function setDashboardNavEnabled(enabled) {
      ["navOverview", "navCharts", "navSimulator", "navWatchlist"].forEach(id => {
        document.getElementById(id).disabled = !enabled;
      });
    }

    function closeMobileSidebar() {
      document.getElementById("wsSidebar").classList.remove("open");
      document.getElementById("wsMobileBackdrop").classList.remove("open");
    }

    function openAuthModal() {
      if (state.user) {
        document.getElementById("authNameInput").value = state.user.isGuest ? "" : (state.user.name || "");
        if (state.user.role) {
          document.getElementById("authRoleSelect").value = state.user.role;
        }
      }
      document.getElementById("authModal").classList.remove("hidden");
      document.getElementById("authEnterBtn").focus();
    }

    function closeAuthModal() {
      document.getElementById("authModal").classList.add("hidden");
    }

    function enterWorkspace(userObj) {
      state.user = userObj;
      safeSetStorage(SESSION_KEY, JSON.stringify(userObj));
      state.stage = "workspace";
      applyUserProfileUI();
      closeAuthModal();
      document.getElementById("landingView").classList.add("hidden");
      document.getElementById("workspaceView").classList.remove("hidden");
      if (activeData && state.wsView === "dashboard") {
        showDashboardStage();
      } else {
        showDataHubStage();
      }
      window.scrollTo({ top: 0, behavior: "instant" });
    }

    function signOutToLanding() {
      safeRemoveStorage(SESSION_KEY);
      state.user = null;
      state.stage = "landing";
      state.wsView = "dataHub";
      state.view = "welcome";
      closeMobileSidebar();
      document.getElementById("workspaceView").classList.add("hidden");
      document.getElementById("landingView").classList.remove("hidden");
      window.scrollTo({ top: 0, behavior: "instant" });
    }

    function showDataHubStage() {
      state.wsView = "dataHub";
      state.view = "welcome";
      state.uploadError = null;
      document.getElementById("dashboardView").classList.add("hidden");
      document.getElementById("wsDataHub").classList.remove("hidden");
      document.getElementById("csvFileInput").value = "";
      updateWelcomeErrorBox();
      setActiveSidebarNav("dataHub");
      closeMobileSidebar();
      window.scrollTo({ top: 0, behavior: "smooth" });
    }

    function showWelcomeStage() {
      showDataHubStage();
    }

    function showDashboardStage() {
      state.wsView = "dashboard";
      state.view = "dashboard";
      document.getElementById("wsDataHub").classList.add("hidden");
      document.getElementById("dashboardView").classList.remove("hidden");
      setDashboardNavEnabled(true);
      setActiveSidebarNav("secOverview");
      closeMobileSidebar();

      if (!charts.city) {
        initCharts();
      }
      applyChartThemeAndFonts();
      populateFilters();
      updateActiveDatasetBanner();
      renderAll();
      window.scrollTo({ top: 0, behavior: "smooth" });
    }

    function loadDemoDataset(demoId) {
      if (!DEMO_DATASETS[demoId]) return;
      activeData = DEMO_DATASETS[demoId];
      state.datasetSource = "demo";
      state.demoId = demoId;
      state.customMeta = null;
      state.uploadError = null;
      state.city = "ALL";
      state.plan = "ALL";
      state.search = "";
      document.getElementById("watchlistSearch").value = "";
      showDashboardStage();
    }

    function formatINRCompact(num) {
      const absVal = Math.abs(num);
      if (absVal >= 1e7) return "₹" + (num / 1e7).toFixed(2) + " Cr";
      if (absVal >= 1e5) return "₹" + (num / 1e5).toFixed(2) + " L";
      return "₹" + Math.round(num).toLocaleString("en-IN");
    }

    function formatINRExact(num) {
      return "₹" + Number(num).toLocaleString("en-IN", {
        minimumFractionDigits: 2,
        maximumFractionDigits: 2
      });
    }

    function escapeHtml(str) {
      return String(str)
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;");
    }

    function getThemeColors() {
      const isDark = state.theme === "dark";
      return {
        text: isDark ? "#F8FAFC" : "#0F172A",
        muted: isDark ? "#CBD5E1" : "#475569",
        grid: isDark ? "rgba(148, 163, 184, 0.16)" : "#E2E8F0",
        surface: isDark ? "#1E293B" : "#FFFFFF",
        primary: isDark ? "#14B8A6" : "#0F766E",
        secondary: isDark ? "#60A5FA" : "#3B5B92",
        warning: isDark ? "#F59E0B" : "#D97706",
        danger: isDark ? "#EF4444" : "#DC2626",
        success: isDark ? "#10B981" : "#059669"
      };
    }
    function getFilteredSubsCube() {
      return activeData.subsCube.filter(r =>
        (state.city === "ALL" || r.city === state.city) &&
        (state.plan === "ALL" || r.plan_type === state.plan)
      );
    }

    function getFilteredRiskCube() {
      return activeData.riskCube.filter(r =>
        (state.city === "ALL" || r.city === state.city) &&
        (state.plan === "ALL" || r.plan_type === state.plan)
      );
    }

    function getFilteredWatchlist() {
      const q = state.search.trim().toLowerCase();
      const rows = activeData.highRiskWatchlist.filter(r => {
        if (state.city !== "ALL" && r.city !== state.city) return false;
        if (state.plan !== "ALL" && r.plan_type !== state.plan) return false;
        if (q) {
          const hay = `${r.customer_id} ${r.city} ${displayCity(r.city)} ${r.plan_type} ${displayPlan(r.plan_type)}`.toLowerCase();
          if (!hay.includes(q)) return false;
        }
        return true;
      });

      rows.sort((a, b) => {
        const va = a[state.sortKey];
        const vb = b[state.sortKey];
        let cmp = 0;
        if (typeof va === "number" && typeof vb === "number") {
          cmp = va - vb;
        } else {
          cmp = String(va).localeCompare(String(vb));
        }
        if (cmp === 0 && state.sortKey !== "monthly_revenue_inr") {
          cmp = a.monthly_revenue_inr - b.monthly_revenue_inr;
        }
        return state.sortDir === "asc" ? cmp : -cmp;
      });

      return rows;
    }

    function updateKPIsAndSimulator(subsRows, riskRows) {
      let totalSubs = 0, churned = 0, totalRev = 0, lostRev = 0;
      subsRows.forEach(r => {
        totalSubs += r.subscribers;
        churned += r.churned;
        totalRev += r.total_revenue;
        lostRev += r.lost_revenue;
      });
      const activeSubs = totalSubs - churned;
      const churnPct = totalSubs > 0 ? (churned / totalSubs) * 100 : 0;
      const leakagePct = totalRev > 0 ? (lostRev / totalRev) * 100 : 0;

      let highRiskCount = 0, highRiskRev = 0;
      riskRows.forEach(r => {
        if (r.risk_tier === "High Risk") {
          highRiskCount += r.customers;
          highRiskRev += r.revenue_at_risk;
        }
      });

      document.getElementById("kpiTotalSubs").textContent = totalSubs.toLocaleString("en-IN");
      document.getElementById("kpiSubsBreakdown").textContent = t("kpiSubsBreakdown", {
        active: activeSubs.toLocaleString("en-IN"),
        churned: churned.toLocaleString("en-IN")
      });

      document.getElementById("kpiChurnRate").textContent = `${churnPct.toFixed(2)}%`;
      document.getElementById("kpiChurnedCount").textContent = t("kpiChurnedCount", {
        churned: churned.toLocaleString("en-IN")
      });

      document.getElementById("kpiRevLost").textContent = formatINRCompact(lostRev);
      document.getElementById("kpiRevLostExact").textContent = t("kpiLostSub", {
        exact: formatINRExact(lostRev),
        pct: leakagePct.toFixed(1),
        total: formatINRCompact(totalRev)
      });

      document.getElementById("kpiHighRiskRev").textContent = formatINRCompact(highRiskRev);
      document.getElementById("kpiHighRiskCount").textContent = t("kpiRiskSub", {
        count: highRiskCount.toLocaleString("en-IN"),
        exact: formatINRExact(highRiskRev)
      });

      const rate = state.savePct / 100;
      const savedCustomers = Math.round(highRiskCount * rate);
      const monthlySaved = highRiskRev * rate;
      const annualSaved = monthlySaved * 12;

      document.getElementById("sliderPctLabel").textContent = `${state.savePct}%`;
      document.getElementById("simCustomersSaved").textContent = savedCustomers.toLocaleString("en-IN");
      document.getElementById("simCustomersBase").textContent = t("simMetric1Sub", {
        count: highRiskCount.toLocaleString("en-IN")
      });
      document.getElementById("simMonthlySaved").textContent = formatINRCompact(monthlySaved);
      document.getElementById("simMonthlySavedExact").textContent = `${formatINRExact(monthlySaved)} ${t("simMetric2Unit")}`;
      document.getElementById("simAnnualSaved").textContent = formatINRCompact(annualSaved);
      document.getElementById("simAnnualSavedExact").textContent = `${formatINRExact(annualSaved)} ${t("simMetric3Unit")}`;
    }

    function updateRecommendations(subsRows) {
      const calcBucket = bucket => {
        let s = 0, ch = 0;
        subsRows.forEach(r => { if (r.late_bucket === bucket) { s += r.subscribers; ch += r.churned; } });
        return s > 0 ? ((ch / s) * 100).toFixed(1) : "0.0";
      };
      const calcCohort = cohort => {
        let s = 0, ch = 0;
        subsRows.forEach(r => { if (r.tenure_cohort === cohort) { s += r.subscribers; ch += r.churned; } });
        return s > 0 ? ((ch / s) * 100).toFixed(1) : "0.0";
      };

      // Dynamically compare highest-churn plan vs. lowest-churn plan in active rows
      const planMap = new Map();
      subsRows.forEach(r => {
        const cur = planMap.get(r.plan_type) || { subs: 0, churned: 0, lost: 0 };
        cur.subs += r.subscribers;
        cur.churned += r.churned;
        cur.lost += r.lost_revenue;
        planMap.set(r.plan_type, cur);
      });
      const sortedPlans = Array.from(planMap.entries())
        .filter(([, st]) => st.subs > 0)
        .map(([name, st]) => ({
          name,
          subs: st.subs,
          rateNum: (st.churned / st.subs) * 100,
          rate: ((st.churned / st.subs) * 100).toFixed(1),
          lost: formatINRCompact(st.lost)
        }))
        .sort((a, b) => (b.rateNum - a.rateNum) || (b.subs - a.subs));

      const highPlanStats = sortedPlans[0] || { name: "N/A", rate: "0.0", lost: formatINRCompact(0) };
      const lowPlanStats = sortedPlans[sortedPlans.length - 1] || highPlanStats;

      const cityMap = new Map();
      subsRows.forEach(r => {
        const cur = cityMap.get(r.city) || { lost: 0, subs: 0, churned: 0 };
        cur.lost += r.lost_revenue;
        cur.subs += r.subscribers;
        cur.churned += r.churned;
        cityMap.set(r.city, cur);
      });
      const byLost = Array.from(cityMap.entries()).sort((a, b) => b[1].lost - a[1].lost);
      const byRate = Array.from(cityMap.entries())
        .filter(([name]) => name !== "Unknown")
        .sort((a, b) => (b[1].subs ? b[1].churned / b[1].subs : 0) - (a[1].subs ? a[1].churned / a[1].subs : 0));

      const topCityEntry = byLost[0] || ["Bengaluru", { lost: 0, subs: 1, churned: 0 }];
      const highRateEntry = byRate[0] || topCityEntry;

      document.getElementById("rec1Body").innerHTML = t("rec1Body", {
        zeroRate: calcBucket("0"),
        threeRate: calcBucket("3+")
      });
      document.getElementById("rec2Body").innerHTML = t("rec2Body", {
        newRate: calcCohort("1-3m (New)"),
        loyalRate: calcCohort("13-24m (Loyal)")
      });
      document.getElementById("rec3Body").innerHTML = t("rec3Body", {
        highPlan: escapeHtml(displayPlan(highPlanStats.name)),
        lowPlan: escapeHtml(displayPlan(lowPlanStats.name)),
        highRate: highPlanStats.rate,
        highLost: highPlanStats.lost,
        lowRate: lowPlanStats.rate
      });
      document.getElementById("rec4Body").innerHTML = t("rec4Body", {
        topCity: escapeHtml(displayCity(topCityEntry[0])),
        topCityLost: formatINRCompact(topCityEntry[1].lost),
        topCityRate: topCityEntry[1].subs > 0 ? ((topCityEntry[1].churned / topCityEntry[1].subs) * 100).toFixed(1) : "0.0",
        highRateCity: escapeHtml(displayCity(highRateEntry[0])),
        highRateVal: highRateEntry[1].subs > 0 ? ((highRateEntry[1].churned / highRateEntry[1].subs) * 100).toFixed(1) : "0.0"
      });
    }

    function updateCharts(subsRows, riskRows) {
      const c = getThemeColors();

      // 1. Monthly Revenue Lost by City
      const cityMap = new Map();
      subsRows.forEach(r => {
        const cur = cityMap.get(r.city) || { lost: 0, subs: 0, churned: 0 };
        cur.lost += r.lost_revenue;
        cur.subs += r.subscribers;
        cur.churned += r.churned;
        cityMap.set(r.city, cur);
      });
      const cityEntries = Array.from(cityMap.entries()).sort((a, b) => b[1].lost - a[1].lost);

      const cityLabels = cityEntries.map(e => displayCity(e[0]));
      const cityValues = cityEntries.map(e => Number((e[1].lost / 1e5).toFixed(2)));
      const topCity = cityEntries[0];
      document.getElementById("cityLeakBadge").textContent = topCity
        ? `#1: ${displayCity(topCity[0])} (${formatINRCompact(topCity[1].lost)})`
        : t("noData");

      charts.city.data.labels = cityLabels;
      charts.city.data.datasets[0].label = t("chart1XAxis");
      charts.city.data.datasets[0].data = cityValues;
      charts.city.data.datasets[0].cityStats = cityEntries.map(e => e[1]);
      charts.city.options.scales.x.title.text = t("chart1XAxis");
      charts.city.update();

      // 2. Churn Rate by Late Deliveries / Friction
      const lateOrder = ["0", "1-2", "3+"];
      const lateMap = new Map(lateOrder.map(b => [b, { subs: 0, churned: 0 }]));
      subsRows.forEach(r => {
        const cur = lateMap.get(r.late_bucket);
        if (cur) {
          cur.subs += r.subscribers;
          cur.churned += r.churned;
        }
      });
      const lateRates = lateOrder.map(b => {
        const s = lateMap.get(b);
        return s.subs > 0 ? Number(((s.churned / s.subs) * 100).toFixed(2)) : 0;
      });
      const zeroRate = lateRates[0];
      const threePlusRate = lateRates[2];
      const multiplier = zeroRate > 0 ? (threePlusRate / zeroRate).toFixed(1) : null;
      document.getElementById("lateSpikeBadge").textContent = multiplier
        ? t("lateSpikeBadge", { mult: multiplier })
        : t("deliveryImpactBadge");

      charts.late.data.labels = t("lateLabels");
      charts.late.data.datasets[0].label = t("churnRatePct");
      charts.late.data.datasets[0].data = lateRates;
      charts.late.data.datasets[0].bucketStats = lateOrder.map(b => lateMap.get(b));
      charts.late.options.scales.y.title.text = t("churnRatePct");
      charts.late.update();

      // 3. Churn Rate by Plan Type & Tenure Cohort
      const cohorts = ["1-3m (New)", "4-12m (Mid)", "13-24m (Loyal)"];
      const activePlans = state.plan === "ALL" ? activeData.plans : [state.plan];
      const slotColors = [c.danger, c.warning, c.primary, c.secondary, c.success];

      charts.cohort.data.labels = t("cohortLabels");
      charts.cohort.options.scales.y.title.text = t("churnRatePct");
      charts.cohort.data.datasets = activePlans.map((plan, idx) => {
        const data = cohorts.map(cohort => {
          let subs = 0, churned = 0;
          subsRows.forEach(r => {
            if (r.plan_type === plan && r.tenure_cohort === cohort) {
              subs += r.subscribers;
              churned += r.churned;
            }
          });
          return subs > 0 ? Number(((churned / subs) * 100).toFixed(2)) : 0;
        });
        return {
          label: displayPlan(plan),
          data,
          backgroundColor: slotColors[idx % slotColors.length],
          borderRadius: 6
        };
      });
      charts.cohort.update();

      // 4. Active Customer Risk Tier Breakdown
      const tiers = ["High Risk", "Medium Risk", "Low Risk"];
      const tierMap = new Map(tiers.map(tier => [tier, { customers: 0, revenue: 0 }]));
      riskRows.forEach(r => {
        const cur = tierMap.get(r.risk_tier);
        if (cur) {
          cur.customers += r.customers;
          cur.revenue += r.revenue_at_risk;
        }
      });
      charts.risk.data.labels = tiers.map(tier => `${displayTier(tier)} (${tierMap.get(tier).customers.toLocaleString("en-IN")})`);
      charts.risk.data.datasets[0].data = tiers.map(tier => tierMap.get(tier).customers);
      charts.risk.data.datasets[0].tierStats = tiers.map(tier => ({ tier, ...tierMap.get(tier) }));
      charts.risk.update();
    }

    function updateWatchlistTable() {
      const filtered = getFilteredWatchlist();
      const limit = state.rowLimit === "ALL" ? filtered.length : Number(state.rowLimit);
      const visible = filtered.slice(0, limit);

      const tbody = document.getElementById("watchlistBody");
      tbody.innerHTML = "";

      if (visible.length === 0) {
        const tr = document.createElement("tr");
        tr.innerHTML = `<td colspan="7" style="text-align:center;color:var(--text-muted);padding:1.5rem;">${t("watchEmpty")}</td>`;
        tbody.appendChild(tr);
      } else {
        const frag = document.createDocumentFragment();
        visible.forEach(r => {
          const tr = document.createElement("tr");
          tr.innerHTML = `
            <td><strong>${escapeHtml(r.customer_id)}</strong></td>
            <td>${escapeHtml(displayCity(r.city))}</td>
            <td>${escapeHtml(displayPlan(r.plan_type))}</td>
            <td class="num">${r.late_deliveries_30d}</td>
            <td class="num">${r.support_tickets_30d}</td>
            <td class="num"><span class="score-pill">${r.risk_score}</span></td>
            <td class="num"><strong>${formatINRExact(r.monthly_revenue_inr)}</strong></td>
          `;
          frag.appendChild(tr);
        });
        tbody.appendChild(frag);
      }

      const totalHighRiskPool = activeData.totalHighRiskCount || filtered.length;
      const isCappedPool = totalHighRiskPool > activeData.highRiskWatchlist.length;
      document.getElementById("watchlistCountLabel").textContent = isCappedPool
        ? t("watchShowingCapped", {
            visible: visible.length.toLocaleString("en-IN"),
            total: filtered.length.toLocaleString("en-IN"),
            cap: activeData.highRiskWatchlist.length.toLocaleString("en-IN"),
            fullTotal: totalHighRiskPool.toLocaleString("en-IN")
          })
        : t("watchShowing", {
            visible: visible.length.toLocaleString("en-IN"),
            total: filtered.length.toLocaleString("en-IN")
          });
    }

    function initCharts() {
      const c = getThemeColors();
      const f = CHART_FONT_PX[state.textSize] || CHART_FONT_PX.normal;
      Chart.defaults.font.family = "'Plus Jakarta Sans', 'Noto Sans Devanagari', 'Noto Sans Kannada', 'Noto Sans Tamil', 'Noto Sans Telugu', 'Noto Sans Bengali', system-ui, sans-serif";
      Chart.defaults.font.size = f.tick;
      Chart.defaults.color = c.muted;

      charts.city = new Chart(document.getElementById("cityChart"), {
        type: "bar",
        data: {
          labels: [],
          datasets: [{
            label: t("chart1XAxis"),
            data: [],
            backgroundColor: c.danger,
            borderRadius: 5
          }]
        },
        options: {
          indexAxis: "y",
          responsive: true,
          maintainAspectRatio: false,
          plugins: {
            legend: { display: false },
            tooltip: {
              callbacks: {
                label: ctx => {
                  const stat = ctx.dataset.cityStats[ctx.dataIndex];
                  const churnPct = stat.subs > 0 ? ((stat.churned / stat.subs) * 100).toFixed(2) : "0.00";
                  return " " + t("chart1Tooltip", { exact: formatINRExact(stat.lost), pct: churnPct });
                }
              }
            }
          },
          scales: {
            x: {
              beginAtZero: true,
              title: { display: true, text: t("chart1XAxis") },
              grid: { color: c.grid }
            },
            y: {
              ticks: { autoSkip: false },
              grid: { display: false }
            }
          }
        }
      });

      charts.late = new Chart(document.getElementById("lateChart"), {
        type: "bar",
        data: {
          labels: t("lateLabels"),
          datasets: [{
            label: t("churnRatePct"),
            data: [],
            backgroundColor: [c.success, c.warning, c.danger],
            borderRadius: 8
          }]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: {
            legend: { display: false },
            tooltip: {
              callbacks: {
                label: ctx => {
                  const stat = ctx.dataset.bucketStats[ctx.dataIndex];
                  return " " + t("lateTooltip", {
                    pct: ctx.parsed.y,
                    churned: stat.churned,
                    subs: stat.subs
                  });
                }
              }
            }
          },
          scales: {
            y: {
              beginAtZero: true,
              max: 100,
              title: { display: true, text: t("churnRatePct") },
              grid: { color: c.grid }
            },
            x: { grid: { display: false } }
          }
        }
      });

      charts.cohort = new Chart(document.getElementById("cohortChart"), {
        type: "bar",
        data: { labels: [], datasets: [] },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: {
            legend: { position: "bottom" },
            tooltip: {
              callbacks: {
                label: ctx => " " + t("cohortTooltip", { plan: ctx.dataset.label, pct: ctx.parsed.y })
              }
            }
          },
          scales: {
            y: {
              beginAtZero: true,
              title: { display: true, text: t("churnRatePct") },
              grid: { color: c.grid }
            },
            x: { grid: { display: false } }
          }
        }
      });

      charts.risk = new Chart(document.getElementById("riskChart"), {
        type: "doughnut",
        data: {
          labels: [],
          datasets: [{
            data: [],
            backgroundColor: [c.danger, c.warning, c.success],
            borderWidth: 2,
            borderColor: c.surface
          }]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          cutout: "60%",
          plugins: {
            legend: { position: "right" },
            tooltip: {
              callbacks: {
                label: ctx => {
                  const stat = ctx.dataset.tierStats[ctx.dataIndex];
                  return " " + t("riskTooltip", {
                    tier: displayTier(stat.tier),
                    count: stat.customers.toLocaleString("en-IN"),
                    rev: formatINRCompact(stat.revenue)
                  });
                }
              }
            }
          }
        }
      });
    }

    function renderAll() {
      if (!activeData || state.view !== "dashboard") return;
      const subsRows = getFilteredSubsCube();
      const riskRows = getFilteredRiskCube();
      updateKPIsAndSimulator(subsRows, riskRows);
      updateCharts(subsRows, riskRows);
      updateWatchlistTable();
      updateRecommendations(subsRows);
    }
    /* =========================================================================
       Client-Side CSV Parsing, Auto-Cleaning & Risk Scoring Engine
       ========================================================================= */
    function parseCsvText(text) {
      const cleanText = text.replace(/^\uFEFF/, "");
      const rows = [];
      let currentRow = [];
      let currentField = "";
      let inQuotes = false;

      for (let i = 0; i < cleanText.length; i++) {
        const ch = cleanText[i];
        const next = cleanText[i + 1];

        if (inQuotes) {
          if (ch === '"' && next === '"') {
            currentField += '"';
            i++;
          } else if (ch === '"') {
            inQuotes = false;
          } else {
            currentField += ch;
          }
        } else {
          if (ch === '"') {
            inQuotes = true;
          } else if (ch === ",") {
            currentRow.push(currentField);
            currentField = "";
          } else if (ch === "\r" && next === "\n") {
            currentRow.push(currentField);
            rows.push(currentRow);
            currentRow = [];
            currentField = "";
            i++;
          } else if (ch === "\n" || ch === "\r") {
            currentRow.push(currentField);
            rows.push(currentRow);
            currentRow = [];
            currentField = "";
          } else {
            currentField += ch;
          }
        }
      }

      if (currentField.length > 0 || currentRow.length > 0) {
        currentRow.push(currentField);
        rows.push(currentRow);
      }

      return rows.filter(r => r.some(cell => cell.trim() !== ""));
    }

    function normalizeTitleCase(val) {
      return val
        .trim()
        .toLowerCase()
        .replace(/\b\w/g, ch => ch.toUpperCase());
    }

    function parseNumericCell(raw) {
      if (raw === undefined || raw === null) return null;
      const cleaned = String(raw).replace(/[₹,\s]/g, "").trim();
      if (!cleaned || /^(na|nan|null|none|-)$/i.test(cleaned)) return null;
      const num = Number(cleaned);
      return Number.isFinite(num) ? num : null;
    }

    function computeMedian(values) {
      if (!values.length) return 0;
      const sorted = [...values].sort((a, b) => a - b);
      const mid = Math.floor(sorted.length / 2);
      return sorted.length % 2 !== 0 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
    }

    function autoMatchCsvColumns(rawHeaders) {
      const normalized = rawHeaders.map(h => h.trim().toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_+|_+$/g, ""));
      const compact = normalized.map(h => h.replaceAll("_", ""));
      const used = new Set();
      const map = {};
      const allFields = [...REQUIRED_MAP_FIELDS, ...OPTIONAL_MAP_FIELDS];

      // Pass 1: exact normalized match
      allFields.forEach(field => {
        const fieldCompact = field.replaceAll("_", "");
        const idx = normalized.findIndex((h, i) => !used.has(i) && (h === field || compact[i] === fieldCompact));
        if (idx !== -1) {
          map[field] = String(idx);
          used.add(idx);
        }
      });

      // Pass 2: alias match
      allFields.forEach(field => {
        if (map[field] !== undefined) return;
        const aliases = FIELD_ALIASES[field] || [field];
        for (const alias of aliases) {
          const aliasCompact = alias.replaceAll("_", "");
          const idx = normalized.findIndex((h, i) =>
            !used.has(i) && (h === alias || compact[i] === aliasCompact || h.includes(alias) || compact[i].includes(aliasCompact))
          );
          if (idx !== -1) {
            map[field] = String(idx);
            used.add(idx);
            break;
          }
        }
      });

      // Default remaining fields
      REQUIRED_MAP_FIELDS.forEach(field => {
        if (map[field] === undefined) map[field] = "";
      });
      OPTIONAL_MAP_FIELDS.forEach(field => {
        if (map[field] === undefined) map[field] = "__DEFAULT_ZERO__";
      });

      return map;
    }

    function renderMapperControls() {
      if (!pendingUpload) return;
      const { filename, parsedRows, columnMap } = pendingUpload;
      const rawHeaders = parsedRows[0].map(h => h.trim());
      const dict = I18N[state.lang] || I18N.en;
      const fieldLabels = dict.mapFields || I18N.en.mapFields;

      document.getElementById("mapperFileInfo").textContent = t("mapperFileInfo", {
        filename,
        rows: (parsedRows.length - 1).toLocaleString("en-IN"),
        cols: rawHeaders.length
      });

      const buildFieldGrid = (containerId, fields, isOptional) => {
        const container = document.getElementById(containerId);
        container.innerHTML = "";
        fields.forEach(field => {
          const wrap = document.createElement("div");
          wrap.className = "mapper-field";

          const label = document.createElement("label");
          const selectId = `mapSelect_${field}`;
          label.setAttribute("for", selectId);
          label.textContent = (fieldLabels[field] || field) + (isOptional ? "" : " *");

          const select = document.createElement("select");
          select.id = selectId;
          select.setAttribute("data-map-field", field);

          const defaultOpt = document.createElement("option");
          if (isOptional) {
            defaultOpt.value = "__DEFAULT_ZERO__";
            defaultOpt.textContent = t("mapperDefaultZero");
          } else {
            defaultOpt.value = "";
            defaultOpt.textContent = t("mapperSelectPlaceholder");
          }
          select.appendChild(defaultOpt);

          rawHeaders.forEach((hdr, idx) => {
            const opt = document.createElement("option");
            opt.value = String(idx);
            opt.textContent = hdr || `Column ${idx + 1}`;
            select.appendChild(opt);
          });

          select.value = columnMap[field] !== undefined ? columnMap[field] : (isOptional ? "__DEFAULT_ZERO__" : "");
          select.addEventListener("change", () => {
            pendingUpload.columnMap[field] = select.value;
            select.classList.remove("unmapped-error");
          });

          wrap.appendChild(label);
          wrap.appendChild(select);
          container.appendChild(wrap);
        });
      };

      buildFieldGrid("mapperRequiredGrid", REQUIRED_MAP_FIELDS, false);
      buildFieldGrid("mapperOptionalGrid", OPTIONAL_MAP_FIELDS, true);

      // Live 3-row preview
      const thead = document.getElementById("mapperPreviewHead");
      const tbody = document.getElementById("mapperPreviewBody");
      thead.innerHTML = `<tr>${rawHeaders.map(h => `<th>${escapeHtml(h || "-")}</th>`).join("")}</tr>`;
      tbody.innerHTML = "";
      parsedRows.slice(1, 4).forEach(row => {
        const tr = document.createElement("tr");
        tr.innerHTML = rawHeaders.map((_, idx) => `<td>${escapeHtml(row[idx] ?? "")}</td>`).join("");
        tbody.appendChild(tr);
      });
    }
    function renderSqlModalList() {
      const container = document.getElementById("sqlListContainer");
      const dict = I18N[state.lang] || I18N.en;
      const descs = dict.sqlDescriptions || I18N.en.sqlDescriptions;
      container.innerHTML = "";

      SQL_QUERIES.forEach((q, idx) => {
        const item = document.createElement("div");
        item.className = "sql-item";

        const head = document.createElement("div");
        head.className = "sql-item-head";

        const meta = document.createElement("div");
        const title = document.createElement("div");
        title.className = "sql-item-title";
        title.textContent = q.title;
        const desc = document.createElement("div");
        desc.className = "sql-item-desc";
        desc.textContent = descs[idx] || q.title;
        meta.appendChild(title);
        meta.appendChild(desc);

        const copyBtn = document.createElement("button");
        copyBtn.type = "button";
        copyBtn.className = "btn-outline";
        copyBtn.textContent = t("copySqlBtn");
        copyBtn.addEventListener("click", () => {
          const onSuccess = () => {
            copyBtn.textContent = t("copiedSqlBtn");
            setTimeout(() => { copyBtn.textContent = t("copySqlBtn"); }, 1500);
          };
          if (navigator.clipboard && navigator.clipboard.writeText) {
            navigator.clipboard.writeText(q.sql).then(onSuccess).catch(() => {});
          } else {
            const ta = document.createElement("textarea");
            ta.value = q.sql;
            document.body.appendChild(ta);
            ta.select();
            try { document.execCommand("copy"); onSuccess(); } catch (_) {}
            document.body.removeChild(ta);
          }
        });

        head.appendChild(meta);
        head.appendChild(copyBtn);

        const pre = document.createElement("pre");
        pre.className = "sql-code";
        pre.textContent = q.sql;

        item.appendChild(head);
        item.appendChild(pre);
        container.appendChild(item);
      });
    }

    function openSqlModal() {
      renderSqlModalList();
      document.getElementById("sqlModal").classList.remove("hidden");
      document.getElementById("sqlModalDoneBtn").focus();
    }

    function closeSqlModal() {
      document.getElementById("sqlModal").classList.add("hidden");
    }
    function openColumnMapper(filename, parsedRows) {
      const rawHeaders = parsedRows[0].map(h => h.trim());
      pendingUpload = {
        filename,
        parsedRows,
        columnMap: autoMatchCsvColumns(rawHeaders)
      };
      const errBox = document.getElementById("mapperErrorBox");
      errBox.textContent = "";
      errBox.classList.remove("visible");
      renderMapperControls();
      document.getElementById("mapperModal").classList.remove("hidden");
      document.getElementById("mapperAnalyzeBtn").focus();
    }

    function closeColumnMapper() {
      pendingUpload = null;
      document.getElementById("mapperModal").classList.add("hidden");
      document.getElementById("csvFileInput").value = "";
    }

    function parseChurnValue(raw) {
      const val = String(raw ?? "").trim().toLowerCase();
      if (!val || /^(na|nan|null|none|-)$/i.test(val)) return null;
      if (["1", "true", "yes", "y", "churn", "churned", "exited", "cancelled", "canceled", "left"].includes(val)) return 1;
      if (["0", "false", "no", "n", "active", "retained", "stayed"].includes(val)) return 0;
      const num = parseNumericCell(val);
      return num !== null ? (num >= 1 ? 1 : 0) : null;
    }

    function processCustomCsv(filename, parsedRows, columnMap) {
      if (parsedRows.length < 2) {
        return { errorKey: "uploadEmptyErr" };
      }

      const getIdx = field => {
        const mapped = columnMap[field];
        if (mapped === "__DEFAULT_ZERO__" || mapped === "" || mapped === undefined) return null;
        return Number(mapped);
      };

      const idxCustomerId = getIdx("customer_id");
      const idxCity = getIdx("city");
      const idxPlan = getIdx("plan_type");
      const idxTenure = getIdx("tenure_months");
      const idxRevenue = getIdx("monthly_revenue_inr");
      const idxChurned = getIdx("is_churned");
      const idxLate = getIdx("late_deliveries_30d");
      const idxTickets = getIdx("support_tickets_30d");
      const idxDays = getIdx("days_since_last_order");

      const seenIds = new Set();
      let dupsRemoved = 0;
      let missingImputed = 0;
      const dedupedRecords = [];

      for (let r = 1; r < parsedRows.length; r++) {
        const row = parsedRows[r];
        const rawId = idxCustomerId !== null ? (row[idxCustomerId] || "").trim() : "";
        const customerId = rawId || `ROW-${r}`;
        if (!rawId) missingImputed++;

        if (seenIds.has(customerId)) {
          dupsRemoved++;
          continue;
        }
        seenIds.add(customerId);

        const rawCity = idxCity !== null ? (row[idxCity] || "").trim() : "";
        let city = "Unknown";
        if (!rawCity || /^(na|nan|null|none)$/i.test(rawCity)) {
          missingImputed++;
        } else {
          city = normalizeTitleCase(rawCity);
        }

        const rawPlan = idxPlan !== null ? (row[idxPlan] || "").trim() : "";
        let planType = rawPlan;
        if (!rawPlan || /^(na|nan|null|none)$/i.test(rawPlan)) {
          planType = "Monthly ₹199";
          missingImputed++;
        }

        const isChurned = idxChurned !== null ? parseChurnValue(row[idxChurned]) : 0;

        dedupedRecords.push({
          customer_id: customerId,
          city,
          plan_type: planType,
          tenure_months: idxTenure !== null ? parseNumericCell(row[idxTenure]) : 0,
          late_deliveries_30d: idxLate !== null ? parseNumericCell(row[idxLate]) : 0,
          support_tickets_30d: idxTickets !== null ? parseNumericCell(row[idxTickets]) : 0,
          days_since_last_order: idxDays !== null ? parseNumericCell(row[idxDays]) : 0,
          monthly_revenue_inr: idxRevenue !== null ? parseNumericCell(row[idxRevenue]) : 0,
          is_churned: isChurned
        });
      }

      if (dedupedRecords.length === 0) {
        return { errorKey: "uploadEmptyErr" };
      }

      const mappedNumericFields = [
        { field: "tenure_months", active: idxTenure !== null },
        { field: "late_deliveries_30d", active: idxLate !== null },
        { field: "support_tickets_30d", active: idxTickets !== null },
        { field: "days_since_last_order", active: idxDays !== null },
        { field: "monthly_revenue_inr", active: idxRevenue !== null }
      ];
      mappedNumericFields.forEach(({ field, active }) => {
        if (!active) return;
        const validVals = dedupedRecords.map(d => d[field]).filter(v => v !== null);
        const median = Number(computeMedian(validVals).toFixed(2));
        dedupedRecords.forEach(d => {
          if (d[field] === null) {
            d[field] = median;
            missingImputed++;
          }
        });
      });

      dedupedRecords.forEach(d => {
        if (d.is_churned === null) {
          d.is_churned = 0;
          missingImputed++;
        }
        d.tenure_months = Math.max(1, Math.round(d.tenure_months));
        d.late_deliveries_30d = Math.max(0, Math.round(d.late_deliveries_30d));
        d.support_tickets_30d = Math.max(0, Math.round(d.support_tickets_30d));
        d.days_since_last_order = Math.max(0, Math.round(d.days_since_last_order));
        d.monthly_revenue_inr = Math.max(0, Number(d.monthly_revenue_inr.toFixed(2)));
      });

      const subsCubeMap = new Map();
      const riskCubeMap = new Map();
      const highRiskWatchlist = [];
      const citySet = new Set();
      const planSet = new Set();

      dedupedRecords.forEach(d => {
        citySet.add(d.city);
        planSet.add(d.plan_type);

        const lateBucket = d.late_deliveries_30d === 0 ? "0" : (d.late_deliveries_30d <= 2 ? "1-2" : "3+");
        const tenureCohort = d.tenure_months <= 3 ? "1-3m (New)" : (d.tenure_months <= 12 ? "4-12m (Mid)" : "13-24m (Loyal)");
        const subKey = `${d.city}||${d.plan_type}||${lateBucket}||${tenureCohort}`;

        const curSub = subsCubeMap.get(subKey) || {
          city: d.city,
          plan_type: d.plan_type,
          late_bucket: lateBucket,
          tenure_cohort: tenureCohort,
          subscribers: 0,
          churned: 0,
          total_revenue: 0,
          lost_revenue: 0
        };
        curSub.subscribers += 1;
        curSub.churned += d.is_churned;
        curSub.total_revenue += d.monthly_revenue_inr;
        if (d.is_churned === 1) curSub.lost_revenue += d.monthly_revenue_inr;
        subsCubeMap.set(subKey, curSub);

        if (d.is_churned === 0) {
          const latePts = d.late_deliveries_30d >= 3 ? 30 : (d.late_deliveries_30d === 2 ? 20 : (d.late_deliveries_30d === 1 ? 10 : 0));
          const ticketPts = d.support_tickets_30d >= 2 ? 25 : (d.support_tickets_30d === 1 ? 12 : 0);
          const inactPts = d.days_since_last_order >= 21 ? 30 : (d.days_since_last_order >= 14 ? 20 : (d.days_since_last_order >= 7 ? 10 : 0));
          const planLower = d.plan_type.toLowerCase();
          const planPts = (planLower.includes("monthly") || planLower.includes("mobile") || planLower.includes("month-to-month"))
            ? 15
            : ((planLower.includes("quarterly") || planLower.includes("super") || planLower.includes("one year")) ? 8 : 0);

          const riskScore = latePts + ticketPts + inactPts + planPts;
          const riskTier = riskScore >= 60 ? "High Risk" : (riskScore >= 30 ? "Medium Risk" : "Low Risk");

          const riskKey = `${d.city}||${d.plan_type}||${riskTier}`;
          const curRisk = riskCubeMap.get(riskKey) || {
            city: d.city,
            plan_type: d.plan_type,
            risk_tier: riskTier,
            customers: 0,
            revenue_at_risk: 0
          };
          curRisk.customers += 1;
          curRisk.revenue_at_risk += d.monthly_revenue_inr;
          riskCubeMap.set(riskKey, curRisk);

          if (riskTier === "High Risk") {
            highRiskWatchlist.push({
              customer_id: d.customer_id,
              city: d.city,
              plan_type: d.plan_type,
              late_deliveries_30d: d.late_deliveries_30d,
              support_tickets_30d: d.support_tickets_30d,
              days_since_last_order: d.days_since_last_order,
              risk_score: riskScore,
              monthly_revenue_inr: d.monthly_revenue_inr
            });
          }
        }
      });

      const knownPlans = ["Monthly ₹199", "Quarterly ₹499", "Annual ₹1499", "Mobile ₹149", "Super ₹499", "Premium ₹1499", "Monthly ₹999", "Quarterly ₹2499", "Annual ₹7999"];
      const orderedPlans = [
        ...knownPlans.filter(p => planSet.has(p)),
        ...Array.from(planSet).filter(p => !knownPlans.includes(p)).sort()
      ];

      const subsCube = Array.from(subsCubeMap.values()).map(r => ({
        ...r,
        total_revenue: Number(r.total_revenue.toFixed(2)),
        lost_revenue: Number(r.lost_revenue.toFixed(2))
      }));
      const riskCube = Array.from(riskCubeMap.values()).map(r => ({
        ...r,
        revenue_at_risk: Number(r.revenue_at_risk.toFixed(2))
      }));

      highRiskWatchlist.sort((a, b) => (b.risk_score - a.risk_score) || (b.monthly_revenue_inr - a.monthly_revenue_inr));
      const totalHighRiskCount = highRiskWatchlist.length;

      return {
        data: {
          totalUniqueRows: dedupedRecords.length,
          totalHighRiskCount,
          cities: Array.from(citySet).sort(),
          plans: orderedPlans,
          subsCube,
          riskCube,
          highRiskWatchlist: highRiskWatchlist.slice(0, WATCHLIST_CAP)
        },
        meta: {
          filename,
          cleanRows: dedupedRecords.length,
          dupsRemoved,
          missingImputed
        }
      };
    }
    function finalizeCustomUpload(filename, parsedRows, columnMap) {
      const result = processCustomCsv(filename, parsedRows, columnMap);
      if (result.errorKey) {
        state.uploadError = { key: result.errorKey, vars: result.errorVars };
        updateWelcomeErrorBox();
        return;
      }
      state.uploadError = null;
      state.datasetSource = "custom";
      state.demoId = null;
      state.customMeta = result.meta;
      activeData = result.data;
      state.city = "ALL";
      state.plan = "ALL";
      state.search = "";
      document.getElementById("watchlistSearch").value = "";
      updateWelcomeErrorBox();
      closeColumnMapper();
      showDashboardStage();
    }

    function handleCsvFile(file) {
      if (!file) return;
      const reader = new FileReader();
      reader.onload = () => {
        try {
          const parsedRows = parseCsvText(String(reader.result || ""));
          if (parsedRows.length < 2) {
            state.uploadError = { key: "uploadEmptyErr" };
            updateWelcomeErrorBox();
            return;
          }

          const lowerHeaders = parsedRows[0].map(h => h.trim().toLowerCase());
          const hasAllStandard = STANDARD_CSV_COLUMNS.every(col => lowerHeaders.includes(col));

          if (hasAllStandard) {
            const exactMap = {};
            STANDARD_CSV_COLUMNS.forEach(col => {
              exactMap[col] = String(lowerHeaders.indexOf(col));
            });
            finalizeCustomUpload(file.name, parsedRows, exactMap);
          } else {
            state.uploadError = null;
            updateWelcomeErrorBox();
            openColumnMapper(file.name, parsedRows);
          }
        } catch (_) {
          state.uploadError = { key: "uploadReadErr" };
          updateWelcomeErrorBox();
        }
      };
      reader.onerror = () => {
        state.uploadError = { key: "uploadReadErr" };
        updateWelcomeErrorBox();
      };
      reader.readAsText(file, "utf-8");
    }
    function downloadTemplateCsv() {
      const sampleCsv = [
        "customer_id,city,plan_type,signup_date,tenure_months,monthly_orders,avg_order_value_inr,late_deliveries_30d,support_tickets_30d,days_since_last_order,monthly_revenue_inr,is_churned",
        "QC-900001,Bengaluru,Monthly ₹199,2026-09-01,3,8,585.00,3,2,22,4879.00,0",
        "QC-900002,Mumbai,Quarterly ₹499,2025-11-15,12,11,610.50,0,0,5,6881.83,0",
        "QC-900003,hyderabad,Monthly ₹199,2026-06-10,6,5,540.00,4,2,31,2899.00,1",
        "QC-900004,Jaipur,Annual ₹1499,2025-05-01,19,12,465.25,1,0,9,5707.92,0",
        "QC-900005,Delhi,Monthly ₹199,2026-08-20,4,7,,2,1,18,3990.00,0"
      ].join("\n");

      const blob = new Blob(["\uFEFF" + sampleCsv], { type: "text/csv;charset=utf-8;" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "churn_template_5rows.csv";
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
    }

    function downloadHighRiskCsv() {
      const rows = getFilteredWatchlist();
      const headers = [
        "customer_id",
        "city",
        "plan_type",
        "late_deliveries_30d",
        "support_tickets_30d",
        "days_since_last_order",
        "risk_score",
        "monthly_revenue_inr"
      ];
      const csvLines = [headers.join(",")];
      rows.forEach(r => {
        const line = headers.map(h => {
          const val = String(r[h]);
          return val.includes(",") ? `"${val}"` : val;
        }).join(",");
        csvLines.push(line);
      });

      const blob = new Blob(["\uFEFF" + csvLines.join("\n")], { type: "text/csv;charset=utf-8;" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "high_risk_active_customers.csv";
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
    }
    function bindEvents() {
      // Stage 1 & 2: Auth Modal triggers
      document.querySelectorAll("[data-open-auth]").forEach(btn => {
        btn.addEventListener("click", openAuthModal);
      });
      document.getElementById("authCloseBtn").addEventListener("click", closeAuthModal);
      document.getElementById("authModal").addEventListener("click", e => {
        if (e.target.id === "authModal") closeAuthModal();
      });
      document.getElementById("authEnterBtn").addEventListener("click", () => {
        const enteredName = document.getElementById("authNameInput").value.trim();
        const role = document.getElementById("authRoleSelect").value;
        enterWorkspace({
          name: enteredName || "Guest Analyst",
          role: role || "Data Analyst",
          isGuest: !enteredName
        });
      });
      document.getElementById("authGuestBtn").addEventListener("click", () => {
        enterWorkspace({
          name: "Guest Reviewer",
          role: "Recruiter / Reviewer",
          isGuest: true
        });
      });

      // SQL Modal triggers (shared across Landing & Workspace)
      document.querySelectorAll("[data-open-sql]").forEach(btn => {
        btn.addEventListener("click", () => {
          closeMobileSidebar();
          openSqlModal();
        });
      });
      document.getElementById("sqlModalBtn").addEventListener("click", openSqlModal);
      document.getElementById("sqlModalCloseBtn").addEventListener("click", closeSqlModal);
      document.getElementById("sqlModalDoneBtn").addEventListener("click", closeSqlModal);
      document.getElementById("sqlModal").addEventListener("click", e => {
        if (e.target.id === "sqlModal") closeSqlModal();
      });

      // Stage 3: Sidebar navigation & mobile drawer
      document.getElementById("wsProfileBtn").addEventListener("click", () => {
        closeMobileSidebar();
        openAuthModal();
      });
      document.getElementById("wsMenuBtn").addEventListener("click", () => {
        document.getElementById("wsSidebar").classList.toggle("open");
        document.getElementById("wsMobileBackdrop").classList.toggle("open");
      });
      document.getElementById("wsMobileBackdrop").addEventListener("click", closeMobileSidebar);
      document.getElementById("wsSignOutBtn").addEventListener("click", signOutToLanding);
      document.getElementById("wsBrandLink").addEventListener("click", e => {
        e.preventDefault();
        showDataHubStage();
      });

      document.querySelectorAll(".ws-nav-item[data-nav]").forEach(btn => {
        btn.addEventListener("click", () => {
          const target = btn.getAttribute("data-nav");
          closeMobileSidebar();
          if (target === "dataHub") {
            showDataHubStage();
            return;
          }
          if (!activeData) return;
          if (state.wsView !== "dashboard") {
            showDashboardStage();
          }
          setActiveSidebarNav(target);
          const sec = document.getElementById(target);
          if (sec) sec.scrollIntoView({ behavior: "smooth", block: "start" });
        });
      });

      // Data Hub: Upload CSV / Dropzone / Demo buttons
      const fileInput = document.getElementById("csvFileInput");
      document.getElementById("uploadCsvBtn").addEventListener("click", () => fileInput.click());
      fileInput.addEventListener("change", e => {
        if (e.target.files && e.target.files[0]) handleCsvFile(e.target.files[0]);
      });

      const dropZone = document.getElementById("welcomeDropZone");
      dropZone.addEventListener("dragover", e => { e.preventDefault(); dropZone.classList.add("drag-over"); });
      dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag-over"));
      dropZone.addEventListener("drop", e => {
        e.preventDefault();
        dropZone.classList.remove("drag-over");
        if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]) {
          handleCsvFile(e.dataTransfer.files[0]);
        }
      });

      document.getElementById("downloadTemplateBtn").addEventListener("click", downloadTemplateCsv);
      document.querySelectorAll(".demo-load-btn").forEach(btn => {
        btn.addEventListener("click", () => loadDemoDataset(btn.getAttribute("data-demo")));
      });

      // Smart CSV Column Mapper Modal
      document.getElementById("mapperCloseBtn").addEventListener("click", closeColumnMapper);
      document.getElementById("mapperCancelBtn").addEventListener("click", closeColumnMapper);
      document.getElementById("mapperModal").addEventListener("click", e => {
        if (e.target.id === "mapperModal") closeColumnMapper();
      });
      document.getElementById("mapperAnalyzeBtn").addEventListener("click", () => {
        if (!pendingUpload) return;
        let hasMissing = false;
        REQUIRED_MAP_FIELDS.forEach(field => {
          const sel = document.getElementById(`mapSelect_${field}`);
          if (!pendingUpload.columnMap[field]) {
            hasMissing = true;
            if (sel) sel.classList.add("unmapped-error");
          } else if (sel) {
            sel.classList.remove("unmapped-error");
          }
        });
        const errBox = document.getElementById("mapperErrorBox");
        if (hasMissing) {
          errBox.textContent = t("mapperMissingRequiredErr");
          errBox.classList.add("visible");
          return;
        }
        errBox.textContent = "";
        errBox.classList.remove("visible");
        finalizeCustomUpload(pendingUpload.filename, pendingUpload.parsedRows, pendingUpload.columnMap);
      });

      // Dashboard Toolbar & Filters
      document.getElementById("printReportBtn").addEventListener("click", () => window.print());
      document.getElementById("wsPrintBtn").addEventListener("click", () => {
        closeMobileSidebar();
        if (activeData && state.wsView !== "dashboard") showDashboardStage();
        window.print();
      });
      document.getElementById("switchDatasetBtn").addEventListener("click", showDataHubStage);

      document.getElementById("cityFilter").addEventListener("change", e => {
        state.city = e.target.value;
        renderAll();
      });
      document.getElementById("planFilter").addEventListener("change", e => {
        state.plan = e.target.value;
        renderAll();
      });
      document.getElementById("resetFiltersBtn").addEventListener("click", () => {
        state.city = "ALL";
        state.plan = "ALL";
        state.search = "";
        document.getElementById("cityFilter").value = "ALL";
        document.getElementById("planFilter").value = "ALL";
        document.getElementById("watchlistSearch").value = "";
        renderAll();
      });
      document.getElementById("saveSlider").addEventListener("input", e => {
        state.savePct = Number(e.target.value);
        if (activeData && state.view === "dashboard") {
          updateKPIsAndSimulator(getFilteredSubsCube(), getFilteredRiskCube());
        }
      });
      document.getElementById("watchlistSearch").addEventListener("input", e => {
        state.search = e.target.value;
        updateWatchlistTable();
      });
      document.getElementById("rowLimitSelect").addEventListener("change", e => {
        state.rowLimit = e.target.value;
        updateWatchlistTable();
      });
      document.getElementById("downloadCsvBtn").addEventListener("click", downloadHighRiskCsv);

      // Synchronized Global Controls (Landing Navbar + Workspace Top Bar)
      document.querySelectorAll("[data-a11y-btn]").forEach(btn => {
        btn.addEventListener("click", () => applyTextSize(btn.getAttribute("data-a11y-btn")));
      });
      document.querySelectorAll("[data-lang-select]").forEach(sel => {
        sel.addEventListener("change", e => {
          const lang = e.target.value;
          if (I18N[lang]) {
            state.lang = lang;
            safeSetStorage("dashboard_lang", lang);
            applyLanguageStaticUI();
            renderAll();
          }
        });
      });
      document.querySelectorAll("[data-theme-toggle]").forEach(btn => {
        btn.addEventListener("click", () => {
          applyTheme(state.theme === "dark" ? "light" : "dark");
          renderAll();
        });
      });

      // Global Escape closes active modals
      document.addEventListener("keydown", e => {
        if (e.key === "Escape") {
          if (pendingUpload) closeColumnMapper();
          if (!document.getElementById("sqlModal").classList.contains("hidden")) closeSqlModal();
          if (!document.getElementById("authModal").classList.contains("hidden")) closeAuthModal();
          closeMobileSidebar();
        }
      });

      // Sortable Watchlist Headers
      document.querySelectorAll("thead th[data-sort]").forEach(th => {
        const handleSort = () => {
          const key = th.getAttribute("data-sort");
          if (state.sortKey === key) {
            state.sortDir = state.sortDir === "asc" ? "desc" : "asc";
          } else {
            state.sortKey = key;
            state.sortDir = (key === "customer_id" || key === "city" || key === "plan_type") ? "asc" : "desc";
          }
          updateWatchlistTable();
        };
        th.addEventListener("click", handleSort);
        th.addEventListener("keydown", e => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            handleSort();
          }
        });
      });
    }

    function initApp() {
      const savedLang = safeGetStorage("dashboard_lang");
      if (savedLang && I18N[savedLang]) state.lang = savedLang;

      const savedTheme = safeGetStorage("dashboard_theme");
      if (savedTheme === "dark" || savedTheme === "light") state.theme = savedTheme;

      const savedSize = safeGetStorage("dashboard_text_size");
      if (savedSize && FONT_SCALE_PX[savedSize]) state.textSize = savedSize;

      applyLanguageStaticUI();
      applyTheme(state.theme);
      applyTextSize(state.textSize);
      bindEvents();

      // Restore persisted local workspace session if present
      const savedSession = safeGetStorage(SESSION_KEY);
      if (savedSession) {
        try {
          const parsed = JSON.parse(savedSession);
          if (parsed && parsed.name) {
            enterWorkspace(parsed);
          }
        } catch (_) {
          safeRemoveStorage(SESSION_KEY);
        }
      }
    }

    initApp();
  </script>
</body>
</html>
"""

def load_sql_queries(project_root: Path) -> list[dict]:
    """Read the 6 named SQLite queries from sql/churn_analysis.sql."""
    sql_path = project_root / "sql" / "churn_analysis.sql"
    sql_text = sql_path.read_text(encoding="utf-8")
    pattern = re.compile(r"^--\s*\[([a-zA-Z0-9_]+)\]\s*$", re.MULTILINE)
    matches = list(pattern.finditer(sql_text))
    titles = {
        "query_1_executive_kpis": "Query 1: Executive KPIs",
        "query_2_city_leakage": "Query 2: City-Level Revenue Leakage (RANK() OVER)",
        "query_3_plan_type_breakdown": "Query 3: Plan Type Breakdown",
        "query_4_operational_friction": "Query 4: Operational Friction (CASE WHEN)",
        "query_5_tenure_cohorts": "Query 5: Tenure Cohort Analysis",
        "query_6_active_risk_scoring": "Query 6: Active Customer Risk Scoring (CTEs)",
    }
    queries = []
    for i, m in enumerate(matches):
        key = m.group(1)
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(sql_text)
        block = sql_text[start:end].strip()
        queries.append({"id": key, "title": titles.get(key, key), "sql": block})
    return queries


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    demos_payload = build_all_demos(project_root)
    sql_queries = load_sql_queries(project_root)

    payload_json = json.dumps(demos_payload, ensure_ascii=False)
    sql_json = json.dumps(sql_queries, ensure_ascii=False)
    html_output = (
        HTML_TEMPLATE
        .replace("__DEMO_DATASETS_JSON__", payload_json)
        .replace("__SQL_QUERIES_JSON__", sql_json)
    )

    output_path = project_root / "index.html"
    output_path.write_text(html_output, encoding="utf-8")

    print(f"Generated two-stage SaaS dashboard at {output_path} ({output_path.stat().st_size:,} bytes)")
    for key, demo in demos_payload.items():
        print(
            f"  - {key}: {demo['totalUniqueRows']:,} rows, "
            f"{len(demo['cities'])} cities, "
            f"{len(demo['highRiskWatchlist']):,} high-risk active accounts"
        )


if __name__ == "__main__":
    main()
