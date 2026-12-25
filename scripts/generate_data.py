"""Generate a realistic synthetic dataset for an Indian quick-commerce subscription service.

Outputs a 25,000-row messy CSV file at `data/raw_subscriptions.csv` across 12 Indian
Tier-1 and Tier-2 quick-commerce hubs with intentional data quality issues (missing
values, duplicate customer IDs, inconsistent city casing) and realistic churn behavior
driven by delivery delays, support tickets, and inactivity.
"""

from pathlib import Path
import numpy as np
import pandas as pd

SEED = 42
TOTAL_ROWS = 25000
DUPLICATE_RATE = 0.02  # 2% duplicate customer_id rows -> 500 duplicate rows
MISSING_RATE = 0.03    # ~3% missing values in avg_order_value_inr and city
REFERENCE_DATE = pd.Timestamp("2026-12-01")

CITIES = [
    # Tier-1 Hubs
    "Bengaluru",
    "Mumbai",
    "Delhi",
    "Hyderabad",
    "Chennai",
    "Kolkata",
    "Gurugram",
    "Noida",
    "Pune",
    "Ahmedabad",
    # High-Growth Tier-2 Hubs
    "Jaipur",
    "Lucknow",
]
CITY_WEIGHTS = [0.17, 0.16, 0.13, 0.10, 0.07, 0.05, 0.08, 0.07, 0.08, 0.04, 0.03, 0.02]

CITY_AOV_SHIFT = {
    "Mumbai": 75.0,
    "Bengaluru": 75.0,
    "Gurugram": 70.0,
    "Delhi": 40.0,
    "Hyderabad": 40.0,
    "Pune": 30.0,
    "Chennai": 25.0,
    "Noida": 10.0,
    "Kolkata": 0.0,
    "Ahmedabad": 0.0,
    "Jaipur": -55.0,
    "Lucknow": -65.0,
}

PLANS = ["Monthly ₹199", "Quarterly ₹499", "Annual ₹1499"]
PLAN_WEIGHTS = [0.55, 0.28, 0.17]
PLAN_MONTHLY_FEE = {
    "Monthly ₹199": 199.0,
    "Quarterly ₹499": round(499.0 / 3, 2),
    "Annual ₹1499": round(1499.0 / 12, 2),
}


def generate_unique_customers(n_unique: int, rng: np.random.Generator) -> pd.DataFrame:
    """Create n_unique synthetic subscriber records with realistic churn dynamics."""
    customer_ids = [f"QC-{100001 + i}" for i in range(n_unique)]
    cities = rng.choice(CITIES, size=n_unique, p=CITY_WEIGHTS)
    plan_types = rng.choice(PLANS, size=n_unique, p=PLAN_WEIGHTS)

    # Annual and quarterly subscribers tend to stay enrolled longer on average
    base_tenure = rng.integers(1, 19, size=n_unique)
    plan_tenure_boost = np.where(
        plan_types == "Annual ₹1499",
        rng.integers(3, 12, size=n_unique),
        np.where(plan_types == "Quarterly ₹499", rng.integers(1, 6, size=n_unique), 0),
    )
    tenure_months = np.clip(base_tenure + plan_tenure_boost, 1, 24)

    # Derive signup_date consistently from tenure_months with slight day jitter
    day_offsets = tenure_months * 30 + rng.integers(-10, 11, size=n_unique)
    day_offsets = np.clip(day_offsets, 15, 750)
    signup_dates = [(REFERENCE_DATE - pd.Timedelta(days=int(d))).strftime("%Y-%m-%d") for d in day_offsets]

    # Operational friction & engagement signals
    # Some customers experience delivery issues (e.g., 0 to 6 late deliveries in last 30d)
    late_deliveries_30d = rng.choice(
        [0, 1, 2, 3, 4, 5, 6],
        size=n_unique,
        p=[0.42, 0.25, 0.14, 0.09, 0.05, 0.03, 0.02],
    )

    # Support tickets correlate with late deliveries plus random baseline inquiries
    ticket_rate = 0.15 + 0.45 * late_deliveries_30d
    support_tickets_30d = np.clip(rng.poisson(lam=ticket_rate), 0, 6)

    # Inactivity tends to be higher for dissatisfied customers
    base_inactivity = rng.exponential(scale=7.5, size=n_unique)
    friction_inactivity = (
        late_deliveries_30d * rng.uniform(2.0, 5.0, size=n_unique)
        + support_tickets_30d * rng.uniform(1.5, 4.0, size=n_unique)
    )
    days_since_last_order = np.clip(
        np.round(base_inactivity + friction_inactivity).astype(int),
        0,
        65,
    )

    # Order frequency drops as days_since_last_order increases
    expected_orders = np.clip(11.0 - 0.14 * days_since_last_order, 1.0, 14.0)
    monthly_orders = np.clip(rng.poisson(lam=expected_orders), 0, 28)

    # Quick-commerce basket size in INR (Tier-1 metros vs. Tier-2 hubs)
    city_aov_shift = np.array([CITY_AOV_SHIFT[c] for c in cities])
    avg_order_value_inr = np.round(
        np.clip(rng.normal(loc=510.0 + city_aov_shift, scale=145.0), 199.0, 1650.0),
        2,
    )

    # Monthly revenue combines amortized subscription fee + monthly order value (GMV)
    monthly_sub_fee = np.array([PLAN_MONTHLY_FEE[p] for p in plan_types])
    monthly_revenue_inr = np.round(
        monthly_sub_fee + monthly_orders * avg_order_value_inr,
        2,
    )

    # Churn probability via logistic model:
    # Higher late deliveries, support tickets, and inactivity strongly raise churn odds.
    plan_churn_adj = np.where(
        plan_types == "Annual ₹1499",
        -0.75,
        np.where(plan_types == "Quarterly ₹499", -0.30, 0.25),
    )
    logit = (
        -3.15
        + 0.62 * late_deliveries_30d
        + 0.70 * support_tickets_30d
        + 0.085 * days_since_last_order
        - 0.04 * tenure_months
        + plan_churn_adj
    )
    churn_prob = 1.0 / (1.0 + np.exp(-logit))
    is_churned = (rng.random(n_unique) < churn_prob).astype(int)

    return pd.DataFrame(
        {
            "customer_id": customer_ids,
            "city": cities,
            "plan_type": plan_types,
            "signup_date": signup_dates,
            "tenure_months": tenure_months,
            "monthly_orders": monthly_orders,
            "avg_order_value_inr": avg_order_value_inr,
            "late_deliveries_30d": late_deliveries_30d,
            "support_tickets_30d": support_tickets_30d,
            "days_since_last_order": days_since_last_order,
            "monthly_revenue_inr": monthly_revenue_inr,
            "is_churned": is_churned,
        }
    )


def inject_messy_data(df: pd.DataFrame, n_duplicates: int, rng: np.random.Generator) -> pd.DataFrame:
    """Inject inconsistent city casing, missing values, and duplicate customer_id rows."""
    messy_df = df.copy()

    # 1. Inject inconsistent city casing into ~30% of rows (e.g., "noida", "NOIDA")
    casing_mask = rng.random(len(messy_df)) < 0.30
    casing_indices = messy_df.index[casing_mask]
    for idx in casing_indices:
        city_val = messy_df.at[idx, "city"]
        style = rng.choice(["lower", "upper"])
        messy_df.at[idx, "city"] = city_val.lower() if style == "lower" else city_val.upper()

    # 2. Inject ~3% missing values in `city` and `avg_order_value_inr` independently
    n_missing = int(round(len(messy_df) * MISSING_RATE))
    missing_city_idx = rng.choice(messy_df.index, size=n_missing, replace=False)
    missing_aov_idx = rng.choice(messy_df.index, size=n_missing, replace=False)
    messy_df.loc[missing_city_idx, "city"] = np.nan
    messy_df.loc[missing_aov_idx, "avg_order_value_inr"] = np.nan

    # 3. Duplicate ~2% of customer_id rows to reach exact TOTAL_ROWS
    dup_rows = messy_df.sample(n=n_duplicates, random_state=SEED)
    combined = pd.concat([messy_df, dup_rows], ignore_index=True)

    # Shuffle rows so duplicate records are realistically spread through the dataset
    combined = combined.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    return combined


def main() -> None:
    rng = np.random.default_rng(SEED)
    n_duplicates = int(round(TOTAL_ROWS * DUPLICATE_RATE))
    n_unique = TOTAL_ROWS - n_duplicates

    base_df = generate_unique_customers(n_unique=n_unique, rng=rng)
    raw_df = inject_messy_data(base_df, n_duplicates=n_duplicates, rng=rng)

    project_root = Path(__file__).resolve().parent.parent
    output_path = project_root / "data" / "raw_subscriptions.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    raw_df.to_csv(output_path, index=False, encoding="utf-8")

    print(f"Generated {len(raw_df):,} rows at {output_path}")
    print(f"Unique customer_ids: {raw_df['customer_id'].nunique():,}")
    print(f"Missing city values: {raw_df['city'].isna().sum():,}")
    print(f"Missing avg_order_value_inr values: {raw_df['avg_order_value_inr'].isna().sum():,}")
    print(f"Overall churn rate: {raw_df['is_churned'].mean():.2%}")


if __name__ == "__main__":
    main()
