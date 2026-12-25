"""Clean raw quick-commerce subscription data and load it into SQLite.

Reads `data/raw_subscriptions.csv`, prints a data quality report, standardizes city
casing, removes duplicate customer records, imputes missing values, exports
`data/clean_subscriptions.csv`, and loads the cleaned table `subscriptions` into
`data/churn.db`.
"""

from pathlib import Path
import sqlite3
import pandas as pd


def print_data_quality_report(df: pd.DataFrame) -> None:
    """Print missing value counts, duplicate counts, and city casing anomalies."""
    print("=" * 60)
    print("DATA QUALITY REPORT (RAW DATA)")
    print("=" * 60)
    print(f"Total rows: {len(df):,}")
    print(f"Total columns: {df.shape[1]}")

    exact_dups = int(df.duplicated().sum())
    id_dups = int(df.duplicated(subset=["customer_id"]).sum())
    print(f"Exact duplicate rows: {exact_dups:,}")
    print(f"Duplicate customer_id rows: {id_dups:,}")

    print("\nMissing values per column:")
    missing_counts = df.isna().sum()
    for col, count in missing_counts.items():
        pct = (count / len(df)) * 100
        print(f"  - {col}: {count:,} ({pct:.2f}%)")

    raw_cities = sorted(df["city"].dropna().unique().tolist())
    print(f"\nDistinct raw city values ({len(raw_cities)}): {raw_cities}")
    print("=" * 60)


def clean_subscriptions(df: pd.DataFrame) -> pd.DataFrame:
    """Deduplicate, standardize city names, and impute missing values."""
    cleaned = df.copy()

    # 1. Remove duplicate customer_id rows first so duplicates do not skew medians
    cleaned = cleaned.drop_duplicates(subset=["customer_id"], keep="first").reset_index(drop=True)

    # 2. Fill missing city with "Unknown" and normalize casing (e.g., "noida" -> "Noida")
    cleaned["city"] = (
        cleaned["city"]
        .fillna("Unknown")
        .astype(str)
        .str.strip()
        .str.title()
    )

    # 3. Fill missing values in all numeric columns using each column's median
    numeric_cols = cleaned.select_dtypes(include="number").columns
    for col in numeric_cols:
        if cleaned[col].isna().any():
            median_val = round(float(cleaned[col].median()), 2)
            cleaned[col] = cleaned[col].fillna(median_val)

    return cleaned


def load_to_sqlite(df: pd.DataFrame, db_path: Path, table_name: str = "subscriptions") -> int:
    """Write the cleaned DataFrame to SQLite and return the stored row count."""
    with sqlite3.connect(db_path) as conn:
        df.to_sql(table_name, conn, if_exists="replace", index=False)
        row_count = conn.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]
    return int(row_count)


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    raw_path = project_root / "data" / "raw_subscriptions.csv"
    clean_path = project_root / "data" / "clean_subscriptions.csv"
    db_path = project_root / "data" / "churn.db"

    raw_df = pd.read_csv(raw_path, encoding="utf-8")
    print_data_quality_report(raw_df)

    clean_df = clean_subscriptions(raw_df)
    clean_df.to_csv(clean_path, index=False, encoding="utf-8")

    sqlite_rows = load_to_sqlite(clean_df, db_path=db_path, table_name="subscriptions")

    print("\nCLEANING & LOAD SUMMARY")
    print("-" * 60)
    print(f"Cleaned rows saved to {clean_path}: {len(clean_df):,}")
    print(f"Remaining missing values: {int(clean_df.isna().sum().sum())}")
    print(f"Remaining duplicate customer_ids: {int(clean_df.duplicated(subset=['customer_id']).sum())}")
    print(f"Clean cities: {sorted(clean_df['city'].unique().tolist())}")
    print(f"Churn rate (cleaned): {clean_df['is_churned'].mean():.2%}")
    print(f"Loaded into SQLite ({db_path}) table 'subscriptions': {sqlite_rows:,} rows")
    print("-" * 60)


if __name__ == "__main__":
    main()
