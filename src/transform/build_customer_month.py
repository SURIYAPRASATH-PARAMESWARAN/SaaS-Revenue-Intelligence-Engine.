import pandas as pd
from pathlib import Path


def load_raw(data_dir: Path) -> dict[str, pd.DataFrame]:
    """Load raw Ravenstack CSVs."""
    tables = {
        "accounts": pd.read_csv(data_dir / "ravenstack_accounts.csv"),
        "subscriptions": pd.read_csv(data_dir / "ravenstack_subscriptions.csv"),
        "churn": pd.read_csv(data_dir / "ravenstack_churn_events.csv"),
        "usage": pd.read_csv(data_dir / "ravenstack_feature_usage.csv"),
        "tickets": pd.read_csv(data_dir / "ravenstack_support_tickets.csv"),
    }
    return tables


def parse_dates(tables: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Parse date columns safely."""
    tables["accounts"]["signup_date"] = pd.to_datetime(tables["accounts"]["signup_date"], errors="coerce")

    subs = tables["subscriptions"]
    subs["start_date"] = pd.to_datetime(subs["start_date"], errors="coerce")
    subs["end_date"] = pd.to_datetime(subs["end_date"], errors="coerce")
    tables["subscriptions"] = subs

    tables["churn"]["churn_date"] = pd.to_datetime(tables["churn"]["churn_date"], errors="coerce")
    tables["usage"]["usage_date"] = pd.to_datetime(tables["usage"]["usage_date"], errors="coerce")
    tables["tickets"]["submitted_at"] = pd.to_datetime(tables["tickets"]["submitted_at"], errors="coerce")
    tables["tickets"]["closed_at"] = pd.to_datetime(tables["tickets"]["closed_at"], errors="coerce")

    return tables


def build_customer_month(accounts: pd.DataFrame, subscriptions: pd.DataFrame) -> pd.DataFrame:
    """
    Build customer-month fact table:
    - One row per (account_id, month)
    - MRR allocated to months where subscription is active
    - cohort_month based on account signup_date
    - month_index = months since signup
    """
    # Monthly periods
    subscriptions = subscriptions.copy()
    subscriptions["start_month"] = subscriptions["start_date"].dt.to_period("M")
    subscriptions["end_month"] = subscriptions["end_date"].dt.to_period("M")

    # Full month range (based on data)
    all_months = pd.period_range(
        start=subscriptions["start_month"].min(),
        end=subscriptions["start_month"].max(),
        freq="M",
    )

    # Base grid: account x month
    account_ids = accounts["account_id"].unique()
    base = (
        pd.MultiIndex.from_product([account_ids, all_months], names=["account_id", "month"])
        .to_frame(index=False)
    )

    # Expand subscriptions into active months
    subs_expanded = subscriptions.copy()
    subs_expanded["end_month"] = subs_expanded["end_month"].fillna(all_months.max())

    active_rows = []
    for _, row in subs_expanded.iterrows():
        active_periods = pd.period_range(start=row["start_month"], end=row["end_month"], freq="M")
        for p in active_periods:
            active_rows.append(
                {"account_id": row["account_id"], "month": p, "mrr_amount": row["mrr_amount"]}
            )

    active_df = pd.DataFrame(active_rows)

    monthly_mrr = (
        active_df.groupby(["account_id", "month"], as_index=False)
        .agg(mrr_amount=("mrr_amount", "sum"))
    )

    customer_month = base.merge(monthly_mrr, on=["account_id", "month"], how="left")
    customer_month["mrr_amount"] = customer_month["mrr_amount"].fillna(0.0)
    customer_month["is_active"] = customer_month["mrr_amount"] > 0

    # Cohort info
    acc = accounts.copy()
    acc["cohort_month"] = acc["signup_date"].dt.to_period("M")

    customer_month = customer_month.merge(acc[["account_id", "cohort_month"]], on="account_id", how="left")
    customer_month["month_index"] = (customer_month["month"] - customer_month["cohort_month"]).apply(lambda x: x.n)

    return customer_month
