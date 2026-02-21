import pandas as pd


def build_monthly_revenue(customer_month: pd.DataFrame) -> pd.DataFrame:
    monthly = (
        customer_month.groupby("month", as_index=False)
        .agg(
            total_mrr=("mrr_amount", "sum"),
            active_accounts=("is_active", "sum"),
        )
        .sort_values("month")
    )

    # growth ratios (not true retention; useful to show)
    monthly["prev_active"] = monthly["active_accounts"].shift(1)
    monthly["logo_growth_ratio"] = monthly["active_accounts"] / monthly["prev_active"]

    monthly["prev_mrr"] = monthly["total_mrr"].shift(1)
    monthly["revenue_growth_ratio"] = monthly["total_mrr"] / monthly["prev_mrr"]

    return monthly


def build_logo_cohort_matrix(customer_month: pd.DataFrame) -> pd.DataFrame:
    cohort_data = customer_month[customer_month["month_index"] >= 0].copy()

    cohort_summary = (
        cohort_data.groupby(["cohort_month", "month_index"])
        .agg(
            total_accounts=("account_id", "nunique"),
            active_accounts=("is_active", "sum"),
        )
        .reset_index()
    )

    cohort_summary["retention_rate"] = cohort_summary["active_accounts"] / cohort_summary["total_accounts"]

    return cohort_summary.pivot(index="cohort_month", columns="month_index", values="retention_rate")


def build_revenue_cohort_matrix(customer_month: pd.DataFrame) -> pd.DataFrame:
    cohort_data = customer_month[customer_month["month_index"] >= 0].copy()

    revenue_cohort = (
        cohort_data.groupby(["cohort_month", "month_index"])
        .agg(cohort_mrr=("mrr_amount", "sum"))
        .reset_index()
    )

    month0 = (
        revenue_cohort[revenue_cohort["month_index"] == 0][["cohort_month", "cohort_mrr"]]
        .rename(columns={"cohort_mrr": "month0_mrr"})
    )

    revenue_cohort = revenue_cohort.merge(month0, on="cohort_month", how="left")
    revenue_cohort["revenue_retention_rate"] = revenue_cohort["cohort_mrr"] / revenue_cohort["month0_mrr"]

    return revenue_cohort.pivot(index="cohort_month", columns="month_index", values="revenue_retention_rate")
