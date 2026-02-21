from pathlib import Path
import pandas as pd

from src.forecast.baselines import run_baselines, forecast_with_lags
from src.viz.plots import plot_mrr_with_naive_forecast

from src.transform.build_customer_month import (
    load_raw,
    parse_dates,
    build_customer_month,
)

from src.metrics.cohorts import (
    build_monthly_revenue,
    build_logo_cohort_matrix,
    build_revenue_cohort_matrix,
)


def main():
    data_dir = Path("data/raw")
    out_tables = Path("outputs/tables")
    out_figures = Path("outputs/figures")

    out_tables.mkdir(parents=True, exist_ok=True)
    out_figures.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------
    # 1️⃣ Load + Parse
    # ---------------------------------------------------
    tables = load_raw(data_dir)
    tables = parse_dates(tables)

    # ---------------------------------------------------
    # 2️⃣ Build customer-month fact table
    # ---------------------------------------------------
    customer_month = build_customer_month(
        tables["accounts"],
        tables["subscriptions"],
    )

    # ---------------------------------------------------
    # 3️⃣ Core metrics
    # ---------------------------------------------------
    monthly_revenue = build_monthly_revenue(customer_month)
    logo_matrix = build_logo_cohort_matrix(customer_month)
    revenue_matrix = build_revenue_cohort_matrix(customer_month)

    # ---------------------------------------------------
    # 4️⃣ Save core tables
    # ---------------------------------------------------
    monthly_revenue.to_csv(out_tables / "monthly_revenue.csv", index=False)
    logo_matrix.to_csv(out_tables / "logo_cohort_matrix.csv")
    revenue_matrix.to_csv(out_tables / "revenue_cohort_matrix.csv")

    # ---------------------------------------------------
    # 5️⃣ Forecasting (MRR)
    # ---------------------------------------------------
    mrr_series = monthly_revenue.set_index("month")["total_mrr"]

    # Baseline models
    baseline_scores = run_baselines(mrr_series, test_size=6)

    # Lag regression model
    lag_result = forecast_with_lags(
        mrr_series,
        test_size=6,
        n_lags=3,
    )

    lag_row = pd.DataFrame(
        [{
            "model": lag_result["model"],
            "MAE": lag_result["MAE"],
            "RMSE": lag_result["RMSE"],
            "MAPE": lag_result["MAPE"],
        }]
    )

    # Combine + sort
    model_comparison = pd.concat(
        [baseline_scores, lag_row],
        ignore_index=True,
    )

    model_comparison = model_comparison.sort_values("RMSE")

    # ---------------------------------------------------
    # 6️⃣ Clean for presentation (resume-ready numbers)
    # ---------------------------------------------------
    model_comparison["MAE"] = model_comparison["MAE"].round(0)
    model_comparison["RMSE"] = model_comparison["RMSE"].round(0)
    model_comparison["MAPE"] = (model_comparison["MAPE"] * 100).round(2)

    model_comparison.to_csv(
        out_tables / "forecast_model_comparison.csv",
        index=False,
    )

    # ---------------------------------------------------
    # 7️⃣ Forecast visualization
    # ---------------------------------------------------
    plot_mrr_with_naive_forecast(
        monthly_revenue,
        out_figures / "mrr_baseline_forecast.png",
        test_size=6,
    )

    # ---------------------------------------------------
    # 8️⃣ Logs
    # ---------------------------------------------------
    print("✅ Saved outputs:")
    print("📁 outputs/tables/")
    print(" - monthly_revenue.csv")
    print(" - logo_cohort_matrix.csv")
    print(" - revenue_cohort_matrix.csv")
    print(" - forecast_model_comparison.csv")
    print("📁 outputs/figures/")
    print(" - mrr_baseline_forecast.png")


if __name__ == "__main__":
    main()
