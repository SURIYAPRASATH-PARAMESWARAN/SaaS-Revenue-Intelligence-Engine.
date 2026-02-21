import matplotlib.pyplot as plt
import pandas as pd


def plot_mrr_with_naive_forecast(monthly_revenue, output_path, test_size=6):
    df = monthly_revenue.copy()
    df = df.sort_values("month")

    # --- Fix Period dtype properly ---
    if str(df["month"].dtype).startswith("period"):
        df["month"] = df["month"].dt.to_timestamp()
    else:
        df["month"] = pd.to_datetime(df["month"])

    series = df.set_index("month")["total_mrr"]

    train = series.iloc[:-test_size]
    test = series.iloc[-test_size:]

    # Naive forecast = last observed value repeated
    naive_value = train.iloc[-1]
    naive_forecast = pd.Series(
        [naive_value] * len(test),
        index=test.index
    )

    plt.figure(figsize=(12, 6))

    plt.plot(train.index, train.values, label="Historical (Train)", linewidth=2)
    plt.plot(test.index, test.values, label="Actual (Test)", linewidth=2)
    plt.plot(test.index, naive_forecast.values,
             linestyle="--",
             linewidth=2,
             label="Naive Forecast")

    plt.axvline(test.index[0], linestyle=":", color="black", alpha=0.6)

    plt.title("MRR Forecast Evaluation (Naive Baseline)", fontsize=14)
    plt.ylabel("Monthly Recurring Revenue")
    plt.xlabel("Month")

    plt.grid(alpha=0.3)
    plt.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
