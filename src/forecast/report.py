from pathlib import Path
import pandas as pd

INP = Path("outputs/tables/forecast_baselines.csv")
OUT = Path("outputs/tables/forecast_baselines_pretty.csv")

df = pd.read_csv(INP)

df = df.rename(columns={"model": "Model", "MAE": "MAE", "RMSE": "RMSE", "MAPE": "MAPE"})
df["MAE"] = df["MAE"].round(2)
df["RMSE"] = df["RMSE"].round(2)
df["MAPE"] = (df["MAPE"] * 100).round(2)  # to %
df = df.sort_values("RMSE")

df.to_csv(OUT, index=False)

winner = df.iloc[0]
print("✅ Saved:", OUT)
print("🏆 Best baseline:", winner["Model"])
print("RMSE:", winner["RMSE"], "| MAE:", winner["MAE"], "| MAPE%:", winner["MAPE"])
