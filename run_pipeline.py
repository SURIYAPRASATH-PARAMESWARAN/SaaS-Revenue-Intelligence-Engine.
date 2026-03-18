"""
run_pipeline.py — SaaS Revenue Intelligence & Forecasting Engine

Entry point.  All configuration lives in PipelineConfig; pass
--config path/to/config.json to override defaults.

Usage
-----
  python run_pipeline.py
  python run_pipeline.py --config custom_config.json
  python run_pipeline.py --test-size 12
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

# ── optional pydantic v2 (graceful fallback to dataclass) ──────────────────
try:
    from pydantic import BaseModel, field_validator

    class PipelineConfig(BaseModel):
        data_dir:        Path = Path("data/raw")
        out_tables:      Path = Path("outputs/tables")
        out_figures:     Path = Path("outputs/figures")
        test_size:       int  = 6
        n_lags:          int  = 3
        ridge_alpha:     float = 1.0
        run_arima:       bool  = True

        @field_validator("test_size", "n_lags")
        @classmethod
        def positive(cls, v: int) -> int:
            if v < 1:
                raise ValueError("must be >= 1")
            return v

except ImportError:
    from dataclasses import dataclass

    @dataclass
    class PipelineConfig:                               # type: ignore[no-redef]
        data_dir:    Path  = Path("data/raw")
        out_tables:  Path  = Path("outputs/tables")
        out_figures: Path  = Path("outputs/figures")
        test_size:   int   = 6
        n_lags:      int   = 3
        ridge_alpha: float = 1.0
        run_arima:   bool  = True


# ── project imports ──────────────────────────────────────────────────────────
from src.forecast.baselines import (
    forecast_arima,
    forecast_with_lags,
    run_baselines,
)
from src.metrics.cohorts import (
    build_logo_cohort_matrix,
    build_monthly_revenue,
    build_revenue_cohort_matrix,
)
from src.transform.build_customer_month import (
    build_customer_month,
    load_raw,
    parse_dates,
)
from src.viz.plots import plot_mrr_with_naive_forecast


# ── logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ── helpers ───────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SaaS Revenue Intelligence Pipeline")
    parser.add_argument("--config",    type=Path, default=None)
    parser.add_argument("--test-size", type=int,  default=None)
    return parser.parse_args()


def _load_config(args: argparse.Namespace) -> PipelineConfig:
    cfg = PipelineConfig()
    if args.config and args.config.exists():
        raw = json.loads(args.config.read_text())
        cfg = PipelineConfig(**raw)  # type: ignore[call-arg]
    if args.test_size is not None:
        cfg.test_size = args.test_size          # CLI override
    return cfg


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> int:
    args = _parse_args()
    cfg  = _load_config(args)

    cfg.out_tables.mkdir(parents=True, exist_ok=True)
    cfg.out_figures.mkdir(parents=True, exist_ok=True)

    # ── 1. Load & parse ──────────────────────────────────────────────────────
    logger.info("Loading raw data from %s", cfg.data_dir)
    tables = load_raw(cfg.data_dir)
    tables = parse_dates(tables)

    # ── 2. Customer-month fact table ─────────────────────────────────────────
    logger.info("Building customer-month fact table …")
    customer_month = build_customer_month(tables["accounts"], tables["subscriptions"])

    # ── 3. Revenue & cohort metrics ──────────────────────────────────────────
    logger.info("Computing revenue and cohort metrics …")
    monthly_revenue  = build_monthly_revenue(customer_month)
    logo_matrix      = build_logo_cohort_matrix(customer_month)
    revenue_matrix   = build_revenue_cohort_matrix(customer_month)

    # ── 4. Save core tables ──────────────────────────────────────────────────
    monthly_revenue.to_csv(cfg.out_tables / "monthly_revenue.csv",         index=False)
    logo_matrix.to_csv    (cfg.out_tables / "logo_cohort_matrix.csv")
    revenue_matrix.to_csv (cfg.out_tables / "revenue_cohort_matrix.csv")

    # ── 5. Forecasting ───────────────────────────────────────────────────────
    logger.info("Running forecast models (test_size=%d) …", cfg.test_size)
    mrr_series = monthly_revenue.set_index("month")["total_mrr"]

    baseline_df = run_baselines(mrr_series, test_size=cfg.test_size)

    lag_result = forecast_with_lags(
        mrr_series, test_size=cfg.test_size, n_lags=cfg.n_lags, alpha=cfg.ridge_alpha
    )
    extra_rows = [{"model": lag_result["model"],
                   "MAE": lag_result["MAE"],
                   "RMSE": lag_result["RMSE"],
                   "MAPE": lag_result["MAPE"]}]

    if cfg.run_arima:
        arima_result = forecast_arima(mrr_series, test_size=cfg.test_size)
        if not pd.isna(arima_result["RMSE"]):
            extra_rows.append({"model": arima_result["model"],
                               "MAE":   arima_result["MAE"],
                               "RMSE":  arima_result["RMSE"],
                               "MAPE":  arima_result["MAPE"]})

    model_comparison = (
        pd.concat([baseline_df, pd.DataFrame(extra_rows)], ignore_index=True)
        .sort_values("RMSE")
        .reset_index(drop=True)
    )

    # Pretty-print for portfolio display
    display = model_comparison.copy()
    display["MAE"]  = display["MAE"].round(0).astype(int)
    display["RMSE"] = display["RMSE"].round(0).astype(int)
    display["MAPE"] = (display["MAPE"] * 100).round(2)
    display.to_csv(cfg.out_tables / "forecast_model_comparison.csv", index=False)

    # ── 6. Visualisation ────────────────────────────────────────────────────
    logger.info("Generating forecast plot …")
    plot_mrr_with_naive_forecast(
        monthly_revenue,
        cfg.out_figures / "mrr_baseline_forecast.png",
        test_size=cfg.test_size,
    )

    # ── 7. Summary ───────────────────────────────────────────────────────────
    winner = display.iloc[0]
    logger.info("=" * 60)
    logger.info("PIPELINE COMPLETE")
    logger.info("Best model : %s", winner["model"])
    logger.info("RMSE       : %s", winner["RMSE"])
    logger.info("MAE        : %s", winner["MAE"])
    logger.info("MAPE%%      : %s", winner["MAPE"])
    logger.info("=" * 60)

    print("\n📁 outputs/tables/")
    for f in sorted(cfg.out_tables.glob("*.csv")):
        print(f"   {f.name}")
    print("📁 outputs/figures/")
    for f in sorted(cfg.out_figures.glob("*.png")):
        print(f"   {f.name}")

    return 0


if __name__ == "__main__":
    sys.exit(main())