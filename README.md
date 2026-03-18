# SaaS Revenue Intelligence & Forecasting Engine

End-to-end analytics pipeline that transforms raw subscription data into a revenue intelligence system — from ETL and cohort modeling through to benchmarked MRR forecasting.

> **Core question:** Can we forecast SaaS MRR better than naive persistence models?

---

## Business Context

SaaS companies run on Monthly Recurring Revenue. But the raw data — subscription tables, churn events, account records — is never analytics-ready out of the box. This project builds the full stack:

- Raw CSVs are not analytics-ready without proper interval expansion
- Cohort retention is frequently miscomputed without a proper fact table
- Revenue expansion vs contraction is invisible without indexed cohort matrices
- Forecasting without baseline benchmarking produces meaningless accuracy claims

---

## What It Builds

### 1. Customer-Month Fact Table

The foundation of all downstream analytics. Granularity: `(account_id, month)`.

| Column | Description |
|---|---|
| `mrr_amount` | Revenue allocated to this account-month |
| `is_active` | Boolean — whether account had active MRR |
| `cohort_month` | Month the account first signed up |
| `month_index` | Months elapsed since cohort_month |

**Key engineering decision:** Subscription intervals are expanded using a vectorized `explode()` pattern instead of row-by-row iteration — approximately 50–200× faster on real-scale datasets.

### 2. Cohort Matrices

**Logo cohort matrix** — account-level retention rate by cohort and month index.  
**Revenue cohort matrix** — MRR retention indexed to month 0. Values above 1.0 indicate net revenue expansion (upsell).

### 3. Forecasting Benchmark

All models are evaluated on a held-out final 6 months. Metrics: MAE, RMSE, MAPE.

| Model | Description |
|---|---|
| `naive_last` | Persistence — repeat last observed value |
| `moving_avg_3` | 3-month rolling mean |
| `seasonal_naive_12` | Repeat last 12-month season |
| `ridge_lag_3` | Ridge regression on lag-1, lag-2, lag-3 features |
| `arima_111` | ARIMA(1,1,1) via statsmodels |

**Result:** `ridge_lag_3` outperforms all baselines — RMSE 305,769 vs ARIMA at 1,874,653. The lag model captures MRR momentum directly; ARIMA struggles with the strong upward trend in this dataset.

---

## Pipeline Architecture

```
data/raw/
  ravenstack_accounts.csv
  ravenstack_subscriptions.csv
  ravenstack_churn_events.csv
  ravenstack_feature_usage.csv      ← optional
  ravenstack_support_tickets.csv    ← optional
        │
        ▼
src/transform/build_customer_month.py
  load_raw() → parse_dates() → build_customer_month()
        │
        ▼
src/metrics/cohorts.py
  build_monthly_revenue()
  build_logo_cohort_matrix()
  build_revenue_cohort_matrix()
        │
        ▼
src/forecast/baselines.py
  run_baselines()
  forecast_with_lags()    ← Ridge regression
  forecast_arima()        ← ARIMA(1,1,1), optional
        │
        ▼
outputs/
  tables/
    monthly_revenue.csv
    logo_cohort_matrix.csv
    revenue_cohort_matrix.csv
    forecast_model_comparison.csv
  figures/
    mrr_baseline_forecast.png
```

---

## Technical Decisions

**Ridge over OLS** — lag features in a time series are highly correlated by construction. Plain linear regression amplifies that multicollinearity. Ridge regularisation stabilises the coefficients without adding model complexity.

**MAPE with zero-guard** — the original naive MAPE implementation divided directly by actuals, producing `inf` on any zero-revenue month. The fix masks zero actuals and returns `NaN` on an empty mask rather than a misleading number.

**Required vs optional tables** — `load_raw()` separates tables into required (pipeline fails loudly if missing) and optional (warning + skip). This lets the core analytics run on 3 tables while supporting richer analysis when usage and ticket data are available.

**Pydantic v2 config** — all pipeline parameters (`test_size`, `n_lags`, `ridge_alpha`) live in a validated config object. Override via JSON file or CLI flags without touching source code.

---

## Tech Stack

Python 3.12 · pandas · scikit-learn · statsmodels · matplotlib · pydantic v2

---

## Project Structure

```
src/
  transform/
    build_customer_month.py   ← ETL + fact table
  metrics/
    cohorts.py                ← MRR + cohort analytics
  forecast/
    baselines.py              ← all forecasting models
  viz/
    plots.py                  ← forecast visualisation

data/raw/                     ← source CSVs (not committed)
outputs/
  tables/
  figures/

run_pipeline.py               ← single entry point
README.md
```

---

## How to Run

```bash
# Default run
python run_pipeline.py

# Custom holdout window
python run_pipeline.py --test-size 12

# Override config via JSON
python run_pipeline.py --config custom_config.json
```

Outputs are written to `outputs/tables/` and `outputs/figures/`.

---

## What's Next

The churn events, feature usage, and support ticket tables are loaded but not yet used analytically. Natural extensions:

- **Churn prediction** — binary classifier (XGBoost/LightGBM) using usage, support, and MRR trajectory features, evaluated with AUC-ROC and SHAP explanations
- **Customer health score** — composite signal combining feature adoption depth, support burden, and MRR momentum
- **LTV segmentation** — cohort-adjusted clustering to identify champion vs at-risk account profiles